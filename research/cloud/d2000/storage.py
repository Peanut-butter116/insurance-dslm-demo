"""D2000-only private persistence and single-create writer ownership.

Research artifacts remain in the authorised Kaggle/Colab VM; never a laptop.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from cloud.d1000.storage import info

ALLOWED = {'scarletthe0116/uk-motor-qa-d2000-checkpoints',
           'scarletthe0116/uk-motor-qa-d2000-training',
           'scarletthe0116/uk-motor-qa-d2000-writer-v1'}


def cloud_root(platform):
    if platform == 'kaggle' and Path('/kaggle/working').is_dir() and os.environ.get('KAGGLE_KERNEL_RUN_TYPE'):
        return Path('/kaggle/working')
    if platform == 'colab':
        import google.colab
        if Path('/content').is_dir() and os.environ.get('COLAB_RELEASE_TAG'):
            return Path('/content/d2000')
    raise RuntimeError('Authorised Kaggle or Colab cloud runtime required')


def verify_file(api,dataset,version,path):
    from cloud.d1000.export import sha
    expected=sha(path)
    with tempfile.TemporaryDirectory(prefix='d2000-readback-') as tmp:
        api.dataset_download_file(dataset+'/'+str(version),path.name,path=tmp,quiet=True,force=True,unzip=True)
        if sha(Path(tmp)/path.name)!=expected:raise RuntimeError('Private cloud readback differs')


def publish(folder,dataset,create=False):
    if dataset not in ALLOWED:raise RuntimeError('Write outside isolated D2000 stores refused')
    platform=os.environ.get('D2000_CLOUD_PLATFORM','kaggle');cloud_root(platform)
    from kaggle import api
    folder=Path(folder)
    (folder/'dataset-metadata.json').write_text(json.dumps({'id':dataset,'title':dataset.split('/')[1],
        'licenses':[{'name':'other'}]}))
    previous=None
    if create:
        result=api.dataset_create_new(str(folder),public=False,quiet=True,convert_to_csv=False,dir_mode='tar')
    else:
        previous=info(api,dataset);assert previous.is_private is True
        result=api.dataset_create_version(str(folder),version_notes='D2000 private checkpoint',quiet=True,
            convert_to_csv=False,delete_old_versions=False,dir_mode='tar')
    if getattr(result,'error',None):raise RuntimeError('D2000 persistence upload rejected; no write retry')
    for _ in range(36):
        try:
            meta=info(api,dataset)
            if meta.is_private is not True:raise RuntimeError('Private persistence required')
            if api.dataset_status(dataset)=='ready' and (create or meta.current_version_number>previous.current_version_number):
                for path in folder.iterdir():
                    if path.is_file() and path.name!='dataset-metadata.json':verify_file(api,dataset,meta.current_version_number,path)
                return {'dataset':dataset,'version':meta.current_version_number,'private':True,'readback_verified':True}
        except Exception as error:
            # Metadata provisioning after a single acknowledged create may lag.
            code=getattr(getattr(error,'response',None),'status_code',None)
            if not create or code not in (403,404):raise
        time.sleep(10)
    raise RuntimeError('Cloud readback not verified; no further requests')


def acquire_writer(base):
    """Same VM can resume; an existing unknown lease is never deleted/stolen."""
    from kaggle import api
    dataset='scarletthe0116/uk-motor-qa-d2000-writer-v1'
    proof=Path(base)/'writer_receipt.json'
    if proof.exists():
        owner=json.loads(proof.read_text());meta=info(api,dataset)
        if not meta.is_private or meta.current_version_number!=owner['version']:
            raise RuntimeError('D2000 writer lease changed')
        with tempfile.TemporaryDirectory() as tmp:
            api.dataset_download_file(dataset+'/'+str(owner['version']),'owner.json',path=tmp,quiet=True,force=True,unzip=True)
            actual=hashlib.sha256((Path(tmp)/'owner.json').read_bytes()).hexdigest()
        if actual!=owner['owner_sha256']:raise RuntimeError('D2000 writer ownership differs')
        return owner
    folder=Path(base)/'writer_claim';folder.mkdir(parents=True,exist_ok=False)
    (folder/'owner.json').write_text(json.dumps({'session':str(uuid.uuid4()),'authority':'owner_d2000_generation_20261109',
        'platform':os.environ['D2000_CLOUD_PLATFORM']}))
    receipt=publish(folder,dataset,create=True)
    receipt['owner_sha256']=hashlib.sha256((folder/'owner.json').read_bytes()).hexdigest()
    proof.write_text(json.dumps(receipt,indent=2))
    return receipt
