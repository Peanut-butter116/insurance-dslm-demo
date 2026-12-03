"""New D1500-only private storage. Never addresses historical model/results v445."""
from pathlib import Path
import json,tarfile,tempfile,time
from cloud.d1500_reproduction.audit import sha,write,read,RUN_ID
STORE='scarletthe0116/uk-motor-d1500-reproduction-20261110-r1'

def publish_stage(root,label):
    from kaggle import api
    from cloud.d1000.storage import info
    root=Path(root).resolve()
    if RUN_ID not in str(root) or not (Path('/kaggle/working').is_dir() or Path('/content').is_dir()):
        raise RuntimeError('New hosted D1500 run only')
    api.authenticate();owned=root/'private_persistence_receipt.json';prior=read(owned) if owned.exists() else None
    try:head=info(api,STORE)
    except Exception as error:
        status=getattr(getattr(error,'response',None),'status_code',None)
        if status!=404 and '404' not in str(error):raise
        head=None
    if head is not None and (not prior or not head.is_private or head.current_version_number!=prior['version']):
        raise RuntimeError('Unknown/stale D1500 storage owner; no overwrite')
    if prior and head is None:raise RuntimeError('Prior private D1500 storage missing')
    with tempfile.TemporaryDirectory(prefix='d1500-private-stage-') as tmp:
        stage=Path(tmp)
        with tarfile.open(stage/'artifacts.bin','w:gz') as tar:
            for path in root.rglob('*'):
                if not path.is_file() or path==owned:continue
                if 'checkpoints' in path.parts:
                    cp=next((a for a in path.parents if a.name.startswith('checkpoint-')),None)
                    if cp is None or not (cp/'COMPLETE.json').exists():continue
                tar.add(path,arcname=str(path.relative_to(root)),recursive=False)
        write(stage/'progress.json',{'run_id':RUN_ID,'stage':label,'artifacts_sha256':sha(stage/'artifacts.bin'),'release_manifest_sha256':sha(root/'bundle/manifest.json'),'new_private_store':STORE,'historical_store_touched':False})
        write(stage/'dataset-metadata.json',{'id':STORE,'title':'D1500 exact D1000 reproduction 20261110 r1','licenses':[{'name':'other'}]})
        if head is None:result=api.dataset_create_new(str(stage),public=False,quiet=True,convert_to_csv=False,dir_mode='tar')
        else:result=api.dataset_create_version(str(stage),version_notes=label,quiet=True,convert_to_csv=False,delete_old_versions=False,dir_mode='tar')
        if getattr(result,'error',None):raise RuntimeError('Private D1500 publish rejected')
        for _ in range(60):
            current=info(api,STORE)
            if not current.is_private:raise RuntimeError('D1500 output is not private')
            if api.dataset_status(STORE)=='ready' and (head is None or current.current_version_number>head.current_version_number):
                with tempfile.TemporaryDirectory(prefix='d1500-private-readback-') as dest:
                    for name in ('progress.json','artifacts.bin'):
                        api.dataset_download_file(STORE+'/'+str(current.current_version_number),name,path=dest,quiet=True,force=True,unzip=True)
                        if sha(Path(dest)/name)!=sha(stage/name):raise RuntimeError('D1500 private readback differs')
                receipt={'dataset':STORE,'version':current.current_version_number,'private':True,'readback_verified':True,'run_id':RUN_ID,'stage':label}
                write(owned,receipt);return receipt
            time.sleep(10)
        raise RuntimeError('Private D1500 persistence did not complete; stop')
