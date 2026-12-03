# D1500 reviewed reproduction, fresh base, private persistence, exact historical worker.
import os,sys,json,hashlib,tarfile,zipfile,subprocess,time
from pathlib import Path
assert Path('/kaggle/working').is_dir(),'Kaggle hosted execution only'
RUN_ID='d1500-exact-d1000-20261110-r1'
STORE='scarletthe0116/uk-motor-d1500-reproduction-20261110-r1'
EXPECTED_RELEASE_ARCHIVE='6ecd89654243279ee08ecdc3cb6af12ec79244c587580815206c194d62222620'
EXPECTED_RELEASE_PROGRESS='2462321d36dfc7c7441eaa5896126bac6967d3de21fdbbc369863a982e353eaa'
work=Path('/kaggle/working');logroot=work/'d1500_resume100_runtime_setup';logroot.mkdir(exist_ok=True)
def event(name,**kw):
    record={'event':name,'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw}
    print(json.dumps(record,sort_keys=True),flush=True);(logroot/'status.json').write_text(json.dumps(record,indent=2))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
event('d1500_training_bootstrap_started',provider_calls=0)
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['KAGGLE_API_TOKEN']=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
except Exception as error:
    event('d1500_checkpoint_credential_unavailable',error_type=type(error).__name__,required_existing_secret='KAGGLE_API_TOKEN',training_started=False)
    raise RuntimeError('Attach existing KAGGLE_API_TOKEN to this private notebook before GPU work') from None
# Isolate the historical torch build from Kaggle's preinstalled cu130 stack.
venv=work/'d1500_resume100_runtime';assert not venv.exists(),'Runtime bootstrap already attempted; inspect before replay'
subprocess.run([sys.executable,'-m','venv','--without-pip','--system-site-packages',str(venv)],check=True)
python=venv/'bin/python'
subprocess.run([str(python),'-m','pip','--version'],check=True)
with (logroot/'install.log').open('w') as log:
    subprocess.run([str(python),'-m','pip','install','torch==2.11.0+cu128','torchvision==0.26.0+cu128','torchaudio==2.11.0+cu128','--index-url','https://download.pytorch.org/whl/cu128'],stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run([str(python),'-m','pip','install','transformers==5.19.0','peft==0.21.2','bitsandbytes==0.50.2','accelerate==1.15.0','tokenizers==0.23.3','mistral-common==1.13.1','jinja2==3.1.6','kaggle==2.2.5','jsonschema','sentencepiece','protobuf','tiktoken==0.14.0'],stdout=log,stderr=subprocess.STDOUT,check=True)
# Owner-authorised recovery only after Colab session manager proved no active sessions.
restore=r"""import json,sys,os,hashlib,tarfile,zipfile,tempfile
from pathlib import Path
from kaggle import api
from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
api.authenticate()
def info(slug):
    r=ApiGetDatasetRequest();r.owner_slug,r.dataset_slug=slug.split('/')
    with api.build_kaggle_client() as c:return c.datasets.dataset_api_client.get_dataset(r)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
store='scarletthe0116/uk-motor-d1500-reproduction-20261110-r1'
head=info(store);assert head.is_private is True and head.current_version_number==8,'Stale recovery pin; stop'
assert info('scarletthe0116/uk-motor-d1000-models-results').current_version_number==445
root=Path('/kaggle/working/d1500-exact-d1000-20261110-r1/resume100-20261111-kaggle1');assert not root.exists();root.mkdir(parents=True)
with tempfile.TemporaryDirectory() as tmp:
    for name in ('progress.json','artifacts.bin'):api.dataset_download_file(store+'/8',name,path=tmp,quiet=True,force=True,unzip=True)
    meta=json.loads((Path(tmp)/'progress.json').read_text());archive=Path(tmp)/'artifacts.bin'
    assert meta['run_id']=='d1500-exact-d1000-20261110-r1' and meta['stage']=='full_complete_optimizer_checkpoint'
    assert sha(archive)==meta['artifacts_sha256']=='9a350b855ee992f0303edbf947cbc7968c90148a6f06ed4aee984b12873f3c7f'
    assert meta['release_manifest_sha256']=='8dec2a5aae862950306c331a41c98b900c20cb4413517d701be0a081827ec7b1'
    with tarfile.open(archive,'r:gz') as t:
        for item in t:
            p=Path(item.name);assert not p.is_absolute() and '..' not in p.parts and item.isfile()
            dest=root/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(t.extractfile(item).read())
assert sha(root/'bundle/manifest.json')==meta['release_manifest_sha256']
cp=root/'runs/ministral3b/full/checkpoints/checkpoint-100'
assert json.loads((cp/'COMPLETE.json').read_text())=={'step':100,'complete':True}
state=json.loads((cp/'trainer_state.json').read_text());assert state['global_step']==100 and state['max_steps']==306
assert state['epoch']==0.6552006552006552
for name in ('optimizer.pt','scheduler.pt','rng_state.pth','training_args.bin','adapter_model.safetensors','adapter_config.json'):assert (cp/name).is_file() and (cp/name).stat().st_size>0
checkpoints=list((cp.parent).glob('checkpoint-*'));assert max(int(p.name.split('-')[-1]) for p in checkpoints)==100
for p in checkpoints:assert json.loads((p/'COMPLETE.json').read_text())['complete'] is True
assert json.loads((root/'runs/ministral3b/smoke/receipt.json').read_text())['passed'] is True
assert not (root/'runs/ministral3b/full/receipt.json').exists()
code=Path('/kaggle/working/d1500_resume100_code');assert not code.exists();code.mkdir()
assert sha(root/'prepared_training_code.zip')==json.loads((root/'code_bundle_receipt.json').read_text())['sha256']
with zipfile.ZipFile(root/'prepared_training_code.zip') as z:
    for item in z.infolist():
        p=Path(item.filename);assert not p.is_absolute() and '..' not in p.parts
    z.extractall(code)
assert sha(code/'cloud/d1000/train_worker.py')=='153654444ed5189bd7f0dfba8bb7d003c1770b855286cd2241ba4557b2ee03ab'
import torch
assert torch.cuda.is_available() and torch.cuda.get_device_name(0)=='Tesla T4','Exact FP16 T4 resume only'
receipt={'dataset':store,'version':8,'private':True,'readback_verified':True,'run_id':meta['run_id'],'stage':'known_terminal_colab_resume100_handoff','input_archive_sha256':meta['artifacts_sha256']}
(root/'private_persistence_receipt.json').write_text(json.dumps(receipt,indent=2))
(root/'resume100_receipt.json').write_text(json.dumps({'previous_session_terminal_proof':'2026-11-11T17:33Z Colab runtime ended; session manager No active sessions','source_version':8,'checkpoint_step':100,'lost_unsaved_steps_at_least':19,'optimizer_rng_present':True,'historical_trainer_unchanged':True},indent=2))
print(json.dumps({'event':'d1500_resume100_verified','step':100,'total_steps':306,'training_rows':1221,'validation_rows':83,'optimizer_rng_present':True}),flush=True)
os.environ['PYTHONPATH']=str(code);sys.path.insert(0,str(code))
from cloud.d1500_reproduction.gpu_coordinator import main
main(root,code)
"""
resume_path=logroot/'restore_resume100.py';resume_path.write_text(restore)
child_env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
subprocess.run([str(python),str(resume_path)],env=child_env,check=True)
