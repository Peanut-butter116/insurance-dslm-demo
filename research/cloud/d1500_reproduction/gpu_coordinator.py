"""Single hosted writer around the unchanged historical trainer; no judging."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,time

def main(root,code):
    root=Path(root).resolve();code=Path(code).resolve()
    assert Path('/kaggle/working').is_dir() or Path('/content').is_dir(), 'Hosted only'
    assert 'd1500-exact-d1000-20261110-r1' in str(root)
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    sys.path.insert(0,str(code))
    from cloud.d1500_reproduction.audit import read,write,rows,sha
    from cloud.d1500_reproduction.release import require_reviews
    from cloud.d1500_reproduction.storage import publish_stage
    from cloud.d1000.storage import info
    from kaggle import api
    import importlib.metadata
    api.authenticate()
    assert info(api,'scarletthe0116/uk-motor-d1000-models-results').current_version_number==445
    expected=read(root/'runtime_expected.json')
    actual={k:importlib.metadata.version(k) for k in expected}
    assert actual==expected, 'Exact historical package versions required'
    import torch
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert torch.cuda.get_device_properties(0).total_memory>=10_000_000_000
    assert sha(code/'cloud/d1000/train_worker.py')=='153654444ed5189bd7f0dfba8bb7d003c1770b855286cd2241ba4557b2ee03ab'
    manifest=read(root/'bundle/manifest.json');release=read(root/'release_receipt.json')
    assert len(manifest['train_ids'])==release['training_rows'] and len(manifest['validation_ids'])==83
    assert manifest['all_new_training_rows_bound_reviewed'] is True and release['new_approved_rows']>0
    proofs=root/'release_proof';source=rows(root/'review_evidence/source/uk_motor_qa_d1500.jsonl')
    assert sha(root/'review_evidence/source/uk_motor_qa_d1500.jsonl')==read(root/'frozen_input_hashes.json')['uk_motor_qa_d1500.jsonl']
    original=set(manifest['train_ids'][:751])|set(manifest['validation_ids'])|{r['record_id'] for r in manifest['original_exclusions']}
    assert len(original)==1000
    new=[r for r in source if r['example_id'] not in original]
    held=rows(proofs/'frozen_d1000_validation.jsonl')+[g for g in rows(proofs/'gold_v2.jsonl') if g.get('split') in ('test','dev')]
    imported=read(root/'review_evidence/review_import/manifest.json')
    accepted=rows(root/'review_evidence/review_import/reviews.jsonl')
    assert sha(root/'review_evidence/review_import/reviews.jsonl')==imported['reviews_sha256']
    approved=require_reviews(new,imported,accepted,held)
    assert set(manifest['train_ids'][751:])<=approved
    assert [r['example_id'] for r in rows(proofs/'frozen_d1000_validation.jsonl')]==manifest['validation_ids']
    env=dict(os.environ,PYTHONPATH=str(code),HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
    def event(name,**kw):
        data={'event':name,'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw}
        print(json.dumps(data,sort_keys=True),flush=True);write(root/'gpu_progress.json',data)
    event('d1500_gpu_preflight_passed',gpu=torch.cuda.get_device_name(0),vram_bytes=torch.cuda.get_device_properties(0).total_memory,versions=actual,training_rows=release['training_rows'],validation_rows=83)
    publish_stage(root,'gpu_runtime_matched_before_smoke')
    for mode in ('smoke','full'):
        args=[sys.executable,'-m','cloud.d1000.train_worker','--root',str(root),'--model','ministral3b']
        if mode=='smoke':args.append('--smoke-only')
        event('d1500_'+mode+'_started',training_rows=release['training_rows'],validation_rows=83)
        with (root/(mode+'_worker.log')).open('w') as log:
            process=subprocess.Popen(args,cwd=code,env=env,stdout=log,stderr=subprocess.STDOUT)
            known=set();last_persist=time.monotonic()
            while process.poll() is None:
                time.sleep(30)
                completed={str(p.relative_to(root)) for p in root.glob('runs/ministral3b/'+mode+'/checkpoints/checkpoint-*/COMPLETE.json')}
                if completed-known:
                    event('d1500_checkpoint_complete',mode=mode,completed_checkpoints=sorted(completed))
                    publish_stage(root,mode+'_complete_optimizer_checkpoint');known=completed;last_persist=time.monotonic()
                # During frozen inference preserve partial responses periodically.
                responses=root/'runs/ministral3b/sft-responses.jsonl'
                if mode=='full' and responses.exists() and time.monotonic()-last_persist>=600:
                    event('d1500_frozen_inference_progress',saved_sft_responses=sum(1 for _ in responses.open()))
                    publish_stage(root,'partial_frozen_inference');last_persist=time.monotonic()
            if process.returncode:
                event('d1500_'+mode+'_failed',exit_code=process.returncode,private_log=str(root/(mode+'_worker.log')))
                publish_stage(root,mode+'_failed_no_automatic_retry')
                raise RuntimeError(mode+' worker failed; inspect exact private failure before any retry')
        receipt=read(root/'runs/ministral3b'/mode/'receipt.json');assert receipt['passed'] is True
        if mode=='smoke':
            event('d1500_smoke_passed',metrics=read(root/'runs/ministral3b/smoke/training.json'))
            publish_stage(root,'original_two_step_smoke_complete')
        else:
            assert read(root/'runs/ministral3b/COMPLETE.json')['status']=='complete'
            event('d1500_full_training_and_inference_complete',training={k:v for k,v in read(root/'runs/ministral3b/full/training.json').items() if k!='log_history'},judge_calls=0)
            publish_stage(root,'full_training_and_frozen_inference_complete')
    assert info(api,'scarletthe0116/uk-motor-d1000-models-results').current_version_number==445

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--code',required=True);a=p.parse_args();main(a.root,a.code)
