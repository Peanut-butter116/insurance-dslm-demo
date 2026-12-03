"""Diagnostic only: reproduce original encodings; never releases pending rows."""
from pathlib import Path
import collections,hashlib,json,tarfile
from cloud.d1500_reproduction.audit import read,rows,sha,write

def run(out):
    from experiments import core
    from experiments.prepare_milestone_sft import messages,grouped_split
    from transformers import AutoTokenizer
    out=Path(out);history=out/'historical';cfg=read(history/'config.json');old=read(history/'bundle/manifest.json')
    audited=read(out/'execution.json')
    original=rows(audited['data']['original_source_path'])
    source=Path(audited['data']['source_path'])
    data=sorted(rows(source),key=lambda r:r['example_id']);oldids={r['example_id'] for r in original}
    report={'status':'DIAGNOSTIC_ONLY_NOT_TRAINING_READY','source_rows':1500,'actual_training_rows':None,'actual_validation_rows':None,'mandatory_pending_reviews':500,'training_started':False,'model_loaded':False}
    # TrainingArguments are from the owner's hash-verified immutable archive,
    # never an arbitrary untrusted pickle or model-weight load.
    argsfiles=list((history/'runs/ministral3b/full/checkpoints').glob('checkpoint-*/training_args.bin'))
    if argsfiles:
        import torch
        path=max(argsfiles,key=lambda p:int(p.parent.name.split('-')[-1]))
        args=torch.load(path,map_location='cpu',weights_only=False)
        d=args.to_dict();write(out/'historical_training_arguments.json',d)
        report['historical_training_arguments']={k:d.get(k) for k in ('optim','lr_scheduler_type','warmup_ratio','warmup_steps','weight_decay','adam_beta1','adam_beta2','adam_epsilon','max_grad_norm','per_device_train_batch_size','gradient_accumulation_steps','num_train_epochs','learning_rate','seed','data_seed','save_strategy','save_steps','bf16','fp16','dataloader_drop_last','gradient_checkpointing','load_best_model_at_end')}
        report['historical_training_arguments_sha256']=sha(path)
    else:
        from transformers import TrainingArguments
        import importlib.metadata
        assert importlib.metadata.version('transformers')=='5.19.0'
        keys=('optim','lr_scheduler_type','warmup_ratio','warmup_steps','weight_decay','adam_beta1','adam_beta2','adam_epsilon','max_grad_norm','dataloader_drop_last')
        report['historical_training_arguments']={k:str(TrainingArguments.__dataclass_fields__[k].default) if k in TrainingArguments.__dataclass_fields__ else 'NOT_PRESENT_IN_HISTORICAL_LIBRARY_DATACLASS' for k in keys}
        report['historical_training_arguments_evidence']='Reconstructed from unchanged D1000 source and exact transformers5.19.0 dataclass defaults; serialized arguments absent from retained archive'
        write(out/'historical_training_arguments_reconstructed.json',report['historical_training_arguments'])
    # Read exact old encodings without loading adapters or optimizer weights.
    archive=Path(read(out/'execution.json')['d1000']['archive_path']);old_encoded={}
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if member.isfile() and member.name.startswith('bundle/') and member.name.endswith(('-train.jsonl','-validation.jsonl')):
                key=Path(member.name).name.split('-')[0]
                old_encoded.setdefault(key,{})
                for line in tar.extractfile(member):
                    r=json.loads(line);eid=r.pop('source_record_id');old_encoded[key][eid]=r
    gold=rows(history/'evaluation/gold.jsonl')
    protected={(c['doc_file'],str(c['page'])) for g in gold if g['split'] in ('test','dev') for c in g['gold_citations']}
    blocked={r['example_id'] for r in data if any((e['policy_id'],str(e['page'])) in protected for e in r['evidence_text'])}
    enc={};failures={};details={}
    for key,spec in cfg['models'].items():
        try:
            kw={'fix_mistral_regex':True} if spec['class']=='mistral3' else {}
            tok=AutoTokenizer.from_pretrained(spec['id'],revision=spec['revision'],**kw);enc[key]={};lengths={}
            for r in data:
                ms=messages(r);n=len(core.token_ids(tok,ms));lengths[r['example_id']]=n
                if n<=cfg['training']['max_length']:enc[key][r['example_id']]=core.encode_training(tok,ms,cfg['training']['max_length'])
            details[key]={'model':spec,'tokenizer_class':type(tok).__name__,'chat_template_sha256':hashlib.sha256(str(tok.chat_template).encode()).hexdigest(),'encodable_rows':len(enc[key]),'over_length':sum(n>2048 for n in lengths.values()),'archived_original_encodings_match':all(enc[key].get(eid)==payload for eid,payload in old_encoded.get(key,{}).items()),'archived_encoding_rows':len(old_encoded.get(key,{}))}
        except Exception as e:
            failures[key]={'error_type':type(e).__name__,'reason':str(e)[:500]}
    good=[k for k in enc if k not in failures]
    assert set(good)=={'qwen3b','ministral3b','smollm1b7'},'Historical model preflight population differs'
    assert all(details[k]['archived_original_encodings_match'] and details[k]['archived_encoding_rows']==834 for k in good),'Historical original encoding changed'
    common=set.intersection(*(set(enc[k]) for k in good))-blocked
    original_eligible=[r for r in original if r['example_id'] in common]
    old_train,old_val=grouped_split(original_eligible,cfg['seed'],cfg['validation_fraction'])
    assert old_train==old['train_ids'] and old_val==old['validation_ids'],'Historical751/83 split differs'
    eligible=[r for r in data if r['example_id'] in common]
    train,val=grouped_split(eligible,cfg['seed'],cfg['validation_fraction'])
    excluded=[{'record_id':r['example_id'],'rule':'protected_supporting_page_overlap' if r['example_id'] in blocked else 'whole_record_over_2048_or_mask_incompatible'} for r in data if r['example_id'] not in common]
    write(out/'diagnostic_filter_exclusions.json',excluded)
    write(out/'diagnostic_potential_split_NOT_RELEASED.json',{'status':'NOT_REVIEWED_NOT_TRAINING_READY','seed':0,'train_ids':train,'validation_ids':val,'original_validation_ids':old_val,'frozen83_holdout_training_ceiling':len(common)-83,'note':'No actual D1500 train/validation release; final choice and bound reviews required.'})
    report.update(models=details,model_preflight_failures=failures,historical_encodings_exact_match=True,historical_split_exact_match=True,conditional_all_source_filter_counts={'eligible':len(eligible),'excluded':dict(collections.Counter(r['rule'] for r in excluded)),'potential_grouped90_10_train':len(train),'potential_grouped90_10_validation':len(val),'new_encodable_eligible_before_review':sum(r['example_id'] not in oldids for r in eligible)},original_actual_train_rows=751,original_actual_validation_rows=83)
    write(out/'tokenisation_diagnostic.json',report)
    print(json.dumps({'event':'d1500_tokenisation_diagnostic',**report},sort_keys=True),flush=True)
    return report
