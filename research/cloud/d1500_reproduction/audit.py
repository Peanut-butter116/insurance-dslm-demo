"""Hosted, read-only D1500/D1000 reconstruction; never starts training or APIs."""
from pathlib import Path
import collections,hashlib,importlib.metadata,json,tarfile,time

RUN_ID='d1500-exact-d1000-20261110-r1'
D1000_ARCHIVE='976b98ac2b1ccc0d1bae15d570d30ca733e831b8e1cf447043cbe80a98149a12'
GOLD='233befbf343d93fcef52aa6983e7c34508d531ca203ae9efcd0a7b3ede678234'
PINS={'uk_motor_qa_d1500.csv':'c8364a1665365f66c1f9767ca2aab48e3f3baa12cd10518ed2a5e23fb7c9970e',
'uk_motor_qa_d1500.jsonl':'15bf087fe912519e36228da0d946881302eefc64a55fb6a6781f6eb63350abf2',
'uk_motor_qa_d1500_manifest.json':'fda6271d3463205713169c7677ae65bf2e334f77e315b5b06a37cabd9aac6ba4',
'uk_motor_qa_d1500_quality_report.json':'a4eb62004b34990b1e6aa39d172da637ad33bcc842c629fe327bbfe22e267940'}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');p.chmod(0o600)
def only(paths,label):
    items=list(paths)
    if len(items)!=1:raise RuntimeError(f'Expected one {label}, found{len(items)}')
    return items[0]

def main(mount='/kaggle/input',output=None):
    if not Path('/kaggle/working').is_dir() and not Path('/content').is_dir():raise RuntimeError('Hosted execution only')
    mount=Path(mount);out=Path(output or '/kaggle/working/'+RUN_ID)
    if out.exists():raise FileExistsError('Run output already exists; choose a new run identifier')
    out.mkdir(parents=True,mode=0o700)
    report={'run_id':RUN_ID,'training_started':False,'training_rows_released':0,'validation_rows_released':0,'judge_calls':0,'generation_calls':0,'full_training_completed':False,'status':'AUDITING'}
    write(out/'execution.json',report)
    source=only(mount.rglob('uk_motor_qa_d1500.jsonl'),'D1500 JSONL');home=source.parent
    for name,pin in PINS.items():assert sha(home/name)==pin,name
    manifest=read(home/'uk_motor_qa_d1500_manifest.json');quality=read(home/'uk_motor_qa_d1500_quality_report.json')
    for name,pin in manifest['files'].items():assert sha(home/name)==pin
    data=rows(source);byid={r['example_id']:r for r in data};assert len(data)==len(byid)==1500 and len(manifest['record_ids'])==1500
    assert [r['example_id'] for r in data]==manifest['record_ids']
    prior_source=only(mount.rglob('uk_motor_qa_d1000.jsonl'),'original D1000 JSONL')
    prior_manifest=read(prior_source.parent/'uk_motor_qa_d1000_manifest.json')
    for name,pin in prior_manifest['files'].items():assert sha(prior_source.parent/name)==pin
    assert prior_manifest['files']['uk_motor_qa_d1000.csv']=='faec491822ce60758d1705fe0f1b71621eaf8dd34f9f9b8168eca001b1acd6b3'
    assert len({hashlib.sha256((r['question']+'\0'+r['context']+'\0'+r['answer']).encode()).hexdigest() for r in data})==1500
    prior=rows(prior_source);original={r['example_id']:r for r in prior};assert len(original)==1000
    assert all(byid[k]==v for k,v in original.items()),'Historical original record changed'
    new=[r for r in data if r['example_id'] not in original]
    assert len(new)==500
    generated=collections.Counter(r['generation_model'] for r in new);assert generated=={'openai/gpt-oss-120b':180,'grok-4.6':320}
    report['data']={'source_rows':1500,'original_rows':1000,'new_rows':500,'new_by_model':dict(generated),'source_path':str(source),'original_source_path':str(prior_source),'hashes':PINS,'all_original_records_equal':True,'unique_ids':1500,'training_ready_export':quality['training_ready']}
    progress=only((p for p in mount.rglob('progress.json') if read(p).get('artifacts_sha256')==D1000_ARCHIVE),'D1000 progress')
    # Later evaluation protocols retain the original config protocol but progress may differ.
    archive=progress.parent/'artifacts.bin';assert sha(archive)==D1000_ARCHIVE
    selected=out/'historical'
    with tarfile.open(archive,'r|gz') as tar:
        for item in tar:
            name=item.name
            keep=(name in ('config.json','bundle/manifest.json','bundle/bundle_hashes.json') or name.startswith('evaluation/') or name.startswith('runs/ministral3b/') and (name.endswith(('configuration.json','training.json','receipt.json','training_args.bin','tokenizer_config.json','chat_template.jinja','adapter_config.json','trainer_state.json'))))
            if not item.isfile() or not keep:continue
            path=Path(name)
            if path.is_absolute() or '..' in path.parts:raise RuntimeError('Unsafe archive name')
            dest=selected/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(tar.extractfile(item).read())
    cfg=read(selected/'config.json');historical=read(selected/'bundle/manifest.json');configuration=read(selected/'runs/ministral3b/configuration.json')
    assert cfg==read(Path(__file__).parents[1]/'d1000/config.json')
    assert historical['eligible_rows']==834 and len(historical['train_ids'])==751 and len(historical['validation_ids'])==83
    assert set(historical['train_ids']).isdisjoint(historical['validation_ids'])
    assert sha(selected/'bundle/manifest.json')=='d412f592d023c5be246c741cf0d04361eb8096f2ec5d8f0ce265603eb72acb32'
    validation=[original[i] for i in historical['validation_ids']]
    configuration['actual_optimizer']='UNRECOVERED_PENDING_TRAINING_ARGS_INSPECTION'
    write(out/'d1000_configuration.json',configuration)
    write(out/'historical_validation_record_ids.json',historical['validation_ids'])
    write(out/'historical_exclusions.json',historical['excluded'])
    report['d1000']={'archive_path':str(archive),'archive_sha256':D1000_ARCHIVE,'input_checkpoint':445,'source_rows':1000,'eligible':834,'train':751,'validation':83,'exclusions':dict(collections.Counter(r['reason'] for r in historical['excluded'])),'model':cfg['models']['ministral3b'],'training':cfg['training'],'configuration':configuration,'bundle_manifest_sha256':sha(selected/'bundle/manifest.json'),'evaluation_manifest':read(selected/'evaluation/manifest.json')}
    full_manifest=only(mount.rglob('migration_manifest.json'),'full447 manifest');migration=read(full_manifest);assert migration['format']==1
    fullarchive=full_manifest.parent/'checkpoint.bin';assert sha(fullarchive)==migration['archive_sha256']
    extracted=out/'source_proof';verified={}
    with tarfile.open(fullarchive,'r|gz') as tar:
        for item in tar:
            if not item.isfile():continue
            name=item.name;h=hashlib.sha256();payload=[]
            keep=migration['files'].get(name)==GOLD or name.endswith('/config/dataset_schema.json')
            f=tar.extractfile(item)
            for part in iter(lambda:f.read(1024*1024),b''):
                h.update(part)
                if keep:payload.append(part)
            assert h.hexdigest()==migration['files'][name],name
            verified[name]=h.hexdigest()
            if keep:
                path=extracted/name
                if Path(name).is_absolute() or '..' in Path(name).parts:raise RuntimeError('Unsafe source archive')
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b''.join(payload))
    assert verified==migration['files']
    goldfile=only((p for p in extracted.rglob('*.jsonl') if sha(p)==GOLD),'frozen full gold')
    gold=rows(goldfile);schemafile=next(extracted.rglob('dataset_schema.json'));schema=read(schemafile)
    candidates=out/'new_500_candidates.jsonl';candidates.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in new));candidates.chmod(0o600)
    empty=out/'empty_accepted.jsonl';empty.write_text('')
    validationfile=out/'frozen_d1000_validation.jsonl';validationfile.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in validation));validationfile.chmod(0o600)
    from research_lab.eligibility_audit import audit
    from research_lab.review_import import import_training_reviews
    from research_lab.backend import fingerprint
    eligibility=audit(empty,candidates,goldfile,schemafile,out/'eligibility',validation=validationfile)
    held=validation+[g for g in gold if g.get('split') in ('test','dev')]
    imported=import_training_reviews(new,out/'eligibility/review_queue.json',schema,held,out/'review_import')
    assert imported['accepted_reviews']==0 and imported['pending_reviews']==500
    write(out/'outstanding_review_ids.json',[{'record_id':r['example_id'],'record_sha256':fingerprint(r),'generation_model':r['generation_model']} for r in new])
    report['eligibility']=eligibility;report['review_import']=imported
    report['source_proof']={'checkpoint_archive_path':str(fullarchive),'archive_sha256':migration['archive_sha256'],'verified_files':len(verified),'all_file_hashes_match':True,'gold_path':str(goldfile),'schema_path':str(schemafile),'all_rows_source_provenance_present':all(bool(r.get('provenance')) and bool(r.get('evidence_text')) for r in data)}
    packages={}
    for name in ('torch','transformers','peft','bitsandbytes','accelerate','tokenizers','mistral-common','jinja2'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    import torch
    report['environment']={'packages':packages,'cuda_available':torch.cuda.is_available(),'gpus':[{'name':torch.cuda.get_device_name(i),'vram_bytes':torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())],'model_loaded':False,'gpu_training_started':False}
    report['status']='BLOCKED_MANDATORY_HUMAN_REVIEW'
    report['actual_d1500_train_rows']=None;report['actual_d1500_validation_rows']=None
    report['private_outputs']={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}
    write(out/'execution.json',report)
    print(json.dumps({'event':'d1500_reproduction_audit','status':report['status'],'source_rows':1500,'original_rows':1000,'new_rows':500,'pending_reviews':500,'accepted_reviews':0,'d1000_train_rows':751,'d1000_validation_rows':83,'environment':report['environment'],'d1000_configuration':{k:v for k,v in configuration.items() if k!='bundle'},'source_files_verified':len(verified),'review_reason_counts':eligibility['reason_counts'],'private_output':str(out),'training_started':False,'judge_calls':0}),flush=True)
    return report
