"""Fail-closed release of a reviewed D1500 extension; frozen D1000 validation83."""
from pathlib import Path
import json,shutil
from cloud.d1500_reproduction.audit import read,rows,sha,write,PINS
from research_lab.backend import fingerprint


def require_reviews(new_records,manifest,reviews,heldout):
    if len(new_records)!=500 or len({r['example_id'] for r in new_records})!=500:
        raise RuntimeError('Exact500-record addition population required')
    if manifest.get('pending_reviews')!=0:
        raise RuntimeError('Mandatory human review incomplete; do not train')
    if sum(manifest.get(k,0) for k in ('accepted_reviews','rejected_reviews','needs_revision_reviews','pending_reviews'))!=500:
        raise RuntimeError('Review decisions do not cover all500 additions')
    if manifest.get('source_sha256')!=fingerprint(new_records) or manifest.get('protected_population_sha256')!=fingerprint(heldout):
        raise RuntimeError('Review export is not bound to current source/holdout')
    source={r['example_id']:r for r in new_records};seen=set()
    for r in reviews:
        eid=r.get('record_id')
        if eid not in source or eid in seen or r.get('record_sha256')!=fingerprint(source[eid]) or r.get('decision')!='accepted':
            raise RuntimeError('Stale, duplicate or non-accepted review')
        if not r.get('reviewer') or not r.get('reviewed_at') or not r.get('reason'):
            raise RuntimeError('Authentic reviewer/date/reason required')
        for flag in ('citation_entailment_checked','source_processing_permitted','protected_semantic_screen_passed'):
            if r.get(flag) is not True:raise RuntimeError('Incomplete accepted review checks')
        if r.get('protected_population_sha256')!=fingerprint(heldout):raise RuntimeError('Wrong protected population')
        if source[eid]['answerability']=='unanswerable' and r.get('full_document_absence_verified') is not True:
            raise RuntimeError('Full-document absence review missing')
        seen.add(eid)
    if len(seen)!=manifest['accepted_reviews']:raise RuntimeError('Accepted review count differs')
    if not seen:raise RuntimeError('No approved addition; do not relabel/retrain D1000 as an extended dataset')
    return seen


def prepare(audit_root,review_dir,output):
    """No training side effect. Imports only completed authentic reviews.

    Original751 rows retain their previous mixed-quality descriptive authority;
    original83 validation IDs are frozen by the owner's10Nov instruction.
    New records require the existing strict bound-review importer.
    """
    from experiments import core
    from experiments.prepare_milestone_sft import messages
    from research_lab.datasets import validate_records
    audit_root=Path(audit_root);review_dir=Path(review_dir);output=Path(output)
    if output.exists():raise FileExistsError('Choose a new versioned release directory')
    report=read(audit_root/'execution.json');source=Path(report['data']['source_path'])
    assert sha(source)==PINS[source.name]
    data=rows(source);byid={r['example_id']:r for r in data}
    old=read(audit_root/'historical/bundle/manifest.json');cfg=read(audit_root/'historical/config.json')
    original=set(old['train_ids'])|set(old['validation_ids'])|{r['record_id'] for r in old['excluded']}
    assert len(original)==1000
    new=[r for r in data if r['example_id'] not in original]
    validation=[byid[i] for i in old['validation_ids']]
    gold=rows(report['source_proof']['gold_path']);held=validation+[g for g in gold if g.get('split') in ('test','dev')]
    imported=read(review_dir/'manifest.json');accepted_reviews=rows(review_dir/'reviews.jsonl')
    assert sha(review_dir/'reviews.jsonl')==imported['reviews_sha256']
    approved=require_reviews(new,imported,accepted_reviews,held)
    checked,failed=validate_records([r for r in new if r['example_id'] in approved],read(report['source_proof']['schema_path']),{r['record_id']:r for r in accepted_reviews},held)
    if failed or len(checked)!=len(approved):raise RuntimeError('Imported approvals fail established structural/leakage checks')
    token=read(audit_root/'tokenisation_diagnostic.json')
    if token.get('historical_encodings_exact_match') is not True or token.get('historical_split_exact_match') is not True:
        raise RuntimeError('Exact historical preprocessing reproduction required')
    potential=read(audit_root/'diagnostic_potential_split_NOT_RELEASED.json')
    encodable=set(potential['train_ids'])|set(potential['validation_ids'])
    addition_ids=sorted(approved & encodable)
    if not addition_ids:raise RuntimeError('No approved addition passes original common-model token/mask rules')
    train_ids=old['train_ids']+addition_ids;val_ids=old['validation_ids']
    assert len(val_ids)==83 and set(train_ids).isdisjoint(val_ids)
    assert not ({core.common.norm(byid[i]['question']) for i in train_ids}&{core.common.norm(byid[i]['question']) for i in val_ids})
    core.config=lambda:cfg
    tok=core.load_tokenizer('ministral3b')
    output.mkdir(parents=True,mode=0o700);bundle=output/'bundle';bundle.mkdir()
    for split,ids in [('train',train_ids),('validation',val_ids)]:
        core.write_rows(bundle/f'ministral3b-{split}.jsonl',[{'source_record_id':i,**core.encode_training(tok,messages(byid[i]),2048)} for i in ids])
    manifest={'run_id':'d1500-exact-d1000-20261110-r1','source_rows':1500,'source_jsonl_sha256':sha(source),'eligible_rows':len(train_ids)+83,'train_ids':train_ids,'validation_ids':val_ids,'models':cfg['models'],'prompt_version':old['prompt_version'],'review_manifest_sha256':sha(review_dir/'manifest.json'),'new_approved_training_rows':len(addition_ids),'validation_policy':'Owner-fixed original83; no new90/10 resplit','original_exclusions':old['excluded'],'excluded_new_by_disposition':{'human_rejected':imported['rejected_reviews'],'needs_revision':imported['needs_revision_reviews'],'approved_but_length_or_mask_excluded':len(approved)-len(addition_ids)},'all_new_training_rows_bound_reviewed':True,'training_ready':True}
    write(bundle/'manifest.json',manifest);write(bundle/'bundle_hashes.json',{p.name:sha(p) for p in bundle.glob('*.jsonl')});write(output/'config.json',cfg)
    shutil.copytree(audit_root/'historical/evaluation',output/'evaluation')
    write(output/'release_receipt.json',{'training_rows':len(train_ids),'validation_rows':83,'new_approved_rows':len(addition_ids),'source_rows':1500,'training_started':False,'bundle_manifest_sha256':sha(bundle/'manifest.json')})
    return manifest


def execute(root,historical_versions,persist=None):
    """Reuses unchanged D1000 worker; never substitutes a runtime or base model.

    `persist` must publish to a NEW private D1500 location with readback. It is
    called before models, after smoke and after full training/inference. The
    caller supplies existing authorised Kaggle/Colab persistence, never v445.
    """
    import importlib.metadata,os
    root=Path(root).resolve()
    from cloud.d1500_reproduction.audit import RUN_ID
    if RUN_ID not in str(root):raise RuntimeError('New versioned D1500 root required; never historical D1000')
    if persist is None:
        from cloud.d1500_reproduction.storage import publish_stage
        persist=publish_stage
    release=read(root/'release_receipt.json')
    if release['new_approved_rows']<1 or release['validation_rows']!=83:
        raise RuntimeError('No reviewed D1500 extension release')
    actual={k:importlib.metadata.version(k) for k in historical_versions}
    if actual!=historical_versions:raise RuntimeError('Historical runtime versions differ; no silent substitution')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or torch.cuda.get_device_properties(0).total_memory<10_000_000_000:
        raise RuntimeError('Isolated hosted CUDA GPU with sufficient VRAM required')
    if not Path('/kaggle/working').is_dir() and not Path('/content').is_dir():raise RuntimeError('No local GPU/CPU training')
    from cloud.d1000.train_worker import run
    persist(root,'released_before_model_load')
    run(root,'ministral3b',smoke_only=True);persist(root,'original_two_step_smoke_complete')
    run(root,'ministral3b',smoke_only=False);persist(root,'full_training_and_frozen_inference_complete')
