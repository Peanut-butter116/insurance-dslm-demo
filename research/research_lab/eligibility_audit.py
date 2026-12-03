"""Read existing authorised private files; write a private queue and safe counts.

This does not approve data, edit source records, generate examples or train.
"""
from collections import Counter
from difflib import SequenceMatcher
import argparse
import hashlib
import json
from pathlib import Path
from experiments import core
from research_lab.backend import private_path,fingerprint

PAYLOAD=('question','context','answer','answerability','abstention_reason','evidence_text')


def visible_hash(row):return fingerprint({k:row.get(k) for k in PAYLOAD})


def audit(accepted, candidates, gold, schema, output, reviews=None, validation=None):
    import jsonschema
    out=private_path(output)
    if out.exists():raise FileExistsError('Choose a fresh private audit directory')
    inputs={label:Path(p) for label,p in [('accepted',accepted),('candidates',candidates),('gold',gold),('schema',schema)]}
    if validation:inputs['validation']=Path(validation)
    data={key:core.rows(p) for key,p in inputs.items() if key!='schema'}
    contract=json.loads(inputs['schema'].read_text());validator=jsonschema.Draft202012Validator(contract)
    held=data.get('validation',[])+[g for g in data['gold'] if g.get('split') in ('test','dev')]
    held_pages={(c['doc_file'],str(c['page'])) for g in held for c in g.get('gold_citations',[])}
    held_pages |= {(c['policy_id'],str(c['page'])) for g in held for c in g.get('evidence_text',[])}
    by_id={};duplicate_inputs=0;conflicts=set()
    for row in data['accepted']+data['candidates']:
        eid=row['example_id']
        if eid in by_id:
            if visible_hash(row)==visible_hash(by_id[eid]):duplicate_inputs+=1
            else:conflicts.add(eid)
        else:by_id[eid]=row
    duplicate_pairs=[];heldout_overlap=set();diagnostics={};prior=[]
    approved_reviews={r['record_id']:r for r in core.rows(reviews)} if reviews else {}
    from eval.abstention import is_abstention_assertion
    for eid,row in by_id.items():
        reasons=[]
        if eid in conflicts:reasons.append('conflicting_record_identity')
        if not validator.is_valid(row):reasons.append('schema_invalid')
        question=core.common.norm(row['question'])
        for other_id,other_q in prior:
            matcher=SequenceMatcher(None,question,other_q)
            if matcher.quick_ratio()>=.85 and matcher.ratio()>=.85:
                duplicate_pairs.append((eid,other_id));reasons.append('near_duplicate_question');break
        prior.append((eid,question))
        for g in held:
            matcher=SequenceMatcher(None,question,core.common.norm(g['question']))
            if matcher.quick_ratio()>=.85 and matcher.ratio()>=.85:
                heldout_overlap.add(eid);reasons.append('heldout_question_overlap');break
        if any((e.get('policy_id'),str(e.get('page'))) in held_pages for e in row.get('evidence_text',[])):
            reasons.append('heldout_evidence_page_overlap')
        allowed={e.get('citation_id') for e in row.get('evidence_text',[])}
        if row.get('unresolved_citations') or any(c not in allowed for c in row.get('citation_ids',[])):
            reasons.append('unresolved_citation_id')
        if row.get('answerability')=='answerable' and (not row.get('citation_ids') or any(c not in row['answer'] for c in row['citation_ids'])):
            reasons.append('citation_missing_from_answer')
        if any(e.get('citation_id','!missing!') not in row['context'] or ' '.join(e.get('text','').split()) not in ' '.join(row['context'].split()) for e in row.get('evidence_text',[])):
            reasons.append('evidence_not_model_visible')
        if row.get('answerability') not in ('answerable','unanswerable'):reasons.append('invalid_refusal_label')
        refused=is_abstention_assertion(row['answer'],abstain_sentence=core.common.ABSTAIN_SENTENCE,citation_re=core.common.CITATION_RE)
        if refused and row.get('answerability')=='answerable':reasons.append('answerable_refusal_requires_review')
        if row.get('answerability')=='unanswerable' and not row.get('abstention_reason'):reasons.append('unanswerable_reason_missing')
        review=approved_reviews.get(eid,{})
        if (review.get('record_sha256')!=fingerprint(row) or review.get('decision')!='accepted'
                or not review.get('reviewer') or not review.get('reviewed_at')
                or not review.get('citation_entailment_checked') or not review.get('source_processing_permitted')
                or not review.get('protected_semantic_screen_passed')
                or review.get('protected_population_sha256')!=fingerprint(held)):
            reasons.append('current_bound_review_missing')
        if row.get('answerability')=='unanswerable' and review.get('full_document_absence_verified') is not True:
            reasons.append('full_document_absence_review_missing')
        diagnostics[eid]={'reasons':sorted(set(reasons)),'record_sha256':fingerprint(row),
            'human_review_status':row.get('human_review_status'),'source_validation_status':row.get('validation_status')}
    eligible=[eid for eid,d in diagnostics.items() if not d['reasons']]
    reason_counts=Counter(reason for d in diagnostics.values() for reason in d['reasons'])
    out.mkdir(parents=True,mode=0o700)
    core.write_rows(out/'candidate_union.jsonl',list(by_id.values()))
    core.write_json(out/'eligibility_private.json',diagnostics)
    queue=[{'record_id':eid,'record_sha256':fingerprint(row),'input':row,
            'blocking_reasons':diagnostics[eid]['reasons'],'human_correctness':None,'human_citation_support':None,
            'decision':None,'reviewer':None,'reviewed_at':None,'reason':None,
            'citation_entailment_checked':None,'source_processing_permitted':None,
            'protected_semantic_screen_passed':None,'full_document_absence_verified':None,
            'protected_population_sha256':fingerprint(held)} for eid,row in by_id.items() if eid not in eligible]
    core.write_json(out/'review_queue.json',queue)
    manifest={'schema':'november-private-eligibility-audit-v1','input_files':{k:{'sha256':core.sha(p),'records':len(data[k]) if k in data else None} for k,p in inputs.items()},
        'union_records':len(by_id),'identical_repeated_records_collapsed':duplicate_inputs,'conflicting_ids':len(conflicts),
        'heldout_questions':len(held),'heldout_population_sha256':fingerprint(held),
        'frozen_validation_rows':len(data.get('validation',[])),
        'frozen_motor_test_questions':sum(g.get('split')=='test' and g.get('line')=='motor' for g in data['gold']),
        'near_duplicate_pairs':len(duplicate_pairs),'heldout_question_overlap_records':len(heldout_overlap),
        'source_human_review_statuses':dict(Counter(r.get('human_review_status','unknown') for r in by_id.values())),
        'pretokenisation_review_eligible':len(eligible),'verified_training_rows':None,
        'shortfall_to_2000_before_tokenisation':max(0,2000-len(eligible)),
        'tokenisation_status':'NOT_RUN; exact pinned tokenizer required','reason_counts':dict(reason_counts),
        'review_queue_records':len(queue),'human_reviews_performed':0,'generation_calls':0,
        'note':'No current bound review is inferred from legacy acceptance. Validation83 remains separate; source count is not train count.'}
    manifest['private_output_hashes']={p.name:core.sha(p) for p in out.iterdir() if p.is_file()}
    core.write_json(out/'manifest.json',manifest)
    for p in out.iterdir():p.chmod(0o600)
    return manifest


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('accepted','candidates','gold','schema','output'):ap.add_argument('--'+name,required=True)
    ap.add_argument('--reviews');ap.add_argument('--validation')
    args=ap.parse_args();print(json.dumps(audit(**vars(args)),indent=2))
