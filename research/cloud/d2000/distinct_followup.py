"""Bounded distinct-question pass over unchanged, already-approved complete pages.

No new documents or paragraph promotion. Candidates remain human-review pending.
"""
from copy import deepcopy
from difflib import SequenceMatcher
import hashlib
import json

MODE='same-approved-full-pages-distinct-questions/1'
MAX_PACKAGES=24


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def page_keys(package):
    return {(package['document']['filename'],str(e['page'])) for e in package['evidence']}


def plan(packages, state, fast, accepted, excluded, protected, *, original_remaining):
    if original_remaining!=0 or state.get('status')!='source_exhausted' or state.get('active') or state.get('kelly_active') or state.get('blocked_providers'):
        raise RuntimeError('Original queue must be terminal and exhausted first')
    if any(j.get('distinct_followup_mode')==MODE for j in state['jobs'].values()):
        raise RuntimeError('One follow-up plan only; do not repeatedly repackage evidence')
    blocked=set()
    for p in packages:
        for jobs in (state['jobs'],fast.get('jobs',{})):
            job=jobs.get(p['id'])
            if job and job.get('status') not in ('completed','excluded'):blocked.update(page_keys(p))
    questions=[]
    for row in accepted+[e['row'] for e in excluded if isinstance(e.get('row'),dict)]:
        evidence=row.get('evidence_text',[])
        questions.append((row,{(row.get('policy_id'),str(e.get('page'))) for e in evidence}))
    reference=digest([{'id':r.get('example_id'),'question':r.get('question'),'answer':r.get('answer')} for r,_ in questions])
    eligible=[]
    for p in packages:
        job=state['jobs'].get(p['id'],{})
        if (p['document'].get('insurer')!='Hastings Direct' or job.get('status')!='completed'
                or not job.get('request_sha256') or page_keys(p)&(protected|blocked)):
            continue
        prior=[{'question':r['question'],'answer':r['answer']} for r,keys in questions if keys&page_keys(p)]
        for excluded_item in excluded:
            item=excluded_item.get('item',{})
            if (excluded_item.get('package_id')==p['id'] and not isinstance(excluded_item.get('row'),dict)
                    and isinstance(item.get('question'),str) and isinstance(item.get('answer'),str)):
                prior.append({'question':item['question'],'answer':item['answer']})
        # Never silently truncate the previous-QA exclusions or source context.
        if not prior or len(prior)>40 or len(json.dumps(prior,ensure_ascii=False).encode())>24000:continue
        q=deepcopy(p);q['source_package_id']=p['id'];q['id']=p['id']+':distinct-qa-v1:'+reference[:16]
        q['previous_qa']=prior;q['distinct_followup_mode']=MODE
        eligible.append(q)
    # Predetermine coverage-oriented ordering, never rank generated outcomes.
    # Python's stable sort retains original package order on exact ties.
    queue=sorted(eligible,key=lambda p:(len(p['previous_qa']),-len(p['context'].encode())))[:MAX_PACKAGES]
    result={'mode':MODE,'source_records':len(accepted),'reference_sha256':reference,'packages':queue,
            'new_documents':0,'human_review_required':True,'semantic_novelty_verified':False,
            'eligible_package_pool':len(eligible),
            'selection':'Fewest previous QA references, then fullest unchanged context, then original source order; no output-based ranking'}
    result['sha256']=digest(result)
    return result


def verify_plan(value, packages):
    if (value.get('mode')!=MODE or value.get('new_documents')!=0 or not value.get('human_review_required')
            or value.get('semantic_novelty_verified') is not False or len(value['packages'])>MAX_PACKAGES
            or digest({k:v for k,v in value.items() if k!='sha256'})!=value['sha256']):
        raise RuntimeError('Invalid bounded follow-up plan')
    original={p['id']:p for p in packages}
    for p in value['packages']:
        source=original[p['source_package_id']]
        if (p['context']!=source['context'] or p['document']!=source['document'] or p['evidence']!=source['evidence']
                or p['document']['insurer']!='Hastings Direct' or p.get('distinct_followup_mode')!=MODE
                or p['id']!=source['id']+':distinct-qa-v1:'+value['reference_sha256'][:16]):
            raise RuntimeError('Follow-up changed source context or identity')
    if len({p['id'] for p in value['packages']})!=len(value['packages']):raise RuntimeError('Repeated follow-up package')
    return value['packages']


def prompt(original, package):
    return (original+'\nThis is a separately recorded distinct-question follow-up over the SAME complete policy pages. '
        'The previously generated QA below is an exclusion list, not policy evidence. Do not repeat its facts, '
        'paraphrase its questions, or merely change names/scenarios. New examples must address different supported '
        'provisions or materially different conditions. This separately labelled follow-up requests only answerable '
        'examples with substantive claims explicitly supported by the policy context. Do not fill space with '
        'unsupported questions or generic abstentions. Produce fewer than four when appropriate. '
        'Use only the original policy context below as evidence; do not infer facts from the previous answers. '
        'All candidates remain unverified pending human review.\nPREVIOUS QA TO AVOID:\n'
        +json.dumps(package['previous_qa'],ensure_ascii=False)+'\nORIGINAL COMPLETE POLICY CONTEXT:\n'+package['context'])


def extra_reasons(row, accepted, prior_qa=()):
    # This pass cannot fill the target with additional generic abstentions.
    if row.get('answerability')!='answerable':return ['followup_requires_positive_supported_answer']
    question=' '.join(row['question'].casefold().split())
    for previous in prior_qa:
        prior_question=' '.join(previous['question'].casefold().split())
        match=SequenceMatcher(None,question,prior_question)
        if question==prior_question or (match.quick_ratio()>=.85 and match.ratio()>=.85):
            return ['followup_repeats_prior_or_excluded_question']
    text=' '.join(row['answer'].casefold().split());tokens=set(text.split())
    for old in accepted:
        if old.get('source_id')!=row.get('source_id'):continue
        prior=' '.join(old['answer'].casefold().split());other=set(prior.split())
        if text==prior or (tokens and other and len(tokens&other)/len(tokens|other)>=.8):return ['followup_duplicate_answer']
        match=SequenceMatcher(None,text,prior)
        if match.quick_ratio()>=.85 and match.ratio()>=.85:return ['followup_near_duplicate_answer']
    return []
