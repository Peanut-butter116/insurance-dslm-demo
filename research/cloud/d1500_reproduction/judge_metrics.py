"""D1500 namespaced mapping with the original deterministic metric definitions."""
import collections
import csv
import json
from pathlib import Path
import statistics
from cloud.single_judge_fast.protocol import PROTOCOL,select,rows


def response_key(model, condition, qid):
    from cloud.d1500_reproduction.judge_audit import digest
    return (digest(model), condition, qid)


def summarise(root,candidates,votes,provider_order=('gemini','groq'),
              selection_protocol=PROTOCOL,methodology=None):
    from experiments import core
    root=Path(root).resolve()
    if not root.is_relative_to(Path('/kaggle/working')):
        raise RuntimeError('Private hosted D1500 metrics only')
    from cloud.d1500_reproduction.judge_audit import RUN_ID, ADAPTER, digest
    if RUN_ID not in str(root):raise RuntimeError('D1500 run scope differs')
    identities={}
    for task,meta in candidates:
        identity=meta['identity']
        if identity['run_id']!=RUN_ID or identity['adapter_sha256']!=ADAPTER or meta['input_sha256']!=digest(task) or task['evaluation_id']!=digest(identity)[:24]:
            raise RuntimeError('Candidate identity differs')
        key=response_key(meta['model'],meta['condition'],meta['qid'])
        if key in identities or task['evaluation_id'] in identities.values():
            raise RuntimeError('Duplicate namespaced candidate')
        identities[key]=task['evaluation_id']
    from cloud.d1500_reproduction.judge_audit import sha
    for _,meta in candidates:
        if any(sha(root/name)!=expected for name,expected in meta['identity']['input_hashes'].items()):
            raise RuntimeError('Metric input differs from bound task')
    valid_ids=set(identities.values())
    if set(votes)!=set(provider_order) or any(set(v)-valid_ids for v in votes.values()):
        raise RuntimeError('Vote belongs to another population')
    out=root/'d1500_judging/results';out.mkdir(parents=True,exist_ok=True)
    ab=core.load_module('_fast_abstention','eval/abstention.py')
    gold={g['id']:g for g in rows(root/'evaluation/gold.jsonl')}
    contexts={r['qid']:r for r in rows(root/'evaluation/contexts.jsonl')}
    if len(gold)!=76 or sum(bool(g['answerable']) for g in gold.values())!=67 or not set(gold).issubset(contexts):
        raise RuntimeError('Frozen metric population differs')
    cfg=json.loads((root/'config.json').read_text());chosen={};results=[]
    for provider in provider_order:
        for ident,vote in votes[provider].items():
            if ident in chosen and provider_order==('grok','gemini'):
                raise RuntimeError('Multiple primary Kelly votes for one response')
            chosen[ident]=(provider,vote)
    mean=lambda xs:statistics.mean(x for x in xs if x is not None) if any(x is not None for x in xs) else None
    for key,spec in [('ministral3b',cfg['models']['ministral3b'])]:
        for condition in ('base','base-rag','sft','sft-rag'):
            path=root/'runs'/key/(('sft' if condition.startswith('sft') else 'base')+'-responses.jsonl')
            responses={r['qid']:r for r in rows(path) if r['condition']==condition}
            parsed=resolved=ncite=answerable_refused=unanswerable_refused=covered=0
            correctness=[];support=[];citation=[];assign=collections.Counter();rag=condition.endswith('-rag')
            for q,g in gold.items():
                r=responses.get(q)
                if r is None:continue
                answer=r['answer'];refused=ab.is_abstention_assertion(answer,abstain_sentence=core.common.ABSTAIN_SENTENCE,citation_re=core.common.CITATION_RE)
                check=core.rag.verify_citations(answer,contexts[q]['chunks']);parsed+=int(refused or check['n_total']>0)
                if g['answerable']:answerable_refused+=int(refused)
                else:unanswerable_refused+=int(refused)
                if rag:resolved+=check['n_supported'];ncite+=check['n_total']
                ident=identities.get(response_key(r['model'],condition,q))
                if ident in chosen:
                    provider,v=chosen[ident];covered+=1;assign[provider]+=1
                    correctness.append(v['correctness']);support.append(v['evidence_support'])
                    if rag:citation.extend(c['support'] for c in v.get('citation_assessments',[]))
            available=len(responses)==76;refusals=answerable_refused+unanswerable_refused
            row={'protocol':selection_protocol,'model':spec['id'],'condition':condition,'available':available,
                 'benchmark_questions':76,'responses':len(responses),'missing_responses':76-len(responses),
                 'judged':covered,'missing_judgements':76-covered if available else None,
                 'groq_selected':assign['groq'],'gemini_selected':assign['gemini'],
                 'correctness':mean(correctness),'correctness_scored':sum(x is not None for x in correctness),
                 'reference_support':mean(support),'citation_support':mean(citation) if rag else None,
                 'parse_rate':parsed/76 if available else None,'citation_resolution':resolved/ncite if rag and ncite else None,
                 'citation_denominator':ncite if rag else None,'answerable_denominator':67,'unanswerable_denominator':9,
                 'appropriate_refusals':unanswerable_refused if available else None,
                 'unnecessary_refusals':answerable_refused if available else None,
                 'false_refusal_rate':answerable_refused/67 if available else None,
                 'correct_refusal_rate':unanswerable_refused/9 if available else None,
                 'over_refusal_rate':answerable_refused/67 if available else None,
                 'judge_coverage':covered/76 if available else None,
                 'actual_training_rows':1221 if condition.startswith('sft') else None,
                 'refusal_correctness':unanswerable_refused/refusals if available and refusals else None,
                 'balanced_abstention':.5*((67-answerable_refused)/67+unanswerable_refused/9) if available else None}
            results.append(row)
            if 'grok' in provider_order:
                row['grok_selected']=assign['grok']
    (out/'comparison.json').write_text(json.dumps(results,indent=2))
    with (out/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    selected={ident:{'provider':p,'request_sha256':v['request_sha256']} for ident,(p,v) in chosen.items()}
    (out/'selected_votes.json').write_text(json.dumps(selected,sort_keys=True))
    return {'protocol':selection_protocol,'run_id':RUN_ID,'adapter_sha256':ADAPTER,
            'unique_judged':len(chosen),'remaining_eligible':len(candidates)-len(chosen),
            'unjudged_responses':304-len(chosen),'excluded_by_original_blinding_rule':304-len(candidates),
            'selected_provider_counts':dict(collections.Counter(p for p,v in chosen.values())),
            'methodological_limitation':methodology or 'Original single valid judgement selection, Groq-first if both valid; new D1500 votes only. Hosted aliases do not establish immutable weight equality. Source count and Groq/Kelly generator/source composition are confounded. Missing judgement scores remain null/Pending.',
            'historical':{'responses':912,'uniquely_judged':833,'unresolved':79},
            'conditions':4,'eligible_coverage_complete':len(chosen)==len(candidates),
            'all_responses_judged':len(chosen)==304}
