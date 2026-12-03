"""Kelly-only source generation adapter; preserves the original candidate and validation path.

Executed only in the authorised private Kaggle or Colab CPU. Original Groq/Gemini usage files are
immutable. New paid-token accounting is kept separately, including reasoning.
"""
import collections
import hashlib
from decimal import Decimal
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

MODEL = 'grok-4.6'
MODEL_CONTEXT = 500_000  # Published upstream context; not an output-token claim.
CEILING = Decimal('33')
MARGIN = Decimal('1')
# Entire context charged at the higher published rate, doubled conservatively.
REQUEST_RESERVE = Decimal('6')
GROQ_LEDGER = 'eae2b6aee9b7349a25f4a5b1d6eed6e2bc128a27a4dec3a73b77b3daa55ecc0d'
GROQ_PAUSE = 1794334796.829747


def measured_cost(usage):
    """Never discount cache; count extra/ambiguous reasoning conservatively."""
    keys = ('prompt_tokens', 'completion_tokens', 'total_tokens')
    if any(type(usage.get(k)) is not int or usage[k] < 0 for k in keys):
        raise ValueError('Complete token usage required; retain entire reservation')
    reasoning = usage.get('completion_tokens_details', {}).get('reasoning_tokens', 0)
    if type(reasoning) is not int or reasoning < 0:
        raise ValueError('Invalid reasoning usage; retain entire reservation')
    p, c, total = (usage[k] for k in keys)
    # Some APIs include reasoning in completion_tokens, others exclude it.
    # Count it twice if ambiguous; overestimation is deliberate.
    output = max(c + reasoning, total - p)
    return (Decimal(p)*2 + Decimal(output)*6)/1_000_000


def require_continuation_credit(ledger, available_usd, newly_committed_usd='0'):
    """Fresh balance includes legacy uncertainty plus all new continuation costs.

    Never release old holds merely because an owner reports a current balance.
    This check supplements, rather than replaces, the original lifetime ceiling.
    """
    if available_usd is None:
        raise RuntimeError('Fresh owner-confirmed credit balance required')
    available = Decimal(str(available_usd))
    newly_committed = Decimal(str(newly_committed_usd))
    if not available.is_finite() or available < 0 or not newly_committed.is_finite() or newly_committed < 0:
        raise ValueError('Nonnegative finite continuation credit required')
    held = sum((Decimal(e['charged_upper_usd']) for e in ledger['entries']
                if e.get('status') != 'usage_recorded'), Decimal('0'))
    required = held + newly_committed + REQUEST_RESERVE + MARGIN
    if required > available:
        raise RuntimeError(f'Continuation credit blocked: {required} required including retained holds; {available} available')
    return {'available_usd': str(available), 'retained_holds_usd': str(held),
            'new_committed_usd': str(newly_committed), 'next_request_reserve_usd': str(REQUEST_RESERVE),
            'safety_margin_usd': str(MARGIN)}


def continuation_envelope(ledger, available_usd):
    """Persist the start boundary so restarting a batch cannot reset its credit."""
    def digest(entries):
        return hashlib.sha256(json.dumps(entries,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if available_usd is None:
        raise RuntimeError('Fresh owner-confirmed credit balance required')
    scope=ledger.get('continuation_20261118')
    if scope is None:
        scope={'entry_start':len(ledger['entries']), 'available_usd':str(available_usd),
               'prefix_sha256':digest(ledger['entries'])}
    start=scope['entry_start']
    if (type(start) is not int or not 0 <= start <= len(ledger['entries'])
            or digest(ledger['entries'][:start]) != scope['prefix_sha256']
            or Decimal(str(available_usd)) != Decimal(scope['available_usd'])):
        raise RuntimeError('Continuation credit boundary changed; explicit reconciliation required')
    legacy={'entries':ledger['entries'][:start]}
    committed=sum((Decimal(e['charged_upper_usd']) for e in ledger['entries'][start:]), Decimal('0'))
    if ledger.get('continuation_budget_reconciliations'):
        from cloud.d2000.resume_accounting import check as check_reconciled_credit
        check_reconciled_credit(ledger,scope,str(REQUEST_RESERVE),str(MARGIN))
    else:
        require_continuation_credit(legacy,scope['available_usd'],committed)
    ledger['continuation_20261118']=scope
    return scope


def reserve_credit(ledger, request_hash):
    if ledger.get('ceiling_usd') != '33' or ledger.get('promo_expiry') != 'never':
        raise RuntimeError('Owner credit configuration differs')
    from cloud.d2000.kelly_quarantine import approved_unknowns
    allowed=approved_unknowns(ledger)
    if any(e.get('status') in ('reserved', 'unknown') and e.get('request_sha256') not in allowed for e in ledger['entries']):
        raise RuntimeError('Unresolved Kelly request; no replay or second writer')
    if any(e['request_sha256'] == request_hash for e in ledger['entries']):
        raise RuntimeError('Request already reserved; no replay')
    committed = sum(Decimal(e['charged_upper_usd']) for e in ledger['entries'])
    if committed + REQUEST_RESERVE + MARGIN > CEILING:
        raise RuntimeError('Promotional credit safety reserve reached')
    entry = {'request_sha256':request_hash,'time':time.time(),'status':'reserved',
             'charged_upper_usd':str(REQUEST_RESERVE),'reserved_usd':str(REQUEST_RESERVE)}
    ledger['entries'].append(entry)
    return entry


def settle_credit(entry, usage):
    cost = measured_cost(usage)
    if cost > Decimal(entry['reserved_usd']):
        entry['status'] = 'unknown'
        raise RuntimeError('Usage exceeds conservative reservation; block further requests')
    entry.update(status='usage_recorded',usage=usage,charged_upper_usd=str(cost))
    return cost


def generation_limits(self_imposed_rpd=100, resume_authorized=False):
    """Local safety allowance, never a claim about the service's actual quota."""
    if type(self_imposed_rpd) is not int or self_imposed_rpd not in (100,150):
        raise ValueError('Bounded self-imposed daily request limit required')
    if self_imposed_rpd!=100 and resume_authorized is not True:
        raise RuntimeError('Current continuation authority required for expanded local request allowance')
    return {'rpm':1,'rpd':self_imposed_rpd,'tpm':600000,'tpd':60000000}


def run(ctx, *, max_packages=3, smoke=True, expected_version=256, target_count=1500, platform='colab', self_imposed_rpd=100):
    from cloud.d2000.generate import milestone_target
    milestone_target(target_count)
    import os
    from kaggle import api
    import jsonschema
    import runner
    from fast_campaign import technical_reasons, SYSTEM
    from cloud.d1000.export import sha, HASHES
    from cloud.d1000.storage import info
    from cloud.d2000.storage import cloud_root, acquire_writer, publish
    from cloud.d2000.checkpoint import snapshot_delta
    from cloud.d2000.generate import download, rows, write, encoded, preserved, duplicate, freeze, export
    from cloud.d2000.generate import STORE, EVALUATION, TERMINAL
    base=cloud_root(platform)
    assert base == ctx['base'] and 1 <= max_packages <= 20
    generation_limits(self_imposed_rpd,ctx.get('resume_after_502_owner_authorized'))
    session, runfolder = ctx['session'], ctx['run']
    sys.path.insert(0,str(session/'uk-insurance-QA-data'))
    from src import providers
    from src.common import norm
    from src.response_contracts import contract
    writer=acquire_writer(base)
    assert info(api,STORE).is_private and info(api,STORE).current_version_number == expected_version
    evaluation=info(api,EVALUATION)
    assert evaluation.is_private and evaluation.current_version_number==445
    for notebook in ('uk-motor-d1000-train-eval','uk-motor-qa-resume'):
        assert api.kernels_status('scarletthe0116/'+notebook).status.name in TERMINAL
    if platform == 'colab':
        from google.colab import userdata
        key=userdata.get('KELLY_API')
    elif platform == 'kaggle':
        from kaggle_secrets import UserSecretsClient
        key=UserSecretsClient().get_secret('KELLY_API')
    else:
        raise RuntimeError('Authorised hosted CPU required')
    assert key
    values={'KELLY_API_KEY':key}
    providers.BASES['kelly']='https://ai.kelly.cloud/v1'
    catalogue,_=providers.transport(values,'kelly')
    assert MODEL in {m['id'] for m in catalogue['data']}
    baseline=rows(runfolder/'data/final/train.jsonl')+rows(runfolder/'fast_unverified_v1/train.jsonl')
    assert len(baseline)==1000
    for name,pin in [('data/final/train.jsonl','verified'),('fast_unverified_v1/train.jsonl','fast')]:
        assert sha(runfolder/name)==HASHES[pin]
    goldfile=session/'uk-insurance-dslm-data/data/gold/gold_v2.jsonl'
    assert sha(goldfile)==HASHES['gold']
    ledger_pins={p:sha(runfolder/'provider_usage'/(p+'.json')) for p in ('groq','gemini')}
    assert ledger_pins['groq']==GROQ_LEDGER
    folder=runfolder/'d2000_v1';statefile=folder/'state.json'
    state=json.loads(statefile.read_text())
    assert not state.get('active') and not state.get('blocked_providers')
    from cloud.d2000.kelly_quarantine import verify as verify_quarantine
    budgetfile=folder/'kelly_credit.json'
    prebudget=json.loads(budgetfile.read_text())
    quarantine_count=verify_quarantine(state,prebudget,json.loads((runfolder/'provider_usage/kelly.json').read_text()),runfolder/'provider_cache/kelly')
    assert state['generation_requests']==state['http_success_responses']+state.get('kelly_known_http_rejections',0)+quarantine_count
    assert state.get('quota_wait_until')==GROQ_PAUSE
    added=rows(folder/'train.jsonl');initial=encoded(added);initial_count=len(added)
    assert 1180 <= 1000+len(added)
    milestone_target(target_count, 1000+len(added))
    excluded=rows(folder/'excluded.jsonl')
    if not smoke and not state.get('kelly_smoke_passed'):
        raise RuntimeError('Actual Kelly smoke required')
    if state.get('kelly_active'):
        raise RuntimeError('Unknown prior Kelly dispatch')
    budgetfile=folder/'kelly_credit.json'
    budget=json.loads(budgetfile.read_text()) if budgetfile.exists() else {
        'ceiling_usd':'33','promo_expiry':'never','automatic_recharge_off_owner_confirmed':True,
        'account_key_binding_owner_confirmed':True,'entries':[],
        'rates_usd_per_million':{'input':'2','output':'6'},
        'cost_accounting':'Conservative reasoning-inclusive estimate; billing verification after smoke',
        'source_processing_owner_approved':True}
    if target_count > 1500:
        continuation_envelope(budget, ctx.get('credit_available_usd'))
    from cloud.d2000.kelly_quarantine import approved_unknowns
    allowed=approved_unknowns(budget)
    if any(e.get('status') in ('reserved','unknown') and e.get('request_sha256') not in allowed for e in budget['entries']):
        raise RuntimeError('Unresolved Kelly budget reservation')
    adapter=session/'cloud-adapter/kelly_generation.py'
    adapter.parent.mkdir(exist_ok=True)
    adapter.write_text(Path(__file__).read_text())
    for helper in ('kelly_http.py','kelly_quarantine.py','resume_accounting.py'):
        (adapter.parent/helper).write_text((Path(__file__).parent/helper).read_text())
    budget['adapter_sha256']=sha(adapter)
    budget['configuration_version']='d1500_kelly_grok46_v1'
    quota_path=runfolder/'provider_usage/kelly.json'
    if not quota_path.exists():write(quota_path,{'entries':[],'blocked_until':0})
    # Self-imposed ceilings for the introductory smoke, NOT asserted provider quotas.
    limits=generation_limits(self_imposed_rpd,ctx.get('resume_after_502_owner_authorized'))
    original_verify=providers.verify_receipt;original_transport=providers.transport
    original_reserve=providers.Quotas.reserve
    spec=importlib.util.spec_from_file_location('d1500_original_kelly',session/'uk-insurance-QA-data/scripts/generate_motor.py')
    generation=importlib.util.module_from_spec(spec);spec.loader.exec_module(generation)
    docs={};packages=generation.packages(SimpleNamespace(run=runfolder,docs=docs))
    historical=json.loads((runfolder/'state.json').read_text())
    fast=json.loads((runfolder/'fast_unverified_v1/state.json').read_text())
    occupied={j['package_id'] for j in historical['generation']}|set(fast['jobs'])
    queue=[p for p in packages if p['document']['insurer']=='Hastings Direct' and p['id'] not in occupied]
    followup=ctx.get('distinct_followup_plan')
    if followup is not None:
        from cloud.d2000.distinct_followup import verify_plan
        if target_count!=1988 or not ctx.get('distinct_followup_authorized_same_documents'):
            raise RuntimeError('Explicit same-document continuation scope required')
        if any(p['id'] not in state['jobs'] for p in queue):
            raise RuntimeError('Original untouched queue must finish before a distinct-question pass')
        queue=verify_plan(followup,packages)
        (adapter.parent/'distinct_followup.py').write_text((Path(__file__).parent/'distinct_followup.py').read_text())
    schema=json.loads((session/'uk-insurance-QA-data/config/dataset_schema.json').read_text())
    _,response_schema=contract('teacher',generation.TEACHER_PROMPT)
    protected={(c['doc_file'],n) for g in rows(goldfile) for c in g['gold_citations'] for n in re.findall(r'\d+',str(c.get('page','')))}
    anchor_manifest=ctx['manifest']
    anchor=ctx.get('anchor') or {'dataset':STORE,'version':256,'archive_sha256':anchor_manifest['archive_sha256'],
            'manifest_sha256':ctx['manifest_sha256']}
    if anchor['dataset'] != STORE or anchor['archive_sha256'] != anchor_manifest['archive_sha256']:
        raise RuntimeError('Continuation full anchor differs')
    def save(full=False):
        nonlocal expected_version
        assert encoded(added).startswith(initial)
        for p,pin in ledger_pins.items():assert sha(runfolder/'provider_usage'/(p+'.json'))==pin
        assert sha(goldfile)==HASHES['gold']
        assert baseline==rows(runfolder/'data/final/train.jsonl')+rows(runfolder/'fast_unverified_v1/train.jsonl')
        assert state.get('quota_wait_until')==GROQ_PAUSE
        assert info(api,STORE).current_version_number==expected_version
        assert info(api,EVALUATION).current_version_number==445
        assert acquire_writer(base)==writer
        verify_quarantine(state,budget,json.loads(quota_path.read_text()),runfolder/'provider_cache/kelly')
        preserved(baseline,added);freeze(folder,baseline,added)
        write(statefile,state);write(budgetfile,budget)
        (folder/'train.jsonl').write_text(encoded(added));(folder/'excluded.jsonl').write_text(encoded(excluded))
        charged=sum(Decimal(e['charged_upper_usd']) for e in budget['entries'])
        report={**ctx['progress'],'target':target_count,'campaign_target':2000,'records':1000+len(added),
            'new_records':len(added),'requiring_human_review':len(added),'human_approved_examples':0,
            'eligible_sft_rows':None,'writer':writer,'status':state['status'],
            'generation_requests':state['generation_requests'],'http_success_responses':state['http_success_responses'],
            'usage':state.get('usage',{}),'raw_examples':state['raw_examples'],
            'schema_compliant_examples':state['schema_compliant_examples'],
            'unique_deterministically_admitted_examples':len(added),
            'enabled_workers':{'kelly_grok_46':['kelly',MODEL]},'kelly_smoke_passed':state.get('kelly_smoke_passed',False),
            'blocked_providers':state.get('blocked_providers',{}),
            'historical_quarantined_unknown_requests':quarantine_count,
            'owner_quarantine':state.get('owner_quarantine'),
            'kelly_credit':{'ceiling_usd':'33','committed_upper_usd':str(charged),
                'remaining_after_safety_margin_usd':str(CEILING-MARGIN-charged),'expiry':'never',
                'requests':len(budget['entries']),'unknown_requests':sum(e['status']!='usage_recorded' for e in budget['entries'])},
            'new_by_model':dict(collections.Counter(r['generation_model'] for r in added)),
            'eligible_unassigned_packages':sum(p['id'] not in state['jobs'] for p in queue),
            'catalogues':{'kelly':{MODEL:True}},
            'historical_catalogues':ctx['progress'].get('catalogues',{}),
            'historical_groq_smoke_estimate':ctx['progress'].get('smoke_estimate'),
            'smoke_estimate':None,
            'excluded_by_reason':dict(collections.Counter(r for e in excluded for r in e['reasons'])),
            'protected_content_exclusions':sum(any('protected' in r or 'heldout' in r for r in e['reasons']) for e in excluded),
            'groq_ledger_sha256_preserved':ledger_pins['groq'],'kelly_rate_limit_basis':'self-imposed 1RPM; actual429 stops',
            'checkpoint_accounting':'Original Groq quota pause retained; Kelly credit ledger separate',
            'continuation_credit':budget.get('continuation_20261118'),
            'continuation_budget_reconciliations':budget.get('continuation_budget_reconciliations',[]),
            'self_imposed_daily_request_allowance':self_imposed_rpd}
        if followup is not None:
            report['distinct_followup']={'mode':followup['mode'],'plan_sha256':followup['sha256'],
                'new_documents':0,'semantic_novelty_verified':False,'human_review_required':True}
        stage=base/('kelly_full' if full else 'kelly_delta');stage.mkdir(exist_ok=True)
        manifest=runner.snapshot(session,stage) if full else snapshot_delta(session,stage,anchor,anchor_manifest)
        report.update(checkpoint_format=manifest['format'],checkpoint_archive_bytes=(stage/'checkpoint.bin').stat().st_size,
                      checkpoint_file_count=len(manifest['files']))
        write(stage/'progress.json',report)
        receipt=publish(stage,STORE);expected_version=receipt['version']
        write(base/'generation_receipt.json',{**report,'checkpoint':receipt})
        print(json.dumps({'event':'kelly_checkpoint_readback','version':expected_version,
            'records':report['records'],'status':state['status'],'kelly_credit':report['kelly_credit']}),flush=True)
    def verify(path,provider,model):
        if Path(path)!=runfolder or provider!='kelly' or model!=MODEL:raise RuntimeError('Kelly-only worker')
        return {**limits,'model':MODEL,'policy_transfer_authorised':True,
            'account_evidence':'Owner confirms$33promo/noexpiry/rechargeoff; controlled initial smoke',
            'synthetic_json_probe_passed':state.get('kelly_smoke_passed',False)}
    def reserve(quota,ident,tokens,now=None):
        if quota.provider!='kelly':raise RuntimeError('Groq/Gemini ledger writes prohibited')
        if state.get('blocked_providers'):raise RuntimeError('Blocked provider')
        local_usage=json.loads(quota.path.read_text())
        if local_usage['blocked_until'] > time.time():
            raise providers.QuotaPause('kelly',local_usage['blocked_until'])
        if local_usage['entries']:
            delay=local_usage['entries'][-1]['time']+61-time.time()
            if delay>0:time.sleep(min(delay,61))
        if target_count > 1500:
            continuation_envelope(budget, ctx.get('credit_available_usd'))
        entry=reserve_credit(budget,ident)
        try:index=original_reserve(quota,ident,tokens,now)
        except Exception:
            # No dispatch occurred; retain an explicit non-billable reservation.
            entry.update(status='local_quota_rejected',charged_upper_usd='0')
            raise
        state['kelly_active']={'request_sha256':ident,'budget_index':len(budget['entries'])-1,'quota_index':index}
        return index
    def transport(values,provider,body=None):
        if provider!='kelly':raise RuntimeError('Only Kelly may dispatch')
        if body is None:return original_transport(values,provider)
        active=state['kelly_active'];entry=budget['entries'][active['budget_index']]
        if len(json.dumps(body).encode())+4096 > MODEL_CONTEXT:
            raise RuntimeError('Conservative prompt/context bound exceeded')
        state['generation_requests']+=1
        save() # Reservation, assignment and intent read back before any HTTP call.
        from cloud.d2000.kelly_http import complete as exact_http
        try:raw,headers=exact_http(values,body,runfolder/'provider_cache/kelly',active['request_sha256'],providers)
        except providers.QuotaPause:
            entry.update(status='known_429_rejection',charged_upper_usd='0')
            state['kelly_known_http_rejections']=state.get('kelly_known_http_rejections',0)+1
            state.pop('kelly_active');raise
        except Exception:
            entry['status']='unknown';raise
        cache=runfolder/'provider_cache/kelly';cache.mkdir(parents=True,exist_ok=True)
        providers.atomic_private(cache/(active['request_sha256']+'.raw.json'),raw)
        state['http_success_responses']+=1
        try:settle_credit(entry,raw.get('usage',{}))
        except Exception:
            entry['status']='unknown';state['blocked_providers']['kelly']='usage_or_cost_uncertain'
        total=state.setdefault('usage',{}).setdefault('kelly',{'prompt_tokens':0,'completion_tokens':0,'total_tokens':0,'reasoning_tokens':0})
        usage=raw.get('usage',{})
        for k in ('prompt_tokens','completion_tokens','total_tokens'):
            if type(usage.get(k)) is int:total[k]+=usage[k]
        reasoning=usage.get('completion_tokens_details',{}).get('reasoning_tokens',0)
        if type(reasoning) is int:total['reasoning_tokens']+=reasoning
        state.pop('kelly_active')
        if raw.get('model')!=MODEL:
            entry['actual_response_model']=raw.get('model')
            if not str(raw.get('model','')).startswith(MODEL+'-'):
                state['blocked_providers']['kelly']='unexpected_model_identity'
        if state['blocked_providers']:raise RuntimeError('Kelly response requires reconciliation')
        return raw,headers
    providers.verify_receipt=verify;providers.Quotas.reserve=reserve;providers.transport=transport
    state['status']='running';completed=0
    try:
        save()
        for package in queue:
            if completed>=max_packages or 1000+len(added)>=target_count:break
            if smoke and len(added)-initial_count>=5:break
            if package['id'] in state['jobs']:continue
            job={'provider':'kelly','model':MODEL,'worker':'kelly_grok_46','package_id':package['id'],'status':'assigned'}
            if followup is not None:
                job.update(distinct_followup_mode=followup['mode'],source_package_id=package['source_package_id'])
            state['jobs'][package['id']]=job;state['active']=job.copy()
            user_prompt=generation.TEACHER_PROMPT+package['context']
            if followup is not None:
                from cloud.d2000.distinct_followup import prompt
                user_prompt=prompt(generation.TEACHER_PROMPT,package)
            messages=[{'role':'system','content':SYSTEM},{'role':'user','content':user_prompt}]
            try:result=providers.complete(values,'kelly',MODEL,messages,runfolder,4096,response_schema,'fast_generation_unverified_v1')
            except providers.QuotaPause as e:
                state['kelly_resume_after_epoch']=e.until
                job.update(status='known_quota_rejection',resume_after_epoch=e.until)
                state.pop('active');state['status']='kelly_quota_wait';break
            except Exception as e:
                job.update(status='blocked',error_type=type(e).__name__)
                state['blocked_providers']['kelly']=type(e).__name__;state.pop('active')
                state['status']='kelly_blocked';break
            for item in result['answer']['records']:
                state['raw_examples']+=1;row=None
                try:
                    row=generation.candidate(package,item,result)
                    row.update(validation_status='schema_checked',validation_method='deterministic_only_no_independent_verification')
                    row['provenance'].update(verification_status='unverified',generation_campaign=f'd{target_count}_kelly_v1',generator_worker='kelly_grok_46')
                    if followup is not None:
                        row['generation_method']='grounded_complete_page_distinct_question_followup_v1'
                        row['provenance'].update(source_package_id=package['source_package_id'],
                            distinct_followup_plan_sha256=followup['sha256'],semantic_novelty_verified=False)
                    jsonschema.validate(row,schema);state['schema_compliant_examples']+=1
                    combined=preserved(baseline,added)
                    reasons=technical_reasons(row,docs,session/'uk-insurance-dslm-data',{norm(r['question']) for r in combined},protected)
                    if duplicate(row['question'],combined):reasons.append('near_duplicate_question')
                    if followup is not None:
                        from cloud.d2000.distinct_followup import extra_reasons
                        reasons.extend(extra_reasons(row,combined,package['previous_qa']))
                    if row['example_id'] in {r['example_id'] for r in combined}:reasons.append('duplicate_id')
                    if len(combined)>=target_count:reasons.append('target_capacity')
                except (ValueError,KeyError,TypeError,jsonschema.ValidationError):reasons=['candidate_schema_failure']
                if reasons:excluded.append({'package_id':package['id'],'row':row,'item':item,'reasons':sorted(set(reasons))})
                else:added.append(row)
            job.update(status='completed',request_sha256=result['request_sha256'],response_sha256=result['response_sha256'])
            state.pop('active');completed+=1;save()
        if smoke:
            state['kelly_smoke_passed']=5<=len(added)-initial_count<=10 and not state['blocked_providers']
            state['kelly_smoke_records']=len(added)-initial_count
        if not state['blocked_providers'] and state['status']=='running':
            state['status']='target_reached' if 1000+len(added)==target_count else 'source_exhausted' if all(p['id'] in state['jobs'] for p in queue) else 'kelly_smoke_passed' if smoke and state['kelly_smoke_passed'] else 'batch_complete'
        save(full=True)
        if state['status'] in ('target_reached','source_exhausted'):
            dest=base/f'd{target_count}_export';export(dest,baseline,added,schema,target_count=target_count)
            write(base/'export_receipt.json',publish(dest,'scarletthe0116/uk-motor-qa-d2000-training',create=(target_count==1500)))
    finally:
        providers.verify_receipt=original_verify;providers.Quotas.reserve=original_reserve;providers.transport=original_transport
