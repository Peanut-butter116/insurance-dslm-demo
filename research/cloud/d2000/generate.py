"""Isolated, cloud-only D2000 dispatcher. No evaluation or production writes.

Reuse the archived generator, schema, technical gates, caches and quota transport.
Each request is single threaded, with cloud readback of its reservation before
dispatch. An interrupted request blocks its provider until raw-reply recovery.
"""
import collections
import csv
import hashlib
import importlib.util
import json
import os
import math
from pathlib import Path
import re
import sys
import tarfile
import time
from types import SimpleNamespace
from difflib import SequenceMatcher

from cloud.d1000.export import ARCHIVE, HASHES, sha
from cloud.d1000.storage import info
from cloud.d2000.storage import cloud_root, publish, acquire_writer
from cloud.d2000.policy import MODELS, merge_ledgers
from cloud.d2000.checkpoint import snapshot_delta, apply_delta, ReservationGate, reusable_session
from cloud.d2000.recovery import schema_failure_evidence

STORE = 'scarletthe0116/uk-motor-qa-d2000-checkpoints'
PRODUCTION = 'scarletthe0116/uk-motor-qa-production-v1'
EVALUATION = 'scarletthe0116/uk-motor-d1000-models-results'
TARGET = 2000
TERMINAL = {'COMPLETE', 'ERROR', 'CANCEL_ACKNOWLEDGED'}
AUTHORITY = 'owner_stop_evaluation_20261109'


def milestone_target(target_count, current_records=1000):
    """Select an immediate source milestone without changing campaign history."""
    if type(target_count) is not int or not 1000 <= target_count <= TARGET:
        raise ValueError('Source target must be an integer between 1000 and 2000')
    if current_records > target_count:
        raise ValueError('Source target cannot discard existing records')
    return target_count


def safety_pause_until(entries, limits, tokens, safety, daily_tokens, now):
    """Read-only extra headroom check; unknown usage keeps its full reservation."""
    for seconds, key, margin in ((60, 'tpm', safety['minute']), (86400, 'tpd', safety['daily'])):
        recent = [e for e in entries if e['time'] > now-seconds]
        used = sum(daily_tokens(e) if seconds == 86400 else e['quota_tokens'] for e in recent)
        if used+tokens > limits[key]-margin:
            if not recent:
                raise ValueError('Request cannot fit inside token safety margin')
            return min(e['time'] for e in recent)+seconds+1
    return None


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def encoded(records):
    return ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True)+'\n' for r in records)


def preserved(baseline, added):
    combined = baseline + added
    if len(baseline) != 1000 or len(combined) > TARGET:
        raise ValueError('Baseline/target count differs')
    if len({r['example_id'] for r in combined}) != len(combined):
        raise ValueError('Duplicate record ID')
    return combined


def duplicate(question, prior):
    q = ' '.join(question.casefold().split())
    for row in prior:
        old = ' '.join(row['question'].casefold().split())
        match = SequenceMatcher(None, q, old)
        if q == old or (match.quick_ratio() >= .9 and match.ratio() >= .9):
            return True
    return False


def smoke_estimate(new_records, requests, usage, remaining, limits):
    """Descriptive measured estimate only; never authorises calls beyond ledgers."""
    if new_records <= 0 or requests <= 0:
        return {'available':False,'reason':'No successful measured generation yield'}
    if any(type(usage.get(k)) is not int or usage[k]<0 for k in ('prompt_tokens','completion_tokens')):
        return {'available':False,'reason':'Actual API token usage unavailable'}
    tokens=usage['prompt_tokens']+usage['completion_tokens']
    calls=math.ceil(remaining*requests/new_records)
    estimated_tokens=math.ceil(remaining*tokens/new_records)
    return {'available':True,'observed_records_per_request':new_records/requests,
        'observed_tokens_per_record':tokens/new_records,'estimated_remaining_calls':calls,
        'estimated_remaining_tokens':estimated_tokens,
        'minimum_full_daily_quota_windows':max(math.ceil(calls/limits['rpd']),math.ceil(estimated_tokens/limits['tpd'])),
        'limitation':'Yield is descriptive; future exclusions, retries and shared usage can increase requirements. Not a one-session/day promise.'}


def metered_transport(original, state, checkpoint):
    """Include usage from ALL HTTP200 replies, including structured retries."""
    def call(values,provider,body=None):
        if body is None:return original(values,provider)
        state['generation_requests']+=1
        checkpoint()  # Never dispatch after failed reservation/intent readback.
        response,headers=original(values,provider,body)
        state['http_success_responses']=state.get('http_success_responses',0)+1
        usage=response.get('usage',{})
        if any(type(usage.get(k)) is not int or usage[k]<0 for k in ('prompt_tokens','completion_tokens')):
            state['actual_usage_missing']=True
        else:
            total=state.setdefault('usage',{}).setdefault(provider,{'prompt_tokens':0,'completion_tokens':0})
            for key in ('prompt_tokens','completion_tokens'):total[key]+=usage[key]
        return response,headers
    return call


def freeze(folder, baseline, added):
    combined = preserved(baseline, added)
    for n in (1000, 1250, 1500, 1750, 2000):
        if len(combined) < n: continue
        selected = combined[:n]; content = encoded(selected)
        dest = Path(folder)/'milestones'/('D'+str(n))
        checksum = hashlib.sha256(content.encode()).hexdigest()
        if dest.exists():
            old = json.loads((dest/'manifest.json').read_text())
            if old['sha256'] != checksum or sha(dest/'train.jsonl') != checksum:
                raise ValueError('Frozen milestone differs')
            continue
        dest.mkdir(parents=True)
        (dest/'train.jsonl').write_text(content)
        write(dest/'manifest.json', {'records': n, 'sha256': checksum,
            'record_ids': [r['example_id'] for r in selected],
            'record_sha256': {r['example_id']: hashlib.sha256(encoded([r]).encode()).hexdigest() for r in selected},
            'models': dict(collections.Counter(r['generation_model'] for r in selected)),
            'sources': dict(collections.Counter(r['policy_id'] for r in selected)),
            'baseline_archive_sha256': ARCHIVE, 'benchmark_sha256': HASHES['gold'],
            'verification_counts': {'verified': 462, 'unverified': n-462}})


def exact_catalogues(providers, values, workers=None):
    result = {}
    specs = workers or MODELS
    for provider in sorted({p for p,m in specs.values()}):
        data, _ = providers.transport(values, provider)
        required = [m for p,m in specs.values() if p == provider]
        if not all(providers.catalogue_contains(provider,m,data) for m in required):
            raise RuntimeError('An exact generation model is unavailable: '+provider)
        result[provider] = {m: True for m in required}
    return result


def authorise_receipts(providers, run, evidence, catalogue, now=None):
    """Renew only with current observed account evidence; retain original file."""
    now = time.time() if now is None else now
    original = json.loads((run/'provider_verification.json').read_text())
    checked = {}
    required = ('free_plan_confirmed', 'model_catalogue_verified', 'synthetic_json_probe_passed',
                'policy_transfer_authorised', 'data_use_terms_compatible', 'training_dataset_use_compatible')
    for p in catalogue:
        e = evidence.get(p, {}); old = original[p]
        if not (e.get('free_plan_observed') is True and e.get('same_existing_account') is True
                and (e.get('terms_reviewed') is True or e.get('original_terms_authorisation_retained') is True)
                and 0 <= now-e.get('observed_at_epoch',0) <= 24*3600):
            raise RuntimeError('Current free account/terms evidence required: '+p)
        if not all(old.get(k) is True for k in required):
            raise RuntimeError('Original account authorisation incomplete: '+p)
        limits = {k:min(old[k],e.get('limits',{}).get(k,0)) for k in ('rpm','tpm','rpd','tpd')}
        if any(type(v) is not int or v <= 0 for v in limits.values()):
            raise RuntimeError('Current positive free quota limits required: '+p)
        checked[p] = {**old, **limits, 'verified_at_epoch':now, 'account_evidence':e}
    def verify(path, provider, model):
        if Path(path) != run or (provider,model) not in MODELS.values() or not catalogue[provider].get(model):
            raise RuntimeError('Unapproved provider/model/runtime')
        if time.time()-checked[provider]['verified_at_epoch'] > 7*86400:
            raise RuntimeError('Account audit expired')
        return {**checked[provider], 'model':model,
                'synthetic_json_probe_passed':model == checked[provider]['model'],
                'generation_compatibility':'controlled generation smoke'}
    providers.verify_receipt = verify
    return checked


def download(api, dataset, version, name, folder):
    folder.mkdir(parents=True, exist_ok=True)
    api.dataset_download_file(dataset+'/'+str(version), name, path=str(folder), quiet=True, force=True, unzip=True)
    return folder/name


def export(folder, baseline, added, schema, target_count=TARGET):
    combined = preserved(baseline, added)
    milestone_target(target_count, len(combined))
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    name = 'uk_motor_qa_d'+str(target_count)
    (folder/(name+'.jsonl')).write_text(encoded(combined))
    columns = list(schema['properties']) + ['verification_status']
    with (folder/(name+'.csv')).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, quoting=csv.QUOTE_ALL); writer.writeheader()
        for i,row in enumerate(combined):
            item = {k:(json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else '' if v is None else v) for k,v in row.items()}
            item['verification_status'] = 'verified' if i < 462 else 'unverified'
            writer.writerow(item)
    quality = {'records':len(combined),'target':target_count,'campaign_target':TARGET,'partial':len(combined)<target_count,
        'verification_counts':{'verified':462,'unverified':len(combined)-462},
        'new_records':len(added),'independent_llm_verification_calls':0,'training_ready':False,
        'limitations':'New rows passed deterministic checks only; factual/semantic support remains unverified.'}
    write(folder/(name+'_quality_report.json'),quality)
    write(folder/(name+'_manifest.json'),{**quality,'record_ids':[r['example_id'] for r in combined],
        'baseline_archive_sha256':ARCHIVE,'benchmark_sha256':HASHES['gold'],
        'files':{p.name:sha(p) for p in folder.iterdir() if p.is_file()},
        'models':dict(collections.Counter(r['generation_model'] for r in combined)),
        'sources':dict(collections.Counter(r['policy_id'] for r in combined))})


def main(account_evidence=None, max_packages=12, session_seconds=7*3600,
         platform='kaggle', enabled_workers=None, smoke_only=True, target_count=TARGET,
         token_safety_margin=None):
    milestone_target(target_count)
    safety = {'daily':0, 'minute':0} if token_safety_margin is None else dict(token_safety_margin)
    if set(safety) != {'daily','minute'} or any(type(v) is not int or v < 0 for v in safety.values()):
        raise ValueError('Nonnegative integer daily/minute token safety margins required')
    try:base=cloud_root(platform)
    except (RuntimeError,ImportError):raise RuntimeError('Kaggle or Colab cloud execution only') from None
    base.mkdir(parents=True,exist_ok=True);os.environ['D2000_CLOUD_PLATFORM']=platform
    workers={w:MODELS[w] for w in (enabled_workers or MODELS)}
    active_providers=sorted({p for p,m in workers.values()})
    if not 1 <= max_packages <= 20: raise ValueError('Small batch required')
    if platform=='kaggle':
        from kaggle_secrets import UserSecretsClient
        secret=UserSecretsClient().get_secret
    else:
        from google.colab import userdata
        secret=userdata.get
    for key in [p.upper()+'_API_KEY' for p in active_providers]+['KAGGLE_API_TOKEN']:
        os.environ[key] = secret(key)
        if not os.environ[key]: raise RuntimeError('Existing secret unavailable: '+key)
    from kaggle import api
    import jsonschema
    import runner
    from fast_campaign import technical_reasons, SYSTEM
    for notebook in ('uk-motor-d1000-train-eval','uk-motor-qa-resume'):
        if api.kernels_status('scarletthe0116/'+notebook).status.name not in TERMINAL:
            raise RuntimeError('Historical provider caller active')
    session = base/('d2000_session_'+str(time.time_ns()))
    checkpoint = info(api,STORE); assert checkpoint.is_private is True
    expected_version = checkpoint.current_version_number
    incoming = base/'incoming_d2000'
    progress = json.loads(download(api,STORE,expected_version,'progress.json',incoming).read_text())
    restoring = progress.get('schema') == 'd2000-generation/1'
    if restoring:
        manifest = json.loads(download(api,STORE,expected_version,'migration_manifest.json',incoming).read_text())
    else:
        archive = download(api,PRODUCTION,319,'checkpoint.bin',incoming)
        manifest = json.loads(download(api,PRODUCTION,319,'migration_manifest.json',incoming).read_text())
        assert manifest['archive_sha256'] == ARCHIVE
    reused = None
    if restoring and manifest.get('format') == 1:
        proof_file = base/'generation_receipt.json'
        local_receipt = json.loads(proof_file.read_text()) if proof_file.exists() else {}
        proof = acquire_writer(base)  # Verify same VM ownership before reuse.
        if local_receipt.get('writer') == proof:
            reused = reusable_session(base,manifest,local_receipt,expected_version)
    if reused is not None:
        session = reused
        print(json.dumps({'event':'verified_workspace_reused','version':expected_version,
            'verified_files':len(manifest['files']),'deleted_files':0}),flush=True)
    else:
        session.mkdir(exist_ok=False)
        if restoring:
            archive = download(api,STORE,expected_version,'checkpoint.bin',incoming)
    if manifest.get('format') == 2:
        anchor = manifest['base']
        if anchor['dataset'] not in (STORE, PRODUCTION) or type(anchor['version']) is not int:
            raise RuntimeError('Unapproved checkpoint anchor')
        anchor_folder = base/'full_anchor'
        anchor_file = download(api,anchor['dataset'],anchor['version'],'migration_manifest.json',anchor_folder)
        if sha(anchor_file) != anchor['manifest_sha256']:
            raise RuntimeError('Full anchor manifest differs')
        anchor_manifest = json.loads(anchor_file.read_text())
        if anchor_manifest.get('format') != 1 or anchor_manifest['archive_sha256'] != anchor['archive_sha256']:
            raise RuntimeError('Full anchor differs')
        anchor_archive = download(api,anchor['dataset'],anchor['version'],'checkpoint.bin',anchor_folder)
        runner.load_archive(anchor_archive,anchor_manifest,session)
        apply_delta(archive,manifest,anchor_manifest,session)
    else:
        if reused is None:
            runner.load_archive(archive,manifest,session)
        anchor_manifest = manifest
        anchor = {'dataset': STORE if restoring else PRODUCTION,
                  'version': expected_version if restoring else 319,
                  'archive_sha256': manifest['archive_sha256'],
                  'manifest_sha256': sha(incoming/'migration_manifest.json')}
    source = session/'uk-insurance-QA-data'; run = session/'uk-insurance-QA-data-local/production-v1'
    sys.path.insert(0,str(source))
    from src import providers
    from src.response_contracts import contract
    from src.common import norm
    baseline = rows(run/'data/final/train.jsonl') + rows(run/'fast_unverified_v1/train.jsonl')
    assert sha(run/'data/final/train.jsonl') == HASHES['verified']
    assert sha(run/'fast_unverified_v1/train.jsonl') == HASHES['fast']
    goldfile = session/'uk-insurance-dslm-data/data/gold/gold_v2.jsonl'
    assert sha(goldfile) == HASHES['gold']
    partition = run/'d2000_v1'; partition.mkdir(exist_ok=True)
    statefile = partition/'state.json'
    state = json.loads(statefile.read_text()) if statefile.exists() else {
        'authority':AUTHORITY,'jobs':{},'blocked_providers':{},'cursor':0,'generation_requests':0,'status':'preflight'}
    added = rows(partition/'train.jsonl') if (partition/'train.jsonl').exists() else []
    milestone_target(target_count, 1000+len(added))
    initial_count=len(added);initial_requests=state['generation_requests']
    initial_usage=json.loads(json.dumps(state.get('usage',{})))
    if not smoke_only and not state.get('smoke_passed'):
        raise RuntimeError('A real 5–10-example generation smoke must pass before continuation')
    previous_added = encoded(added)
    excluded = rows(partition/'excluded.jsonl') if (partition/'excluded.jsonl').exists() else []
    # Interrupted requests are never silently replayed or reclassified.
    if state.get('active'):
        active=state['active'];state['blocked_providers'][active['provider']]='unresolved_prior_dispatch'
        state['jobs'][active['package_id']]['status']='interrupted_unresolved'
        state.pop('active')
    evaluation = info(api,EVALUATION); assert evaluation.is_private is True
    evfolder = base/'evaluation_input'
    ep=json.loads(download(api,EVALUATION,evaluation.current_version_number,'progress.json',evfolder).read_text())
    evarchive=download(api,EVALUATION,evaluation.current_version_number,'artifacts.bin',evfolder)
    assert sha(evarchive)==ep['artifacts_sha256']
    with tarfile.open(evarchive) as tar:
        for provider in ('groq','gemini'):
            matches=[m for m in tar.getmembers() if m.isfile() and m.name.endswith('/provider_usage/'+provider+'.json')]
            if not matches: raise RuntimeError('Evaluation ledger absent: '+provider)
            ledgerpath=run/'provider_usage'/(provider+'.json')
            ledgers=[json.loads(ledgerpath.read_text())]+[json.loads(tar.extractfile(m).read()) for m in matches]
            write(ledgerpath,merge_ledgers(*ledgers))
    spec=importlib.util.spec_from_file_location('d2000_original',source/'scripts/generate_motor.py')
    generation=importlib.util.module_from_spec(spec);spec.loader.exec_module(generation)
    docs={}; packages=generation.packages(SimpleNamespace(run=run,docs=docs))
    old=json.loads((run/'state.json').read_text());fast=json.loads((run/'fast_unverified_v1/state.json').read_text())
    occupied={j['package_id'] for j in old['generation']} | set(fast['jobs'])
    queue=[p for p in packages if p['document']['insurer']=='Hastings Direct' and p['id'] not in occupied]
    schema=json.loads((source/'config/dataset_schema.json').read_text())
    _, response_schema=contract('teacher',generation.TEACHER_PROMPT)
    gold=rows(goldfile)
    protected={(c['doc_file'],n) for g in gold for c in g['gold_citations'] for n in re.findall(r'\d+',str(c.get('page','')))}
    values={p.upper()+'_API_KEY':os.environ[p.upper()+'_API_KEY'] for p in active_providers}
    catalogues=exact_catalogues(providers,values,workers)
    accounts=authorise_receipts(providers,run,account_evidence or {},catalogues)
    writer=acquire_writer(base)
    write(partition/'account_audit.json',{'accounts':accounts,'catalogues':catalogues,'authority':AUTHORITY})
    baseline_hash=hashlib.sha256(encoded(baseline).encode()).hexdigest()
    end=time.monotonic()+session_seconds
    def checkpoint_save(full=False):
        nonlocal expected_version
        started = time.monotonic()
        assert sha(goldfile)==HASHES['gold']
        current_baseline = rows(run/'data/final/train.jsonl') + rows(run/'fast_unverified_v1/train.jsonl')
        assert baseline_hash == hashlib.sha256(encoded(current_baseline).encode()).hexdigest()
        assert encoded(added).startswith(previous_added)
        preserved(baseline,added); freeze(partition,baseline,added)
        (partition/'train.jsonl').write_text(encoded(added));(partition/'excluded.jsonl').write_text(encoded(excluded))
        write(statefile,state)
        report={'schema':'d2000-generation/1','authority':AUTHORITY,'target':target_count,'campaign_target':TARGET,'token_safety_margin':safety,'records':1000+len(added),
            'new_records':len(added),'generation_requests':state['generation_requests'],'status':state['status'],
            'http_success_responses':state.get('http_success_responses',0),
            'request_count_scope':'Durable HTTP dispatch intents, including retries and any unresolved outcomes',
            'runtime':platform,'enabled_workers':workers,'writer':writer,
            'raw_examples':state.get('raw_examples',0),'schema_compliant_examples':state.get('schema_compliant_examples',0),
            'raw_examples_scope':'Records from contract-compliant responses; failed-attempt occurrences separate',
            'failed_attempt_candidate_occurrences':state.get('failed_attempt_candidate_occurrences',0),
            'failed_attempt_candidate_counts_unknown':state.get('failed_attempt_candidate_counts_unknown',0),
            'resolved_schema_failure_packages':state.get('resolved_schema_failure_packages',0),
            'protected_content_exclusions':sum(any('protected' in reason or 'heldout' in reason for reason in x['reasons']) for x in excluded),
            'unique_deterministically_admitted_examples':len(added),'requiring_human_review':len(added),
            'human_approved_examples':0,'eligible_sft_rows':None,'usage':state.get('usage',{}),
            'smoke_passed':state.get('smoke_passed',False),
            'smoke_estimate':state.get('smoke_estimate'),
            'quota_wait_until':state.get('quota_wait_until'),
            'blocked_providers':state['blocked_providers'],'evaluation_checkpoint_preserved':evaluation.current_version_number,
            'baseline_preserved':True,'independent_llm_verification_calls':0,
            'four_model_smoke_passed':all(any(r['generation_model']==m for r in added) for _,m in MODELS.values()),
            'new_by_model':dict(collections.Counter(r['generation_model'] for r in added)),
            'catalogues':catalogues,'eligible_unassigned_packages':sum(p['id'] not in state['jobs'] for p in queue)}
        stage=base/('d2000_publish_full' if full else 'd2000_publish_delta');stage.mkdir(exist_ok=True)
        saved_manifest = runner.snapshot(session,stage) if full else snapshot_delta(session,stage,anchor,anchor_manifest)
        report['checkpoint_format'] = saved_manifest['format']
        report['checkpoint_archive_bytes'] = (stage/'checkpoint.bin').stat().st_size
        report['checkpoint_file_count'] = len(saved_manifest['files'])
        write(stage/'progress.json',report)
        if info(api,STORE).current_version_number != expected_version:raise RuntimeError('Concurrent D2000 writer')
        if info(api,EVALUATION).current_version_number != evaluation.current_version_number:raise RuntimeError('Evaluation changed after stop')
        receipt=publish(stage,STORE);expected_version=receipt['version']
        write(base/'generation_receipt.json',{**report,'checkpoint':receipt,
            'checkpoint_seconds':time.monotonic()-started})
        print(json.dumps({'event':'checkpoint_readback','version':expected_version,'new_records':len(added),'status':state['status']}),flush=True)
    original_reserve=providers.Quotas.reserve
    original_transport=providers.transport
    gate=ReservationGate(original_reserve,checkpoint_save)
    # Assign a plain wrapper: assigning a bound method would lose the quota instance.
    def durable_reserve(quota,ident,tokens,now=None):
        moment=time.time() if now is None else now
        ledger=json.loads(quota.path.read_text())
        pause=safety_pause_until(ledger['entries'],quota.limits,tokens,safety,providers.daily_tokens,moment)
        if pause is not None:raise providers.QuotaPause(quota.provider,pause)
        return gate.reserve(quota,ident,tokens,now)
    providers.Quotas.reserve=durable_reserve
    providers.transport=metered_transport(original_transport,state,gate.before_dispatch)
    state['status']='running'
    completed=0
    try:
        checkpoint_save()
        for package in queue:
            if completed>=max_packages or time.monotonic()>end-300 or 1000+len(added)>=target_count:break
            if smoke_only and len(added)-initial_count>=5:break
            if package['id'] in state['jobs']:continue
            worker_names=list(workers);chosen=None
            for offset in range(len(worker_names)):
                wid=worker_names[(state['cursor']+offset)%len(worker_names)];provider,model=workers[wid]
                usage=json.loads((run/'provider_usage'/(provider+'.json')).read_text())
                if provider not in state['blocked_providers'] and usage['blocked_until']<=time.time():
                    chosen=(wid,provider,model);state['cursor']=(state['cursor']+offset+1)%len(worker_names);break
            if chosen is None:state['status']='blocked_or_quota_wait';break
            wid,provider,model=chosen
            messages=[{'role':'system','content':SYSTEM},{'role':'user','content':generation.TEACHER_PROMPT+package['context']}]
            reservation=providers.token_reservation(provider,model,messages,4096)
            if reservation>min(accounts[provider]['tpm']-safety['minute'],accounts[provider]['tpd']-safety['daily']):
                state.setdefault('oversized_packages',{})[package['id']]={'provider':provider,'model':model,'reservation':reservation}
                continue  # No prompt clipping, no request or reservation created.
            job={'provider':provider,'model':model,'worker':wid,'package_id':package['id'],'status':'assigned'}
            state['jobs'][package['id']]=job;state['active']=job.copy()
            try:
                result=providers.complete(values,provider,model,messages,run,4096,response_schema,'fast_generation_unverified_v1')
            except providers.QuotaPause as error:
                job.update(status='quota_rejected',resume_after_epoch=error.until)
                state['quota_wait_until']=error.until
                # This explicit rejection is safely retryable in a later session.
                state['jobs'].pop(package['id']);state.pop('active');checkpoint_save();break
            except Exception as error:
                evidence = schema_failure_evidence(providers,run,provider,model,messages,response_schema) \
                    if isinstance(error,providers.StructuredOutputError) else None
                if evidence is not None:
                    # A known terminal package failure is not an unknown provider outcome.
                    job.update(status='excluded',reason=evidence['reason'],retry_evidence=evidence)
                    excluded.append({'package_id':package['id'],'row':None,'item':None,
                        'reasons':['generation_schema_retry_exhausted'],'retry_evidence':evidence})
                    state['resolved_schema_failure_packages']=state.get('resolved_schema_failure_packages',0)+1
                    for key in ('candidate_occurrences','candidate_counts_unknown'):
                        field='failed_attempt_'+key
                        state[field]=state.get(field,0)+evidence[key]
                    state.pop('active');completed+=1;checkpoint_save();continue
                # Preserve uncertain history/reservations, no fallback/replay.
                job.update(status='blocked',error_type=type(error).__name__)
                state['blocked_providers'][provider]=type(error).__name__
                state.pop('active');checkpoint_save();continue
            state['successful_responses']=state.get('successful_responses',0)+1
            for item in result['answer']['records']:
                state['raw_examples']=state.get('raw_examples',0)+1
                row=None
                try:
                    row=generation.candidate(package,item,result)
                    row.update(validation_status='schema_checked',validation_method='deterministic_only_no_independent_verification')
                    row['provenance'].update(verification_status='unverified',generation_campaign='d2000_unverified_v1',generator_worker=wid)
                    jsonschema.validate(row,schema)
                    state['schema_compliant_examples']=state.get('schema_compliant_examples',0)+1
                    combined=preserved(baseline,added)
                    reasons=technical_reasons(row,docs,session/'uk-insurance-dslm-data',{norm(r['question']) for r in combined},protected)
                    if duplicate(row['question'],combined):reasons.append('near_duplicate_question')
                    if row['example_id'] in {r['example_id'] for r in combined}:reasons.append('duplicate_id')
                    if len(combined)>=target_count:reasons.append('target_capacity')
                except (ValueError,KeyError,TypeError,jsonschema.ValidationError):reasons=['candidate_schema_failure']
                if reasons:excluded.append({'package_id':package['id'],'row':row,'item':item,'reasons':sorted(set(reasons))})
                else:added.append(row)
            job.update(status='completed',request_sha256=result['request_sha256'],response_sha256=result['response_sha256'])
            state.pop('active');completed+=1;checkpoint_save()
        if smoke_only:
            state['smoke_passed']=5<=len(added)-initial_count<=10 and not state.get('actual_usage_missing')
            state['smoke_records']=len(added)-initial_count
            state['smoke_usage']=state.get('usage',{}).copy()
            if len(active_providers)==1:
                p=active_providers[0]
                measured={k:state.get('usage',{}).get(p,{}).get(k,0)-initial_usage.get(p,{}).get(k,0)
                          for k in ('prompt_tokens','completion_tokens')}
                state['smoke_estimate']=smoke_estimate(state['smoke_records'],state['generation_requests']-initial_requests,
                    measured,target_count-1000-len(added),accounts[p])
        state['status']='target_reached' if 1000+len(added)==target_count else 'source_exhausted' if all(p['id'] in state['jobs'] for p in queue) else 'smoke_passed' if smoke_only and state['smoke_passed'] else 'quota_wait' if state.get('quota_wait_until',0)>time.time() else 'batch_complete' if completed else 'blocked_or_quota_wait'
        checkpoint_save(full=True)  # Full, independently restorable batch boundary.
        if state['status'] in ('target_reached','source_exhausted'):
            dest=base/('d'+str(target_count)+'_export');export(dest,baseline,added,schema,target_count=target_count)
            receipt=publish(dest,'scarletthe0116/uk-motor-qa-d2000-training',create=True)
            write(base/'export_receipt.json',receipt)
    finally:
        providers.Quotas.reserve=original_reserve
        providers.transport=original_transport
