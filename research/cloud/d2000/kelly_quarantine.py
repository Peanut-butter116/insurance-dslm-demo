"""Owner-approved exception for exactly one historical request; no replay/release."""
from copy import deepcopy
import hashlib
import json
from decimal import Decimal

REQUEST='949851684e8824c71fbac1a99d8726823c0f84bc29d6a2d3ea8d47ce4e1e436b'
PACKAGE='d28af8347b3292b6991b1e09cc0b6d89c68d13ccaaca0150c20a82382bdac823:p34'
HISTORY='210785ea7e0c667d19411e2ab7b5325c41052e731c5233921f1de3d5404c7290.attempts.json'
HISTORY_SHA='ea167871b36c03606556191495a3e9ad8207f4b2e3b0d228b08c753163470203'
APPROVAL='Approve one-request quarantine and continue'

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def approved_unknowns(budget):
    proof=budget.get('owner_quarantine')
    if not proof:return set()
    if proof.get('approval')!=APPROVAL or proof.get('request_sha256')!=REQUEST or proof.get('source_package_id')!=PACKAGE or proof.get('checkpoint')!=359:
        raise RuntimeError('Invalid one-request owner exception')
    entries=budget['entries']
    if len(entries)<46:raise RuntimeError('Missing retained request46')
    entry=entries[45]
    if entry.get('request_sha256')!=REQUEST or entry.get('status')!='unknown' or Decimal(entry['reserved_usd'])!=6 or Decimal(entry['charged_upper_usd'])!=6 or digest(entry)!=proof['credit_entry_sha256']:
        raise RuntimeError('Quarantined credit history/reserve changed')
    return {REQUEST} | additional_unknowns(budget)

def verify(state,budget,quota,cache):
    allowed=approved_unknowns(budget)
    if not allowed:return 0
    proof=budget['owner_quarantine']
    if state.get('owner_quarantine')!=proof or state['jobs'][PACKAGE]!=proof['original_job']:
        raise RuntimeError('Quarantine history/job changed')
    if digest(quota['entries'][45])!=proof['quota_entry_sha256']:
        raise RuntimeError('Retained quota reservation changed')
    if hashlib.sha256((cache/HISTORY).read_bytes()).hexdigest()!=HISTORY_SHA:
        raise RuntimeError('Original uncertain attempt changed')
    if (cache/(REQUEST+'.raw.json')).exists():
        raise RuntimeError('Exact raw reply appeared; explicit reconciliation required')
    return 1 + verify_additional(state,budget,quota,cache)

def install(state,budget,quota,cache,approval):
    if approval!=APPROVAL:raise RuntimeError('Explicit owner exception required')
    if state.get('owner_quarantine') or budget.get('owner_quarantine'):
        raise RuntimeError('Exception already installed; never repeat boundary mutation')
    if state.get('active') or state['blocked_providers']!={'kelly':'SafeAPIError'} or state['generation_requests']!=127 or state['http_success_responses']!=126:
        raise RuntimeError('Not the exact blocked359 boundary')
    active={'budget_index':45,'quota_index':45,'request_sha256':REQUEST}
    if state.get('kelly_active')!=active or len(budget['entries'])!=46 or len(quota['entries'])!=46:
        raise RuntimeError('Different outstanding request')
    entry=budget['entries'][45];q=quota['entries'][45];job=state['jobs'][PACKAGE]
    if entry!={'charged_upper_usd':'6','request_sha256':REQUEST,'reserved_usd':'6','status':'unknown','time':1794337145.5183861}:
        raise RuntimeError('Uncertain credit entry differs')
    if q.get('request_sha256')!=REQUEST or q.get('status')!='reserved' or q.get('quota_tokens')!=16505 or job.get('status')!='blocked' or job.get('error_type')!='SafeAPIError':
        raise RuntimeError('Uncertain quota/job differs')
    if hashlib.sha256((cache/HISTORY).read_bytes()).hexdigest()!=HISTORY_SHA or (cache/(REQUEST+'.raw.json')).exists():
        raise RuntimeError('Original cache proof differs')
    proof={'approval':approval,'checkpoint':359,'request_sha256':REQUEST,'source_package_id':PACKAGE,
        'credit_entry_sha256':digest(entry),'quota_entry_sha256':digest(q),'original_job':deepcopy(job),
        'original_active_marker':deepcopy(active),'original_provider_block':deepcopy(state['blocked_providers']),
        'historical_outcome':'unresolved_no_exact_raw_reply','permanent_hold_usd':'6','replay_authorised':False}
    state['owner_quarantine']=deepcopy(proof);budget['owner_quarantine']=deepcopy(proof)
    # Move only the live scheduling blockers into the permanent exception proof.
    # Neither request, quota, job nor cache history is edited or deleted.
    state.pop('kelly_active');state['blocked_providers'].pop('kelly')
    verify(state,budget,quota,cache)
    return proof

# The owner's explicit resume request follows the reported checkpoint542 HTTP502.
# This is one exact additional exception, not an automatic policy for future errors.
RESUME_REQUEST='fe158bd116247350d91c6b82fa148ab9bdd567c23ece16e4d8c17ceb23fb7f4a'
RESUME_ERROR_SHA='137f97008df772dd37ca1e0b4e0be4ab1ffec2ba6f20151b32776cd098d0e4ed'
RESUME_ERROR_BYTES=131
RESUME_AUTHORITY='owner_resume_after_reported_502_20261118'


def additional_unknowns(budget):
    proofs=budget.get('additional_owner_quarantines',[])
    if not proofs:return set()
    if len(proofs)!=1:raise RuntimeError('No blanket approval for additional unknowns')
    p=proofs[0]
    if (p.get('authority')!=RESUME_AUTHORITY or p.get('checkpoint')!=542
            or p.get('request_sha256')!=RESUME_REQUEST or p.get('budget_index')!=129
            or p.get('http_status')!=502 or p.get('http_error_sha256')!=RESUME_ERROR_SHA
            or p.get('replay_authorised') is not False or p.get('permanent_hold_usd')!='6'):
        raise RuntimeError('Exact reported502 exception required')
    if len(budget['entries'])<130:raise RuntimeError('Missing retained502 reservation')
    entry=budget['entries'][129]
    if (entry.get('request_sha256')!=RESUME_REQUEST or entry.get('status')!='unknown'
            or Decimal(entry['reserved_usd'])!=6 or Decimal(entry['charged_upper_usd'])!=6
            or digest(entry)!=p['credit_entry_sha256']):
        raise RuntimeError('Reported502 history or reservation changed')
    return {RESUME_REQUEST}


def verify_additional(state,budget,quota,cache):
    allowed=additional_unknowns(budget)
    if not allowed:return 0
    import re
    p=budget['additional_owner_quarantines'][0]
    if state.get('additional_owner_quarantines')!=budget['additional_owner_quarantines']:
        raise RuntimeError('Reported502 approval history changed')
    if state['jobs'][p['source_package_id']]!=p['original_job']:
        raise RuntimeError('Reported502 package changed')
    if digest(quota['entries'][p['quota_index']])!=p['quota_entry_sha256']:
        raise RuntimeError('Reported502 quota reservation changed')
    name=p['history_file']
    if not re.fullmatch(r'[0-9a-f]{64}\.attempts\.json',name):raise RuntimeError('Invalid private history name')
    if hashlib.sha256((cache/name).read_bytes()).hexdigest()!=p['history_sha256']:
        raise RuntimeError('Reported502 attempts changed')
    if (cache/(RESUME_REQUEST+'.raw.json')).exists():raise RuntimeError('Exact reply appeared; reconcile explicitly')
    body=cache/(RESUME_REQUEST+'.http_error.bin')
    if hashlib.sha256(body.read_bytes()).hexdigest()!=RESUME_ERROR_SHA or body.stat().st_size!=RESUME_ERROR_BYTES:
        raise RuntimeError('Reported502 error proof changed')
    return 1


def install_reported_502(state,budget,quota,cache,authority):
    if authority!=RESUME_AUTHORITY or budget.get('additional_owner_quarantines') or state.get('additional_owner_quarantines'):
        raise RuntimeError('Current explicit resume authority required; never repeat an exception')
    assert verify(state,budget,quota,cache)==1
    active={'budget_index':129,'quota_index':129,'request_sha256':RESUME_REQUEST}
    if (state.get('active') or state.get('kelly_active')!=active
            or state.get('blocked_providers')!={'kelly':'SafeAPIError'}
            or state.get('generation_requests')!=211 or state.get('http_success_responses')!=209
            or len(budget['entries'])!=130 or len(quota['entries'])!=130):
        raise RuntimeError('Not the exact terminal542 failure')
    entry=budget['entries'][129];qe=quota['entries'][129]
    if (entry.get('request_sha256')!=RESUME_REQUEST or entry.get('status')!='unknown'
            or Decimal(entry['charged_upper_usd'])!=6 or Decimal(entry['reserved_usd'])!=6
            or qe.get('request_sha256')!=RESUME_REQUEST or qe.get('status')!='reserved'):
        raise RuntimeError('Reported502 reservation differs')
    failed=[(k,v) for k,v in state['jobs'].items() if k!=PACKAGE and v.get('provider')=='kelly'
            and v.get('status')=='blocked' and v.get('error_type')=='SafeAPIError']
    if len(failed)!=1:raise RuntimeError('Ambiguous failed source package')
    source_package,job=failed[0]
    metadata=json.loads((cache/(RESUME_REQUEST+'.http_error.json')).read_text())
    if (metadata.get('http_status')!=502 or metadata.get('raw_response_sha256')!=RESUME_ERROR_SHA
            or metadata.get('raw_response_bytes')!=RESUME_ERROR_BYTES or metadata.get('secret_echo_blocked') is not False
            or metadata.get('raw_response_saved') is not True or (cache/(RESUME_REQUEST+'.raw.json')).exists()):
        raise RuntimeError('Exact reported HTTP error required; no inferred zero cost')
    histories=[]
    for path in cache.glob('*.attempts.json'):
        value=json.loads(path.read_text())
        if any(e.get('request_sha256')==RESUME_REQUEST for e in value):histories.append((path,value))
    if len(histories)!=1:raise RuntimeError('Ambiguous private attempt history')
    path,history=histories[0]
    if len(history)!=1 or history[0].get('status')!='transport_uncertain' or history[0].get('reservation')!=129:
        raise RuntimeError('Unexpected original reported502 attempt')
    proof={'authority':authority,'checkpoint':542,'request_sha256':RESUME_REQUEST,'source_package_id':source_package,
           'budget_index':129,'quota_index':129,'credit_entry_sha256':digest(entry),'quota_entry_sha256':digest(qe),
           'original_job':deepcopy(job),'original_active_marker':deepcopy(active),
           'original_provider_block':deepcopy(state['blocked_providers']),
           'history_file':path.name,'history_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
           'http_status':502,'http_error_sha256':RESUME_ERROR_SHA,'permanent_hold_usd':'6','replay_authorised':False,
           'billing_note':'Console displays zero charge; full hold nevertheless retained. No completion outcome inferred.'}
    budget['additional_owner_quarantines']=[deepcopy(proof)]
    state['additional_owner_quarantines']=[deepcopy(proof)]
    state.pop('kelly_active');state['blocked_providers'].pop('kelly')
    assert verify_additional(state,budget,quota,cache)==1
    return proof
