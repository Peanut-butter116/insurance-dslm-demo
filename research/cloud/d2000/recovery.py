"""Resolve only fully recorded, exhausted schema failures; never replay requests."""
import json
import hashlib
import time
from pathlib import Path

from cloud.d1000.export import sha


def validate_writer_handoff(progress, state, owner_bytes, writer_version,
                            checkpoint_version, old_runtime_absent, now=None,
                            preserve_quota_pause_for_provider=None):
    """Prove a known terminal predecessor before preserving it in a new epoch.

    Read-only validator. Never authorises unknown requests, an active predecessor,
    deleting an old claim, or changing any quota history.
    """
    now = time.time() if now is None else now
    proof = progress.get('writer', {})
    future_pause = (progress.get('quota_wait_until') or 0) > now
    paused_handoff = (preserve_quota_pause_for_provider == 'kelly'
                      and progress.get('status') == 'quota_wait'
                      and state.get('quota_wait_until') == progress.get('quota_wait_until'))
    if (old_runtime_absent is not True or proof.get('dataset') != 'scarletthe0116/uk-motor-qa-d2000-writer-v1'
            or proof.get('version') != writer_version or proof.get('private') is not True
            or proof.get('readback_verified') is not True
            or proof.get('owner_sha256') != hashlib.sha256(owner_bytes).hexdigest()
            or type(checkpoint_version) is not int or checkpoint_version < 1
            or progress.get('status') not in ('batch_complete', 'quota_wait', 'blocked_or_quota_wait')
            or progress.get('baseline_preserved') is not True
            or progress.get('smoke_passed') is not True
            or progress.get('blocked_providers') != {} or state.get('blocked_providers') != {}
            or state.get('active') or (future_pause and not paused_handoff)):
        raise RuntimeError('Predecessor writer is not verifiably terminal')
    requests = progress.get('generation_requests')
    if (type(requests) is not int or requests < 1
            or progress.get('http_success_responses') != requests
            or state.get('generation_requests') != requests
            or state.get('http_success_responses') != requests
            or any(j.get('status') not in ('completed', 'excluded') for j in state.get('jobs', {}).values())):
        raise RuntimeError('Unresolved predecessor dispatch or assignment')
    owner = json.loads(owner_bytes)
    if (owner.get('authority') != 'owner_d2000_generation_20261109'
            or owner.get('platform') != 'colab' or not isinstance(owner.get('session'), str)
            or not owner['session']):
        raise RuntimeError('Unknown predecessor ownership')
    result = {'predecessor_version': writer_version, 'predecessor_sha256': proof['owner_sha256'],
            'terminal_checkpoint': checkpoint_version, 'accounted_requests': requests,
            'old_runtime_absent_ui_verified': True, 'deleted_claims': 0}
    if future_pause:
        result.update(quota_pause_preserved_until=progress['quota_wait_until'],
                      permitted_provider='kelly', groq_dispatch_authorised=False)
    return result


def schema_failure_evidence(providers, run, provider, model, messages, schema,
                            stage='fast_generation_unverified_v1', max_tokens=4096):
    """Return hash-only evidence or None. No mutations and no transport calls.

    Deliberately narrow: three completed stop replies, each reproducibly failing
    the original schema validator, with exact original request/reservation/usage.
    Refusals, truncations, missing files, uncertainty and other errors stay blocked.
    """
    body = {'model': model, 'messages': messages, 'temperature': 0,
            'max_tokens': max_tokens, 'stream': False,
            'response_format': {'type': 'json_object'}}
    ident = providers.digest({'provider': provider, 'body': body, 'schema': schema, 'stage': stage})
    cache = Path(run)/'provider_cache'/provider
    history_path = cache/(ident+'.attempts.json')
    try:
        history = json.loads(history_path.read_text())
        ledger = json.loads((Path(run)/'provider_usage'/(provider+'.json')).read_text())
        if not isinstance(history,list) or len(history) != 3 or (cache/(ident+'.json')).exists():
            return None
        attempts = []; reservations = set()
        for i, entry in enumerate(history):
            if entry.get('status') != 'structured_failure' or entry.get('kind') != 'schema_validation_failed':
                return None
            actual = json.loads(json.dumps(body))
            if i:
                actual['messages'].append({'role': 'user', 'content':
                    'Return one complete JSON document. Keep facts unchanged and explanations concise.'})
            request = providers.digest({'provider': provider, 'body': actual, 'attempt': i})
            index = entry['reservation']
            if type(index) is not int or index < 0 or index in reservations:
                return None
            reservations.add(index)
            reserved = ledger['entries'][index]
            if request != entry['request_sha256'] or request != reserved['request_sha256']:
                return None
            raw_path = cache/(request+'.raw.json')
            raw = json.loads(raw_path.read_text()); usage = raw['usage']
            if reserved.get('status') != 'usage_recorded' or reserved.get('usage') != usage:
                return None
            if any(type(usage.get(k)) is not int or usage[k] < 0
                   for k in ('prompt_tokens', 'completion_tokens')):
                return None
            required = providers.token_reservation(provider, model, actual['messages'], max_tokens)
            if type(reserved.get('quota_tokens')) is not int or reserved['quota_tokens'] < max(required, usage['prompt_tokens']+usage['completion_tokens']):
                return None
            choice = raw['choices'][0]; message = choice['message']
            if choice.get('finish_reason') != 'stop' or message.get('refusal'):
                return None
            answer = providers.parse_json_content(message.get('content'))
            try:
                providers.validate_answer(answer, schema)
            except providers.StructuredOutputError as error:
                if error.kind != 'schema_validation_failed':
                    return None
            else:
                return None
            count = len(answer['records']) if isinstance(answer, dict) and isinstance(answer.get('records'), list) else None
            attempts.append({'request_sha256': request, 'response_sha256': providers.digest(raw),
                             'raw_file_sha256': sha(raw_path), 'reservation': index,
                             'kind': 'schema_validation_failed', 'candidate_occurrences': count})
        return {'reason': 'original_three_schema_retries_exhausted', 'request_identity': ident,
                'history_sha256': sha(history_path), 'attempts': attempts,
                'candidate_occurrences': sum(a['candidate_occurrences'] or 0 for a in attempts),
                'candidate_counts_unknown': sum(a['candidate_occurrences'] is None for a in attempts)}
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, providers.StructuredOutputError):
        return None


def validate_completed_kelly_handoff(progress, state, budget, owner_bytes,
                                      writer_version, checkpoint_version):
    """Narrow terminal-D1500 handoff; retained unknown is never replayed."""
    from cloud.d2000.kelly_quarantine import approved_unknowns, REQUEST, PACKAGE
    proof=progress.get('writer', {})
    if (checkpoint_version != 447 or writer_version != 3
            or proof.get('dataset') != 'scarletthe0116/uk-motor-qa-d2000-writer-v1'
            or proof.get('version') != writer_version or proof.get('private') is not True
            or proof.get('readback_verified') is not True
            or proof.get('owner_sha256') != hashlib.sha256(owner_bytes).hexdigest()
            or progress.get('status') != 'target_reached' or state.get('status') != 'target_reached'
            or progress.get('records') != 1500 or progress.get('target') != 1500
            or progress.get('baseline_preserved') is not True
            or progress.get('blocked_providers') != {} or state.get('blocked_providers') != {}
            or state.get('active') or state.get('kelly_active')
            or approved_unknowns(budget) != {REQUEST}
            or state.get('owner_quarantine') != budget.get('owner_quarantine')
            or progress.get('owner_quarantine') != budget.get('owner_quarantine')):
        raise RuntimeError('Exact completed D1500 predecessor required')
    requests=state.get('generation_requests'); successes=state.get('http_success_responses')
    rejected=state.get('kelly_known_http_rejections',0)
    if (requests != progress.get('generation_requests') or successes != progress.get('http_success_responses')
            or type(requests) is not int or requests != successes + rejected + 1
            or any(j.get('status') not in ('completed','excluded') for ident,j in state['jobs'].items() if ident != PACKAGE)):
        raise RuntimeError('Unresolved predecessor request or assignment')
    owner=json.loads(owner_bytes)
    if owner.get('authority') != 'owner_d2000_generation_20261109' or owner.get('platform') != 'colab' or not owner.get('session'):
        raise RuntimeError('Unknown predecessor writer')
    return {'predecessor_version':writer_version,'predecessor_sha256':proof['owner_sha256'],
            'terminal_checkpoint':checkpoint_version,'accounted_requests':requests-1,
            'permanent_unknowns':1,'permanent_unknown_hold_usd':'6','unknown_replay_authorized':False,
            'predecessor_terminal_proved':True,'deleted_claims':0}


def validate_reported_502_handoff(progress,state,budget,owner_bytes,writer_version,checkpoint_version):
    """Resume only the specifically reported failure, retaining both unknowns."""
    from cloud.d2000.kelly_quarantine import approved_unknowns,REQUEST,RESUME_REQUEST,RESUME_AUTHORITY,PACKAGE
    from cloud.d2000.resume_accounting import check
    p=progress.get('writer',{})
    if (writer_version!=4 or checkpoint_version!=542 or p.get('version')!=4
            or p.get('dataset')!='scarletthe0116/uk-motor-qa-d2000-writer-v1'
            or p.get('private') is not True or p.get('readback_verified') is not True
            or p.get('owner_sha256')!=hashlib.sha256(owner_bytes).hexdigest()
            or progress.get('status')!='kelly_blocked' or progress.get('records')!=1656
            or progress.get('target')!=1988 or progress.get('baseline_preserved') is not True
            or state.get('status')!='kelly_blocked' or state.get('blocked_providers')!={}
            or state.get('active') or state.get('kelly_active')
            or approved_unknowns(budget)!={REQUEST,RESUME_REQUEST}
            or state.get('generation_requests')!=211 or state.get('http_success_responses')!=209
            or progress.get('generation_requests')!=211 or progress.get('http_success_responses')!=209):
        raise RuntimeError('Exact terminal542 state and retained exceptions required')
    extra=budget['additional_owner_quarantines'][0]
    if extra['authority']!=RESUME_AUTHORITY:raise RuntimeError('Current resume authority required')
    exceptions={PACKAGE,extra['source_package_id']}
    if any(j.get('status') not in ('completed','excluded') for k,j in state['jobs'].items() if k not in exceptions):
        raise RuntimeError('Another unresolved source job exists')
    owner=json.loads(owner_bytes)
    if owner.get('authority')!='owner_d2000_generation_20261109' or owner.get('platform')!='kaggle' or not owner.get('session'):
        raise RuntimeError('Unknown predecessor owner')
    check(budget,budget['continuation_20261118'])
    return {'predecessor_version':4,'predecessor_sha256':p['owner_sha256'],'terminal_checkpoint':542,
            'permanent_unknowns':2,'generation_holds_usd':'12','unknown_replay_authorized':False,
            'predecessor_terminal_proved':True,'deleted_claims':0,'authority':RESUME_AUTHORITY}
