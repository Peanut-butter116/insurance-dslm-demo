"""Fail-closed, provider-wide priority policy; never changes judge state."""
import copy

MODELS = {
    'groq_120b': ('groq', 'openai/gpt-oss-120b'),
    'groq_20b': ('groq', 'openai/gpt-oss-20b'),
    'gemini_35': ('gemini', 'gemini-3.5-flash-lite'),
    'gemini_31': ('gemini', 'gemini-3.1-flash-lite'),
}


def merge_ledgers(*ledgers):
    """Union exact durable reservations; conflicting identities fail closed.

    Original ledgers remain immutable. Even expired reservations are retained.
    This sidecar is an audit, not a replacement for an active judge ledger.
    """
    entries = {}
    for ledger in ledgers:
        for entry in ledger['entries']:
            # A known quota rejection can be retried with the same request
            # hash. Each reserve() invocation retains a separate timestamped
            # reservation, so a hash alone is not the ledger identity.
            key = (entry['request_sha256'], entry['time'])
            if key in entries and entries[key] != entry:
                raise ValueError('Conflicting durable quota reservation')
            entries[key] = copy.deepcopy(entry)
    return {'entries': sorted(entries.values(), key=lambda e: (e['time'], e['request_sha256'])),
            'blocked_until': max([v.get('blocked_until', 0) for v in ledgers] or [0])}


def priority_policy(progress, evaluation_status):
    """Reserve both accounts while either evaluation workload is unresolved.

    No estimate of spare quota authorises generation. A terminal Kaggle session
    or an elapsed reset time does not mean the research evaluation is complete.
    Release requires a separate live ledger/capacity audit after both finish.
    """
    completed = all(progress.get('judge_counts', {}).get(p) == 912 and
                    progress.get('judges', {}).get(p, {}).get('status') == 'complete'
                    for p in ('groq', 'gemini'))
    return {'schema': 'd2000-provider-priority/1',
            'evaluation_status': evaluation_status,
            'evaluation_workload_complete': completed,
            'generation_requests_allowed': False,
            'provider_generation_budget': {'groq': 0, 'gemini': 0},
            'reason': ('await_post_evaluation_capacity_audit' if completed else
                       'all_shared_free_capacity_reserved_for_pending_d1000_judging'),
            'quota_resets_release_generation': False,
            'paid_fallback_allowed': False, 'new_accounts_allowed': False,
            'ledger_reset_allowed': False}
