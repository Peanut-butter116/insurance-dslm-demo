"""Separate a continuation's new-spend cap from observed wallet collateral."""
from decimal import Decimal
import hashlib
import json

AUTHORITY='owner_resume_after_reported_502_20261118'
SHARED_PRIOR_HOLDS=Decimal('1.9948326')


def digest(entries):
    return hashlib.sha256(json.dumps(entries,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def finite_amount(value):
    amount=Decimal(str(value))
    if not amount.is_finite() or amount<0:raise ValueError('Nonnegative finite amount required')
    return amount


def check(ledger, scope, reserve='6', margin='1'):
    events=ledger.get('continuation_budget_reconciliations',[])
    if len(events)!=1:raise RuntimeError('One explicit accounting reconciliation required')
    event=events[0]
    start=event['wallet_entry_start'];entries=ledger['entries']
    if (event.get('authority')!=AUTHORITY or event.get('checkpoint')!=542
            or event.get('new_spend_ceiling_usd')!='20'
            or event.get('source_envelope_sha256')!=digest(scope)
            or type(start) is not int or not 0<=start<=len(entries)
            or event['wallet_prefix_sha256']!=digest(entries[:start])):
        raise RuntimeError('Accounting boundary changed')
    ceiling=finite_amount(event['new_spend_ceiling_usd'])
    cash=finite_amount(event['wallet_balance_usd'])
    reserve=finite_amount(reserve);margin=finite_amount(margin)
    new_commitments=sum((finite_amount(e['charged_upper_usd']) for e in entries[scope['entry_start']:]),Decimal('0'))
    prior_wallet_holds=sum((finite_amount(e['charged_upper_usd']) for e in entries[:start]
                            if e['status']!='usage_recorded'),Decimal('0'))
    future_wallet_commitments=sum((finite_amount(e['charged_upper_usd']) for e in entries[start:]),Decimal('0'))
    shared=finite_amount(event['shared_prior_holds_usd'])
    if shared!=SHARED_PRIOR_HOLDS:raise RuntimeError('Prior shared-account holds changed')
    new_required=new_commitments+reserve+margin
    wallet_required=prior_wallet_holds+shared+future_wallet_commitments+reserve+margin
    if new_required>ceiling:raise RuntimeError('New-spend ceiling reached; holds retained')
    if wallet_required>cash:raise RuntimeError('Wallet collateral insufficient; holds retained')
    return {'new_spend_ceiling_usd':str(ceiling),'new_commitments_upper_usd':str(new_commitments),
            'wallet_balance_observed_usd':str(cash),'wallet_required_upper_usd':str(wallet_required),
            'next_request_reserve_usd':str(reserve),'margin_usd':str(margin)}


def install(ledger, wallet_balance_usd, authority):
    if authority!=AUTHORITY or ledger.get('continuation_budget_reconciliations'):
        raise RuntimeError('Exact current resume authority required; no repeated boundary reset')
    scope=ledger['continuation_20261118']
    if (scope['entry_start']!=86 or scope['available_usd']!='20' or len(ledger['entries'])!=130
            or digest(ledger['entries'][:86])!=scope['prefix_sha256']):
        raise RuntimeError('Exact stopped continuation required')
    event={'authority':authority,'checkpoint':542,'source_envelope_sha256':digest(scope),
           'new_spend_ceiling_usd':'20','wallet_balance_usd':str(finite_amount(wallet_balance_usd)),
           'wallet_entry_start':130,'wallet_prefix_sha256':digest(ledger['entries']),
           'shared_prior_holds_usd':str(SHARED_PRIOR_HOLDS),
           'basis':'Read-only Kelly console balance; old and new holds retained; no purchases or invoice inference'}
    candidate={**ledger,'continuation_budget_reconciliations':[event]}
    check(candidate,scope)
    ledger['continuation_budget_reconciliations']=[event]
    return event
