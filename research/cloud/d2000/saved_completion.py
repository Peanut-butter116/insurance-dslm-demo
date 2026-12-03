"""Validate one exact saved completion; no network calls or historical edits."""
from copy import deepcopy


def validate_saved_completion(providers, body, raw, canonical, history, quota, credit, schema, active, *, already_settled=False):
    if not history or history[-1].get('status')!='success' or len(history)>3:
        raise RuntimeError('A completed original attempt is required')
    actual=deepcopy(body)
    if len(history)>1:
        actual['messages'].append({'role':'user','content':'Return one complete JSON document. Keep facts unchanged and explanations concise.'})
    request=providers.digest({'provider':'kelly','body':actual,'attempt':len(history)-1})
    last=history[-1]
    if (request!=active['request_sha256'] or last.get('request_sha256')!=request
            or last.get('reservation')!=active['quota_index']
            or quota.get('request_sha256')!=request or credit.get('request_sha256')!=request
            or quota.get('status')!='usage_recorded'
            or credit.get('status')!=('usage_recorded' if already_settled else 'reserved')):
        raise RuntimeError('Saved request/reservation identities differ')
    if (canonical.get('request_sha256')!=request or canonical.get('provider')!='kelly'
            or canonical.get('model')!='grok-4.6' or raw.get('model')!='grok-4.6'
            or canonical.get('stage')!='fast_generation_unverified_v1'
            or canonical.get('response_sha256')!=providers.digest(raw)
            or canonical.get('generation_config')!={k:v for k,v in actual.items() if k!='messages'}):
        raise RuntimeError('Saved canonical/raw binding differs')
    choice=raw['choices'][0];message=choice['message']
    if choice.get('finish_reason')!='stop' or message.get('refusal'):
        raise RuntimeError('Saved reply is incomplete or refused')
    answer=providers.validate_answer(providers.parse_json_content(message.get('content')),schema)
    if (answer!=canonical['answer'] or raw['usage']!=canonical['usage']
            or quota.get('usage')!=raw['usage']):
        raise RuntimeError('Saved answer/usage differs')
    from cloud.d2000.kelly_generation import measured_cost
    from decimal import Decimal
    cost=measured_cost(raw['usage'])
    if cost>Decimal(credit['reserved_usd']):raise RuntimeError('Saved usage exceeds reservation')
    if already_settled and (credit.get('usage')!=raw['usage'] or Decimal(credit['charged_upper_usd'])!=cost):
        raise RuntimeError('Previously settled charge differs; no billing rewrite allowed')
    return {'request_sha256':request,'response_sha256':providers.digest(raw),
            'records':len(answer['records']),'usage_upper_usd':str(cost),'original_schema_validated':True,
            'already_settled':already_settled}
