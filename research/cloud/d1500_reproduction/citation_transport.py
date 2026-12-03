"""Lossless citation-claim ID resolution; never resolve reference IDs as claims."""
import copy
import hashlib
import json
import re

from cloud.d1000 import judging
from eval import judge_span_ids as indexed, semantic_judge as sj


def normalize(raw, task):
    """Return a copy plus auditable mappings; accepted literal quotes stay exact.

    Only supplied A-segment IDs/ranges in citation_assessments.answer_span can
    be resolved. Evidence quotes, scores, IDs and every other field stay intact.
    Caller must still run all original rubric/grounding validators afterward.
    """
    import jsonschema
    result = copy.deepcopy(raw)
    message = result.get('choices', [{}])[0].get('message', {})
    content = message.get('content')
    if not isinstance(content, str):
        return result, []
    value = json.loads(content, object_pairs_hook=sj._unique_pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite')))
    # No coercion of booleans/scores, missing fields, extra fields or enums.
    jsonschema.validate(value, judging.schema(task))
    if len(value['evaluations']) != 1:
        raise ValueError('Expected exactly one evaluation')
    mappings = []
    for i, assessment in enumerate(value['evaluations'][0]['citation_assessments']):
        claim = assessment['answer_span']
        if claim and claim in task['model_answer']:
            continue
        if not re.fullmatch(r'A[0-9]+(?:-A[0-9]+)?', claim):
            continue
        resolved = indexed.resolve(claim, [indexed.segments(task['model_answer'], 'A')])
        if not resolved or resolved not in task['model_answer']:
            raise ValueError('Citation claim ID did not resolve losslessly')
        assessment['answer_span'] = resolved
        mappings.append({'path': f'citation_assessments[{i}].answer_span', 'supplied_id': claim,
                         'resolved_utf8_sha256': hashlib.sha256(resolved.encode()).hexdigest()})
    if mappings:
        message['content'] = json.dumps(value, ensure_ascii=False)
    return result, mappings
