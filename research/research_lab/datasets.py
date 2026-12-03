"""Private, nested training populations. Validation is never invented by generation."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
import random
from pathlib import Path
from experiments import core
from experiments.prepare_milestone_sft import messages
from research_lab.backend import private_path, fingerprint

SIZES = (500, 1000, 2000)
D1500_SIZES = (500, 1000, 1500)


def validate_sizes(sizes):
    """Bind three exact training-row counts; source counts are not substitutes."""
    sizes = tuple(sizes)
    if (len(sizes) != 3 or any(type(n) is not int or n <= 0 for n in sizes)
            or tuple(sorted(set(sizes))) != sizes):
        raise ValueError('Expected three strictly increasing positive training-row counts')
    return sizes


def normal(text):
    return core.common.norm(text)


def similar(a, b, threshold=.85):
    matcher = SequenceMatcher(None, normal(a), normal(b))
    return matcher.quick_ratio() >= threshold and matcher.ratio() >= threshold


def stratum(row, include_source=False):
    fields = ('answerability', 'insurer', 'category', 'complexity')
    if include_source:
        fields += ('policy_id',)
    return tuple(str(row.get(k, 'unspecified')) for k in fields)


def stratified_order(records, seed, include_source=False):
    """Deterministic proportional interleaving, without replacement at every prefix."""
    groups = defaultdict(list)
    for r in sorted(records, key=lambda r:r['example_id']): groups[stratum(r, include_source)].append(r)
    rng = random.Random(seed)
    for key in sorted(groups): rng.shuffle(groups[key])
    sizes = {k:len(v) for k,v in groups.items()}; used = Counter(); total = len(records); result = []
    for i in range(total):
        key = max((k for k in sorted(groups) if used[k] < sizes[k]),
                  key=lambda k: ((i+1)*sizes[k]/total-used[k], k))
        result.append(groups[key][used[key]]); used[key] += 1
    return result


def validate_records(records, schema, reviews, heldout):
    """Schema + exact/near duplicates + protected-page/question + bound review.

    `reviews` is an authentic independent review export, not flags assigned by
    this module. Entailment/absence review remains a human/approved verifier gate.
    """
    import jsonschema
    seen_ids = set(); accepted = []; rejected = []
    held_pages = {(c['doc_file'], str(c['page'])) for g in heldout for c in g.get('gold_citations', [])}
    held_pages |= {(c['policy_id'], str(c['page'])) for g in heldout for c in g.get('evidence_text', [])}
    for r in sorted(records, key=lambda r:r.get('example_id','')):
        reasons = []
        try: jsonschema.validate(r, schema)
        except jsonschema.ValidationError: reasons.append('schema_error')
        rid = r.get('example_id')
        if not rid or rid in seen_ids: reasons.append('duplicate_id')
        seen_ids.add(rid)
        if not all(isinstance(r.get(k), str) and r[k].strip() for k in ('question','answer','context')):
            reasons.append('missing_model_visible_text')
        review = reviews.get(rid, {})
        if (review.get('record_sha256') != fingerprint(r) or review.get('decision') != 'accepted'
                or not review.get('reviewer') or not review.get('reviewed_at')
                or review.get('citation_entailment_checked') is not True
                or review.get('protected_semantic_screen_passed') is not True
                or review.get('source_processing_permitted') is not True):
            reasons.append('independent_verified_review_missing')
        if review.get('protected_population_sha256')!=fingerprint(heldout):
            reasons.append('review_protected_population_mismatch')
        if r.get('answerability') not in ('answerable','unanswerable'):
            reasons.append('invalid_answerability')
        if r.get('answerability') == 'unanswerable' and (
                not r.get('abstention_reason') or review.get('full_document_absence_verified') is not True):
            reasons.append('unverified_refusal')
        if r.get('unresolved_citations'): reasons.append('unresolved_citation')
        evidence = r.get('evidence_text', [])
        if not evidence or any(not e.get('text','').strip() for e in evidence):
            reasons.append('missing_source_evidence')
        if any((e.get('policy_id'), str(e.get('page'))) in held_pages for e in evidence):
            reasons.append('protected_supporting_page_overlap')
        if any(similar(r.get('question',''), g['question']) for g in heldout):
            reasons.append('heldout_question_overlap')
        if any(similar(r.get('question',''), prev['question']) for prev in accepted):
            reasons.append('near_duplicate_question')
        citations = r.get('citation_ids', [])
        if r.get('answerability') == 'answerable' and (not citations or any(c not in r.get('answer','') for c in citations)):
            reasons.append('citation_missing_from_target')
        # Production distinguishes opaque evidence IDs from printable citation
        # IDs. Resolve against the evidence's actual citation_id, not its hash.
        known = {e['citation_id'] for e in evidence if e.get('citation_id')}
        if not known:known=set(r.get('evidence_ids', []))
        if any(c not in known for c in citations): reasons.append('citation_not_in_source_ids')
        if reasons: rejected.append({'record_id': rid, 'reasons': sorted(set(reasons))})
        else: accepted.append(r)
    return accepted, rejected


def build_nested(records, schema, reviews, validation, gold, tokenizer, output, seed=0, sizes=SIZES):
    """Require the largest exact TRAIN population after separate held-out removal.

    Legacy callers retain 500/1,000/2,000. D1500 callers explicitly pass
    D1500_SIZES; this never reduces human-review, leakage or tokenisation gates.
    """
    sizes = validate_sizes(sizes)
    target = sizes[-1]
    heldout = list(validation) + list(gold)
    accepted, rejected = validate_records(records, schema, reviews, heldout)
    train = []; encoded = {}
    for r in accepted:
        try:
            encoded[r['example_id']] = core.encode_training(tokenizer, messages(r), 2048)
            train.append(r)
        except ValueError:
            rejected.append({'record_id':r['example_id'], 'reasons':['overlength_or_mask_incompatible']})
    if len(train) < target:
        return {'status':'BLOCKED', 'validated_training_rows':len(train),
                'needed':target-len(train), 'training_sizes':list(sizes),
                'rejection_counts':dict(Counter(x for r in rejected for x in r['reasons'])),
                'datasets_written':False}
    if not validation or not gold: raise ValueError('Separate validation and frozen test required')
    accepted_validation, failed_validation=validate_records(validation,schema,reviews,gold)
    if failed_validation or len(accepted_validation)!=len(validation):
        raise ValueError('Validation rows require the same independent quality gates')
    val_ids = {r.get('example_id',r.get('id')) for r in validation}
    gold_ids = {r.get('id',r.get('example_id')) for r in gold}
    if val_ids & gold_ids or not all(val_ids) or not all(gold_ids): raise ValueError('Heldout ID overlap')
    for i,r in enumerate(validation):
        if any(similar(r['question'],g['question']) for g in gold): raise ValueError('Validation/test question overlap')
    val_encoded = [{'source_record_id':r['example_id'], **core.encode_training(tokenizer,messages(r),2048)} for r in validation]
    # D1500 explicitly balances source documents as well as the inherited
    # answerability/category strata. The legacy D2000 ordering is unchanged.
    include_source = sizes == D1500_SIZES
    order = stratified_order(train, seed, include_source=include_source)[:target]
    out = core.private_output(private_path(output)); out.chmod(0o700)
    manifest = {'protocol':'november-nested-sft-v1', 'seed':seed, 'train_sizes':list(sizes),
                'validation_rows':len(validation), 'test_questions':len(gold),
                'validation_sha256':fingerprint(validation), 'gold_sha256':fingerprint(gold),
                'review_sha256':fingerprint(reviews), 'schema_sha256':fingerprint(schema),
                'source_rows':len(records), 'eligible_rows':len(train), 'verified_rows':target,
                'max_length':2048, 'selection_permitted':False, 'nested':True, 'subsets':{}}
    cfg=json.loads((core.ROOT/'cloud/d1000/config.json').read_text())
    manifest['tokenizer']=cfg['models']['ministral3b']
    manifest['prompt_version']='production-context-citations-refusal/1'
    manifest['stratification_fields'] = ['answerability','insurer','category','complexity'] + (['policy_id'] if include_source else [])
    for size in sizes:
        subset = order[:size]
        file = out/f'train_{size}.jsonl'
        core.write_rows(file, [{'source_record_id':r['example_id'], **encoded[r['example_id']]} for r in subset])
        manifest['subsets'][str(size)] = {'rows':size, 'sha256':core.sha(file),
            'record_ids':[r['example_id'] for r in subset],
            'record_hashes':{r['example_id']:fingerprint(r) for r in subset},
            'distribution':dict(Counter('|'.join(stratum(r, include_source)) for r in subset)),
            'source_distribution':dict(Counter(str(r.get('policy_id','unspecified')) for r in subset))}
    core.write_rows(out/'validation.jsonl',val_encoded)
    manifest['validation_encoded_sha256'] = core.sha(out/'validation.jsonl')
    core.write_json(out/'manifest.json',manifest); core.write_json(out/'exclusions.json',rejected)
    for p in out.iterdir(): p.chmod(0o600)
    return {'status':'VALIDATED_NOT_TRAINED', 'manifest_sha256':core.sha(out/'manifest.json'),
            'train_rows':target, 'training_sizes':list(sizes)}
