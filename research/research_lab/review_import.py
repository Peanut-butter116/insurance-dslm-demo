"""Validate authentic private review decisions; never invent review labels."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from experiments import core
from research_lab.backend import fingerprint, private_path
from research_lab.datasets import validate_records


def import_training_reviews(records, sheet, schema, heldout, output):
    source = {r['example_id']: r for r in records}
    if len(source) != len(records):
        raise ValueError('Duplicate source identities')
    rows = json.loads(private_path(sheet).read_text())
    if not isinstance(rows, list):
        raise ValueError('Expected private JSON review array')
    seen = set(); reviews = {}; pending = rejected = revisions = 0
    for row in rows:
        ident = row.get('record_id')
        if ident not in source or ident in seen:
            raise ValueError('Unknown or duplicate review identity')
        seen.add(ident)
        if row.get('input') != source[ident] or row.get('record_sha256') != fingerprint(source[ident]):
            raise ValueError('Review source changed; review again')
        decision = row.get('decision')
        if decision is None:
            pending += 1
            continue
        if decision not in ('accepted', 'rejected', 'needs_revision'):
            raise ValueError('Unsupported review decision')
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ('reviewer', 'reviewed_at', 'reason')):
            raise ValueError('Completed review needs reviewer, date and reason')
        datetime.fromisoformat(row['reviewed_at'])
        if decision == 'needs_revision':
            revisions += 1
            continue
        if decision == 'rejected':
            rejected += 1
            continue
        if row.get('protected_population_sha256') != fingerprint(heldout):
            raise ValueError('Review is not bound to the complete frozen held-out population')
        for key in ('citation_entailment_checked', 'source_processing_permitted', 'protected_semantic_screen_passed'):
            if row.get(key) is not True:
                raise ValueError('Accepted review has an incomplete required check')
        if source[ident].get('answerability') == 'unanswerable' and row.get('full_document_absence_verified') is not True:
            raise ValueError('Unanswerable review lacks full-document absence verification')
        reviews[ident] = {k: v for k, v in row.items() if k not in ('input', 'blocking_reasons')}
    if seen != set(source):
        raise ValueError('Review population is incomplete')
    accepted, excluded = validate_records([r for r in records if r['example_id'] in reviews], schema, reviews, heldout)
    if excluded:
        raise ValueError('Accepted reviews still fail structural/leakage gates; inspect the private eligibility audit')
    out = private_path(output)
    if out.exists():
        raise FileExistsError('Choose a fresh private review export directory')
    out.mkdir(parents=True, mode=0o700)
    core.write_rows(out / 'reviews.jsonl', [reviews[r['example_id']] for r in accepted])
    report = {'schema': 'november-training-review-import-v1', 'source_records': len(records),
              'accepted_reviews': len(accepted), 'rejected_reviews': rejected, 'pending_reviews': pending,
              'needs_revision_reviews': revisions,
              'source_sha256': fingerprint(records), 'sheet_sha256': core.sha(sheet),
              'protected_population_sha256': fingerprint(heldout),
              'reviews_sha256': core.sha(out / 'reviews.jsonl'), 'tokenisation_run': False,
              'status': 'REVIEW_EXPORT_ONLY_NOT_TRAINING_READY'}
    core.write_json(out / 'manifest.json', report)
    for p in out.iterdir():
        p.chmod(0o600)
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('records', 'sheet', 'schema', 'validation', 'gold', 'output'):
        ap.add_argument('--' + name, required=True)
    args = ap.parse_args()
    gold = core.rows(private_path(args.gold))
    heldout = core.rows(private_path(args.validation)) + [r for r in gold if r.get('split') in ('test', 'dev')]
    print(json.dumps(import_training_reviews(core.rows(private_path(args.records)), args.sheet,
          json.loads(private_path(args.schema).read_text()), heldout, args.output), indent=2))
