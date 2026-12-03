"""CPU-only final artifact audit and isolated judge identities. No API dispatch."""
import hashlib
import json
import tarfile
import tempfile
from pathlib import Path
RUN_ID = 'd1500-exact-d1000-20261110-r1'
RELEASE = '8dec2a5aae862950306c331a41c98b900c20cb4413517d701be0a081827ec7b1'
ADAPTER = 'c7a2b410ce8d0d7e8d8e8916bee1a1991f9a26a31329de285c30c79e65cee95e'
PROTOCOL = 'd1000-single-judge-fast-v1'
GOLD = '233befbf343d93fcef52aa6983e7c34508d531ca203ae9efcd0a7b3ede678234'
D1000_ARCHIVE = '976b98ac2b1ccc0d1bae15d570d30ca733e831b8e1cf447043cbe80a98149a12'

def frozen_motor_gold(mount=Path('/kaggle/input')):
    """The historical manifest hashes the full gold source, not its motor subset."""
    for manifest_path in Path(mount).rglob('migration_manifest.json'):
        migration = read(manifest_path)
        names = [n for n, value in migration.get('files', {}).items() if value == GOLD]
        if not names:
            continue
        with tarfile.open(manifest_path.parent / 'checkpoint.bin') as archive:
            payload = archive.extractfile(names[0]).read()
        assert hashlib.sha256(payload).hexdigest() == GOLD, 'Frozen full gold bytes differ'
        return [r for r in (json.loads(line) for line in payload.splitlines() if line.strip())
                if r['split'] == 'test' and r['line'] == 'motor']
    # The training notebook mounts the D1500 release, not the full production
    # source archive. Compare with the immutable original D1000 evaluation
    # subset instead, after verifying the entire historical v445 archive.
    from kaggle import api
    with tempfile.TemporaryDirectory(prefix='d1500-historical-gold-') as tmp:
        api.dataset_download_file('scarletthe0116/uk-motor-d1000-models-results/445',
                                  'artifacts.bin', path=tmp, quiet=True, force=True, unzip=True)
        archive_path = Path(tmp) / 'artifacts.bin'
        assert sha(archive_path) == D1000_ARCHIVE, 'Historical v445 archive hash differs'
        with tarfile.open(archive_path) as archive:
            manifest = json.load(archive.extractfile('evaluation/manifest.json'))
            assert manifest['gold_sha256'] == GOLD, 'Historical full gold source pin differs'
            payload = archive.extractfile('evaluation/gold.jsonl').read()
        return [json.loads(line) for line in payload.splitlines() if line.strip()]

def read(path):
    return json.loads(Path(path).read_text())

def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda : stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def bind_task(task, metadata, input_hashes):
    """Preserve the rubric payload while preventing cross-run cache adoption."""
    original = dict(task)
    identity = {'run_id': RUN_ID, 'adapter_sha256': ADAPTER, 'input_hashes': input_hashes, 'task_sha256': digest(original), 'qid': metadata['qid'], 'condition': metadata['condition'], 'selection_protocol': PROTOCOL}
    bound = {**original, 'evaluation_id': digest(identity)[:24]}
    return (bound, {**metadata, 'identity': identity, 'original_evaluation_id': original['evaluation_id'], 'input_sha256': digest(bound)})

def audit(root):
    root = Path(root)
    if not any((root.is_relative_to(Path(p)) for p in ('/kaggle/working', '/content'))):
        raise RuntimeError('Hosted private artifact audit only')
    manifest = read(root / 'bundle/manifest.json')
    assert sha(root / 'bundle/manifest.json') == RELEASE, "Final audit gate failed: sha(root / 'bundle/manifest.json') == RELEASE"
    assert manifest['run_id'] == RUN_ID, "Final audit gate failed: manifest['run_id'] == RUN_ID"
    assert len(manifest['train_ids']) == 1221 and len(manifest['validation_ids']) == 83, "Final audit gate failed: len(manifest['train_ids']) == 1221 and len(manifest['validation_ids']) == 83"
    assert len(set(manifest['train_ids'])) == 1221, "Final audit gate failed: len(set(manifest['train_ids'])) == 1221"
    assert len(set(manifest['validation_ids'])) == 83, "Final audit gate failed: len(set(manifest['validation_ids'])) == 83"
    assert set(manifest['train_ids']).isdisjoint(manifest['validation_ids']), "Final audit gate failed: set(manifest['train_ids']).isdisjoint(manifest['validation_ids'])"
    for (name, expected) in read(root / 'bundle/bundle_hashes.json').items():
        assert Path(name).name == name and sha(root / 'bundle' / name) == expected, "Final audit gate failed: Path(name).name == name and sha(root / 'bundle' / name) == expected"
    out = root / 'runs/ministral3b'
    full = out / 'full'
    (receipt, training, reload) = (read(full / name) for name in ('receipt.json', 'training.json', 'reload.json'))
    assert receipt['passed'] is True, "Final audit gate failed: receipt['passed'] is True"
    assert receipt['dataset_manifest_sha256'] == RELEASE, "Final audit gate failed: receipt['dataset_manifest_sha256'] == RELEASE"
    assert receipt['adapter_sha256'] == training['adapter_sha256'] == ADAPTER, "Final audit gate failed: receipt['adapter_sha256'] == training['adapter_sha256'] == ADAPTER"
    assert sha(full / 'adapter/adapter_model.safetensors') == ADAPTER, "Final audit gate failed: sha(full / 'adapter/adapter_model.safetensors') == ADAPTER"
    assert training['steps'] == 306 and training['epoch'] == 2.0, "Final audit gate failed: training['steps'] == 306 and training['epoch'] == 2.0"
    assert reload['weights']['equal'] is True, "Final audit gate failed: reload['weights']['equal'] is True"
    gates = ('logits_within_original_tolerance', 'top1_equal', 'generated_tokens_equal', 'generated_text_equal', 'generation_nonempty', 'runtime_equal')
    assert all((reload['comparison'][name] is True for name in gates)), "Final audit gate failed: all((reload['comparison'][name] is True for name in gates))"
    complete = read(out / 'COMPLETE.json')
    assert complete['status'] == 'complete' and complete['responses'] == 304, "Final audit gate failed: complete['status'] == 'complete' and complete['responses'] == 304"
    assert complete['adapter_sha256'] == ADAPTER, "Final audit gate failed: complete['adapter_sha256'] == ADAPTER"
    evaluation = root / 'evaluation'
    frozen = read(evaluation / 'manifest.json')
    assert sha(evaluation / 'tasks.jsonl') == frozen['tasks_sha256'], "Final audit gate failed: sha(evaluation / 'tasks.jsonl') == frozen['tasks_sha256']"
    assert frozen['gold_sha256'] == GOLD, 'Historical full gold hash differs'
    gold = rows(evaluation / 'gold.jsonl')
    assert gold == frozen_motor_gold(), 'Motor test subset differs from pinned full gold source'
    assert len(gold) == 76 and sum(r['answerable'] for r in gold) == 67
    for name in ('contexts.jsonl', 'chunks.jsonl'):
        expected = frozen['reference_corpus_hashes'][name]
        assert Path(name).name == name and sha(evaluation / name) == expected, 'Final audit gate failed: Path(name).name == name and sha(evaluation / name) == expected'
    tasks = rows(evaluation / 'tasks.jsonl')
    expected = {t['qid'] + '/' + t['mode'] for t in tasks}
    assert len(tasks) == len(expected) == 152, 'Final audit gate failed: len(tasks) == len(expected) == 152'
    assert len({t['qid'] for t in tasks}) == 76, "Final audit gate failed: len({t['qid'] for t in tasks}) == 76"
    hashes = {'evaluation/' + p.name: sha(p) for p in evaluation.glob('*.jsonl')}
    counts = {}
    for label in ('sft', 'base'):
        path = out / (label + '-responses.jsonl')
        responses = rows(path)
        assert len(responses) == 152, 'Final audit gate failed: len(responses) == 152'
        assert {r['task_id'] for r in responses} == expected, "Final audit gate failed: {r['task_id'] for r in responses} == expected"
        assert len({r['task_id'] for r in responses}) == 152, "Final audit gate failed: len({r['task_id'] for r in responses}) == 152"
        for row in responses:
            mode = row['task_id'].split('/')[-1]
            assert row['task_id'] == row['qid'] + '/' + mode, "Final audit gate failed: row['task_id'] == row['qid'] + '/' + mode"
            assert row['condition'] == label + ('-rag' if mode == 'openbook' else ''), "Final audit gate failed: row['condition'] == label + ('-rag' if mode == 'openbook' else '')"
        hashes['runs/ministral3b/' + path.name] = sha(path)
        counts[label] = len(responses)
    return {'run_id': RUN_ID, 'passed': True, 'adapter_sha256': ADAPTER, 'release_manifest_sha256': RELEASE, 'response_counts': counts, 'question_ids': 76, 'task_count': 152, 'input_hashes': hashes, 'judge_calls': 0, 'selection_protocol': PROTOCOL}

def prepare_tasks(root, audit_receipt):
    """Use the original blinded task builder and original exclusion rules."""
    from cloud.d1000 import judging
    candidates = judging.tasks(Path(root))
    bound = [bind_task(task, meta, audit_receipt['input_hashes']) for (task, meta) in candidates]
    assert len({task['evaluation_id'] for (task, _) in bound}) == len(bound), "Final audit gate failed: len({task['evaluation_id'] for (task, _) in bound}) == len(bound)"
    assert len(bound) <= 304, 'Final audit gate failed: len(bound) <= 304'
    return bound
