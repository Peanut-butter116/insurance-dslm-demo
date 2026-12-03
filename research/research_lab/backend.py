"""Real local inference through the existing policy QA functions. No canned answers."""
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlparse
from experiments import core

MODEL_CONFIG = core.ROOT / 'cloud/d1000/config.json'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def private_path(path):
    p = Path(path).expanduser().resolve()
    if p == core.ROOT or core.ROOT in p.parents or any((a/'.git').exists() for a in (p,*p.parents)):
        raise ValueError('Private assets must remain outside the public repository')
    return p


class Backend:
    """One server model per explicit click. The app never loads GPU weights itself.

    A private serving manifest binds each local server alias to the exact source
    model and adapter. A /models GET confirms availability, not scientific identity.
    """
    def __init__(self, manifest=None, client=None, retriever=None):
        self.manifest = manifest
        self.client = client
        self.retriever = retriever or core.rag.retrieve
        self.lock = threading.Lock()
        self.asset_hashes = {}

    def configurations(self):
        if not self.manifest:
            return []
        value = json.loads(private_path(self.manifest).read_text())
        pinned = json.loads(MODEL_CONFIG.read_text())['models']
        configurations = []
        for r in value['configurations']:
            if r['model_key'] not in pinned or r['model_key'] == 'deepseek1b5':
                continue
            if r['training_size'] not in ('Base', 500, 751, 1000, 1500, 2000):
                continue
            if r['base_model'] != pinned[r['model_key']]:
                continue
            if r.get('identity_verified') is not True:
                continue
            # Source asset hash is verified on every discovery, outside Git.
            asset = private_path(r['asset_path'])
            if not asset.is_file():continue
            stat=asset.stat();key=(str(asset),stat.st_size,stat.st_mtime_ns)
            if key not in self.asset_hashes:
                from cloud.d1000.export import sha as streaming_sha
                self.asset_hashes={k:v for k,v in self.asset_hashes.items() if k[0]!=str(asset)}
                self.asset_hashes[key]=streaming_sha(asset)
            if self.asset_hashes[key] != r['asset_sha256']:
                continue
            if r['training_size'] != 'Base':
                receipt_path = private_path(r['training_receipt'])
                receipt = json.loads(receipt_path.read_text())
                if (not receipt.get('passed') or receipt.get('train_rows') != r['training_size']
                        or receipt.get('adapter_sha256') != r['asset_sha256']):
                    continue
            configurations.append(r)
        try:
            loaded = {x.id for x in self._client().models.list().data}
        except Exception:
            return []
        return [r for r in configurations if r['server_model'] in loaded]

    def _client(self):
        return self.client or core.rag.client()

    def answer_question(self, question, model_id, training_size, use_rag):
        start = time.monotonic()
        record = {'question_id': fingerprint(question)[:24], 'model_id': model_id,
                  'training_size': training_size, 'training_checkpoint': None,
                  'rag': {'enabled': bool(use_rag), 'k': 6, 'pool': 24,
                          'reranker': core.rag.RERANKER_MODEL},
                  'question': question, 'answer': None, 'refused': None,
                  'citations': [], 'retrieved_evidence': [], 'latency_seconds': None,
                  'error': None, 'source': 'live', 'output_complete': False}
        try:
            if not question.strip() or len(question) > 4000:
                raise ValueError('Question must contain 1–4000 characters')
            cfg = next((r for r in self.configurations() if r['model_key'] == model_id
                        and r['training_size'] == training_size), None)
            if cfg is None:
                raise LookupError('Verified checkpoint is not currently served')
            with self.lock:
                chunks = self.retriever(question, k=6, pool=24, rerank=True) if use_rag else []
                if use_rag and (not chunks or core.rag.reranker() is None):
                    raise RuntimeError('Pinned retrieval/reranker unavailable; no silent fallback')
                messages = core.rag.build_messages(question, 'end_user', chunks)
                response = self._client().chat.completions.create(
                    model=cfg['server_model'], messages=messages, temperature=0,
                    max_tokens=700, stream=False)
            choice = response.choices[0]
            raw = choice.message.content or ''
            from experiments.six_model_benchmark import normalise_answer
            parsed = normalise_answer(raw)
            answer = parsed['answer']
            checked = core.rag.verify_citations(answer, chunks)
            citations = []
            for c in checked['citations']:
                m = core.common.CITATION_RE.search(c['citation'])
                citations.append({'citation': c['citation'], 'resolves': c['supported'],
                                  'insurer': m[1], 'document': m[2],
                                  'section': m[3], 'page': int(m[4])})
            record.update(answer=answer, refused=checked['abstained'], citations=citations,
                          retrieved_evidence=chunks, training_checkpoint=cfg['asset_sha256'],
                          base_model=cfg['base_model'], server_model=cfg['server_model'],
                          prompt_version='existing-demo-system-template/1',
                          output_complete=parsed['final_answer_present'] and choice.finish_reason == 'stop',
                          structured_parse_valid=None,
                          inherited_parse_valid=bool(checked['abstained'] or checked['n_total']))
        except Exception as exc:
            # Do not echo provider bodies, user content, keys or private paths.
            record['error'] = {'type': type(exc).__name__, 'message': {
                ValueError: 'Invalid question or serving manifest',
                LookupError: 'Selected configuration is not available',
            }.get(type(exc), 'Inference/retrieval unavailable; consult private runtime diagnostics')}
        record['latency_seconds'] = time.monotonic() - start
        record['prediction_id'] = fingerprint(record)
        return record


_backend = None


def answer_question(question, model_id, training_size, use_rag):
    global _backend
    if _backend is None:
        _backend = Backend(os.environ.get('POLICY_QA_SERVING_MANIFEST'))
    return _backend.answer_question(question, model_id, training_size, use_rag)


def load_replay(path):
    """Only an explicitly configured private, hash-bound authentic saved prediction."""
    manifest = json.loads(private_path(path).read_text())
    source = private_path(manifest['prediction_path'])
    if core.sha(source) != manifest['sha256'] or manifest.get('authentic_saved_output') is not True:
        raise ValueError('Replay identity or checksum missing')
    value = json.loads(source.read_text())
    if not value.get('answer') or not value.get('model_id') or not value.get('training_checkpoint'):
        raise ValueError('Incomplete authentic replay provenance')
    return {**value, 'source': 'saved_replay', 'replay_sha256': manifest['sha256']}


def replay_choices(path):
    """Read labels only from a private gallery; each selected replay is hash-checked."""
    manifest=json.loads(private_path(path).read_text())
    if manifest.get('schema')!='policy-qa-authentic-replay-gallery/1':
        raise ValueError('Unknown replay gallery schema')
    choices=manifest.get('cases',[])
    if not choices or len({c['case_id'] for c in choices})!=len(choices):
        raise ValueError('Empty or duplicate replay cases')
    for case in choices:
        private_path(case['manifest_path'])
        if not isinstance(case.get('label'),str) or not case['label'].strip():
            raise ValueError('Replay label missing')
    return choices
