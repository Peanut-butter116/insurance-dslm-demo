"""Cumulative changed-file checkpoints anchored to an immutable full snapshot.

No checkpoint chain, deletions, credential files, or local cloud execution bypass.
"""
from pathlib import Path, PurePosixPath
import json
import tarfile
import time

from cloud.d1000.export import sha


def inventory(session):
    session = Path(session)
    return {str(p.relative_to(session)): sha(p) for p in session.rglob('*')
            if p.is_file() and not p.is_symlink()
            and not {'__pycache__', '.git'}.intersection(p.parts)
            and p.name != '.env' and p.suffix != '.lock'}


def reusable_session(base, manifest, receipt, version, now=None):
    """Reuse only an exact, idle, fully accounted-for private full checkpoint.

    This never deletes a workspace or changes its ledgers. A mismatch falls back
    to the existing cloud archive restore, including unknown-request handling.
    """
    now = time.time() if now is None else now
    saved = receipt.get('checkpoint', {})
    if (manifest.get('format') != 1 or saved.get('version') != version
            or saved.get('private') is not True or saved.get('readback_verified') is not True
            or receipt.get('status') not in ('batch_complete', 'smoke_passed')
            or receipt.get('blocked_providers') != {}
            or (receipt.get('quota_wait_until') or 0) > now
            or type(receipt.get('generation_requests')) is not int
            or receipt['generation_requests'] != receipt.get('http_success_responses')):
        return None
    base = Path(base).resolve()
    for session in sorted(base.glob('d2000_session_*'), reverse=True):
        if session.is_symlink() or not session.is_dir() or session.parent.resolve() != base:
            continue
        state_path = session/'uk-insurance-QA-data-local/production-v1/d2000_v1/state.json'
        name = str(state_path.relative_to(session))
        if not state_path.is_file() or sha(state_path) != manifest['files'].get(name):
            continue
        state = json.loads(state_path.read_text())
        if state.get('active') or state.get('generation_requests') != receipt['generation_requests']:
            continue
        if inventory(session) == manifest['files']:
            return session
    return None


def destination(session, name):
    path = PurePosixPath(name)
    root = Path(session).resolve()
    if path.is_absolute() or '..' in path.parts or str(path) != name:
        raise ValueError('Unsafe checkpoint path')
    target = root / name
    if not target.resolve().is_relative_to(root):
        raise ValueError('Checkpoint path escapes session')
    return target


def snapshot_delta(session, output, anchor, base_manifest):
    """Store all changes since the same full anchor, never just the last delta."""
    if base_manifest.get('format') != 1:
        raise ValueError('Delta anchor must be a full checkpoint')
    if anchor['archive_sha256'] != base_manifest['archive_sha256']:
        raise ValueError('Full anchor hash differs')
    current = inventory(session)
    if set(base_manifest['files']) - set(current):
        raise ValueError('Checkpoint deletion refused')
    changed = {n: h for n, h in current.items() if base_manifest['files'].get(n) != h}
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    archive = output / 'checkpoint.bin'
    with tarfile.open(archive, 'w:gz') as tar:
        for name in sorted(changed):
            tar.add(destination(session, name), arcname=name, recursive=False)
    manifest = {'format': 2, 'base': anchor, 'files': changed,
                'archive_sha256': sha(archive), 'source_commit': base_manifest['source_commit']}
    (output / 'migration_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest


def apply_delta(archive, manifest, base_manifest, session):
    """Verify the overlay and entire reconstructed inventory before resuming."""
    if manifest.get('format') != 2 or base_manifest.get('format') != 1:
        raise ValueError('Unsupported checkpoint format')
    if (manifest['base']['archive_sha256'] != base_manifest['archive_sha256']
            or manifest['source_commit'] != base_manifest['source_commit']
            or sha(archive) != manifest['archive_sha256']):
        raise ValueError('Delta checkpoint hash or anchor differs')
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)) or set(names) != set(manifest['files']):
            raise ValueError('Delta inventory differs')
        for member in members:
            if not member.isfile():
                raise ValueError('Delta links/directories refused')
            destination(session, member.name)
        tar.extractall(session, filter='data')
    expected = {**base_manifest['files'], **manifest['files']}
    if inventory(session) != expected:
        raise ValueError('Restored checkpoint inventory differs')


class ReservationGate:
    """Combine assignment, original reservation and intent in one durable save."""
    def __init__(self, original_reserve, checkpoint):
        self.original_reserve = original_reserve
        self.checkpoint = checkpoint
        self.pending = False

    def reserve(self, quota, ident, tokens, now=None):
        if self.pending:
            raise RuntimeError('Unconsumed quota reservation')
        index = self.original_reserve(quota, ident, tokens, now)
        self.pending = True
        return index

    def before_dispatch(self):
        if not self.pending:
            raise RuntimeError('No quota reservation for dispatch')
        self.checkpoint()
        self.pending = False
