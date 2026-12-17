"""历史交付归档：真实文件/SQLite/子进程中断；仅使用合成回执与隔离目录。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import errno
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading

import pytest

from shinku.agent_runtime.contracts import AgentScope
from shinku.angelos.artifact_file import MAX_ARTIFACT_BYTES, read_artifact
from shinku.angelos.artifact_store import (
    ArtifactAccess, ArtifactArchiveError, ArtifactReference, ArtifactStore,
)


def receipt(path, data):
    return {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}


def reference(**kwargs):
    return ArtifactReference(**{'scope': AgentScope('fixture-owner', 'fixture-session'),
                                'task_id': 'fixture-task', 'attempt': 1,
                                'result_hash': 'a' * 64, 'artifact_index': 0, **kwargs})


class Authority:
    """代表宿主的当前资格；按完整引用取原回执，摘要相同不产生跨会话资格。"""
    def __init__(self):
        self.receipts = {}
        self.allowed = set()
        self.operations = []

    def add(self, ref, artifact, workspace=None):
        self.receipts[ref] = (artifact, workspace or {})
        self.allowed.add(ref)

    def resolve(self, ref, operation):
        self.operations.append(operation)
        if ref not in self.allowed or ref not in self.receipts:
            return None
        artifact, workspace = self.receipts[ref]
        return ArtifactAccess(artifact, workspace, lambda: ref in self.allowed)


@pytest.fixture
def archive_env(tmp_path):
    path = tmp_path / 'result.txt'
    data = b'original delivered bytes\x00\xff'
    path.write_bytes(data)
    ref = reference()
    authority = Authority()
    authority.add(ref, receipt(path, data))
    store = ArtifactStore(tmp_path / 'archive', resolve=authority.resolve)
    return store, authority, ref, path, data


def counts(store):
    with sqlite3.connect(store.root / 'catalog.sqlite3') as db:
        return (db.execute('SELECT count(*) FROM blobs').fetchone()[0],
                db.execute('SELECT count(*) FROM refs').fetchone()[0])


@pytest.mark.parametrize('change', ['edit', 'delete'])
def test_archived_bytes_survive_original_and_reopen(archive_env, change):
    store, authority, ref, path, data = archive_env
    before = store.describe(ref)
    assert before['status'] == 'not_archived' and before['reason'] == 'artifact_not_archived'
    assert counts(store) == (0, 0)  # 描述和读取不偷偷补建历史。
    with pytest.raises(ArtifactArchiveError, match='artifact_not_archived'):
        store.read(ref)
    saved = store.archive(ref)
    assert saved == {'schema_version': 1, 'artifact_id': ref.artifact_id,
                     'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data),
                     'task_id': ref.task_id, 'attempt': 1,
                     'scope': {'requester': ref.scope.requester, 'session': ref.scope.session},
                     'status': 'archived', 'downloadable': True, 'reason': None}
    if change == 'edit':
        path.write_bytes(b'current new file')
    else:
        path.unlink()
    with pytest.raises(ValueError):
        read_artifact(authority.receipts[ref][0], {})
    reopened = ArtifactStore(store.root, resolve=authority.resolve)
    assert reopened.read(ref) == ('result.txt', data)
    assert reopened.describe(ref) == saved
    assert reopened.archive(ref) == saved
    assert counts(store) == (1, 1)
    assert {'archive', 'describe', 'read'} <= set(authority.operations)


@pytest.mark.parametrize('change', ['edit', 'delete'])
def test_backfill_requires_original_receipt_bytes(archive_env, change):
    store, authority, ref, path, data = archive_env
    path.write_bytes(b'new') if change == 'edit' else path.unlink()
    row = store.archive(ref)
    assert row['reason'] == ('artifact_changed_or_oversized' if change == 'edit' else 'artifact_unavailable')
    assert not row['downloadable'] and counts(store) == (0, 0)
    path.write_bytes(data)
    assert store.archive(ref)['downloadable']


def test_same_content_dedup_does_not_share_access(archive_env):
    store, authority, first, path, data = archive_env
    variants = [replace(first, scope=AgentScope('another-owner', first.scope.session)),
                replace(first, scope=AgentScope(first.scope.requester, 'another-session')),
                replace(first, task_id='another-task'), replace(first, attempt=2),
                replace(first, result_hash='b' * 64), replace(first, artifact_index=1)]
    assert store.archive(first)['downloadable']
    for ref in variants:
        assert ref.artifact_id != first.artifact_id
        assert store.describe(ref)['reason'] == 'artifact_access_denied'
        with pytest.raises(ArtifactArchiveError, match='artifact_access_denied'):
            store.read(ref)
        authority.add(ref, receipt(path, data))
        assert store.describe(ref)['reason'] == 'artifact_not_archived'
        assert store.archive(ref)['downloadable']
    assert counts(store) == (1, 7)
    assert len(list((store.root / 'objects').iterdir())) == 1
    authority.allowed.remove(first)
    for operation in (store.archive, store.describe):
        denied = operation(first)
        assert denied['reason'] == 'artifact_access_denied'
        assert denied['sha256'] is None and denied['size'] is None
    with pytest.raises(ArtifactArchiveError, match='artifact_access_denied'):
        store.read(first)
    assert all(store.read(ref)[1] == data for ref in variants)


@pytest.mark.parametrize('conflict', ['digest', 'path', 'workspace', 'size'])
def test_reference_conflict_never_replaces_history(archive_env, tmp_path, conflict):
    store, authority, ref, path, data = archive_env
    original = {'path': path.name, **{k: v for k, v in receipt(path, data).items() if k != 'path'}}
    authority.add(ref, original, {'path': str(tmp_path)})
    saved = store.archive(ref)
    changed = dict(original)
    workspace = {'path': str(tmp_path)}
    if conflict == 'digest':
        changed['sha256'] = 'f' * 64
    elif conflict == 'path':
        changed['path'] = 'other.txt'
    elif conflict == 'workspace':
        workspace = {'path': str(tmp_path / 'other')}
    else:
        changed['bytes'] += 1
    authority.add(ref, changed, workspace)
    assert store.archive(ref)['reason'] == 'artifact_reference_conflict'
    with pytest.raises(ArtifactArchiveError, match='artifact_reference_conflict'):
        store.read(ref)
    authority.add(ref, original, {'path': str(tmp_path)})
    assert store.describe(ref) == saved and store.read(ref)[1] == data
    assert counts(store) == (1, 1)


@pytest.mark.parametrize('kind', ['file_link', 'parent_link', 'fifo', 'directory', 'escape', 'oversized'])
def test_source_nofollow_type_path_and_budget(archive_env, tmp_path, kind):
    store, authority, ref, path, data = archive_env
    bad = tmp_path / 'bad'
    if kind == 'file_link':
        bad.symlink_to(path)
    elif kind == 'parent_link':
        bad.symlink_to(tmp_path, target_is_directory=True)
        bad = bad / path.name
    elif kind == 'fifo':
        os.mkfifo(bad)
    elif kind == 'directory':
        bad.mkdir()
    elif kind == 'escape':
        authority.add(ref, receipt('../result.txt', data), {'path': str(tmp_path / 'sub')})
    else:
        with bad.open('wb') as stream:
            stream.truncate(MAX_ARTIFACT_BYTES + 1)
    if kind != 'escape':
        authority.add(ref, receipt(bad, data))
    result = store.archive(ref)
    assert result['reason'] == ('artifact_changed_or_oversized' if kind == 'oversized' else 'artifact_unavailable')
    assert counts(store) == (0, 0) and path.read_bytes() == data


def test_exact_limit_empty_and_receipt_size(archive_env, tmp_path):
    store, authority, ref, path, _ = archive_env
    # 稀疏原文件仍经过真实32MiB读取、摘要核对和副本落盘。
    data = b'\0' * MAX_ARTIFACT_BYTES
    path.write_bytes(data)
    authority.add(ref, receipt(path, data))
    assert store.archive(ref)['size'] == MAX_ARTIFACT_BYTES
    assert store.read(ref)[1] == data
    empty = replace(ref, artifact_index=1)
    path.write_bytes(b'')
    authority.add(empty, receipt(path, b''))
    assert store.archive(empty)['size'] == 0 and store.read(empty)[1] == b''
    wrong = replace(ref, artifact_index=2)
    authority.add(wrong, {**receipt(path, b''), 'bytes': 1})
    assert store.archive(wrong)['reason'] == 'artifact_size_mismatch'
    assert counts(store) == (2, 2)


@pytest.mark.parametrize('kind', ['changed', 'truncated', 'missing', 'link', 'fifo'])
def test_corrupt_blob_is_never_repaired_from_original(archive_env, kind):
    store, _, ref, path, data = archive_env
    assert store.archive(ref)['downloadable']
    blob = store.root / 'objects' / hashlib.sha256(data).hexdigest()
    blob.unlink()
    if kind == 'changed':
        blob.write_bytes(b'x' * len(data))
    elif kind == 'truncated':
        blob.write_bytes(data[:-1])
    elif kind == 'link':
        blob.symlink_to(path)
    elif kind == 'fifo':
        os.mkfifo(blob)
    reason = 'artifact_blob_corrupt' if kind in ('changed', 'truncated') else 'artifact_blob_unavailable'
    assert store.describe(ref)['reason'] == reason
    assert store.archive(ref)['reason'] == reason
    with pytest.raises(ArtifactArchiveError, match=reason):
        store.read(ref)
    assert counts(store) == (1, 1) and path.read_bytes() == data


@pytest.mark.parametrize('target', ['root', 'ancestor', 'objects', 'database', 'journal'])
def test_archive_storage_links_fail_closed(archive_env, tmp_path, target):
    store, authority, ref, _, _ = archive_env
    assert store.archive(ref)['downloadable']
    if target == 'root':
        real = tmp_path / 'real'
        store.root.rename(real)
        store.root.symlink_to(real, target_is_directory=True)
    elif target == 'ancestor':
        alias = tmp_path / 'alias'
        alias.symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(ArtifactArchiveError, match='artifact_store_unavailable'):
            ArtifactStore(alias / 'archive', resolve=authority.resolve)
        return
    else:
        name = {'objects': 'objects', 'database': 'catalog.sqlite3', 'journal': 'catalog.sqlite3-journal'}[target]
        entry = store.root / name
        saved = tmp_path / 'saved'
        if entry.exists():
            entry.rename(saved)
        else:
            saved.write_bytes(b'sentinel')
        entry.symlink_to(saved, target_is_directory=target == 'objects')
    assert store.describe(ref)['reason'] == 'artifact_store_unavailable'
    with pytest.raises(ArtifactArchiveError, match='artifact_store_unavailable'):
        store.read(ref)


@pytest.mark.parametrize('sql,reason', [
    ("UPDATE refs SET requester='forged'", 'artifact_reference_conflict'),
    ("UPDATE refs SET sha256='" + 'f' * 64 + "'", 'artifact_reference_conflict'),
    ('UPDATE refs SET size=size+1', 'artifact_store_corrupt'),
    ('UPDATE blobs SET size=size+1', 'artifact_store_corrupt'),
    ('PRAGMA user_version=99', 'artifact_store_schema_unsupported'),
])
def test_catalog_corruption_cannot_authorize_other_bytes(archive_env, sql, reason):
    store, _, ref, _, _ = archive_env
    assert store.archive(ref)['downloadable']
    with sqlite3.connect(store.root / 'catalog.sqlite3') as db:
        db.execute(sql)
    assert store.describe(ref)['reason'] == reason
    with pytest.raises(ArtifactArchiveError, match=reason):
        store.read(ref)


def test_invalid_database_is_explicit_and_not_recreated(archive_env):
    store, authority, ref, _, _ = archive_env
    database = store.root / 'catalog.sqlite3'
    database.write_bytes(b'corrupted database')
    assert store.describe(ref)['reason'] == 'artifact_store_corrupt'
    with pytest.raises(ArtifactArchiveError, match='artifact_store_corrupt'):
        ArtifactStore(store.root, resolve=authority.resolve)
    assert database.read_bytes() == b'corrupted database'


def test_concurrent_dedup_and_idempotency_use_real_sqlite(archive_env):
    store, authority, ref, _, data = archive_env
    barrier = threading.Barrier(8)
    def archive_once(_):
        other = ArtifactStore(store.root, resolve=authority.resolve)
        barrier.wait(timeout=10)
        return other.archive(ref)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(archive_once, range(8)))
    assert all(row['downloadable'] for row in results), results
    assert len({json.dumps(row, sort_keys=True) for row in results}) == 1
    assert counts(store) == (1, 1) and store.read(ref)[1] == data
    assert not list((store.root / 'objects').glob('.pending-*'))


def test_concurrent_conflicting_reference_has_one_immutable_winner(archive_env, tmp_path):
    store, first_authority, ref, _, data = archive_env
    other_path = tmp_path / 'other.txt'
    other_data = b'conflicting original result'
    other_path.write_bytes(other_data)
    other_authority = Authority()
    other_authority.add(ref, receipt(other_path, other_data))
    other = ArtifactStore(store.root, resolve=other_authority.resolve)
    barrier = threading.Barrier(2)
    def archive_once(selected):
        barrier.wait(timeout=10)
        return selected.archive(ref)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(archive_once, [store, other]))
    assert sorted(row['downloadable'] for row in results) == [False, True]
    loser = next(row for row in results if not row['downloadable'])
    assert loser['reason'] == 'artifact_reference_conflict'
    winner = store if results[0]['downloadable'] else other
    assert winner.read(ref)[1] == (data if winner is store else other_data)
    assert counts(store) == (1, 1)


def test_authority_callbacks_never_run_under_catalog_write_lock(archive_env):
    store, authority, ref, _, _ = archive_env
    def check():
        # 若宿主回调被移入写事务，这个独立连接立即失败，可捕获真实锁顺序回归。
        with sqlite3.connect(store.root / 'catalog.sqlite3', timeout=0) as db:
            db.execute('BEGIN IMMEDIATE')
            db.rollback()
        return True
    artifact, workspace = authority.receipts[ref]
    store.resolve = lambda *_: ArtifactAccess(artifact, workspace, check)
    assert store.archive(ref)['downloadable']
    assert store.describe(ref)['downloadable']
    assert store.read(ref)[1]


def test_capacity_dedup_and_enospc_preserve_existing_versions(archive_env, monkeypatch):
    store, authority, ref, path, data = archive_env
    limited = ArtifactStore(store.root, resolve=authority.resolve, max_total_bytes=len(data))
    assert limited.archive(ref)['downloadable']
    shared = replace(ref, artifact_index=1)
    authority.add(shared, receipt(path, data))
    assert limited.archive(shared)['downloadable']
    new = replace(ref, artifact_index=2)
    path.write_bytes(b'another version')
    authority.add(new, receipt(path, b'another version'))
    assert limited.archive(new)['reason'] == 'artifact_store_capacity'
    assert counts(store) == (1, 2) and limited.read(ref)[1] == data
    real_fsync = os.fsync
    def full(fd):
        if os.fstat(fd).st_size == len(b'another version'):
            raise OSError(errno.ENOSPC, 'synthetic full disk')
        return real_fsync(fd)
    with monkeypatch.context() as patch:
        patch.setattr(os, 'fsync', full)
        assert store.archive(new)['reason'] == 'artifact_store_capacity'
    assert not list((store.root / 'objects').glob('.pending-*'))
    assert counts(store) == (1, 2)
    assert store.archive(new)['downloadable']
    assert store.read(ref)[1] == data and counts(store) == (2, 3)


@pytest.mark.parametrize('stage', ['before_source', 'before_commit', 'after_commit', 'during_read'])
def test_revocation_is_rechecked_outside_database_lock(archive_env, monkeypatch, stage):
    store, authority, ref, path, data = archive_env
    if stage == 'before_source':
        authority.allowed.clear()
    elif stage == 'before_commit':
        original = store._write_pending
        def pending(*args):
            result = original(*args)
            authority.allowed.clear()
            return result
        monkeypatch.setattr(store, '_write_pending', pending)
    elif stage == 'after_commit':
        original = store._insert_reference
        def insert(*args):
            original(*args)
            authority.allowed.clear()
        monkeypatch.setattr(store, '_insert_reference', insert)
    else:
        assert store.archive(ref)['downloadable']
        original = store._read_blob
        def read(*args):
            result = original(*args)
            authority.allowed.clear()
            return result
        monkeypatch.setattr(store, '_read_blob', read)
        with pytest.raises(ArtifactArchiveError, match='artifact_access_denied'):
            store.read(ref)
    denied = store.archive(ref)
    assert denied['reason'] == 'artifact_access_denied' and denied['sha256'] is None
    expected = (1, 1) if stage in ('after_commit', 'during_read') else (0, 0)
    assert counts(store) == expected and path.read_bytes() == data


def test_resolver_failure_and_missing_gate_never_grant_access(archive_env):
    store, _, ref, path, data = archive_env
    def failed(*args):
        raise RuntimeError('private host details')
    store.resolve = failed
    assert store.archive(ref)['reason'] == 'artifact_authorization_unavailable'
    store.resolve = lambda *_: ArtifactAccess(receipt(path, data), {}, None)
    assert store.describe(ref)['reason'] == 'artifact_authorization_unavailable'
    assert counts(store) == (0, 0)


CHILD = '''
import json, os, sys
from pathlib import Path
from test_angelos_maint_f_store import Authority, reference
from shinku.angelos.artifact_store import ArtifactStore
root, saved, phase = sys.argv[1:]
authority = Authority()
ref = reference()
authority.add(ref, json.loads(saved))
store = ArtifactStore(Path(root), resolve=authority.resolve)
if phase == 'pending':
    original = store._write_pending
    def stop(*args):
        original(*args)
        os._exit(71)
    store._write_pending = stop
elif phase == 'published':
    original = store._publish_blob
    def stop(*args):
        original(*args)
        os._exit(72)
    store._publish_blob = stop
elif phase == 'inserted':
    original = store._insert_reference
    def stop(*args):
        original(*args)
        os._exit(73)
    store._insert_reference = stop
elif phase == 'committed':
    original = store._archive
    def stop(*args):
        original(*args)
        os._exit(74)
    store._archive = stop
if phase == 'read':
    print(store.read(ref)[1].hex())
else:
    print(json.dumps(store.archive(ref)))
'''


@pytest.mark.parametrize('phase,code', [('pending', 71), ('published', 72), ('inserted', 73), ('committed', 74)])
def test_process_interruption_and_reopen(archive_env, phase, code):
    store, authority, ref, path, data = archive_env
    saved = json.dumps(authority.receipts[ref][0])
    child = subprocess.run([sys.executable, '-c', CHILD, str(store.root), saved, phase],
                           capture_output=True, text=True, timeout=20)
    assert child.returncode == code, child.stderr
    reopened = ArtifactStore(store.root, resolve=authority.resolve)
    row = reopened.describe(ref)
    assert row['downloadable'] is (phase == 'committed')
    if phase != 'committed':
        assert row['reason'] == 'artifact_not_archived' and counts(store) == (0, 0)
    assert path.read_bytes() == data
    assert reopened.archive(ref)['downloadable']
    assert counts(store) == (1, 1)
    path.unlink()
    reader = subprocess.run([sys.executable, '-c', CHILD, str(store.root), saved, 'read'],
                            capture_output=True, text=True, timeout=20)
    assert reader.returncode == 0, reader.stderr
    assert bytes.fromhex(reader.stdout.strip()) == data


def test_parallel_process_archives(archive_env):
    store, authority, ref, _, data = archive_env
    args = [sys.executable, '-c', CHILD, str(store.root), json.dumps(authority.receipts[ref][0]), 'archive']
    children = [subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]
    for child in children:
        output, error = child.communicate(timeout=25)
        assert child.returncode == 0, error
        assert json.loads(output)['downloadable'], output
    assert counts(store) == (1, 1) and store.read(ref)[1] == data


@pytest.mark.parametrize('changes', [
    {'scope': 'caller'}, {'task_id': ''}, {'attempt': 0}, {'attempt': True},
    {'result_hash': 'invalid'}, {'artifact_index': -1}, {'artifact_index': True},
])
def test_invalid_reference_rejected(changes):
    with pytest.raises(ArtifactArchiveError, match='artifact_reference_invalid'):
        reference(**changes)


@pytest.mark.parametrize('artifact', [
    {'path': '\0', 'sha256': 'a' * 64}, {'path': '\ud800', 'sha256': 'a' * 64},
    {'path': 'result.txt', 'sha256': 'z' * 64}, {'path': 'result.txt', 'sha256': 'a' * 64, 'bytes': True},
])
def test_malformed_receipt_has_stable_reason(archive_env, artifact):
    store, authority, ref, _, _ = archive_env
    authority.add(ref, artifact, {'path': str(store.root.parent)})
    assert store.archive(ref)['reason'] == 'artifact_receipt_invalid'
    assert counts(store) == (0, 0)


def test_untyped_reference_is_not_accepted(archive_env):
    store, _, _, _, _ = archive_env
    for action in (store.archive, store.describe, store.read):
        with pytest.raises(ArtifactArchiveError, match='artifact_reference_invalid'):
            action({'artifact_id': 'not-an-access-credential'})
