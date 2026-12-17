"""I1 的真实 Workbench/ServiceHost/AgentService/HTTP 集成，只运行合成离线模型。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import copy
import hashlib
import sqlite3
import threading
import time
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from shinku.agent_runtime.contracts import canonical_hash
from shinku.agent_runtime.demo import DemoFileTool, demo_request
from shinku.agent_runtime.service import AgentClient
from shinku.angelos.artifact_store import ArtifactArchiveError
from shinku.angelos.host import ServiceHost
from shinku.angelos.permissions import PermissionControls
from shinku.api.angelos import build_angelos_router
from test_agent_recovery import Runtime, service_at, write, FINAL
from test_agent_runtime_boundary import settled
from test_angelos import new, post, wait


@pytest.fixture
def integration(tmp_path):
    tool = DemoFileTool(tmp_path)
    runtime = Runtime([{'tool_call': {'type': 'declare_task_contract', 'task_contract': demo_request(tool).contract}},
                       write(tool), FINAL])
    service, _, tool, runtime = service_at(tmp_path, runtime, tool=tool, materials=True)
    permissions = PermissionControls(tmp_path / 'permissions.json', default='aleph')
    host = ServiceHost(service, requester='i1-fixture-owner', permissions=permissions)
    router, bench = build_angelos_router(SimpleNamespace(data_root=tmp_path), host=host)
    @asynccontextmanager
    async def lifespan(app):
        yield
        bench.close()
        assert bench.drain_archives(timeout=5), 'archive workers still own host/database access'
        service.coordinator.shutdown(wait=True)
        host.close()
        service.task_store.close()
    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    with TestClient(app) as client:
        client.headers['x-angelos-token'] = client.get('/angelos/api/bootstrap').json()['token']
        yield client, bench, host, tool, runtime


def archived_observation(client, cid, turn_id='write'):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = client.get(f'/angelos/api/conversations/{cid}/artifact-history/{turn_id}')
        assert result.status_code == 200, result.text
        items = result.json()['history']['items']
        if items and all(row['observation'] and row['observation'].get('reason') != 'artifact_archive_incomplete' for row in items):
            return items
        time.sleep(.005)
    raise AssertionError('archive observation did not settle')


def finish(env, *, wait_archive=True):
    client, bench, host, tool, _ = env
    cid = new(client)
    post(client, f'/conversations/{cid}/messages', {'text': '创建合成文件并核验', 'request_key': 'write'})
    conversation = wait(client, cid)
    turn = conversation['turns'][0]
    assert turn['stage'] == 'finished', turn
    assert tool.calls == 1
    if wait_archive:
        archived_observation(client, cid)
    return cid, turn


def history_url(cid, turn, *, attempt=None, result_hash=None, index=0):
    result = turn['result']
    return (f'/angelos/api/conversations/{cid}/artifact-history/{turn["id"]}/'
            f'{attempt if attempt is not None else result["attempt"]}/{result_hash or result["result_hash"]}/{index}')


def task_record(bench, host, cid, turn):
    return host.service._get(host.port(cid)._scope, turn['task_id'])


@pytest.mark.parametrize('change', ['edit', 'delete'])
def test_terminal_archive_old_and_historical_http_are_distinct(integration, change):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    original = copy.deepcopy(turn['result'])
    before = task_record(bench, host, cid, turn)
    calls = (tool.calls, len(runtime.calls))
    url = history_url(cid, turn)
    manifest = client.get(f'/angelos/api/conversations/{cid}/artifact-history/write').json()['history']
    assert len(manifest['items']) == 1
    assert manifest['items'][0]['observation']['downloadable']
    assert manifest['items'][0]['requires_revalidation']
    assert client.get(url).json()['artifact']['downloadable']
    if change == 'edit':
        tool.path.write_bytes(b'current modified file')
    else:
        tool.path.unlink()
    current = client.get(f'/angelos/api/conversations/{cid}/artifacts/write/0')
    assert current.status_code == 409
    assert current.json()['reason'] == ('artifact_changed_or_oversized' if change == 'edit' else 'artifact_unavailable')
    archived = client.get(url + '/download')
    assert archived.status_code == 200 and archived.content == b'standalone agent verified'
    assert archived.headers['cache-control'] == 'no-store'
    assert archived.headers['x-content-type-options'] == 'nosniff'
    assert client.post(url + '/archive', json={}).json()['artifact']['downloadable']
    assert client.get(f'/angelos/api/conversations/{cid}').json()['conversation']['turns'][0]['result'] == original
    assert original['result_hash'] == canonical_hash({k: v for k, v in original.items() if k != 'result_hash'})
    assert task_record(bench, host, cid, turn) == before
    assert (tool.calls, len(runtime.calls)) == calls


def test_detail_lightweight_list_and_activity_share_b_projection(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    expected = turn['presentation']
    assert expected['available'] and expected['revision'] == turn['view']['version']
    assert (expected['task_id'], expected['attempt']) == (turn['task_id'], turn['result']['attempt'])
    before = (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn))
    monkeypatch.setattr(AgentClient, 'recovery', lambda *_: pytest.fail('display invoked recovery'))
    monkeypatch.setattr(AgentClient, 'resume', lambda *a, **k: pytest.fail('display invoked resume'))
    monkeypatch.setattr(bench.artifacts.archive_store(), 'describe', lambda *_: pytest.fail('display read archived bytes'))
    monkeypatch.setattr(bench.artifacts.archive_store(), '_read_blob', lambda *_: pytest.fail('poll read archived bytes'))
    for _ in range(3):
        detail = client.get(f'/angelos/api/conversations/{cid}').json()['conversation']['turns'][0]
        listing = client.get('/angelos/api/conversations').json()['items'][0]
        bootstrap = client.get('/angelos/api/bootstrap?compact=true').json()['conversations'][0]
        activity = client.get(f'/angelos/api/conversations/{cid}/tools/write').json()['activity']
        assert detail['presentation'] == listing['latestPresentation'] == bootstrap['latestPresentation'] == activity['presentation'] == expected
        assert listing['taskPresentations'] == [{'turnId': 'write', 'presentation': expected}]
        assert 'turns' not in listing and 'result' not in listing
    original_read = bench.store.read
    def no_history(kind, key):
        assert kind != 'conversation'
        return original_read(kind, key)
    with monkeypatch.context() as patch:
        patch.setattr(bench.store, 'read', no_history)
        assert client.get('/angelos/api/bootstrap?compact=true').status_code == 200
        assert client.get('/angelos/api/conversations?q=合成').status_code == 200
    assert (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn)) == before
    assert 'presentation' not in bench.store.read('conversation', cid)['turns'][0]


def test_historical_identity_origin_write_token_and_revocation(integration):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    url = history_url(cid, turn)
    other = new(client)
    for bad in (url.replace(cid, other), history_url(cid, turn, attempt=2),
                history_url(cid, turn, result_hash='f' * 64), history_url(cid, turn, index=1)):
        assert client.get(bad + '/download').status_code == 409
    assert client.get(url + '/download', headers={'origin': 'https://foreign.invalid'}).status_code == 403
    assert client.post(url + '/archive', json={}, headers={'x-angelos-token': ''}).status_code == 403
    assert client.post(url + '/archive', json={'path': str(tool.path), 'scope': {'requester': 'forged'}}).status_code == 409
    before = (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn))
    authorize = host.service.authorize
    host.service.authorize = lambda *_: None
    for suffix in ('', '/download'):
        assert client.get(url + suffix).status_code == 409
    assert client.post(url + '/archive', json={}).status_code == 409
    host.service.authorize = authorize
    assert client.get(url + '/download').content == b'standalone agent verified'
    assert (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn)) == before


def test_he_workspace_migration_and_deletion_use_original_scope(integration, tmp_path):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    url = history_url(cid, turn)
    host.permissions.select('he', host.permissions.revision)
    assert client.get(url + '/download').content == b'standalone agent verified'
    other = tmp_path / 'new-workspace'
    other.mkdir()
    (other / tool.path.name).write_bytes(b'wrong current workspace')
    workspace = post(client, '/workspaces', {'name': '另一个合成目录', 'path': str(other)})['workspace']
    post(client, f'/conversations/{cid}', {'workspaceId': workspace['id']})
    assert client.get(url + '/download').content == b'standalone agent verified'
    assert client.get(f'/angelos/api/conversations/{cid}/artifacts/write/0').content == b'standalone agent verified'
    post(client, f'/workspaces/{workspace["id"]}/delete', {'confirm': True})
    assert client.get(url + '/download').content == b'standalone agent verified'
    assert tool.calls == 1
    post(client, f'/conversations/{cid}/delete', {'confirm': True})
    assert client.get(url + '/download').status_code == 409
    assert client.post(url + '/archive', json={}).status_code == 409
    # 删除会话撤回可达资格，但不借此清理留存字节或审计。
    assert list((bench.artifacts.root / 'objects').iterdir())


def test_capacity_failure_is_recorded_once_and_preserves_business(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    bench.artifacts.max_total_bytes = 0
    archive = bench.artifacts.archive_store()
    original = archive.archive
    captures = []
    def capture(reference):
        captures.append(reference)
        return original(reference)
    monkeypatch.setattr(archive, 'archive', capture)
    cid, turn = finish(integration)
    before = (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn), copy.deepcopy(turn['result']))
    url = history_url(cid, turn)
    for _ in range(4):
        client.get(f'/angelos/api/conversations/{cid}')
        client.get('/angelos/api/bootstrap')
    assert len(captures) == 1
    manifest = client.get(f'/angelos/api/conversations/{cid}/artifact-history/write').json()['history']
    assert manifest['items'][0]['observation']['reason'] == 'artifact_store_capacity'
    assert client.get(url).json()['artifact']['reason'] == 'artifact_not_archived'
    assert client.get(url + '/download').status_code == 409
    assert client.get(f'/angelos/api/conversations/{cid}/artifacts/write/0').status_code == 200
    archive.max_total_bytes = None  # 宿主恢复容量，仍不由读取轮询偷偷重试。
    client.get(f'/angelos/api/conversations/{cid}')
    assert len(captures) == 1
    assert client.post(url + '/archive', json={}).json()['artifact']['downloadable']
    assert len(captures) == 2
    saved = bench.store.read('conversation', cid)['turns'][0]['result']
    assert (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn), saved) == before


def test_corrupt_archive_does_not_repair_or_rerun_business(integration):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    before = (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn))
    blob = bench.artifacts.root / 'objects' / hashlib.sha256(b'standalone agent verified').hexdigest()
    blob.unlink(); blob.write_bytes(b'corrupt historical bytes')
    url = history_url(cid, turn)
    assert client.get(url).json()['artifact']['reason'] == 'artifact_blob_corrupt'
    assert client.get(url + '/download').json()['reason'] == 'artifact_blob_corrupt'
    assert client.post(url + '/archive', json={}).json()['artifact']['reason'] == 'artifact_blob_corrupt'
    assert client.get(f'/angelos/api/conversations/{cid}/artifacts/write/0').status_code == 200
    assert (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn)) == before


def test_concurrent_history_download_and_explicit_archive_are_idempotent(integration):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    result = turn['result']
    before = (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn))
    def operation(i):
        return bench.artifacts.operate(cid, 'write', result['attempt'], result['result_hash'], 0,
                                       operation='archive' if i % 2 else 'read')
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(operation, range(12)))
    assert all(row['downloadable'] if isinstance(row, dict) else row[1] == b'standalone agent verified' for row in rows)
    with sqlite3.connect(bench.artifacts.root / 'catalog.sqlite3') as db:
        assert db.execute('SELECT count(*) FROM refs').fetchone()[0] == 1
    assert len(bench.store.read('conversation', cid)['turns'][0]['artifact_history']) == 1
    assert (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn)) == before


@pytest.mark.parametrize('changed', [False, True])
def test_legacy_result_requires_explicit_matching_backfill(integration, changed):
    client, bench, host, tool, runtime = integration
    cid = new(client)
    port = host.port(cid)
    handle = port.submit(demo_request(tool, key='legacy'))
    settled(port, handle.task_id)
    result = port.result(handle.task_id)
    turn = {'id': 'legacy', 'task_id': handle.task_id, 'stage': 'finished', 'text': '旧轮次',
            'view': port.status(handle.task_id), 'result': result, 'workspace_snapshot': bench.store.read('workspace', 'default')}
    bench.store.change('conversation', cid, lambda c: c['turns'].append(turn))
    if changed:
        tool.path.write_bytes(b'replaced old original')
    url = history_url(cid, turn)
    for _ in range(3):
        assert client.get(f'/angelos/api/conversations/{cid}').status_code == 200
    assert not bench.artifacts.root.exists()
    manifest = client.get(f'/angelos/api/conversations/{cid}/artifact-history/legacy').json()['history']
    assert manifest['items'][0]['observation'] is None
    assert not bench.artifacts.root.exists()
    response = client.post(url + '/archive', json={}).json()['artifact']
    assert response['downloadable'] is not changed
    if changed:
        assert response['reason'] == 'artifact_changed_or_oversized'
    else:
        assert client.get(url + '/download').content == b'standalone agent verified'
    assert port.result(handle.task_id) == result and tool.calls == 1


def test_failed_task_artifact_and_new_attempt_keep_separate_references(integration):
    client, bench, host, tool, runtime = integration
    runtime.decisions[-1] = RuntimeError('synthetic provider failure after file write')
    cid, turn = finish(integration)
    assert turn['view']['status'] == 'failed'
    old_url = history_url(cid, turn)
    assert client.get(old_url + '/download').content == b'standalone agent verified'
    old_result = copy.deepcopy(turn['result'])
    runtime.decisions.append(FINAL)
    result = post(client, f'/conversations/{cid}/turns/write/resume', {
        'attempt': turn['view']['attempt'], 'version': turn['view']['version'], 'request_key': 'recover'})
    settled(host.port(cid), turn['task_id'])
    resumed = client.get(f'/angelos/api/conversations/{cid}').json()['conversation']['turns'][0]
    assert resumed['view']['attempt'] == old_result['attempt'] + 1
    assert resumed['presentation']['attempt'] == resumed['view']['attempt']
    assert client.get(history_url(cid, turn, attempt=resumed['view']['attempt']) + '/download').status_code == 409
    tool.path.write_bytes(b'new current file')
    assert client.get(old_url + '/download').content == b'standalone agent verified'
    row = bench.store.read('artifact_result', turn['artifact_history'][0]['record_id'])
    assert row['result'] == old_result and tool.calls == 1
    before = len(runtime.calls)
    rejected = client.post(f'/angelos/api/conversations/{cid}/turns/write/resume', json={
        'attempt': old_result['attempt'], 'version': turn['view']['version'], 'request_key': 'stale'})
    assert rejected.status_code == 409 and len(runtime.calls) == before


def test_concurrent_first_terminal_observation_claims_once(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    cid = new(client)
    post(client, f'/conversations/{cid}/messages', {'text': '创建合成文件并核验', 'request_key': 'write'})
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        turn = bench.store.read('conversation', cid)['turns'][0]
        if turn.get('task_id'):
            break
        time.sleep(.005)
    settled(host.port(cid), turn['task_id'])
    assert not bench.artifacts.root.exists()
    archive = bench.artifacts.archive_store()
    original, calls = archive.archive, []
    def capture(reference):
        calls.append(reference)
        return original(reference)
    monkeypatch.setattr(archive, 'archive', capture)
    with ThreadPoolExecutor(max_workers=4) as pool:
        conversations = list(pool.map(lambda _: bench.refresh(cid), range(8)))
    archived_observation(client, cid)
    assert len(calls) == 1 and tool.calls == 1
    assert all(c['turns'][0]['result'] == conversations[0]['turns'][0]['result'] for c in conversations)
    assert len(bench.store.read('conversation', cid)['turns'][0]['artifact_history']) == 1


def test_archive_constructor_failure_is_not_retried_by_poll(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    calls = []
    def failed():
        calls.append(True)
        raise ArtifactArchiveError('artifact_store_unavailable')
    monkeypatch.setattr(bench.artifacts, 'archive_store', failed)
    cid, turn = finish(integration)
    before = (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn), turn['result'])
    for _ in range(3):
        client.get(f'/angelos/api/conversations/{cid}')
    assert len(calls) == 1
    item = client.get(f'/angelos/api/conversations/{cid}/artifact-history/write').json()['history']['items'][0]
    assert item['observation']['reason'] == 'artifact_store_unavailable'
    retried = client.post(history_url(cid, turn) + '/archive', json={}).json()['artifact']
    assert len(calls) == 2 and retried == item['observation']
    assert retried['schema_version'] == 1 and retried['artifact_id'] == item['artifact_id']
    assert retried['sha256'] is None and retried['size'] is None and not retried['downloadable']
    assert (tool.calls, len(runtime.calls), task_record(bench, host, cid, turn),
            bench.store.read('conversation', cid)['turns'][0]['result']) == before


def test_reopen_retains_history_and_incomplete_intent_requires_explicit_retry(integration, monkeypatch):
    from shinku.angelos.store import WorkbenchStore
    from shinku.angelos.workbench import Workbench
    client, bench, host, tool, runtime = integration
    # 模拟登记意图以后、首次文件复制以前的进程中断，不制造一个成功归档回执。
    failed = threading.Event()
    def interrupted(*args):
        failed.set()
        raise RuntimeError('interrupted archive')
    with monkeypatch.context() as patch:
        patch.setattr(bench.artifacts, '_capture', interrupted)
        cid, turn = finish(integration, wait_archive=False)
        assert failed.wait(5)
    url = history_url(cid, turn)
    assert not bench.artifacts.root.exists()
    reopened = Workbench(WorkbenchStore(bench.store.path), host)
    try:
        reopened.refresh(cid)
        assert not reopened.artifacts.root.exists()
        item = reopened.artifacts.manifest(cid, 'write')['items'][0]
        assert item['observation']['reason'] == 'artifact_archive_incomplete'
        assert client.post(url + '/archive', json={}).json()['artifact']['downloadable']
        tool.path.unlink()
        result = turn['result']
        assert reopened.artifacts.operate(cid, 'write', result['attempt'], result['result_hash'], 0,
                                           operation='read')[1] == b'standalone agent verified'
        assert tool.calls == 1
    finally:
        reopened.close()


def test_revoke_during_file_read_does_not_return_bytes(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    archive = bench.artifacts.archive_store()
    original = archive._read_blob
    authorize = host.service.authorize
    def read_and_revoke(*args):
        result = original(*args)
        host.service.authorize = lambda *_: None
        return result
    monkeypatch.setattr(archive, '_read_blob', read_and_revoke)
    response = client.get(history_url(cid, turn) + '/download')
    host.service.authorize = authorize
    assert response.status_code == 409 and response.json()['reason'] == 'artifact_access_denied'
    assert tool.calls == 1
