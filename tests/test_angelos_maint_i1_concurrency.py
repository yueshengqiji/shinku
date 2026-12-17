"""慢副本I/O不阻塞全局控制；释放锁后删除/撤权仍阻断最终字节交付。"""
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import pytest

from test_agent_runtime_boundary import settled
from test_angelos import new, post
from test_angelos_maint_i1_http import integration, finish, history_url, archived_observation, task_record


@pytest.mark.parametrize('operation', ['automatic', 'duplicate_send', 'explicit_archive', 'read', 'describe'])
def test_slow_io_leaves_other_conversation_and_event_loop_available(integration, monkeypatch, operation):
    client, bench, host, tool, runtime = integration
    other = new(client)
    first = operation in {'automatic', 'duplicate_send'}
    if first:
        cid = new(client)
        post(client, f'/conversations/{cid}/messages', {'text': '创建合成文件并核验', 'request_key': 'write'})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            turn = bench.store.read('conversation', cid)['turns'][0]
            if turn.get('task_id'):
                break
            time.sleep(.005)
        settled(host.port(cid), turn['task_id'])
        result = host.port(cid).result(turn['task_id'])
    else:
        cid, turn = finish(integration)
        result = turn['result']
    before = (tool.calls, len(runtime.calls), host.port(cid).result(turn['task_id']))
    archive = bench.artifacts.archive_store()
    name = 'archive' if operation in {'automatic', 'duplicate_send', 'explicit_archive'} else operation
    original = getattr(archive, name)
    entered, release = threading.Event(), threading.Event()
    def blocked(reference):
        entered.set()
        assert release.wait(5), 'synthetic storage wait expired'
        return original(reference)
    monkeypatch.setattr(archive, name, blocked)
    url = history_url(cid, {**turn, 'result': result})
    def request():
        if operation == 'duplicate_send':
            return client.post(f'/angelos/api/conversations/{cid}/messages',
                               json={'text': '创建合成文件并核验', 'request_key': 'write'})
        if operation == 'explicit_archive':
            return client.post(url + '/archive', json={})
        return client.get(f'/angelos/api/conversations/{cid}' if first else url + ('/download' if operation == 'read' else ''))
    with ThreadPoolExecutor(max_workers=3) as pool:
        waiting = pool.submit(request)
        assert entered.wait(3)
        try:
            read = pool.submit(client.get, f'/angelos/api/conversations/{other}')
            edit = pool.submit(client.post, f'/angelos/api/conversations/{other}', json={'draft': '磁盘等待期间仍可编辑'})
            assert read.result(timeout=1).status_code == 200
            assert edit.result(timeout=1).status_code == 200
        finally:
            release.set()
        assert waiting.result(timeout=5).status_code == 200
    if first:
        archived_observation(client, cid)
    assert bench.store.read('conversation', other)['draft'] == '磁盘等待期间仍可编辑'
    assert (tool.calls, len(runtime.calls), host.port(cid).result(turn['task_id'])) == before


@pytest.mark.parametrize('revoke', ['delete', 'grant'])
@pytest.mark.parametrize('operation', ['read', 'describe', 'archive'])
def test_authority_is_rechecked_after_unlocked_io(integration, monkeypatch, revoke, operation):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    original_result = host.port(cid).result(turn['task_id'])
    before = (tool.calls, len(runtime.calls))
    archive = bench.artifacts.archive_store()
    read_blob = archive._read_blob
    entered, release = threading.Event(), threading.Event()
    def blocked(*args):
        data = read_blob(*args)
        entered.set()
        assert release.wait(5)
        return data
    monkeypatch.setattr(archive, '_read_blob', blocked)
    url = history_url(cid, turn)
    authorize = host.service.authorize
    with ThreadPoolExecutor(max_workers=2) as pool:
        waiting = (pool.submit(client.post, url + '/archive', json={}) if operation == 'archive'
                   else pool.submit(client.get, url + ('/download' if operation == 'read' else '')))
        assert entered.wait(3)
        try:
            if revoke == 'delete':
                removed = pool.submit(client.post, f'/angelos/api/conversations/{cid}/delete', json={'confirm': True})
                assert removed.result(timeout=1).status_code == 200
            else:
                host.service.authorize = lambda *_: None
        finally:
            release.set()
        response = waiting.result(timeout=5)
    host.service.authorize = authorize
    if operation == 'read':
        assert response.status_code == 409 and response.json()['reason'] == 'artifact_access_denied'
    else:
        assert response.status_code == 200
        value = response.json()['artifact']
        assert not value['downloadable'] and value['reason'] == 'artifact_access_denied'
        assert value['sha256'] is None and value['size'] is None
    assert (tool.calls, len(runtime.calls)) == before
    assert host.port(cid).result(turn['task_id']) == original_result


def test_shutdown_drains_running_io_and_records_queued_cancellation(integration, monkeypatch):
    from shinku.agent_runtime.demo import demo_request
    from shinku.angelos.store import WorkbenchStore
    from shinku.angelos.workbench import Workbench
    from test_agent_recovery import write, FINAL
    from test_angelos import wait
    client, bench, host, tool, runtime = integration
    archive = bench.artifacts.archive_store()
    original = archive.archive
    entered, release = threading.Event(), threading.Event()
    calls, count_lock = [], threading.Lock()
    def blocked(reference):
        with count_lock:
            calls.append(reference)
            if len(calls) == 2:
                entered.set()
        assert release.wait(8)
        return original(reference)
    monkeypatch.setattr(archive, 'archive', blocked)
    turns = []
    try:
        for i in range(3):
            if i:
                runtime.decisions.extend([
                    {'tool_call': {'type': 'declare_task_contract', 'task_contract': demo_request(tool).contract}},
                    write(tool), FINAL])
            cid = new(client)
            post(client, f'/conversations/{cid}/messages', {'text': '创建合成文件并核验', 'request_key': 'write'})
            turn = wait(client, cid)['turns'][0]
            assert turn['stage'] == 'finished'
            turns.append((cid, turn))
        assert entered.wait(3) and len(calls) == 2  # 第三个意图仍在队列，不加载正文/字节。
        before = len(runtime.calls), tool.calls
        bench.close()  # 保持原非阻塞兼容行为，不能假称借入资源已经可关闭。
        assert not bench.drain_archives(timeout=.01)
        assert not host.resources.closed
        for cid, turn in turns:
            assert host.port(cid).result(turn['task_id']) == turn['result']
    finally:
        release.set()
    assert bench.drain_archives(timeout=5)
    assert not bench._artifact_jobs and len(calls) == 2
    cid, turn = turns[-1]
    row = bench.store.read('artifact_result', turn['artifact_history'][0]['record_id'])
    assert row['observations']['0']['reason'] == 'artifact_archive_canceled'
    assert row['observations']['0']['retryable'] is True
    assert (len(runtime.calls), tool.calls) == before
    assert client.post(history_url(cid, turn) + '/archive', json={}).json()['reason'] == 'artifact_archive_stopped'
    # 新工作台只重开本机记录；取消意图需用户显式补建，不重跑模型或文件工具。
    reopened = Workbench(WorkbenchStore(bench.store.path), host)
    try:
        result = turn['result']
        observation = reopened.artifacts.operate(cid, 'write', result['attempt'], result['result_hash'], 0,
                                                 operation='archive')
        assert observation['downloadable']
        assert (len(runtime.calls), tool.calls) == before
    finally:
        reopened.close()
        assert reopened.drain_archives(timeout=5)


def test_pending_limit_rejects_without_wait_or_automatic_replay(integration, monkeypatch):
    from shinku.agent_runtime.demo import demo_request
    from test_agent_recovery import write, FINAL
    from test_angelos import wait
    client, bench, host, tool, runtime = integration
    bench.artifact_pending_limit = 2  # 宿主额度；HTTP不能修改。
    archive = bench.artifacts.archive_store()
    original = archive.archive
    entered, release = threading.Event(), threading.Event()
    calls, count_lock = [], threading.Lock()
    def blocked(reference):
        with count_lock:
            calls.append(reference)
            if len(calls) == 2:
                entered.set()
        assert release.wait(8)
        return original(reference)
    monkeypatch.setattr(archive, 'archive', blocked)
    turns = []
    try:
        for i in range(3):
            if i:
                runtime.decisions.extend([
                    {'tool_call': {'type': 'declare_task_contract', 'task_contract': demo_request(tool).contract}},
                    write(tool), FINAL])
            cid = new(client)
            post(client, f'/conversations/{cid}/messages', {'text': '创建合成文件并核验', 'request_key': 'write'})
            turn = wait(client, cid)['turns'][0]
            assert turn['stage'] == 'finished'
            turns.append((cid, turn))
        assert entered.wait(3) and len(bench._artifact_jobs) == 2
        cid, turn = turns[-1]
        observation = bench.artifacts.manifest(cid, 'write')['items'][0]['observation']
        assert observation['reason'] == 'artifact_archive_queue_full' and observation['retryable']
        # 队列满不能挡住当前会话编辑，也不能让重复读取不断重新入队。
        assert client.post(f'/angelos/api/conversations/{cid}', json={'draft': '容量不足仍可编辑'}).status_code == 200
        for _ in range(3):
            bench.refresh(cid)
        assert len(calls) == 2 and len(bench._artifact_jobs) == 2
        before = len(runtime.calls), tool.calls
    finally:
        release.set()
    for archived_cid, _ in turns[:2]:
        archived_observation(client, archived_cid)
    bench.refresh(cid)
    assert len(calls) == 2
    assert client.post(history_url(cid, turn) + '/archive', json={}).json()['artifact']['downloadable']
    assert len(calls) == 3 and (len(runtime.calls), tool.calls) == before
    for archived_cid, original_turn in turns:
        assert host.port(archived_cid).result(original_turn['task_id']) == original_turn['result']


@pytest.mark.parametrize('submitted_before_stop', [False, True])
def test_archive_registration_race_is_drained_or_retryable(integration, monkeypatch, submitted_before_stop):
    from test_angelos_maint_i1_lifecycle import submitted
    client, bench, host, tool, runtime = integration
    cid = new(client)
    post(client, f'/conversations/{cid}/messages', {'text': '创建合成文件并核验', 'request_key': 'write'})
    turn = submitted(bench, host, cid)
    original_result = host.port(cid).result(turn['task_id'])
    registering, register, copying, copied, reading_turn = (threading.Event() for _ in range(5))
    archive = bench.artifacts.archive_store()
    original_archive, submit = archive.archive, bench.artifact_pool.submit
    original_turn = bench.artifacts._turn
    def worker_turn(*args):
        if threading.current_thread().name.startswith('angelos-artifacts'):
            # 后台已通过停止门，随后取目标轮次会等注册者持有的工作台锁。
            reading_turn.set()
        return original_turn(*args)
    def blocked_archive(reference):
        copying.set()
        assert copied.wait(5)
        return original_archive(reference)
    def delayed_submit(*args, **kwargs):
        future = submit(*args, **kwargs) if submitted_before_stop else None
        if submitted_before_stop:
            assert reading_turn.wait(3)
        registering.set()
        assert register.wait(5)
        return future if future is not None else submit(*args, **kwargs)
    monkeypatch.setattr(archive, 'archive', blocked_archive)
    monkeypatch.setattr(bench.artifacts, '_turn', worker_turn)
    monkeypatch.setattr(bench.artifact_pool, 'submit', delayed_submit)
    with ThreadPoolExecutor(max_workers=2) as pool:
        observing = pool.submit(bench.refresh, cid)
        try:
            assert registering.wait(3)
            bench.stop_archiving()
            assert pool.submit(bench.drain_archives, .01).result(timeout=.2) is False
            register.set()
            observing.result(timeout=3)
            if submitted_before_stop:
                assert copying.wait(3)
                assert not bench.drain_archives(timeout=.01)
            assert not host.resources.closed and not bench.stop.is_set()
        finally:
            register.set()
            copied.set()
    assert bench.drain_archives(timeout=5)
    observation = bench.artifacts.manifest(cid, 'write')['items'][0]['observation']
    if submitted_before_stop:
        assert observation['downloadable']
    else:
        assert observation['reason'] == 'artifact_archive_canceled' and observation['retryable']
    assert host.port(cid).result(turn['task_id']) == original_result
    assert tool.calls == 1 and len(runtime.calls) == 3
