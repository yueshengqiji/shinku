"""C4关闭方使用的Workbench协议；真实服务/账本，Event控制在途准备和归档。"""
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from test_agent_runtime_boundary import settled
from test_angelos import new, post
from test_angelos_maint_i1_http import integration, history_url


def submitted(bench, host, cid):
    """只等原任务，不通过HTTP详情提前触发终态归档。"""
    assert bench.drain_inputs(timeout=5)
    turn = bench.store.read('conversation', cid)['turns'][0]
    settled(host.port(cid), turn['task_id'])
    return turn


def test_stop_inputs_preserves_running_and_queued_preparations(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    entered, release = threading.Event(), threading.Event()
    calls, calls_lock = [], threading.Lock()
    def prepare(text, sources, workspace):
        with calls_lock:
            calls.append(text)
            if len(calls) == 2:
                entered.set()
        assert release.wait(5)
        return {'single_loop': True} if text == 'queued' else {'reply': '合成准备回复'}
    monkeypatch.setattr(host, 'single_loop', False)
    monkeypatch.setattr(host, 'prepare', prepare)
    cids = [new(client) for _ in range(3)]
    try:
        for cid, text in zip(cids, ['first', 'second', 'queued']):
            post(client, f'/conversations/{cid}/messages', {'text': text, 'request_key': 'write'})
        assert entered.wait(3) and len(calls) == 2
        bench.stop_inputs()
        bench.stop_inputs()
        assert not bench.drain_inputs(timeout=.01)
        assert host.ready() and not bench.stop.is_set() and not bench._artifact_stopping.is_set()
        with pytest.raises(ValueError, match='workbench_inputs_stopped'):
            bench.send(cids[0], {'text': 'first', 'request_key': 'write'})
        with pytest.raises(ValueError, match='workbench_inputs_stopped'):
            bench.control(cids[0], 'write', 'cancel', {})
        with pytest.raises(ValueError, match='workbench_inputs_stopped'):
            bench.select_model(cids[0], {})
        assert client.get(f'/angelos/api/conversations/{cids[0]}').status_code == 200
        assert all(bench.store.read('conversation', cid)['turns'][0]['stage'] == 'preparing' for cid in cids)
    finally:
        release.set()
    assert bench.drain_inputs(timeout=5) and bench.drain_inputs(timeout=0)
    assert sorted(calls) == ['first', 'queued', 'second']
    assert all(bench.store.read('conversation', cid)['turns'][0]['stage'] == 'replied' for cid in cids[:2])
    turn = bench.store.read('conversation', cids[2])['turns'][0]
    settled(host.port(cids[2]), turn['task_id'])
    assert bench.drain_observers(timeout=0)
    bench.observe_final()
    assert bench.drain_archives(timeout=5)
    assert len(runtime.calls) == 3 and tool.calls == 1
    assert host.port(cids[2]).result(turn['task_id'])['execution']['result_available']


def test_observer_timeout_leaves_authority_and_resources_open(integration, monkeypatch):
    client, bench, host, _, _ = integration
    cid = new(client)
    entered, release = threading.Event(), threading.Event()
    calls = []
    def ids(*, monitoring=False, **kwargs):
        return [cid]
    def refresh(key, **kwargs):
        with bench.lock:
            calls.append(key)
            entered.set()
            assert release.wait(5)
        return bench.store.read('conversation', key)
    monkeypatch.setattr(bench.store, 'conversation_ids', ids)
    monkeypatch.setattr(bench, 'refresh', refresh)
    bench.start()
    try:
        assert entered.wait(3)
        # monitor持工作台锁时，排空必须仍能按限时返回，不能在join之前等该锁。
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(bench.drain_observers, .01).result(timeout=1) is False
        assert not bench.stop.is_set() and host.ready() and not host.resources.closed
    finally:
        release.set()
    assert bench.drain_observers(timeout=3) and bench.drain_observers(timeout=0)
    bench.start()
    assert not bench.monitor.is_alive() and calls == [cid]


def test_final_observation_archives_after_observers_stop(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    cid = new(client)
    post(client, f'/conversations/{cid}/messages', {'text': '创建合成文件并核验', 'request_key': 'write'})
    turn = submitted(bench, host, cid)
    result = host.port(cid).result(turn['task_id'])
    assert turn['stage'] == 'executing' and not turn.get('artifact_history')
    archive = bench.artifacts.archive_store()
    original = archive.archive
    entered, release = threading.Event(), threading.Event()
    def blocked(reference):
        entered.set()
        assert release.wait(5)
        return original(reference)
    monkeypatch.setattr(archive, 'archive', blocked)
    assert bench.drain_observers(timeout=0)
    try:
        bench.observe_final()
        assert entered.wait(3)
        assert not bench.drain_archives(timeout=.01)
        assert not host.resources.closed and not bench.stop.is_set()
        assert host.port(cid).result(turn['task_id']) == result
    finally:
        release.set()
    assert bench.drain_archives(timeout=5)
    saved = bench.store.read('conversation', cid)['turns'][0]
    assert saved['stage'] == 'finished' and saved['result'] == result
    assert bench.artifacts.manifest(cid, 'write')['items'][0]['observation']['downloadable']
    assert client.get(history_url(cid, saved) + '/download').content == b'standalone agent verified'
    bench.observe_final()
    assert tool.calls == 1 and len(runtime.calls) == 3
    bench.close()
    assert bench.stop.is_set()


@pytest.mark.parametrize('reason', ['task_not_found', 'task_read_failed'])
def test_final_observation_propagates_read_failure_and_can_retry(integration, monkeypatch, reason):
    import shinku.angelos.workbench_presentation as presentation
    client, bench, host, tool, runtime = integration
    cid = new(client)
    post(client, f'/conversations/{cid}/messages', {'text': '创建合成文件并核验', 'request_key': 'write'})
    turn = submitted(bench, host, cid)
    result = host.port(cid).result(turn['task_id'])
    original = presentation.read_task_snapshot
    def failed(*args, **kwargs):
        raise ValueError(reason)
    monkeypatch.setattr(presentation, 'read_task_snapshot', failed)
    assert bench.drain_observers(timeout=0)
    for _ in range(2):
        with pytest.raises(ValueError, match=reason):
            bench.observe_final()
        saved = bench.store.read('conversation', cid)['turns'][0]
        assert saved['read_error'] == reason and saved['stage'] == 'executing'
        assert not host.resources.closed and not bench.stop.is_set()
    monkeypatch.setattr(presentation, 'read_task_snapshot', original)
    bench.observe_final()
    # 等自动归档完成再停止队列，测试读取缺口恢复不重跑任务。
    from test_angelos_maint_i1_http import archived_observation
    archived_observation(client, cid)
    assert bench.drain_archives(timeout=5)
    saved = bench.store.read('conversation', cid)['turns'][0]
    assert saved['stage'] == 'finished' and saved['result'] == result and not saved.get('read_error')
    assert tool.calls == 1 and len(runtime.calls) == 3


@pytest.mark.parametrize('method', ['drain_inputs', 'drain_observers', 'drain_archives'])
@pytest.mark.parametrize('timeout', [-1, 3601, float('nan'), 'invalid'])
def test_invalid_drain_deadline_does_not_close_any_gate(integration, method, timeout):
    _, bench, host, _, _ = integration
    with pytest.raises(ValueError, match='invalid_.*_drain_timeout'):
        getattr(bench, method)(timeout=timeout)
    assert not bench._inputs_stopping.is_set() and not bench._monitor_stopping.is_set()
    assert not bench._artifact_stopping.is_set() and not bench.stop.is_set() and host.ready()


@pytest.mark.parametrize('method', ['stop_inputs', 'stop_archiving', 'close'])
def test_stopping_does_not_wait_for_workbench_lock(integration, method):
    _, bench, host, _, runtime = integration
    entered, release = threading.Event(), threading.Event()
    def holder():
        with bench.lock:
            entered.set()
            assert release.wait(5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        held = pool.submit(holder)
        assert entered.wait(3)
        try:
            pool.submit(getattr(bench, method)).result(timeout=.2)
            assert not host.resources.closed and not runtime.calls
        finally:
            release.set()
        held.result(timeout=3)


@pytest.mark.parametrize(('method', 'lock_name'), [
    ('drain_inputs', 'lock'), ('drain_inputs', '_input_jobs_lock'),
    ('drain_archives', 'lock'), ('drain_archives', '_artifact_jobs_lock'),
    ('drain_observers', '_monitor_lock')])
def test_drain_deadline_includes_registration_locks(integration, method, lock_name):
    _, bench, host, _, runtime = integration
    lock = getattr(bench, lock_name)
    entered, release = threading.Event(), threading.Event()
    def holder():
        with lock:
            entered.set()
            assert release.wait(5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        held = pool.submit(holder)
        assert entered.wait(3)
        try:
            assert pool.submit(getattr(bench, method), .01).result(timeout=.2) is False
            assert not bench.stop.is_set() and not host.resources.closed and not runtime.calls
        finally:
            release.set()
        held.result(timeout=3)
    assert getattr(bench, method)(timeout=0)


def test_admitted_input_is_not_missed_before_future_registration(integration, monkeypatch):
    client, bench, host, _, runtime = integration
    cid = new(client)
    registering, register, preparing, finish = (threading.Event() for _ in range(4))
    submit = bench.pool.submit
    calls = []
    def delayed_submit(*args, **kwargs):
        registering.set()
        assert register.wait(5)
        return submit(*args, **kwargs)
    def prepare(*args):
        calls.append(True)
        preparing.set()
        assert finish.wait(5)
        return {'reply': '只准备一次的合成回复'}
    monkeypatch.setattr(bench.pool, 'submit', delayed_submit)
    monkeypatch.setattr(host, 'single_loop', False)
    monkeypatch.setattr(host, 'prepare', prepare)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sending = pool.submit(bench.send, cid, {'text': '合成输入', 'request_key': 'once'})
        try:
            assert registering.wait(3)
            bench.stop_inputs()
            assert pool.submit(bench.drain_inputs, .01).result(timeout=.2) is False
            register.set()
            sending.result(timeout=3)
            assert preparing.wait(3)
            assert not bench.drain_inputs(timeout=.01)
            assert not bench.stop.is_set() and not host.resources.closed
        finally:
            register.set()
            finish.set()
    assert bench.drain_inputs(timeout=5)
    assert bench.store.read('conversation', cid)['turns'][0]['stage'] == 'replied'
    assert calls == [True] and not runtime.calls
