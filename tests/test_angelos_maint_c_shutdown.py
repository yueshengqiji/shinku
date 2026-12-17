"""C4 关闭期限/原工厂回收回归；任务与SQLite真实，慢操作由事件控制。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import sys
import threading
import gc
import weakref
from types import ModuleType
from types import SimpleNamespace

import pytest

from shinku.angelos.app import create_angelos_app
from shinku.angelos.host_lifecycle import HostLifetime
from shinku.angelos.host_lifecycle import HostShutdownError
from shinku.agent_runtime.demo import demo_request
from test_angelos_maint_c_lifecycle import host_fixture


def test_final_refresh_wait_obeys_deadline_and_is_reused(tmp_path, monkeypatch):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    calls = []
    with host_fixture(tmp_path) as f:
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        bench = create_angelos_app(tmp_path/'data', host=f.host, lifetime=life).state.angelos
        cid = bench.store.conversation('default')['id']
        monkeypatch.setattr(bench.store, 'conversation_ids', lambda **kwargs: [cid])
        refresh = bench.refresh
        def blocking(*args, **kwargs):
            calls.append('refresh')
            entered.set()
            assert release.wait(5)
            return refresh(*args, **kwargs)
        monkeypatch.setattr(bench, 'refresh', blocking)
        def close():
            try:
                life.shutdown(timeout=.01)
            except Exception:
                pass
            finally:
                finished.set()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(close)
            try:
                assert entered.wait(3)
                on_time = finished.wait(.2)
                facts = {'on_time': on_time, 'phase': life.phase, 'resources_closed': f.host.resources.closed,
                         'refresh_calls': len(calls), 'model_calls': len(f.runtime.calls)}
            finally:
                release.set()
            pending.result(timeout=3)
        life.shutdown(timeout=3)
        assert on_time, facts
        assert calls == ['refresh'] and f.host.resources.closed


@pytest.mark.parametrize('caller_error', [False, True])
def test_cli_drain_failure_does_not_exit_borrowed_context_factory(tmp_path, monkeypatch, caller_error):
    import shinku.angelos.__main__ as cli
    entered, release = threading.Event(), threading.Event()
    closes = []
    with host_fixture(tmp_path) as f:
        execute = f.tool.execute
        def blocking(**kwargs):
            entered.set()
            assert release.wait(5)
            return execute(**kwargs)
        monkeypatch.setattr(f.tool, 'execute', blocking)
        @contextmanager
        def factory():
            try:
                yield f.host
            finally:
                closes.append('factory')
                f.runtime.close()
                f.original.task_store.close()
        module = ModuleType('synthetic_deadline_factory'); module.factory = factory
        monkeypatch.setitem(sys.modules, module.__name__, module)
        monkeypatch.setattr(cli, 'HostLifetime', lambda host=None: HostLifetime(host, timeout=.01))
        def serve(app, **kwargs):
            f.host.port('a').submit(demo_request(f.tool))
            assert entered.wait(3)
            if caller_error:
                raise LookupError('synthetic original server error')
        monkeypatch.setattr(cli, 'serve', serve)
        error = None
        try:
            cli.main(['--factory', module.__name__ + ':factory', '--data-root', str(tmp_path/'data')])
        except BaseException as exc:
            error = exc
        facts = {'caller_error': caller_error, 'factory_closes': len(closes),
                 'runtime_closes': f.runtime.closes, 'tasks_closed': f.original.task_store._closed,
                 'exception': type(error).__name__}
        try:
            assert facts['factory_closes'] == 0 and not facts['tasks_closed'], facts
            if caller_error:
                assert isinstance(error, LookupError) and str(error) == 'synthetic original server error'
            pending = weakref.ref(error.host_lifetime)
            del error
            gc.collect()
            assert pending() is not None and not closes
        finally:
            release.set()
            f.original.coordinator.shutdown(wait=True)
        pending().shutdown(timeout=3)
        assert closes == ['factory'] and f.runtime.closes == 1


@pytest.mark.parametrize('stage', ['maintenance', 'resources'])
def test_uncancelable_phase_keeps_one_pending_owner_and_retry_waits_same_work(tmp_path, stage):
    entered, release = threading.Event(), threading.Event()
    calls = []
    with host_fixture(tmp_path) as f:
        life = HostLifetime(f.host, timeout=.02)
        life.attach_host(f.host, owned=True)
        def blocked():
            calls.append(stage)
            entered.set()
            assert release.wait(5)
        if stage == 'maintenance':
            f.host.maintenance = SimpleNamespace(stop=blocked)
        else:
            life.own('blocking_close', object(), blocked)
        try:
            with pytest.raises(HostShutdownError) as first:
                life.shutdown()
            assert first.value.phase == stage and entered.is_set()
            pending = life._stages[stage]
            with pytest.raises(HostShutdownError):
                life.shutdown()
            assert pending is life._stages[stage] and not pending.done() and calls == [stage]
            assert first.value.host_lifetime is life
            assert not f.host.resources.closed and not life.resources.closed
            assert life.resources.closing is (stage == 'resources')
        finally:
            release.set()
        life.shutdown(timeout=3)
        assert calls == [stage] and f.host.resources.closed and life.resources.closed


@pytest.mark.parametrize('failure', ['none', 'initial_chat', 'reload_chat', 'sdk_close', 'metrics'])
def test_owned_runtime_closes_all_constructed_sdk_clients_once(monkeypatch, failure):
    from shinku.angelos.session_models import OwnedRuntime
    from shinku.llm.runtime import LLMRuntime
    clients, metrics = [], []
    attempts = []
    def build(**options):
        attempts.append(options)
        if (failure == 'initial_chat' and len(attempts) == 2 or
                failure == 'reload_chat' and len(attempts) == 4):
            raise LookupError('synthetic client construction failure')
        client = SimpleNamespace(closes=0)
        def close():
            client.closes += 1
            if failure == 'sdk_close' and client is clients[-1]:
                raise OSError('synthetic SDK close failure')
        client.close = close
        clients.append(client)
        return client
    def close_metrics(self):
        metrics.append('metrics')
        if failure == 'metrics':
            raise OSError('synthetic metrics close failure')
    monkeypatch.setattr('shinku.llm.runtime_core.build_llm_client', build)
    monkeypatch.setattr(LLMRuntime, 'close', close_metrics)
    if failure == 'initial_chat':
        with pytest.raises(LookupError, match='synthetic client construction failure'):
            OwnedRuntime()
        assert len(clients) == 1 and clients[0].closes == 1 and metrics == ['metrics']
        return
    runtime = OwnedRuntime()
    first = (runtime.aux.client, runtime.chat.client)
    if failure == 'reload_chat':
        with pytest.raises(LookupError, match='synthetic client construction failure'):
            runtime.reload_from_config()
        assert (runtime.aux.client, runtime.chat.client) == first
        assert len(clients) == 3
    else:
        runtime.reload_from_config()
        assert runtime.aux.client is not first[0] and len(clients) == 4
    # 热切换不能关掉仍被旧执行器借用的客户端；宿主排空后一次释放所有版本。
    assert all(client.closes == 0 for client in clients)
    if failure in {'sdk_close', 'metrics'}:
        with pytest.raises(HostShutdownError, match='runtime_clients'):
            runtime.close_checked()
    else:
        runtime.close_checked()
    runtime.close()
    assert all(client.closes == 1 for client in clients) and metrics == ['metrics']
    before = len(attempts)
    with pytest.raises(ValueError, match='owned_runtime_closed'):
        runtime.reload_from_config()
    assert len(attempts) == before
