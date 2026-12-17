"""请求退出与真实线程结束分离；排队/取消/异常不能提前释放宿主资源。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextvars
import threading
from types import SimpleNamespace

import pytest

from shinku.angelos.host_lifecycle import HostShutdownError, RequestGate, deadline_for, request_thread


@pytest.mark.parametrize('queued', [False, True])
@pytest.mark.parametrize('worker_error', [False, True])
def test_cancelled_request_keeps_running_or_queued_job_owned(queued, worker_error, caplog):
    async def scenario():
        gate = RequestGate()
        entered, release, completed = (threading.Event() for _ in range(3))
        calls, unhandled = [], []
        marker = contextvars.ContextVar('synthetic_request_marker')
        marker.set('copied request context')
        loop = asyncio.get_running_loop()
        loop.set_exception_handler(lambda loop, context: unhandled.append(context))
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        def occupied():
            entered.set()
            assert release.wait(3)
        blocker = loop.run_in_executor(None, occupied) if queued else None
        if queued:
            # 这个事件只表示executor的唯一worker被占用，业务读尚未开始。
            async with asyncio.timeout(2):
                while not entered.is_set():
                    await asyncio.sleep(.001)
        def read(*, value):
            calls.append((value, marker.get()))
            entered.set()
            try:
                assert release.wait(3)
                if worker_error:
                    raise LookupError('synthetic worker detail')
                return value
            finally:
                completed.set()
        async def app(scope, receive, send):
            return await request_thread(SimpleNamespace(scope=scope), read, value='once')
        task = asyncio.create_task(gate.serve(app, {'type': 'http', 'path': '/read'}, None, None))
        try:
            async with asyncio.timeout(2):
                while gate.pending_jobs != 1 or not entered.is_set():
                    await asyncio.sleep(.001)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert gate.active == 0 and gate.pending_jobs == 1 and not completed.is_set()
            assert calls == ([] if queued else [('once', 'copied request context')])
            assert not gate.drain(deadline_for(.01))
        finally:
            release.set()
            if blocker is not None:
                await blocker
            assert await asyncio.to_thread(completed.wait, 3)
        assert gate.drain(deadline_for(1)) and gate.pending_jobs == 0
        assert calls == [('once', 'copied request context')]
        await asyncio.sleep(0)
        assert not unhandled
    asyncio.run(scenario())
    if worker_error:
        assert 'request_thread_failed:LookupError' in caplog.text
        assert 'synthetic worker detail' not in caplog.text


def test_thread_result_and_original_error_are_preserved_and_submit_failure_unregisters(monkeypatch):
    async def scenario():
        gate, original = RequestGate(), LookupError('synthetic original')
        async def app(scope, receive, send):
            request = SimpleNamespace(scope=scope)
            result = object()
            assert await request_thread(request, lambda: result) is result
            def fail():
                raise original
            with pytest.raises(LookupError) as error:
                await request_thread(request, fail)
            assert error.value is original and gate.pending_jobs == 0
            def reject(*args, **kwargs):
                raise RuntimeError('synthetic executor rejected submission')
            monkeypatch.setattr(asyncio.get_running_loop(), 'run_in_executor', reject)
            with pytest.raises(RuntimeError, match='synthetic executor rejected'):
                await request_thread(request, lambda: pytest.fail('not submitted'))
            assert gate.pending_jobs == 0
        await gate.serve(app, {'type': 'http', 'path': '/read'}, None, None)
        assert gate.active == 0 and gate.drain(deadline_for(1))
    asyncio.run(scenario())


def test_request_return_seals_late_registration_and_legacy_callers_keep_context():
    async def scenario():
        gate, scopes = RequestGate(), []
        async def app(scope, receive, send):
            scopes.append(scope)
        await gate.serve(app, {'type': 'http', 'path': '/read'}, None, None)
        with pytest.raises(HostShutdownError, match='request_closed'):
            await request_thread(SimpleNamespace(scope=scopes[0]), lambda: pytest.fail('late job'))
        assert gate.pending_jobs == 0 and gate.drain(deadline_for(1))
        marker = contextvars.ContextVar('legacy_context')
        marker.set('unchanged')
        assert await request_thread(SimpleNamespace(), marker.get) == 'unchanged'
    asyncio.run(scenario())


@pytest.mark.parametrize('scenario_name', ['connected', 'disconnect', 'initial_cancel'])
def test_actual_activity_request_never_closes_sqlite_before_its_snapshot(tmp_path, monkeypatch, scenario_name):
    """自然ASGI断线与首次快照外部取消分别测试，不把两种触发方式混为一谈。"""
    from shinku.angelos import live_activity as live
    from shinku.angelos.app import create_angelos_app
    from shinku.angelos.host_lifecycle import HostLifetime
    from test_angelos_maint_c_lifecycle import host_fixture, database_open
    entered, release, finished = (threading.Event() for _ in range(3))
    calls, errors = [], []
    with host_fixture(tmp_path) as f:
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        app = create_angelos_app(tmp_path/'data', host=f.host, lifetime=life)
        bench = app.state.angelos
        cid = bench.store.conversation('default')['id']
        bench.store.change('conversation', cid, lambda row: row['turns'].append(
            {'id': 'synthetic', 'stage': 'preparing', 'task_id': None, 'text': 'synthetic'}))
        original_snapshot, original_events = live.turn_snapshot, live.events
        def snapshot(*args, **kwargs):
            calls.append(True)
            if len(calls) != (1 if scenario_name == 'initial_cancel' else 2):
                return original_snapshot(*args, **kwargs)
            entered.set()
            try:
                assert release.wait(5)
                return original_snapshot(*args, **kwargs)
            except BaseException as exc:
                errors.append(type(exc).__name__)
                raise
            finally:
                finished.set()
        async def events(*args, **kwargs):
            async for value in original_events(*args, **kwargs, duration=3, interval=.001):
                yield value
        monkeypatch.setattr(live, 'turn_snapshot', snapshot)
        monkeypatch.setattr(live, 'events', events)
        async def scenario():
            incoming, sent = asyncio.Queue(), []
            incoming.put_nowait({'type': 'http.request', 'body': b'', 'more_body': False})
            async def send(message):
                sent.append(message)
            path = f'/angelos/api/conversations/{cid}/activity'
            scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.3'},
                'http_version': '1.1', 'method': 'GET', 'scheme': 'http', 'path': path,
                'raw_path': path.encode(), 'query_string': b'', 'root_path': '',
                'headers': [(b'host', b'localhost')], 'client': ('127.0.0.1', 43210), 'server': ('localhost', 80)}
            request = asyncio.create_task(app(scope, incoming.get, send))
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                if scenario_name == 'disconnect':
                    incoming.put_nowait({'type': 'http.disconnect'})
                    await asyncio.wait_for(asyncio.shield(request), 1)
                elif scenario_name == 'initial_cancel':
                    request.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await request
                assert life.gate.active == (1 if scenario_name == 'connected' else 0)
                assert life.gate.pending_jobs == 1 and not finished.is_set()
                with pytest.raises(HostShutdownError, match='requests'):
                    await asyncio.to_thread(life.shutdown, timeout=.01)
                assert not f.host.resources.closed and database_open(f.host.reasoning_view.db)
                assert database_open(f.host.usage_view.db)
            finally:
                release.set()
                assert await asyncio.to_thread(finished.wait, 3)
                if not request.done():
                    await asyncio.wait_for(request, 3)
                await asyncio.to_thread(life.shutdown, timeout=3)
            assert not errors and life.gate.pending_jobs == 0 and f.host.resources.closed
            assert len(calls) == (1 if scenario_name == 'initial_cancel' else 2)
            assert not f.runtime.calls and f.tool.calls == 0
        asyncio.run(scenario())
