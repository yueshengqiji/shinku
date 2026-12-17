"""I 的真实 API 取消场景：HTTP离开后同步作业仍持有资源，直到实际线程退出。"""
import asyncio
from contextvars import ContextVar
import json
import threading
from types import SimpleNamespace

import pytest

from shinku.angelos.app import create_angelos_app
from shinku.angelos.host_lifecycle import HostLifetime, HostShutdownError
from test_angelos_maint_c_lifecycle import host_fixture, database_open


@pytest.mark.parametrize('operation', ['models_refresh', 'context_window', 'initial_snapshot', 'artifact_archive'])
def test_cancelled_api_request_keeps_actual_worker_in_shutdown_drain(tmp_path, monkeypatch, operation):
    import shinku.angelos.live_activity as live
    entered, release, finished = (threading.Event() for _ in range(3))
    observed, loop_state = [], {}
    context = ContextVar('synthetic_request_context', default='missing')
    with host_fixture(tmp_path) as f:
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        app = create_angelos_app(tmp_path/'data', host=f.host, lifetime=life)
        bench = app.state.angelos
        cid = bench.store.conversation('default')['id']
        def blocking(*args, **kwargs):
            observed.append((args, kwargs, context.get()))
            entered.set()
            loop_state['loop'].call_soon_threadsafe(loop_state['entered'].set)
            try:
                assert release.wait(5), 'synthetic worker release timeout'
                assert database_open(f.host.reasoning_view.db), 'resource closed before actual worker exit'
                if operation == 'initial_snapshot':
                    return {'conversationId': cid, 'turnId': None, 'active': False,
                        'reasoning': [], 'tools': {'available': True, 'rows': []}}
                return {'available': True}
            finally:
                finished.set()
                loop_state['loop'].call_soon_threadsafe(loop_state['finished'].set)
        if operation in {'models_refresh', 'context_window'}:
            monkeypatch.setattr(f.host, 'models', SimpleNamespace())
            monkeypatch.setattr(f.host, 'update_model_capacity', blocking)
        elif operation == 'artifact_archive':
            monkeypatch.setattr(bench.artifacts, 'operate', blocking)
        else:
            monkeypatch.setattr(live, 'turn_snapshot', blocking)

        async def scenario():
            import httpx
            loop_state.update(loop=asyncio.get_running_loop(), entered=asyncio.Event(), finished=asyncio.Event())
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                bootstrap = await client.get('/angelos/api/bootstrap')
                assert bootstrap.status_code == 200, bootstrap.text
                token = bootstrap.json()['token']
            routes = {
                'models_refresh': ('POST', '/angelos/api/models/refresh', {'providerId': 'synthetic'}),
                'context_window': ('POST', '/angelos/api/models/context-window', {'window': 1000}),
                'initial_snapshot': ('GET', f'/angelos/api/conversations/{cid}/activity', None),
                'artifact_archive': ('POST', f'/angelos/api/conversations/{cid}/artifact-history/turn/1/hash/0/archive', {}),
            }
            method, path, payload = routes[operation]
            incoming = asyncio.Queue()
            incoming.put_nowait({'type': 'http.request', 'body': json.dumps(payload).encode() if payload is not None else b'',
                                 'more_body': False})
            async def receive():
                return await incoming.get()
            async def send(message):
                pass
            scope = {'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.3'},
                'http_version': '1.1', 'method': method, 'scheme': 'http', 'path': path,
                'raw_path': path.encode(), 'query_string': b'', 'root_path': '',
                'headers': [(b'host', b'localhost'), (b'content-type', b'application/json'),
                            (b'x-angelos-token', token.encode())],
                'client': ('127.0.0.1', 43210), 'server': ('localhost', 80)}
            context.set('copied-to-worker')
            request = asyncio.create_task(app(scope, receive, send))
            try:
                await asyncio.wait_for(loop_state['entered'].wait(), 3)
                assert entered.is_set() and not finished.is_set()
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
                assert life.gate.active == 0 and life.gate.pending_jobs == 1
                with pytest.raises(HostShutdownError, match='requests'):
                    await asyncio.to_thread(life.shutdown, timeout=.02)
                assert not f.host.resources.closed and database_open(f.host.reasoning_view.db)
                assert observed[0][2] == 'copied-to-worker' and len(observed) == 1
            finally:
                release.set()
                if entered.is_set():
                    await asyncio.wait_for(loop_state['finished'].wait(), 3)
                if not request.done():
                    request.cancel()
                try:
                    await request
                except asyncio.CancelledError:
                    pass
                await asyncio.to_thread(life.shutdown, timeout=3)
            assert finished.is_set() and life.gate.pending_jobs == 0 and life.phase == 'closed'
            assert not f.runtime.calls and f.tool.calls == 0
        asyncio.run(scenario())
