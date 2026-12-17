"""C4 组合/所有权及停机协议：真实服务和本机 SQLite，合成模型，无外部 I/O。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.agent_runtime.demo import demo_request, demo_service
from shinku.agent_runtime.service import AgentService
from shinku.angelos.host_assembly import assemble_host
from shinku.angelos.host_lifecycle import HostLifetime, HostShutdownError, RequestGate, deadline_for
from shinku.angelos.permissions import PermissionControls
from shinku.angelos.store import WorkbenchStore


def database_open(db):
    try:
        db.execute('SELECT 1')
    except sqlite3.ProgrammingError:
        return False
    return True


@contextmanager
def host_fixture(tmp_path, **options):
    original, tool, runtime = demo_service(tmp_path)
    runtime.closes = 0
    def close():
        runtime.closes += 1
    runtime.close = close
    host = None
    try:
        host = assemble_host(tool_registry=original.executor.tool_host.registry,
            profile=original.executor.profile, authorize=original.authorize,
            task_store=original.task_store, coordinator=original.coordinator,
            requester='owner', diagnostic_units=(), **options)
        yield SimpleNamespace(original=original, host=host, tool=tool, runtime=runtime)
    finally:
        original.coordinator.shutdown(wait=True)
        if host is not None:
            host.close()
        original.task_store.close()


def test_constructor_binds_once_preserves_borrowed_executor_and_real_service(tmp_path, monkeypatch):
    source, tool, runtime = demo_service(tmp_path)
    original_profile, original_executor, source_authorize = source.executor.profile, source.executor, source.authorize
    publications, source_calls = [], []
    actual = AgentService.__setattr__
    def assignment(self, name, value):
        if name == 'authorize':
            publications.append((self, value))
        actual(self, name, value)
    monkeypatch.setattr(AgentService, '__setattr__', assignment)
    def authorize(scope, task, operation):
        source_calls.append(operation)
        return source_authorize(scope, task, operation)
    host = assemble_host(tool_registry=original_executor.tool_host.registry, profile=original_profile,
        authorize=authorize, task_store=source.task_store, coordinator=source.coordinator,
        requester='owner', diagnostic_units=())
    try:
        assert type(host.service) is AgentService and len(publications) == 1
        assert publications[0] == (host.service, host.service.authorize)
        assert not source_calls and source.authorize is source_authorize
        assert source.executor is original_executor and source.executor.profile is original_profile
        assert source.executor.profile.runtime is runtime and host.profile.runtime.runtime is runtime
        assert host.service.executor is not original_executor
        assert host.task_records.service is host.service
        assert host.service.conversation_scope == ('owner', 'angelos:')
        host.service.authorize(AgentScope('owner', 'angelos:a'), {}, 'inspect')
        assert source_calls == ['inspect']
    finally:
        source.coordinator.shutdown(wait=True)
        host.close()
        source.task_store.close()


@pytest.mark.parametrize('level', ['zayin', 'he', 'waw', 'aleph'])
def test_new_binding_keeps_four_levels_and_borrowed_profile(tmp_path, level):
    controls = PermissionControls(tmp_path/'permission.json', default=level)
    with host_fixture(tmp_path, permissions=controls) as f:
        grant = f.host.service._grant(AgentScope('owner', 'angelos:a'), {}, 'inspect')
        assert f.runtime is f.original.executor.profile.runtime
        assert f.host.service.executor.tool_host.registry.get('demo_file').handler is f.tool
        assert ('demo_file' in grant.allowed_tools) is (level in {'waw', 'aleph'})
        assert bool(grant.allowed_tools) is (level != 'zayin')
        f.host.close()
        assert f.runtime.closes == 0 and not f.host.ready()


def test_two_session_clients_have_one_owner_and_base_is_borrowed(tmp_path):
    from test_angelos_maint_c_assembly import ModelFactory, A, B
    models = ModelFactory()
    with host_fixture(tmp_path, models=models) as f:
        store = WorkbenchStore(tmp_path/'workbench.sqlite3')
        with store.transaction() as db:
            for cid in ('a', 'b'):
                store.put(db, 'conversation', dict(id=cid, workspaceId='default', title='合成',
                    draft='', turns=[], created=1, updated=1, modelSettings=dict(A)))
        f.host.bind_workbench(store)
        one = f.host.session_models.for_task(AgentScope('owner', 'angelos:a'), {})
        f.host.session_models.select('b', B)
        two = f.host.session_models.for_task(AgentScope('owner', 'angelos:b'), {})
        assert one.profile.runtime.chat.model == 'model-a' and two.profile.runtime.chat.model == 'model-b'
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        life.shutdown(); life.shutdown()
        assert [r.closes for r in models.created] == [1, 1]
        assert f.runtime.closes == 0
        assert not any(database_open(view.db) for view in (f.host.reasoning_view, f.host.usage_view,
                                                          one.profile.runtime.compactor, two.profile.runtime.compactor))


class ProtocolWorkbench:
    """只用于独立验证工厂协议；真实 Workbench 协议由 I1 的固定候选另验。"""
    def __init__(self, events, fail=None):
        self.events, self.fail = events, fail
    def stop_inputs(self):
        self.events.append('stop_inputs')
    def drain_inputs(self, timeout):
        self.events.append('inputs')
        return self.fail != 'inputs'
    def drain_observers(self, timeout):
        self.events.append('observers')
        return self.fail != 'observers'
    def observe_final(self):
        self.events.append('final')
        if self.fail == 'final_observation':
            raise LookupError('synthetic observation error')
    def drain_archives(self, timeout):
        self.events.append('archives')
        return self.fail != 'archives'
    def close(self):
        self.events.append('workbench_close')


@pytest.mark.parametrize('failure', ['inputs', 'observers', 'final_observation', 'archives'])
def test_failed_drain_keeps_resources_and_can_retry(tmp_path, failure):
    events = []
    with host_fixture(tmp_path) as f:
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        wb = ProtocolWorkbench(events, failure)
        life.attach_workbench(wb)
        with pytest.raises((HostShutdownError, LookupError)):
            life.shutdown(timeout=.1)
        assert life.phase == failure and not life.resources.closed and not f.host.resources.closed
        assert database_open(f.host.reasoning_view.db) and 'workbench_close' not in events
        wb.fail = None
        life.shutdown()
        assert events[-2:] == ['archives', 'workbench_close']
        assert events.index('final') < len(events) - 2
        # 已成功的最后观察不因归档超时重做；明确失败的观察才允许显式重试。
        assert events.count('final') == (2 if failure == 'final_observation' else 1)
        assert f.host.resources.closed and f.runtime.closes == 0


def test_observation_timeout_does_not_close_in_use_databases(tmp_path):
    with host_fixture(tmp_path) as f:
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        with f.host.observation_scope('a', 'turn'):
            with pytest.raises(ValueError, match='host_close_busy'):
                f.host.close()
            with pytest.raises(HostShutdownError, match='tasks'):
                life.shutdown(timeout=0)
            assert database_open(f.host.reasoning_view.db)
        life.shutdown(timeout=1)
        assert f.host.resources.closed


@pytest.mark.parametrize('lock_name', ['service', 'coordinator', 'reasoning'])
def test_busy_dependency_lock_is_part_of_shutdown_deadline(tmp_path, lock_name):
    entered, release = threading.Event(), threading.Event()
    with host_fixture(tmp_path) as f:
        lock = {'service': f.host.service._lock, 'coordinator': f.host.service.coordinator._lock,
                'reasoning': f.host.reasoning_view.lock}[lock_name]
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        def hold():
            with lock:
                entered.set()
                assert release.wait(3)
        with ThreadPoolExecutor(max_workers=2) as pool:
            held = pool.submit(hold)
            assert entered.wait(2)
            try:
                future = pool.submit(life.shutdown, timeout=.01)
                with pytest.raises(HostShutdownError, match='tasks'):
                    future.result(timeout=.5)
                assert not f.host.resources.closed
            finally:
                release.set()
            held.result(timeout=2)
        life.shutdown()


def test_stop_gate_preserves_inflight_grants_and_cancels_no_authority(tmp_path):
    from shinku.angelos.host_lifecycle import AdmissionAuthorization
    with host_fixture(tmp_path) as f:
        scope = AgentScope('owner', 'angelos:a')
        original = f.host.service.authorize.original
        calls = []
        def tracked(scope, task, operation):
            calls.append(operation)
            return original(scope, task, operation)
        gate = AdmissionAuthorization(f.host.activity, tracked)
        submitted = gate(scope, {}, 'submit')
        f.host.activity.stop_submissions()
        for operation in ('submit', 'resume', 'supplement'):
            assert gate(scope, {}, operation) is None
        for operation in ('run', 'inspect', 'cancel'):
            assert gate(scope, {}, operation).still_authorized()
        assert submitted.still_authorized() and f.host.ready()
        assert calls == ['submit', 'run', 'inspect', 'cancel']


def test_final_session_cleanup_reports_failure_and_closes_other_clients(tmp_path):
    from test_angelos_maint_c_assembly import ModelFactory, A
    models = ModelFactory()
    with host_fixture(tmp_path, models=models) as f:
        store = WorkbenchStore(tmp_path/'workbench.sqlite3')
        with store.transaction() as db:
            for cid in ('a', 'b'):
                store.put(db, 'conversation', dict(id=cid, workspaceId='default', title='合成', draft='',
                    turns=[], created=1, updated=1, modelSettings=dict(A)))
        f.host.bind_workbench(store)
        for cid in ('a', 'b'):
            f.host.session_models.for_task(AgentScope('owner', 'angelos:' + cid), {})
        # 关闭回调在构建时已经固定；故障由该客户端当时的真实 close 函数体现。
        owned = next(iter(f.host.session_models._resources.values()))
        name, raw, callback = owned._entries[0]
        def fail():
            callback()
            raise OSError('synthetic SDK close error')
        owned._entries[0] = (name, raw, fail)
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        with pytest.raises(HostShutdownError, match='resources'):
            life.shutdown()
        assert [r.closes for r in models.created] == [1, 1] and f.runtime.closes == 0
        assert f.host.session_models.close_failures == (('model_client', 'OSError'),)
        assert not database_open(f.host.reasoning_view.db) and not database_open(f.host.usage_view.db)


def test_real_running_task_finishes_without_replay_cancel_or_early_close(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    with host_fixture(tmp_path) as f:
        execute = f.tool.execute
        def blocked(**kwargs):
            entered.set()
            assert release.wait(5)
            return execute(**kwargs)
        monkeypatch.setattr(f.tool, 'execute', blocked)
        port = f.host.port('a')
        handle = port.submit(demo_request(f.tool))
        assert entered.wait(5)
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                with pytest.raises(HostShutdownError, match='tasks'):
                    life.shutdown(timeout=0)
                future = pool.submit(life.shutdown)
                assert not f.host.resources.closed and database_open(f.host.usage_view.db)
                with pytest.raises(AgentBoundaryError, match='host_authorization_denied'):
                    port.submit(demo_request(f.tool, key='new-during-shutdown'))
                assert not f.host.service.coordinator.get(handle.task_id).get('cancel_requested')
            finally:
                release.set()
            future.result(timeout=5)
        task = f.original.task_store.get(handle.task_id, requester='owner', session='angelos:a')
        assert task['status'] == 'completed' and f.tool.calls == 1
        assert f.host.resources.closed and f.runtime.closes == 0


@pytest.mark.parametrize('caller_error', [False, True])
def test_cleanup_failure_keeps_original_and_attempts_other_resources(caller_error):
    events = []
    life = HostLifetime()
    life.own('first', object(), lambda: events.append('first'))
    def broken():
        events.append('broken')
        raise OSError('synthetic private details')
    life.own('broken', object(), broken)
    original = ValueError('original caller') if caller_error else None
    if original:
        life.finish(original)
        assert original.args == ('original caller',)
        assert original.__notes__ == ['host_cleanup_failed:resources:HostShutdownError']
    else:
        with pytest.raises(HostShutdownError) as error:
            life.finish()
        assert error.value.failures == (('broken', 'OSError'),)
    with pytest.raises(HostShutdownError):
        life.shutdown()
    assert events == ['broken', 'first']


def test_failed_new_construction_closes_views_and_preserves_source(tmp_path, monkeypatch):
    source, tool, runtime = demo_service(tmp_path)
    original = source.executor.profile
    views = []
    from shinku.angelos.runtime_view import ReasoningView
    def observe(*args, **kwargs):
        view = ReasoningView(*args, **kwargs)
        views.append(view)
        return view
    monkeypatch.setattr('shinku.angelos.runtime_view.ReasoningView', observe)
    def broken(*args, **kwargs):
        raise ValueError('synthetic binding failure')
    try:
        with pytest.raises(ValueError, match='synthetic binding failure'):
            assemble_host(tool_registry=source.executor.tool_host.registry, profile=original,
                authorize=source.authorize, task_store=source.task_store, coordinator=source.coordinator,
                diagnostic_units=(), authorization_adapter=broken)
        assert source.executor.profile is original and original.runtime is runtime
        assert len(views) == 1 and not database_open(views[0].db)
        assert not runtime.calls and not source._sessions
    finally:
        source.coordinator.shutdown(wait=True)
        source.task_store.close()


def test_request_gate_drains_write_and_ends_sse_at_completed_snapshot_boundary():
    async def scenario():
        gate = RequestGate()
        write_started, stream_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        sent = []
        async def send(message):
            sent.append(message)
        async def receive():
            return {'type': 'http.request', 'body': b'', 'more_body': False}
        async def app(scope, receive, send):
            if scope['path'] == '/write':
                write_started.set()
                await release.wait()
                await send({'type': 'http.response.start', 'status': 200, 'headers': []})
                await send({'type': 'http.response.body', 'body': b'done'})
            else:
                await send({'type': 'http.response.start', 'status': 200,
                            'headers': [(b'content-type', b'text/event-stream')]})
                stream_started.set()
                while not scope['angelos_shutdown'].is_set():
                    await asyncio.sleep(.01)
                    await send({'type': 'http.response.body', 'body': b': heartbeat\n\n', 'more_body': True})
                await send({'type': 'http.response.body', 'body': b'', 'more_body': False})
        write = asyncio.create_task(gate.serve(app, {'type': 'http', 'path': '/write'}, receive, send))
        stream = asyncio.create_task(gate.serve(app, {'type': 'http', 'path': '/stream'}, receive, send))
        await write_started.wait(); await stream_started.wait()
        gate.stop()
        assert not await asyncio.to_thread(gate.drain, deadline_for(.02))
        await stream
        assert not write.done() and gate.active == 1
        release.set(); await write
        assert await asyncio.to_thread(gate.drain, deadline_for(1)) and gate.active == 0
        await gate.serve(app, {'type': 'http', 'path': '/write'}, receive, send)
        assert sent[-2]['status'] == 503 and b'host_stopping' in sent[-1]['body']
    asyncio.run(scenario())


def test_actual_starlette_sse_finishes_without_cancelling_an_unfinished_snapshot():
    from starlette.responses import StreamingResponse
    async def scenario():
        gate = RequestGate()
        started, ended = asyncio.Event(), asyncio.Event()
        messages = []
        async def rows():
            try:
                started.set()
                while not gate.stop_event.is_set():
                    await asyncio.sleep(.01)
                    yield ': completed snapshot\n\n'
            finally:
                ended.set()
        async def receive():
            await asyncio.Event().wait()
        async def send(message):
            messages.append(message)
        scope = {'type': 'http', 'method': 'GET', 'path': '/events', 'headers': [],
                 'asgi': {'version': '3.0', 'spec_version': '2.3'}}
        request = asyncio.create_task(gate.serve(StreamingResponse(rows(), media_type='text/event-stream'),
                                                scope, receive, send))
        await started.wait()
        gate.stop()
        await asyncio.wait_for(request, 1)
        await asyncio.wait_for(ended.wait(), 1)
        assert gate.active == 0 and messages[-1]['more_body'] is False
    asyncio.run(scenario())


def test_experiment_identity_uses_dom_independent_of_display_words():
    from goozam.host import _experiment_page
    raw = (Path(__file__).resolve().parents[1]/'frontend/angelos/index.html').read_text()
    altered = raw.replace('PERSONAL<br>WORKBENCH', '任意新文案').replace('ANGELOS</span>', 'NEW BRAND</span>')
    page = _experiment_page(altered)
    assert 'GOOZAM<br>离线实验' in page and 'ANGELOS2</span>' in page
    assert page.count('href="/angelos/goozma"') == 1
    assert page == _experiment_page(raw)
    with pytest.raises(ValueError, match='goozam_experiment_identity_unavailable'):
        _experiment_page(raw.replace('id="sidebar"', 'id="missing"'))
