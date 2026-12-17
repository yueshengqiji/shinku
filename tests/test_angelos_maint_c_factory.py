"""C4 实际组合根验收；依赖 Workbench 已发布排空协议，使用事件而非真实模型等待。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import sys
import threading
import time
from types import ModuleType

import httpx
import pytest

from goozam.host import experiment
from goozam.offline import OfflineRuntime
from shinku.angelos.app import create_angelos_app
from shinku.angelos.host_lifecycle import AdmissionAuthorization, HostLifetime, HostShutdownError
from test_angelos_maint_c_lifecycle import database_open, host_fixture


@pytest.fixture
def root(tmp_path):
    for name in ('data', 'workspace', 'learning', 'evaluations', 'logs'):
        (tmp_path/name).mkdir()
    return tmp_path


def test_actual_factory_waits_for_running_and_queued_preparations(root, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    count_lock, calls = threading.Lock(), []
    runtime = OfflineRuntime()
    manager = experiment(root, runtime)
    lab = manager.__enter__()
    bench = lab.workbench
    def prepare(text, sources, workspace):
        with count_lock:
            calls.append(text)
            if len(calls) == 2:
                entered.set()
        assert release.wait(5)
        return {'single_loop': True} if text == 'queued' else {'reply': '合成准备回复'}
    monkeypatch.setattr(lab.host, 'single_loop', False)
    monkeypatch.setattr(lab.host, 'prepare', prepare)
    cids = [bench.store.conversation('default')['id'] for _ in range(3)]
    for cid, text in zip(cids, ('first', 'second', 'queued')):
        bench.send(cid, {'text': text, 'request_key': text})
    assert entered.wait(5)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(manager.__exit__, None, None, None)
        try:
            deadline = time.monotonic() + 3
            while lab.app.state.angelos_lifetime.phase != 'inputs':
                assert time.monotonic() < deadline
                time.sleep(.005)
            with pytest.raises(ValueError, match='workbench_inputs_stopped'):
                bench.send(cids[0], {'text': 'late', 'request_key': 'late'})
            assert not lab.host.resources.closed and lab.host.ready() and not bench.stop.is_set()
            assert len(calls) == 2 and database_open(lab.host.reasoning_view.db)
        finally:
            release.set()
        assert future.result(timeout=8) is False
    turns = [bench.store.read('conversation', cid)['turns'][0] for cid in cids]
    assert [t['stage'] for t in turns] == ['replied', 'replied', 'finished']
    assert sorted(calls) == ['first', 'queued', 'second'] and len(runtime.calls) == 1
    assert lab.host.resources.closed and lab.host.service.task_store._closed
    assert lab.host.service.coordinator.storage_status()['closed']


@pytest.mark.parametrize('cleanup_error', [False, True])
def test_factory_app_construction_failure_closes_every_owned_resource(root, monkeypatch, cleanup_error):
    import goozam.host as module
    hosts, closed, original = [], [], module.assemble_host
    def assembled(**kwargs):
        host = original(**kwargs); hosts.append(host); return host
    def fail_app(*args, **kwargs):
        raise LookupError('synthetic app construction failure')
    monkeypatch.setattr(module, 'assemble_host', assembled)
    monkeypatch.setattr(module, 'create_angelos_app', fail_app)
    close_plugin = module.PluginManager.close
    def close(self):
        close_plugin(self)
        closed.append('plugin')
        if cleanup_error:
            raise OSError('synthetic plugin cleanup')
    monkeypatch.setattr(module.PluginManager, 'close', close)
    runtime = OfflineRuntime()
    with pytest.raises(LookupError, match='synthetic app construction failure') as error:
        with experiment(root, runtime):
            pytest.fail('construction must not publish host')
    host, = hosts
    assert closed == ['plugin'] and host.resources.closed and not host.ready()
    assert not database_open(host.reasoning_view.db) and not database_open(host.usage_view.db)
    assert host.service.task_store._closed and host.service.coordinator.storage_status()['closed']
    assert not runtime.calls
    if cleanup_error:
        assert error.value.__notes__ == ['host_cleanup_failed:resources:HostShutdownError']


def test_last_observation_and_archive_drain_precede_actual_resource_close(tmp_path, monkeypatch):
    from shinku.agent_runtime.demo import demo_request
    from test_agent_runtime_boundary import settled
    entered, release = threading.Event(), threading.Event()
    with host_fixture(tmp_path) as f:
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        app = create_angelos_app(tmp_path/'data', host=f.host, lifetime=life)
        bench = app.state.angelos
        original_runtime, declared = f.runtime.call_chat_json, []
        def runtime(**kwargs):
            if not declared:
                declared.append(True)
                return {'tool_call': {'type': 'declare_task_contract', 'task_contract': demo_request(f.tool).contract}}
            return original_runtime(**kwargs)
        monkeypatch.setattr(f.runtime, 'call_chat_json', runtime)
        workspace = bench.store.workspace({'name': 'fixture', 'path': str(tmp_path)})
        cid = bench.store.conversation(workspace['id'])['id']
        bench.send(cid, {'text': '创建合成文件', 'request_key': 'write'})
        assert bench.drain_inputs(5)
        turn = bench.store.read('conversation', cid)['turns'][0]
        settled(f.host.port(cid), turn['task_id'])
        result = f.host.port(cid).result(turn['task_id'])
        assert turn['stage'] == 'executing' and not turn.get('artifact_history')
        archive = bench.artifacts.archive_store()
        save, observe = archive.archive, bench.observe_final
        def blocked(reference):
            entered.set()
            assert release.wait(5)
            return save(reference)
        def final():
            observe()
            assert entered.wait(3)
        monkeypatch.setattr(archive, 'archive', blocked)
        monkeypatch.setattr(bench, 'observe_final', final)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(life.shutdown, timeout=.2)
            try:
                assert entered.wait(3)
                with pytest.raises(HostShutdownError, match='archives'):
                    future.result(timeout=3)
                assert not life.resources.closed and not f.host.resources.closed and not bench.stop.is_set()
                assert database_open(f.host.reasoning_view.db) and f.tool.calls == 1
                assert f.host.port(cid).result(turn['task_id']) == result
            finally:
                release.set()
            life.shutdown(timeout=3)
        saved = bench.store.read('conversation', cid)['turns'][0]
        assert saved['stage'] == 'finished' and saved['result'] == result
        # 关闭后不再调用需要活宿主授权的HTTP/manifest接口；直接核对已经落盘的观察。
        reference, = saved['artifact_history']
        archived = bench.store.read('artifact_result', reference['record_id'])
        assert archived['observations']['0']['downloadable']
        assert f.tool.calls == 1 and f.runtime.closes == 0 and f.host.resources.closed


def test_actual_asgi_request_is_drained_before_views_close(tmp_path):
    with host_fixture(tmp_path) as f:
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        app = create_angelos_app(tmp_path/'data', host=f.host, lifetime=life)
        async def scenario():
            entered, release = asyncio.Event(), asyncio.Event()
            @app.post('/synthetic-write')
            async def write():
                entered.set()
                await release.wait()
                assert database_open(f.host.reasoning_view.db)
                app.state.angelos.store.conversation('default')
                return {'ok': True}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                request = asyncio.create_task(client.post('/synthetic-write'))
                await entered.wait()
                with pytest.raises(HostShutdownError, match='requests'):
                    await asyncio.to_thread(life.shutdown, timeout=.01)
                assert not f.host.resources.closed
                assert (await client.post('/synthetic-write')).status_code == 503
                release.set()
                assert (await request).json() == {'ok': True}
                await asyncio.to_thread(life.shutdown)
            assert len(app.state.angelos.store.list('conversation')) == 1
        asyncio.run(scenario())
        assert f.host.resources.closed


@pytest.mark.parametrize('context_factory', [False, True])
@pytest.mark.parametrize('run_error', [False, True])
def test_cli_closes_host_before_original_factory_even_if_uvicorn_never_starts(tmp_path, monkeypatch, context_factory, run_error):
    from shinku.angelos.__main__ import main
    with host_fixture(tmp_path) as f:
        exited = []
        @contextmanager
        def factory():
            try:
                yield f.host
            finally:
                assert f.host.resources.closed
                exited.append('factory')
        module = ModuleType('synthetic_c4_factory')
        module.factory = factory if context_factory else lambda: f.host
        monkeypatch.setitem(sys.modules, module.__name__, module)
        def run(app, **kwargs):
            assert app.state.angelos_lifetime.host is f.host
            if run_error:
                raise LookupError('synthetic server failure')
        monkeypatch.setattr('shinku.angelos.__main__.serve', run)
        args = ['--factory', module.__name__ + ':factory', '--data-root', str(tmp_path/'data')]
        if run_error:
            with pytest.raises(LookupError, match='synthetic server failure'):
                main(args)
        else:
            main(args)
        assert exited == (['factory'] if context_factory else [])
        assert f.host.resources.closed and f.runtime.closes == 0
        assert not f.original.task_store._closed  # 未转交给CLI；仍由原工厂/夹具所有。


def test_legacy_cli_delegation_keeps_one_admission_layer_and_original_service(tmp_path):
    from shinku.angelos.delegation_config import install_from_file
    from shinku.agent_runtime import AgentScope
    with host_fixture(tmp_path) as f:
        token = tmp_path/'synthetic.token'; token.write_text('synthetic-c4-delegation-secret-' + '0'*32); token.chmod(0o600)
        path = tmp_path/'hosts.json'
        path.write_text(json.dumps({'schema_version': 1, 'hosts': [{'id': 'fixture', 'token_file': token.name,
            'requesters': ['remote'], 'sessions': ['private:'], 'allowed_tools': ['demo_file'],
            'budget_limits': {'max_requests': 4, 'max_tokens': 10000, 'max_tools': 4, 'max_active_seconds': 10}}]}))
        path.chmod(0o600)
        gateway = f.host.configure_delegation(lambda target: install_from_file(target, path))
        assert gateway.service is f.host.service and f.host.delegation is gateway
        assert isinstance(f.host.service.authorize, AdmissionAuthorization)
        assert not isinstance(f.host.service.authorize.original, AdmissionAuthorization)
        f.host.activity.stop_submissions()
        scope = AgentScope('owner', 'angelos:a')
        assert f.host.service.authorize(scope, {}, 'submit') is None
        assert f.host.service.authorize(scope, {}, 'inspect') is not None


def test_server_drains_before_listener_close_and_keeps_real_delegation_renewal(tmp_path, monkeypatch):
    """真实 Gateway/ASGI/任务执行；只替换 uvicorn 最后停监听动作以观察顺序。"""
    from dataclasses import asdict
    from shinku.agent_runtime import AgentScope, AgentTurnRequest, ExecutionGrant
    from shinku.agent_runtime.delegation import DelegationPrincipal
    from shinku.agent_runtime.delegation_http import authority_payload, signature
    from shinku.agent_runtime.demo import demo_request
    from shinku.angelos.__main__ import draining_server
    from shinku.tools.execution import ExecutionPolicy
    import uvicorn
    entered, release = threading.Event(), threading.Event()
    secret = 'synthetic-c4-connection-' + '0'*32
    scope = AgentScope('remote-fixture', 'private:fixture')
    base = ExecutionGrant('fixture', frozenset({'demo_file'}),
        policy=ExecutionPolicy(risk_by_tool={'demo_file': 'low'}),
        budget_limits={'max_requests': 12, 'max_tokens': 600000, 'max_tools': 8, 'max_active_seconds': 30})
    principals = {'fixture': DelegationPrincipal(secret, lambda scope, task, operation: base)}
    with host_fixture(tmp_path, delegation_principals=principals) as f:
        life = HostLifetime(f.host)
        life.attach_host(f.host, owned=True)
        app = create_angelos_app(tmp_path/'data', host=f.host, lifetime=life)
        assert f.host.delegation.service is f.host.service
        runtime, declared, execute = f.runtime.call_chat_json, [], f.tool.execute
        def response(**kwargs):
            if not declared:
                declared.append(True)
                return {'tool_call': {'type': 'declare_task_contract', 'task_contract': demo_request(f.tool).contract}}
            return runtime(**kwargs)
        def blocked(**kwargs):
            entered.set()
            assert release.wait(5)
            return execute(**kwargs)
        monkeypatch.setattr(f.runtime, 'call_chat_json', response)
        monkeypatch.setattr(f.tool, 'execute', blocked)
        listener = []
        async def stop_listener(self, sockets=None):
            assert f.tool.calls == 1 and life.gate.closed and life.phase == 'drained'
            listener.append('closed')
        monkeypatch.setattr(uvicorn.Server, 'shutdown', stop_listener)
        server = draining_server(uvicorn.Config(app, log_level='error'), life)
        async def scenario():
            headers = {'x-angelos-host': 'fixture', 'authorization': 'Bearer ' + secret}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                async def call(operation, arguments):
                    payload = {'scope': asdict(scope), 'authority': authority_payload(base),
                        'operation': operation, 'arguments': arguments, 'nonce': 'a'*48}
                    result = await client.post('/angelos/host/v1', json=payload, headers=headers)
                    if result.status_code != 503:
                        assert result.headers['x-angelos-signature'] == signature(secret, result.content)
                    return result
                submitted = await call('submit', {'request': asdict(AgentTurnRequest('one', demo_request(f.tool).original_request)),
                    'materials': [], 'material_gaps': []})
                assert submitted.status_code == 200, submitted.text
                task_id = submitted.json()['value']['task_id']
                assert await asyncio.to_thread(entered.wait, 3)
                shutdown = asyncio.create_task(server.shutdown())
                try:
                    while not life.gate.stopping:
                        await asyncio.sleep(.001)
                    assert not listener and not f.host.resources.closed
                    renewal = await call('renew', {'task_id': task_id})
                    assert renewal.status_code == 200 and renewal.json()['value']['renewed']
                    refused = await call('submit', {'request': asdict(AgentTurnRequest('late', 'new work')),
                        'materials': [], 'material_gaps': []})
                    assert refused.status_code == 409 and refused.json()['reason'] == 'host_stopping'
                finally:
                    release.set()
                await asyncio.wait_for(shutdown, 5)
                assert listener == ['closed'] and f.tool.calls == 1
                assert (await call('renew', {'task_id': task_id})).status_code == 503
                result = f.host.service.bind(scope).result(task_id)
                assert result['execution']['status'] == 'completed'
        asyncio.run(scenario())
        life.shutdown()
        assert f.host.resources.closed and f.runtime.closes == 0
