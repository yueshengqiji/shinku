"""离线验证模型实际收到的工具定义、宿主发现回执和跨进程检查点。"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from shinku.agent_runtime import AgentTurnRequest
from shinku.angelos.tool_discovery import EXPANDED
from shinku.tools.workspace import tool_result
from test_agent_runtime_boundary import settled, handle_from
from test_angelos_maint_d_modes import mode_service, close, stored, WAIT, FINAL
from shinku.angelos_cli.session import WatchCursor, render_progress
from test_angelos_task_checkpoint import checkpoint_sdk
from test_angelos_task_closeout import tool
from test_angelos_tool_batches import native_final
from test_angelos_workspace_tools import workbench, conversation, send
from test_angelos import wait


class Media:
    tool_type = 'private_media_info'
    agent_permission_class = 'read'
    agent_progress_class = 'observe'

    def tool_metadata(self):
        return SimpleNamespace(input_schema={'type': 'object', 'properties': {'path': {'type': 'string'}},
                                            'required': ['path']})

    def normalize_call(self, call):
        return {'path': call['path']}

    def execute(self, *, call, context):
        return tool_result(self.tool_type, {'size': self.path.stat().st_size})


def install(service, root, *, enabled=None):
    media = Media()
    media.path = root / 'sample.dat'
    media.path.write_bytes(b'fixture')
    service.executor.tool_host.registry.register(media)
    original = service.authorize

    def authorize(*args):
        grant = original(*args)
        context = dict(grant.tool_context)
        if enabled is not None:
            context['angelos_tool_discovery'] = enabled
        return replace(grant, allowed_tools=grant.allowed_tools | {media.tool_type}, tool_context=context)

    service.authorize = authorize


def names(specs):
    return [s['function']['name'] for s in specs]


@pytest.mark.parametrize('discover', [False, True])
def test_sdk_receives_only_expanded_tools(tmp_path, monkeypatch, discover):
    import test_angelos_workspace_tools as fixtures
    original = fixtures.demo_service

    def demo(root):
        service, handler, runtime = original(root)
        install(service, root)
        return service, handler, runtime

    monkeypatch.setattr(fixtures, 'demo_service', demo)
    def respond(payload, index):
        if discover and index == 1:
            return tool('find-media', 'discover_tools', {'group': 'media_info'})
        if discover and index == 2:
            return tool('probe-media', 'private_media_info', {'path': 'sample.dat'})
        return native_final()

    with checkpoint_sdk(respond) as (runtime, requests):
        with workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
            cid = conversation(client, tmp_path)
            send(client, cid)
            turn = wait(client, cid)['turns'][0]
            first = names(requests[0]['tools'])
            assert 'discover_tools' in first and 'private_media_info' not in first
            assert 'workspace_read_lines' in first and 'request_task_extension' in first
            schema = requests[0]['tools'][first.index('discover_tools')]['function']['parameters']
            assert schema['properties']['group']['enum'] == ['media_info']
            assert len(requests) == (3 if discover else 1)
            if discover:
                assert names(requests[1]['tools']) == first + ['private_media_info']
                assert requests[2]['tools'] == requests[1]['tools']
                task = service.task_store.get(turn['task_id'], requester=host.requester, session='angelos:'+cid)
                assert [c['status'] for c in task['tool_calls']] == ['ok', 'ok']
                assert task['progress'][EXPANDED] == ['private_media_info']
                notifications = []
                observer = SimpleNamespace(notify=notifications.append)
                cursor = WatchCursor()
                value = {'active': False, 'status': 'completed', 'progress': turn['live_progress']}
                render_progress(observer, value, cursor)
                render_progress(observer, value, cursor)
                assert notifications.count('[tools] 展开工具组 · media_info：已取得回执') == 1


@pytest.mark.parametrize('blocked', [False, True])
def test_expansion_survives_wait_and_service_recreation(tmp_path, blocked):
    env = mode_service(tmp_path, direct=True)
    try:
        install(env.service, tmp_path, enabled=True)
        env.runtime.decisions = [{'tool_call': {'type': 'discover_tools', 'group': 'media_info'}}, WAIT]
        task = env.port.submit(AgentTurnRequest('discover', '检查样本并等待补充。'))
        first = settled(env.port, task.task_id)
        assert first['status'] == 'waiting_user'
        assert stored(env, task.task_id)['progress'][EXPANDED] == ['private_media_info']
        close(env)
        env = mode_service(tmp_path, direct=True)
        install(env.service, tmp_path, enabled=True)
        if blocked:
            original = env.service.authorize
            def without_media(*args):
                grant = original(*args)
                return replace(grant, allowed_tools=grant.allowed_tools - {'private_media_info'})
            env.service.authorize = without_media
        env.runtime.decisions = [FINAL]
        env.port.resume(handle_from(first), request_key='continue-after-restart')
        assert settled(env.port, task.task_id)['status'] == 'completed'
        assert ('private_media_info' in names(env.runtime.calls[0]['native_tools'])) == (not blocked)
        assert len(env.runtime.calls) == 1
    finally:
        close(env)


def test_repeated_discovery_is_idempotent_and_not_business_progress():
    from shinku.agent.progress import ProgressLedger
    from shinku.angelos.tool_discovery import DiscoverTools
    from shinku.tools.execution import ExecutionPolicy
    from shinku.tools.invocation import ToolInvocation, ToolResultEnvelope

    media = frozenset({'private_media_info'})
    grant = SimpleNamespace(policy=ExecutionPolicy(), allowed_tools=media)
    turn = SimpleNamespace(current=lambda _: ({}, grant), admitted_tool_names=media,
                           state=SimpleNamespace(progress={}))
    handler = DiscoverTools(turn, media)
    ledger = ProgressLedger(stalled=2)
    for expected in [2, 3]:
        call = ToolInvocation('discover_tools', {'group': 'media_info'})
        result = handler.execute(call=call.arguments, context={})
        envelope = ToolResultEnvelope(call.id, 'ok', result['followup_context'], result)
        event = ledger.observe(call, envelope, progress_class='observe', navigation_only=True)
        assert not event['progress'] and not event['new_evidence']
        assert event['stalled'] == expected
    assert turn.state.progress[EXPANDED] == ['private_media_info']
    assert handler.normalize_call({'group': 'music_search'}) is None


@pytest.mark.parametrize('direct,enabled', [(False, True), (True, False)])
def test_other_execution_paths_keep_native_tools(tmp_path, direct, enabled):
    env = mode_service(tmp_path, direct=direct)
    try:
        install(env.service, tmp_path, enabled=enabled)
        env.runtime.decisions = [WAIT]
        task = env.port.submit(AgentTurnRequest('old-path', '等待补充。'))
        settled(env.port, task.task_id)
        first = names(env.runtime.calls[0]['native_tools'])
        assert 'discover_tools' not in first and 'private_media_info' in first
    finally:
        close(env)
