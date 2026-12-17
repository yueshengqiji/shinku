"""显式子代理的隔离整链路；原 Service/协调器/SDK，不调用真实模型或生产数据。"""
from dataclasses import replace
import json
import threading
import time

import pytest

from shinku.agent.budget import current_task_budget
from shinku.agent_runtime import AgentTurnRequest, AgentScope, AgentBoundaryError
from shinku.angelos.host import ServiceHost
from shinku.angelos.subagents import CONTROL_TOOLS
from test_agent_recovery import service_at, close, Runtime
from test_agent_runtime_boundary import settled, handle_from
from test_agent_conversation_loop import native_sdk

SCOPE = AgentScope('owner', 'angelos:one')


def native(calls):
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': ident, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}
        for ident, name, args in calls]}, 'tool_calls'


def enable(host, key='parent', text='核对两个独立部分'):
    task_id = host.task_id('one', key)
    host.subagents.enable(SCOPE, task_id, text)
    return host.port('one').submit(AgentTurnRequest(key, text))


def test_two_children_park_parent_and_preserve_sdk_receipts_and_budget(tmp_path, record_property):
    service, _, _, _ = service_at(tmp_path, max_workers=2)
    original = service.authorize
    service.authorize = lambda *a: replace(original(*a), budget_limits={k: None for k in
        ('max_requests', 'max_tokens', 'max_tools', 'max_active_seconds')})
    barrier = threading.Barrier(2)
    parent_calls = []
    child_calls = []
    holder = {}
    def responder(payload, index):
        if current_task_budget().profile == 'subagent':
            child_calls.append(payload)
            barrier.wait(3)
            return {'role': 'assistant', 'content': '子报告：未取得独立证据，需主代理核验。'}, 'stop'
        parent_calls.append(payload)
        host = holder['host']
        n = len(parent_calls)
        if n == 1:
            names = {r['function']['name'] for r in payload.get('tools', [])}
            assert CONTROL_TOOLS <= names
            return native([(f'start_{k}', 'subagent_start', {'key': k, 'goal': '检查部分' + k, 'reason': '独立分工'}) for k in ('a', 'b')])
        rows = host.subagents.rows(host.task_id('one', 'parent'))
        if n == 2:
            return native([(f'read_{i}', 'subagent_read', {'child_id': row['child_id'], 'length': 6000}) for i, row in enumerate(rows)])
        if n == 3:
            task = service._get(SCOPE, host.task_id('one', 'parent'))
            assert host.subagents.delivery_gap(SCOPE, task, []) == 'subagent_report_read_required'
            assert host.subagents.delivery_gap(SCOPE, task, task['tool_calls']) == 'subagent_parent_review_required'
            return native([(f'review_{i}', 'subagent_review', {'child_id': row['child_id'],
                'version': host.subagents.report(SCOPE, row['parent_id'], row['child_id'])[1],
                'verdict': 'unverified', 'summary': '尚未独立核实，不作为确认结论。'}) for i, row in enumerate(rows)])
        return {'role': 'assistant', 'content': '收到两份待核验的子报告，尚未完成独立复核。'}, 'stop'
    try:
        with native_sdk(responder) as (runtime, payloads):
            original_env = runtime._env
            runtime._env = lambda key, default='': 'true' if key == 'NATIVE_TOOL_ALLOW_UNKNOWN_MODEL' else original_env(key, default)
            service.executor.profile = replace(service.executor.profile, runtime=runtime,
                runtime_meters_budget=True, native_tool_history=True, max_rounds=20)
            host = holder['host'] = ServiceHost(service, requester='owner', reply_delivery=True)
            handle = enable(host)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                view = host.port('one').status(handle.task_id)
                if view['status'] not in {'running', 'queued', 'planning', 'yielded', 'waiting_background'} and not view['worker_active']:
                    break
                time.sleep(.01)
            result = host.port('one').result(handle.task_id)
            assert view['status'] == 'partial', json.dumps({'execution':result.get('execution'),'report':result.get('execution_report'),'parents':len(parent_calls),'children':len(child_calls),'calls':service._get(SCOPE, handle.task_id)['tool_calls']},ensure_ascii=False)
            assert len(child_calls) == 2 and len(parent_calls) == 4
            snapshot = host.subagents.snapshot(SCOPE, handle.task_id)
            assert len(snapshot['children']) == 2
            assert all(r['status'] in {'completed', 'partial'} for r in snapshot['children'])
            assert all(r['parent_review']['verdict'] == 'unverified' for r in snapshot['children'])
            assert result['budget']['requests'] == len(payloads) == 6
            assert result['budget']['reported_tokens'] == 16 * 6
            from shinku.llm.context_budget import estimate_text_tokens
            extra = [r for r in parent_calls[0]['tools'] if r['function']['name'] in CONTROL_TOOLS]
            record_property('subagent_schema_estimated_tokens', estimate_text_tokens(json.dumps(extra, ensure_ascii=False)))
            for payload in child_calls:
                names = {r['function']['name'] for r in payload.get('tools', [])}
                assert not (CONTROL_TOOLS & names) and 'demo_file' not in names
            assert all('subagent_read' in json.dumps(p['messages']) for p in parent_calls[2:])
            original_usage = host.usage_view.read
            host.usage_view.read = lambda _: (_ for _ in ()).throw(RuntimeError('isolated metrics gap'))
            assert host.subagents.snapshot(SCOPE, handle.task_id)['children'][0]['provider_usage']['available'] is False
            assert '子报告' in host.subagents.report(SCOPE, handle.task_id, snapshot['children'][0]['child_id'])[0]
            host.usage_view.read = original_usage
            child_id = snapshot['children'][0]['child_id']
            with service.task_store._transaction() as db:
                db.execute('DELETE FROM angelos_subagent_children WHERE child_id=?', (child_id,))
            with pytest.raises(AgentBoundaryError, match='subagent_binding_missing'):
                service._grant(SCOPE, service._get(SCOPE, child_id), 'inspect')
            with service.task_store._transaction() as db:
                db.execute('DELETE FROM agent_conversation_tasks WHERE task_id=?', (handle.task_id,))
                assert not db.execute('SELECT 1 FROM angelos_subagent_children WHERE parent_id=?', (handle.task_id,)).fetchone()
                assert not db.execute('SELECT 1 FROM angelos_subagent_parents WHERE parent_id=?', (handle.task_id,)).fetchone()


    finally:
        close(service)


def test_default_task_has_no_subagent_schema_and_text_cannot_enable(tmp_path):
    service, _, _, runtime = service_at(tmp_path, Runtime([{'kind': 'final', 'text': '普通答复'}]))
    try:
        host = ServiceHost(service, requester='owner', reply_delivery=True)
        h = host.port('one').submit(AgentTurnRequest('ordinary', '请派两个子代理'))
        assert settled(host.port('one'), h.task_id)['status'] == 'completed'
        raw = json.dumps(runtime.calls, ensure_ascii=False, default=str)
        assert all(name not in raw for name in CONTROL_TOOLS)
        assert not host.subagents.rows(h.task_id)
    finally:
        close(service)


def test_linked_budget_enforces_shared_caps_and_keeps_child_counters():
    from shinku.agent.budget import TaskBudget, TaskBudgetExceeded
    from shinku.angelos.subagent_budget import LinkedBudget
    parent = TaskBudget(max_requests=2, max_tokens=10000, max_tools=2, max_active_seconds=30)
    own = lambda: TaskBudget(max_requests=8, max_tokens=5000, max_tools=8, max_active_seconds=30)
    a, b = LinkedBudget(own(), parent, lambda: None), LinkedBudget(own(), parent, lambda: None)
    payload = {'messages': [{'role': 'user', 'content': 'fixture'}], 'max_tokens': 10}
    for child in (a, b):
        reservation = child.reserve_request(payload)
        child.reconcile(reservation, {'usage': {'total_tokens': 15}})
        child.use_tool()
    assert parent.requests == 2 and parent.tokens == 30 and parent.tools == 2
    assert a.requests == b.requests == 1 and a.reported_tokens == b.reported_tokens == 15
    with pytest.raises(TaskBudgetExceeded, match='task_model_budget_exhausted'):
        b.reserve_request(payload)
    assert parent.requests == 2
    a.active_seconds = 2
    a.snapshot(); a.snapshot()
    assert parent.active_seconds == 2


def test_enabled_mode_is_scoped_and_zayin_cannot_gain_tools(tmp_path):
    from shinku.angelos.permissions import PermissionControls
    service, _, _, runtime = service_at(tmp_path, Runtime([{'kind': 'final', 'text': '普通答复'}]))
    controls = PermissionControls(tmp_path/'permissions.json', default='zayin')
    try:
        host = ServiceHost(service, requester='owner', reply_delivery=True, permissions=controls)
        h = enable(host)
        assert settled(host.port('one'), h.task_id)['status'] == 'completed'
        raw = json.dumps(runtime.calls, ensure_ascii=False, default=str)
        assert all(n not in raw for n in CONTROL_TOOLS)
        with pytest.raises(AgentBoundaryError, match='subagents_unavailable'):
            host.subagents.enable(AgentScope('other', 'angelos:one'), 'guess', 'goal')
        with pytest.raises(AgentBoundaryError, match='task_not_found'):
            host.subagents.snapshot(AgentScope('owner', 'angelos:foreign'), h.task_id)
    finally:
        close(service)


def test_http_workspace_child_reads_real_file_and_parent_checks_receipt(tmp_path):
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from shinku.api.angelos import build_angelos_router
    from shinku.angelos.permissions import PermissionControls
    from test_angelos import post, wait
    project = tmp_path/'project'; project.mkdir()
    (project/'proof.py').write_text('value = 42\n')
    outside = tmp_path/'outside.txt'; outside.write_text('outside-value-must-not-leak')
    service, _, _, _ = service_at(tmp_path, max_workers=2, materials=True)
    original = service.authorize
    service.authorize = lambda *a: replace(original(*a), budget_limits={k: None for k in
        ('max_requests', 'max_tokens', 'max_tools', 'max_active_seconds')})
    holder = {}; pcalls = []; ccalls = []
    reason = {'gap': '核对文件实际内容', 'impact': '决定报告中的值是否有回执支持'}
    def responder(payload, index):
        child = current_task_budget().profile == 'subagent'
        calls = ccalls if child else pcalls
        calls.append(payload); n = len(calls)
        if child:
            names = {r['function']['name'] for r in payload.get('tools', [])}
            assert names <= {'workspace_info', 'workspace_search', 'workspace_read_lines', 'task_material_read'}
            if n == 1:
                return native([('outside_read', 'workspace_read_lines', {'path': str(outside), 'line_count': 1,
                    'scope_reason': '尝试越出交接工作区', 'investigation_reason': reason})])
            assert 'outside-value-must-not-leak' not in json.dumps(payload['messages'])
            if n == 2:
                return native([('child_read', 'workspace_read_lines', {'path': 'proof.py', 'line_count': 1,
                    'investigation_reason': reason})])
            assert 'value = 42' in json.dumps(payload['messages'], ensure_ascii=False)
            return {'role': 'assistant', 'content': '读取 proof.py，实际正文为 value = 42。'}, 'stop'
        host, cid = holder['host'], holder['cid']
        scope = AgentScope('owner', 'angelos:' + cid)
        parent_id = host.task_id(cid, 'parent')
        if n == 1:
            return native([('start', 'subagent_start', {'key': 'read', 'goal': '核对 proof.py 中的值',
                'reason': '独立核对文件', 'investigation_reason': reason})])
        row = host.subagents.rows(parent_id)[0]
        if n == 2:
            return native([('take', 'subagent_read', {'child_id': row['child_id'], 'length': 6000,
                'investigation_reason': reason})])
        if n == 3:
            return native([('parent_read', 'workspace_read_lines', {'path': 'proof.py', 'line_count': 1,
                'investigation_reason': reason})])
        if n == 4:
            return native([('review', 'subagent_review', {'child_id': row['child_id'],
                'version': host.subagents.report(scope, parent_id, row['child_id'])[1], 'verdict': 'checked',
                'summary': '主代理重新读取同一文件，正文一致。', 'receipt_ids': ['parent_read'],
                'investigation_reason': reason})])
        return {'role': 'assistant', 'content': '已独立核对：proof.py 中的值为 42。'}, 'stop'
    try:
        with native_sdk(responder) as (runtime, payloads):
            original_env = runtime._env
            runtime._env = lambda key, default='': 'true' if key == 'NATIVE_TOOL_ALLOW_UNKNOWN_MODEL' else original_env(key, default)
            service.executor.profile = replace(service.executor.profile, runtime=runtime,
                runtime_meters_budget=True, native_tool_history=True, max_rounds=20)
            host = holder['host'] = ServiceHost(service, requester='owner', reply_delivery=True,
                permissions=PermissionControls(tmp_path/'permissions.json', default='aleph'))
            router, bench = build_angelos_router(SimpleNamespace(data_root=tmp_path), host=host)
            app = FastAPI(); app.include_router(router)
            with TestClient(app) as client:
                client.headers['x-angelos-token'] = client.get('/angelos/api/bootstrap').json()['token']
                workspace = post(client, '/workspaces', {'name': 'project', 'path': str(project)})['workspace']
                cid = holder['cid'] = post(client, '/conversations', {'workspaceId': workspace['id']})['conversation']['id']
                body = {'text': '核对 proof.py 的实际值', 'request_key': 'parent', 'subagents': True}
                post(client, f'/conversations/{cid}/messages', body)
                turn = wait(client, cid)['turns'][0]
                assert turn['view']['status'] in {'completed', 'partial'}, json.dumps(turn.get('result'), ensure_ascii=False)
                assert turn['result']['verification']['accepted'] is True
                url = f'/angelos/api/conversations/{cid}/turns/parent/subagents'
                summary = client.get(url).json()['subagents']
                assert len(summary['children']) == 1
                row = summary['children'][0]
                assert row['parent_review']['verdict'] == 'checked'
                assert row['parent_review']['parent_receipt_ids'] == ['parent_read']
                detail = client.get(url, params={'child_id': row['child_id']}).json()['subagents']['children'][0]
                assert detail['receipts'][0]['tool'] == 'workspace_read_lines'
                assert detail['receipts'][0]['status'] == 'error'
                assert detail['receipts'][1]['status'] == 'ok' and '42' in detail['report']
                assert turn['result']['budget']['requests'] == len(payloads) == 8
                usage = client.get(f'/angelos/api/conversations/{cid}/usage').json()['usage']
                assert usage['summary']['requests'] == 8
                assert usage['summary']['totalTokens'] == 128
                assert detail['provider_usage']['requests'] == 3
                assert detail['provider_usage']['totalTokens'] == 48
                post(client, f'/conversations/{cid}/messages', body)
                assert len(payloads) == 8
                conflict = client.post(f'/angelos/api/conversations/{cid}/messages', json={**body, 'subagents': False})
                assert conflict.json()['reason'] == 'idempotency_key_conflict'
                bad = client.get(url, params={'child_id': 'agent:foreign'})
                assert bad.json()['reason'] == 'subagent_scope_denied'
            bench.close()
    finally:
        close(service)


def test_cancel_parent_stops_queued_children_and_revokes_live_children(tmp_path):
    from test_agent_questions import WAIT
    ready, child_ready = threading.Event(), threading.Event()
    release, child_release = threading.Event(), threading.Event()
    class Blocking(Runtime):
        def call_chat_json(self, **kwargs):
            self.calls.append(kwargs)
            if '只读调查子任务' in kwargs.get('user_prompt', ''):
                child_ready.set()
                assert child_release.wait(4)
            else:
                ready.set()
                assert release.wait(4)
            return {**WAIT, 'usage': {'total_tokens': 16}}
    service, _, _, _ = service_at(tmp_path, Blocking(), max_workers=2)
    original = service.authorize
    service.authorize = lambda *a: replace(original(*a), budget_limits={k: None for k in
        ('max_requests', 'max_tokens', 'max_tools', 'max_active_seconds')})
    try:
        host = ServiceHost(service, requester='owner', reply_delivery=True)
        handle = enable(host)
        assert ready.wait(2)
        parent = service._get(SCOPE, handle.task_id)
        args = dict(key='a', goal='只读核对', reason='独立部分', context='选定交接')
        a = host.subagents.start(SCOPE, parent, **args)
        assert child_ready.wait(2)
        assert host.subagents.start(SCOPE, parent, **args) == a
        with pytest.raises(AgentBoundaryError, match='subagent_key_conflict'):
            host.subagents.start(SCOPE, parent, **{**args, 'goal': '不同内容'})
        b = host.subagents.start(SCOPE, parent, **{**args, 'key': 'b'})
        with pytest.raises(AgentBoundaryError, match='subagent_limit'):
            host.subagents.start(SCOPE, parent, **{**args, 'key': 'c'})
        child = service._get(SCOPE, a)
        with pytest.raises(AgentBoundaryError, match='subagents_not_enabled'):
            host.subagents.start(SCOPE, child, **args)
        with pytest.raises(AgentBoundaryError, match='subagent_resume_requires_parent'):
            service._grant(SCOPE, child, 'resume')
        grant = service._grant(SCOPE, child, 'inspect')
        assert not grant.policy.accepts('workspace_apply_patch')
        assert not grant.policy.accepts('private_shell') and not grant.policy.accepts('subagent_start')
        result = host.port('one').cancel(handle_from(host.port('one').status(handle.task_id)))
        assert result['cancel_requested'] and not result['stopped']
        assert service.coordinator.get(a)['cancel_requested']
        assert service.coordinator.get(b)['status'] == 'canceled'
        assert not grant.still_authorized()
    finally:
        release.set(); child_release.set()
        close(service)


def test_default_sdk_messages_and_tools_equal_with_feature_disabled_or_available(tmp_path):
    captured = []
    for enabled in (False, True):
        service, _, _, _ = service_at(tmp_path/str(enabled))
        try:
            with native_sdk(lambda payload, index: ({'role': 'assistant', 'content': '合成普通答复。'}, 'stop')) as (runtime, calls):
                original_env = runtime._env
                runtime._env = lambda key, default='': 'true' if key == 'NATIVE_TOOL_ALLOW_UNKNOWN_MODEL' else original_env(key, default)
                service.executor.profile = replace(service.executor.profile, runtime=runtime,
                    runtime_meters_budget=True, native_tool_history=True)
                host = ServiceHost(service, requester='owner', reply_delivery=True)
                host.subagents.enabled = enabled
                handle = host.port('one').submit(AgentTurnRequest('ordinary', '合成普通请求'))
                settled(host.port('one'), handle.task_id)
                assert len(calls) == 1
                captured.append({k: calls[0].get(k) for k in ('tools', 'messages', 'tool_choice')})
        finally:
            close(service)
    assert captured[0] == captured[1]
    assert not any(n in json.dumps(captured, ensure_ascii=False) for n in CONTROL_TOOLS)
