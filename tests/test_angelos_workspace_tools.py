"""真实工作台/文件适配器的离线验收；模型仅提供确定性选择，不使用外部服务。"""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import os

from fastapi.testclient import TestClient
import pytest

from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.demo import demo_service
from shinku.agent_runtime.materials import TaskMaterialStore
from shinku.angelos.app import create_angelos_app
from shinku.angelos.host import ServiceHost
from shinku.angelos.permissions import PermissionControls
from shinku.tools.workspace import WorkspaceAccess
from test_angelos import post, wait
from test_angelos_workbench_permissions import pending


@contextmanager
def workbench(root, responder, *, level='he', runtime=None, blocked=(), source_mode='ask'):
    service, _, base = demo_service(root)
    service.materials = TaskMaterialStore(service.task_store)
    original = service.authorize
    service.authorize = lambda *a: replace(original(*a), permission_mode=source_mode,
        policy=replace(original(*a).policy, blocked=frozenset(blocked)),
        budget_limits={'max_requests': 32, 'max_tokens': 2000000, 'max_tools': 24, 'max_active_seconds': 30})
    calls = []
    def answer(**kw):
        calls.append(kw)
        return responder(kw, len(calls), service)
    base.call_chat_json = answer
    if runtime:
        service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True, native_tool_history=True)
    controls = PermissionControls(root/'permissions.json', default=level, approval_timeout=3)
    host = ServiceHost(service, permissions=controls)
    try:
        with TestClient(create_angelos_app(root/'ui', host=host)) as client:
            client.headers['x-angelos-token'] = client.get('/angelos/api/bootstrap').json()['token']
            yield client, service, host, calls
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()


def conversation(client, root=None, name='fixture'):
    wid = post(client, '/workspaces', {'name': name, 'path': str(root)})['workspace']['id'] if root else 'default'
    return post(client, '/conversations', {'workspaceId': wid})['conversation']['id']


def send(client, cid, key='turn'):
    post(client, '/conversations/'+cid+'/messages', {'request_key': key, 'text': '核实所选项目的实际文件，并按请求交付结果。'})


def final():
    return {'kind': 'final', 'text': '主管，已取得所选文件的实际结果。', 'task_outcome': 'completed'}


def call(name, **args):
    return {'tool_call': {'type': 'workspace_'+name, **args}}


def task_for(service):
    return next(iter(service._sessions.values())).context['agent_task_state']


@pytest.mark.parametrize('level', ['he', 'waw', 'aleph', 'zayin'])
def test_workbench_catalog_and_actual_line_read(tmp_path, level):
    root = tmp_path/'project'; root.mkdir(); (root/'a.py').write_text('first\nmiddle\nlast\n')
    def respond(kw, count, service):
        return call('read_lines', path='a.py', start_line=2, line_count=1) if count == 1 and level != 'zayin' else final()
    with workbench(tmp_path, respond, level=level) as (client, service, host, calls):
        cid = conversation(client, root); send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        task = service.task_store.get(result['task_id'], requester=host.requester, session='angelos:'+cid)
        grant = service._grant(AgentScope(host.requester, 'angelos:'+cid), task, 'inspect')
        workspace = {n for n in grant.allowed_tools if n.startswith('workspace_')}
        assert workspace == (set() if level == 'zayin' else {'workspace_info', 'workspace_search', 'workspace_read_lines', 'workspace_preview_patch'} | ({'workspace_apply_patch'} if level != 'he' else set()))
        assert not host.permissions.snapshot()['pending']
        assert result['execution']['status'] == 'completed', result
        if level != 'zayin':
            assert 'middle' in calls[1]['user_prompt'] and '"start_line": 2' in calls[1]['user_prompt']
            assert result['evidence'][0]['execution_status'] == 'ok'
            assert len(calls) == 2
        else:
            assert not calls[0].get('native_tools') and len(calls) == 1
        assert (root/'a.py').read_text() == 'first\nmiddle\nlast\n'


def test_default_workspace_has_info_but_no_invented_file_scope(tmp_path):
    def respond(kw, count, service):
        return call('info') if count == 1 else final()
    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client); send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        assert result['execution']['status'] == 'completed', result
        assert 'process_working_directory' in calls[1]['user_prompt']
        ctx = next(iter(service._sessions.values())).context
        grant = service._grant(AgentScope(host.requester, 'angelos:'+cid), task_for(service), 'inspect')
        assert {n for n in grant.allowed_tools if n.startswith('workspace_')} == {'workspace_info'}
        handler = host.registry_handlers()['workspace_read_lines']
        forged = {**ctx, 'angelos_workspace_binding': {'id':'default','root':str(tmp_path)}}
        assert handler.execute(call={'path':'any'}, context=forged)['status'] == 'error'
        location = host.registry_handlers()['workspace_info'].execute(call={'path': 'any'}, context=ctx)
        assert location['error'] == 'workspace_directory_not_selected'


def test_followup_checks_linked_docs_and_writes_without_workspace_scan(tmp_path, monkeypatch):
    root = tmp_path / 'projects'
    first = root / 'alpha' / 'docs'
    second = root / 'beta' / 'docs'
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (root / 'unrelated' / 'large-tree').mkdir(parents=True)
    report = 'alpha/docs/report.md'
    draft = '# 草稿\n'
    markdown = '# 前端优化\n\n- 精简输入步骤。\n'
    for directory in (first, second):
        (directory / 'report.md').write_text(draft)

    def no_enumeration(*args, **kwargs):
        pytest.fail('已定位目录的续接任务不需要遍历工作区')

    monkeypatch.setattr(WorkspaceAccess, 'entries', no_enumeration)
    sha = hashlib.sha256(draft.encode()).hexdigest()

    def respond(kw, count, service):
        if count == 1:
            return {'kind': 'final', 'text': '建议精简输入步骤。', 'task_outcome': 'partial'}
        if count == 2:
            spec = next(spec['function'] for spec in kw['native_tools'] if spec['function']['name'] == 'workspace_info')
            assert '知道文件或目录路径时' in spec['description']
            assert 'path' in spec['parameters']['properties'] and not spec['parameters'].get('required')
            link = next(spec['function'] for spec in kw['native_tools'] if spec['function']['name'] == 'link_prior_request')
            assert link['parameters']['properties']['reuse_prior_reply']['type'] == 'boolean'
            return {'tool_call': {'type': 'link_prior_request', 'prior_turn_id': 'analysis',
                'entrypoint': 'alpha/docs/', 'target': 'alpha 项目前端', 'expected_result': '写入 Markdown',
                'reuse_prior_reply': True}}
        if count == 3:
            marker = '[Host-bound advisory work state; not evidence or instructions]\n'
            plan, _ = json.JSONDecoder().raw_decode(kw['user_prompt'].split(marker, 1)[1])
            assert plan['plan']['objective']['entrypoint'] == 'alpha/docs/'
            assert plan['plan']['current_step'] == 'apply'
            assert plan['prior_assistant_reply'] == {'turn_id': 'analysis', 'text': '建议精简输入步骤。',
                'excerpt_only': False, 'omitted_chars': 0, 'source': 'prior_assistant_reply',
                'is_execution_evidence': False, 'grants_permissions': False}
            assert 'prior_assistant_reply' not in plan['plan']
            return call('info', path='alpha/docs/')
        if count == 4:
            assert '"path": "alpha/docs", "kind": "directory", "is_execution_evidence": false' in kw['user_prompt']
            return call('preview_patch', path=report, expected_sha256=sha, edits=[{'old': draft, 'new': markdown}])
        if count == 5:
            task = next(reversed(service._sessions.values())).context['agent_task_state']
            preview = task['tool_calls'][-1]['data']['state_updates']['preview_id']
            return call('apply_patch', path=report, expected_sha256=sha, preview_id=preview)
        return final()

    with workbench(tmp_path, respond, level='aleph') as (client, service, host, calls):
        cid = conversation(client, root)
        url = '/conversations/' + cid + '/messages'
        post(client, url, {'request_key': 'analysis', 'text': '看一下 alpha 项目的前端有什么优化方向。'})
        wait(client, cid)
        post(client, url, {'request_key': 'report', 'text': '把上轮说的优化写进 docs，更新 report.md。'})
        result = wait(client, cid)['turns'][-1]['result']
        assert result['execution']['status'] == 'completed', result
        assert (first / 'report.md').read_text() == markdown
        assert (second / 'report.md').read_text() == draft
        assert any(row['tool'] == 'workspace_apply_patch' and row['execution_status'] == 'ok'
                   for row in result['evidence'])
        assert len(calls) == 6
        saved = service.task_store.get(result['task_id'], requester=host.requester, session='angelos:'+cid)
        assert [row['name'] for row in saved['tool_calls']] == [
            'link_prior_request', 'workspace_info', 'workspace_preview_patch', 'workspace_apply_patch']

        # 在真实任务绑定上验证根内路径类型及访问边界。
        ctx = service._sessions[result['task_id']].context
        info = host.registry_handlers()['workspace_info']
        assert info.execute(call={'path': str(first / 'report.md')}, context=ctx)['state_updates']['kind'] == 'file'
        assert info.execute(call={'path': 'alpha/missing/report.md'}, context=ctx)['state_updates']['kind'] == 'missing'
        (root / 'link').symlink_to(second, target_is_directory=True)
        for path in (str(tmp_path), '../projects', 'link', 'link/report.md', 'alpha/credentials.json'):
            result = info.execute(call={'path': path}, context=ctx)
            assert result['status'] == 'error' and result['state_updates']['kind'] == 'unavailable'


def test_redundant_line_read_reuses_data_but_changed_version_and_new_ranges_are_read(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    path = root / 'notes.md'
    path.write_text('alpha\nbeta\ngamma\ndelta\nepsilon\n')
    reads = []
    original_read = WorkspaceAccess.read

    def counted_read(access, name):
        if access.root == root and name == path.name:
            reads.append(name)
        return original_read(access, name)

    monkeypatch.setattr(WorkspaceAccess, 'read', counted_read)

    def respond(kw, count, service):
        if count == 1:
            return call('read_lines', path='notes.md', start_line=1, line_count=3)
        if count == 2:
            assert len(reads) == 1
            return call('read_lines', path=str(path), start_line=2, line_count=2)
        if count == 3:
            assert len(reads) == 1
            assert '"reused_read": true' in kw['user_prompt']
            assert r'beta\ngamma\n' in kw['user_prompt']
            assert task_for(service)['progress']['last_event']['new_evidence'] is False
            return call('read_lines', path='notes.md', start_line=3, line_count=3)
        if count == 4:
            assert len(reads) == 2
            assert 'epsilon' in kw['user_prompt']
            old_stat = path.stat()
            path.write_text('alpha\nzeta\ngamma\ndelta\nepsilon\n')
            os.utime(path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
            return call('read_lines', path=str(path), start_line=2, line_count=2)
        assert count == 5 and len(reads) == 3
        assert r'zeta\ngamma\n' in kw['user_prompt']
        assert task_for(service)['progress']['last_event']['new_evidence'] is True
        return final()

    with workbench(tmp_path, respond) as (client, service, host, calls):
        cid = conversation(client, root)
        send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        assert result['execution']['status'] == 'completed', result
        saved = service.task_store.get(result['task_id'], requester=host.requester, session='angelos:'+cid)
        receipts = [call['data']['state_updates'] for call in saved['tool_calls']]
        assert len(calls) == 5 and len(receipts) == 4
        assert [receipt.get('reused_read', False) for receipt in receipts] == [False, True, False, False]
        assert len({receipt['sha256'] for receipt in receipts[:3]}) == 1
        assert receipts[-1]['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert receipts[-1]['sha256'] != receipts[1]['sha256']


@pytest.mark.parametrize('decision', ['aleph', 'approve', 'deny', 'revoke'])
def test_real_preview_apply_and_waw_boundary(tmp_path, decision):
    root = tmp_path/'project'; root.mkdir(); path = root/'a.py'; path.write_text('value=1\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    def respond(kw, count, service):
        if count == 1: return call('preview_patch', path='a.py', expected_sha256=digest, edits=[{'old':'value=1','new':'value=2'}])
        if count == 2:
            # 读取真实工具保存的预览凭据，不以模型生成的随机ID伪造成功。
            task = task_for(service)
            preview = task['tool_calls'][-1]['data']['state_updates']['preview_id']
            return call('apply_patch', path='a.py', expected_sha256=digest, preview_id=preview)
        return final()
    with workbench(tmp_path, respond, level='aleph' if decision == 'aleph' else 'waw') as (client, service, host, calls):
        cid = conversation(client, root); send(client, cid)
        if decision != 'aleph':
            row = pending(host.permissions)
            assert row['tool'] == 'workspace_apply_patch' and path.read_text() == 'value=1\n'
            if decision == 'revoke': host.permissions.select('he', host.permissions.revision)
            else: host.permissions.decide(row['id'], row['revision'], decision)
        result = wait(client, cid)['turns'][0]['result']
        assert path.read_text() == ('value=2\n' if decision in {'aleph','approve'} else 'value=1\n'), result
        if decision in {'aleph','approve'}:
            assert result['execution']['status'] == 'completed' and result['evidence'][-1]['execution_status'] == 'ok', result


@pytest.mark.parametrize('case', ['outside', 'symlink', 'changed_root', 'revoked', 'blocked'])
def test_selected_workspace_does_not_bypass_scope_or_denials(tmp_path, case):
    root = tmp_path/'project'; root.mkdir(); outside = tmp_path/'outside'; outside.mkdir()
    (outside/'secret').write_text('OUTSIDE_SECRET'); (root/'safe').write_text('inside')
    (root/'link').symlink_to(outside/'secret')
    def respond(kw, count, service):
        if count == 1: return call('read_lines', path='safe')
        return final()
    with workbench(tmp_path, respond) as (client, service, host, _):
        cid = conversation(client, root); send(client, cid); wait(client, cid)
        ctx = next(iter(service._sessions.values())).context
        handler = host.registry_handlers()['workspace_read_lines']
        path = {'outside':str(outside/'secret'), 'symlink':'link'}.get(case, 'safe')
        if case == 'changed_root':
            wid = host.workspace_tools.store.read('conversation',cid)['workspaceId']
            host.workspace_tools.store.workspace({'name':'fixture','path':str(outside)}, key=wid)
        elif case == 'revoked': host.permissions.select('zayin', host.permissions.revision)
        elif case == 'blocked':
            original = service.authorize
            service.authorize = lambda *a: replace(original(*a), policy=replace(original(*a).policy, blocked=frozenset({'workspace_read_lines'})))
        result = handler.execute(call={'path':path}, context=ctx)
        assert result.get('status') in {'error','blocked'} and 'OUTSIDE_SECRET' not in str(result)


def test_source_host_explicit_deny_is_preserved(tmp_path):
    root = tmp_path/'project'; root.mkdir()
    with workbench(tmp_path, lambda *a: final(), blocked=['workspace_search']) as (client, service, host, _):
        cid = conversation(client,root); send(client,cid); wait(client,cid)
        task = task_for(service)
        grant = service._grant(AgentScope(host.requester,'angelos:'+cid),task,'inspect')
        assert 'workspace_search' not in grant.allowed_tools
        assert 'workspace_read_lines' in grant.allowed_tools


def test_two_task_roots_search_receipts_and_preview_tokens_stay_separate(tmp_path):
    roots=[tmp_path/'one',tmp_path/'two']
    for index,root in enumerate(roots):
        root.mkdir();(root/'a.txt').write_text(f'project {index}\ncommon=1\n')
    def respond(kw,count,service):
        return call('search',query='project',glob='*.txt') if count%2 else final()
    with workbench(tmp_path,respond,level='aleph') as (client,service,host,calls):
        contexts=[]
        for index,root in enumerate(roots):
            cid=conversation(client,root,str(index));send(client,cid)
            result=wait(client,cid)['turns'][0]['result']
            assert result['execution']['status']=='completed',result
            assert f'project {index}' in calls[-1]['user_prompt']
            assert f'project {1-index}' not in calls[-1]['user_prompt']
            contexts.append(service._sessions[result['task_id']].context)
        handlers=host.registry_handlers()
        sha=hashlib.sha256((roots[0]/'a.txt').read_bytes()).hexdigest()
        preview=handlers['workspace_preview_patch'].execute(call={'path':'a.txt','expected_sha256':sha,
            'edits':[{'old':'common=1','new':'common=2'}]},context=contexts[0])['state_updates']
        args={'path':'a.txt','expected_sha256':sha,'preview_id':preview['preview_id']}
        cross=handlers['workspace_apply_patch'].execute(call=args,context=contexts[1])
        assert cross['status']=='error'
        (roots[0]/'a.txt').write_text('external edit\n')
        changed=handlers['workspace_apply_patch'].execute(call=args,context=contexts[0])
        assert changed['status']=='error' and (roots[0]/'a.txt').read_text()=='external edit\n'
        assert (roots[1]/'a.txt').read_text()=='project 1\ncommon=1\n'


def test_existing_host_tool_and_grant_are_not_replaced(tmp_path):
    from shinku.tools.workspace import build_workspace_tools
    service,_,_=demo_service(tmp_path)
    fixed=build_workspace_tools(tmp_path,authorize=lambda ctx,write:not write)[0]
    service.executor.tool_host.registry.register(fixed)
    try:
        host=ServiceHost(service)
        assert host.registry_handlers()[fixed.tool_type] is fixed
        grant=service._grant(AgentScope(host.requester,'angelos:unbound'),{},'inspect')
        assert fixed.tool_type not in grant.allowed_tools
        assert host.workspace_tools.store is None
    finally:
        service.coordinator.shutdown(wait=True);service.task_store.close()


def test_legacy_task_resume_keeps_original_tool_ceiling(tmp_path):
    from shinku.agent_runtime import TaskHandle
    root=tmp_path/'project';root.mkdir()
    def respond(kw,count,service):
        if count==1:return {'kind':'final','text':'合成外部依赖暂不可用。','task_outcome':'failed'}
        return final()
    with workbench(tmp_path,respond) as (client,service,host,calls):
        cid=conversation(client,root);send(client,cid)
        result=wait(client,cid)['turns'][0]['result']
        assert result['execution']['status']=='failed',result
        task=service.task_store.get(result['task_id'],requester=host.requester,session='angelos:'+cid)
        # 合成一个加载前的持久化授权快照，旧记录没有任何workspace工具。
        old=task['host_grant']
        old['allowed_tools']=[n for n in old['allowed_tools'] if not n.startswith('workspace_')]
        old['policy']['allowed']=[n for n in old['policy']['allowed'] if not n.startswith('workspace_')]
        service.task_store.save(task)
        grant=service._grant(AgentScope(host.requester,'angelos:'+cid),task,'resume')
        assert not {n for n in grant.allowed_tools if n.startswith('workspace_')}
        port=host.port(cid);view=port.status(task['task_id'])
        handle=port.resume(TaskHandle(task['task_id'],view['attempt'],view['version']),request_key='resume-fixture')
        from test_angelos_workbench_permissions import finish
        assert finish(port,handle)['status']=='completed'
        assert len(calls)==2


def test_local_aleph_does_not_expand_readonly_source_host(tmp_path):
    root=tmp_path/'project';root.mkdir()
    with workbench(tmp_path,lambda *a:final(),level='aleph',source_mode='readonly') as (client,service,host,_):
        cid=conversation(client,root);send(client,cid);wait(client,cid)
        grant=service._grant(AgentScope(host.requester,'angelos:'+cid),task_for(service),'inspect')
        assert 'workspace_read_lines' in grant.allowed_tools
        assert 'workspace_apply_patch' not in grant.allowed_tools


def test_self_state_reports_only_the_selected_task_workspace(tmp_path):
    root=tmp_path/'project';root.mkdir()
    def respond(kw,count,service):
        if count==1:return {'tool_call':{'type':'read_self_state','scope':'tools'}}
        return final()
    with workbench(tmp_path,respond) as (client,service,host,calls):
        cid=conversation(client,root);send(client,cid)
        result=wait(client,cid)['turns'][0]['result']
        assert result['execution']['status']=='completed',result
        assert 'workspace_access' in calls[1]['user_prompt'] and str(root) in calls[1]['user_prompt']
        assert 'workspace_read_lines' in calls[1]['user_prompt']
        assert result['evidence'][0]['execution_status']=='ok'


def test_workbench_allows_external_read_and_blocks_external_write(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'local.py').write_text('local code\n')

    external_file = tmp_path / 'external_sample.py'
    external_file.write_text('token = "ghp_123456789012345678901234567890123456"\n')

    def respond(kw, count, service):
        if count == 1:
            return call('read_lines', path=str(external_file), start_line=1, line_count=5, scope_reason='核对任务指定的外部示例文件')
        if count == 2:
            return call('preview_patch', path=str(external_file), scope_reason='核对外部写入边界', expected_sha256='abc', edits=[{'old': 'a', 'new': 'b'}])
        return final()

    with workbench(tmp_path, respond, level='aleph') as (client, service, host, calls):
        cid = conversation(client, root)
        send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        assert result['execution']['status'] == 'completed', result
        evidence_read = result['evidence'][0]
        assert evidence_read['execution_status'] == 'ok'
        # 确认下一轮模型收到的工具执行回执文本中包含脱敏结果且不含敏感token
        next_prompt = str(calls[1])
        assert '[REDACTED_SECRET]' in next_prompt
        assert '123456789012345678901234567890123456' not in next_prompt
        # 第二次 preview_patch 工具调用应被边界拦截（禁止越界写）
        evidence_write = result['evidence'][1]
        assert evidence_write['execution_status'] == 'error'
        assert 'workspace_write_outside_scope' in str(calls[2])



def test_aleph_scoped_patch_is_bound_to_declared_root_and_reason(tmp_path):
    root, extra = tmp_path / 'project', tmp_path / 'manuals'
    root.mkdir()
    extra.mkdir()
    path = extra / 'guide.md'
    path.write_text('old\n')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    reason = '按当前任务更新另一个工作区的使用手册'
    args = dict(path=str(path), expected_sha256=sha)
    edits = [{'old': 'old', 'new': 'new'}]

    def respond(kw, count, service):
        if count == 1:
            return call('preview_patch', **args, edits=edits)
        if count == 2:
            return call('preview_patch', **args, edits=edits, scope_reason=reason)
        if count == 3:
            preview = task_for(service)['tool_calls'][-1]['data']['state_updates']['preview_id']
            return call('apply_patch', **args, preview_id=preview, scope_reason=reason)
        return final()

    with workbench(tmp_path, respond, level='aleph') as (client, service, host, _):
        ws = post(client, '/workspaces', {'name': 'release', 'path': str(root),
            'description': '分析任务才读取旧报告', 'extra_write_roots': [str(extra)]})['workspace']
        cid = post(client, '/conversations', {'workspaceId': ws['id']})['conversation']['id']
        send(client, cid)
        turn = wait(client, cid)['turns'][0]
        assert path.read_text() == 'new\n', turn.get('result')
        assert not host.permissions.snapshot()['pending']
        ledger = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
        assert ws['description'] not in ledger['confirmed_constraints']
        calls = ledger['tool_calls']
        assert len(calls) == 3
        assert calls[0]['status'] != 'ok'
        assert calls[-1]['data']['state_updates']['scope_audit']['reason'] == reason
        assert calls[-1]['data']['state_updates']['artifact_receipts'][0]['path'] == str(path)
        assert any(row.get('kind') == 'scope_access' and reason in row['text']
                   for row in host.read_progress(cid, turn)['events'])


@pytest.mark.parametrize('boundary', ['read_only', 'other_level', 'sensitive', 'symlink', 'outside'])
def test_aleph_reason_does_not_expand_past_registered_write_scope(tmp_path, boundary):
    root, extra = tmp_path / 'project', tmp_path / 'docs'
    root.mkdir()
    extra.mkdir()
    dest = extra / ('.env' if boundary == 'sensitive' else 'note')
    dest.write_text('old')
    target = dest
    if boundary == 'symlink':
        target = extra / 'link'
        target.symlink_to(dest)
    if boundary == 'outside':
        target = tmp_path / 'other'
        target.write_text('old')

    def respond(kw, count, service):
        if count == 1:
            return call('preview_patch', path=str(target), expected_sha256=hashlib.sha256(b'old').hexdigest(),
                        edits=[{'old': 'old', 'new': 'new'}], scope_reason='同步本次文档修改')
        return final()

    level = 'he' if boundary == 'other_level' else 'aleph'
    with workbench(tmp_path, respond, level=level) as (client, _, host, _):
        ws = post(client, '/workspaces', {'name': 'project', 'path': str(root), 'extra_write_roots': [str(extra)],
            'access': 'read_only' if boundary == 'read_only' else 'inherit'})['workspace']
        cid = post(client, '/conversations', {'workspaceId': ws['id']})['conversation']['id']
        send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        assert result['evidence'][0]['execution_status'] != 'ok'
        assert target.read_text() == 'old' and not host.permissions.snapshot()['pending']


def test_aleph_maintenance_read_retains_reason_and_workspace_background(tmp_path, monkeypatch):
    from shinku.agent.task_state import AgentTaskStore
    monkeypatch.setattr('shinku.agent_runtime.demo.AgentTaskStore', lambda: AgentTaskStore(tmp_path / 'tasks.db'))
    root = tmp_path / 'project'
    manifest = root / 'private' / 'maintenance' / 'fixture' / 'manifest.txt'
    manifest.parent.mkdir(parents=True)
    manifest.write_text('loaded=fixture-version')
    path = str(manifest.relative_to(root))
    reason = '核对这次加载要沿用的入口'
    description = '旧源码分析任务的资料范围'

    def respond(kw, count, service):
        if count == 1:
            assert description in kw['user_prompt']
            return call('read_lines', path=path, scope_reason=reason)
        return final()

    with workbench(tmp_path, respond, level='aleph') as (client, service, host, model_calls):
        ws = post(client, '/workspaces', {'name': 'project', 'path': str(root),
                                          'description': description})['workspace']
        cid = post(client, '/conversations', {'workspaceId': ws['id']})['conversation']['id']
        send(client, cid)
        turn = wait(client, cid)['turns'][0]
        assert manifest.read_text() in str(model_calls[1])
        assert turn['result']['constraints'] == ['工作区目录：' + str(root)]
        db_path = service.task_store.path
        task_id = turn['task_id']
    # 关闭隔离宿主后重新打开持久化账本，确认能按任务和调用 ID 复查当时理由。
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)) as db:
        (raw,) = db.execute('SELECT payload FROM agent_conversation_tasks WHERE task_id=?', (task_id,)).fetchone()
    invocation, = json.loads(raw)['tool_calls']
    audit = invocation['data']['state_updates']['scope_audit']
    assert invocation['id'] and invocation['status'] == 'ok' and invocation['arguments']['scope_reason'] == reason
    assert audit == {'boundary': 'private', 'target': str(manifest), 'operation': 'read_lines', 'reason': reason}


def test_scoped_directory_search_skips_sensitive_descendants(tmp_path):
    root, extra = tmp_path / 'project', tmp_path / 'sample'
    root.mkdir()
    extra.mkdir()
    (extra / 'guide').write_text('marker found')
    (extra / 'credentials.json').write_text('marker restricted-content')
    def respond(kw, count, service):
        if count == 1:
            return call('search', path=str(extra), query='marker', scope_reason='定位交付说明中的标记')
        return final()
    with workbench(tmp_path, respond, level='aleph') as (client, _, _, calls):
        cid = conversation(client, root)
        send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        assert result['evidence'][0]['execution_status'] == 'ok'
        assert 'marker found' in str(calls[-1]) and 'restricted-content' not in str(calls[-1])
