"""真实工作台、SQLite 和记账前置条件的离线验收，模型回复由本地传输夹具提供。"""
from contextlib import contextmanager
from hashlib import sha256
import json
import shutil
import subprocess
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from shinku.angelos import task_checkpoint
from shinku.angelos_cli.session import Session
from shinku.llm.runtime_types import ProviderToolProfile
from shinku.tools.invocation import ToolInvocation
from shinku.tools.workspace import WorkspaceTool
from test_angelos import post, wait
from test_angelos_workspace_tools import conversation, workbench
from test_angelos_tool_batches import native_batch, native_final
from test_agent_reply_delivery import native_sdk


@contextmanager
def checkpoint_sdk(respond, *, explain_discovery=True):
    # 收尾/配额用例的脚本模型用成批 info 定位候选文件。让它随批次提交说明，
    # 保留这些测试原有的调用次数与准入断言。调查门本身的测试传入原始模型输出。
    def scripted_model(payload, count):
        message, finish = respond(payload, count)
        for call in message.get('tool_calls', []):
            fn = call['function']
            if fn['name'] == 'workspace_info':
                args = json.loads(fn['arguments'])
                args.setdefault('investigation_reason', {
                    'gap': '还需定位本批候选文件', 'impact': '由定位结果决定后续核对哪些文件'})
                fn['arguments'] = json.dumps(args)
                break
        return message, finish

    with native_sdk(scripted_model if explain_discovery else respond) as (runtime, requests):
        # 隔离 URL 无已知供应商画像，显式启用该夹具的真实原生 schema 传输。
        runtime._tool_profile = lambda bundle: ProviderToolProfile(supports_native_tools=True, force_response_json=False)
        yield runtime, requests


def extension(ident, reference, *, missing='目标说明缺少默认模式', path='source.py'):
    # native_batch 给普通工作区工具补前缀，内部控制工具使用自己的名称。
    msg, finish = native_batch((ident, 'request_task_extension', {
        'missing': missing, 'reference': reference, 'path': path, 'start_line': 3,
        'line_count': 2, 'stop_when': '确认默认模式后更新目标文档'}))
    msg['tool_calls'][0]['function']['name'] = task_checkpoint.EXTENSION_TOOL
    return msg, finish


def latest_receipt(payload):
    return next(row['content'] for row in reversed(payload['messages']) if row['role'] == 'tool')


def assert_extension_visibility(payload, *, available):
    """逐次对照模型真收到的协议与宿主可见工具清单。"""
    name = task_checkpoint.EXTENSION_TOOL
    sent = {(item.get('function') or item)['name'] for item in payload['tools']}
    root = next(row['content'] for row in payload['messages']
                if row['role'] == 'user' and '"current_capabilities":' in row['content'])
    catalog = json.JSONDecoder().raw_decode(root.split('"current_capabilities":', 1)[1].lstrip())[0]
    assert ('workspace_read_lines' in sent and 'workspace_read_lines' in catalog['available_names'])
    assert (name in sent) is available
    assert (name in catalog['available_names']) is available
    assert name not in catalog['not_allowed_names']


def assert_client_rendering(turn, expected):
    """复用实际 CLI watch 与网页渲染入口，无需真实网络或改变已安装的客户端。"""
    progress = turn['live_progress']
    printed = []
    def observe(*args, **kwargs):
        return {'progress': progress, 'active': False, 'status': 'completed', 'stage': 'finished'}

    client = SimpleNamespace(observe=observe, notify=lambda *_a, **_k: None, say=printed.append)
    Session.watch(client, 'fixture', turn['id'])
    assert printed.count(expected) == 1

    node = shutil.which('node')
    if node:
        script = """
        const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
        const window = {};
        vm.runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), {window});
        const {turn, expected} = JSON.parse(fs.readFileSync(0, 'utf8'));
        const escape = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        const view = window.AngelosTurnView.create({state:{online:true},esc:escape,active:()=>false});
        assert(view.progressHTML(turn).includes(escape(expected)));
        """
        source = Path(__file__).resolve().parents[1] / 'frontend/angelos/turn-view.js'
        subprocess.run([node, '-e', script, str(source)], check=True, text=True, timeout=10,
                       input=json.dumps({'turn': turn, 'expected': expected}, ensure_ascii=False))


@pytest.mark.parametrize('withhold_persisted', [False, True])
def test_extension_reason_is_visible_before_exact_read_and_cannot_authorize_unrelated_work(
        tmp_path, monkeypatch, withhold_persisted):
    root = tmp_path / 'project'
    root.mkdir()
    target = root / 'target.md'
    target.write_text('draft\n')
    (root / 'source.py').write_text('one\ntwo\ndefault = 1\nfour\nlast\n')
    (root / 'other.py').write_text('other file\n')
    digest = sha256(b'draft\n').hexdigest()
    entered, release = Event(), Event()
    reads = []
    original_read = WorkspaceTool._read_lines

    def track_read(tool, args, context):
        path = args['path']
        if tool.access.root == root and path in {'source.py', 'other.py'}:
            reads.append(path)
            if reads == ['source.py', 'source.py']:
                entered.set()
                assert release.wait(7)
        return original_read(tool, args, context)

    monkeypatch.setattr(WorkspaceTool, '_read_lines', track_read)
    notices = []

    def respond(payload, count):
        if count == 1:
            assert_extension_visibility(payload, available=True)
            return native_batch(('source', 'read_lines', {'path': 'source.py', 'line_count': 2}),
                                ('other', 'info', {'path': 'other.py'}),
                                ('index-1', 'info', {'path': 'item1.md'}), ('index-2', 'info', {'path': 'item2.md'}))
        if count <= 4:
            return native_batch(*((f'index-{count}-{n}', 'info', {'path': f'item{count}-{n}.md'}) for n in range(4)))
        if count == 5:
            return native_batch(('over-limit', 'read_lines', {'path': 'source.py', 'start_line': 3, 'line_count': 2}))
        if count == 6:
            assert 'investigation_reason_required' in latest_receipt(payload)
            assert 'investigation_reason' in latest_receipt(payload)
            assert_extension_visibility(payload, available=True)
            return extension('wrong-source', 'other')
        if count == 7:
            assert 'task_extension_rejected' in latest_receipt(payload)
            return extension('accepted', 'source')
        if count == 8:
            assert '续跑说明' in latest_receipt(payload)
            return native_batch(('other-read', 'read_lines', {'path': 'other.py'}))
        if count == 9:
            assert 'task_checkpoint_required' in latest_receipt(payload)
            return native_batch(('exact', 'read_lines', {'path': 'source.py', 'start_line': 3, 'line_count': 2}))
        if withhold_persisted:
            assert '续跑理由尚未写入任务进度' in latest_receipt(payload)
            return native_final()
        if count == 10:
            assert 'default = 1' in latest_receipt(payload)
            return extension('duplicate', 'source', missing='重新表达相同交付缺口')
        if count == 11:
            assert 'task_extension_rejected' in latest_receipt(payload)
            return native_batch(('preview', 'preview_patch', {'path': 'target.md', 'expected_sha256': digest,
                'edits': [{'old': 'draft', 'new': '默认模式为 1'}]}))
        if count == 12:
            data = json.loads(latest_receipt(payload).rsplit('[host receipt]\n', 1)[1])['data']['state_updates']
            return native_batch(('apply', 'apply_patch', {'path': 'target.md', 'expected_sha256': digest,
                                                         'preview_id': data['preview_id']}))
        return native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        if withhold_persisted:
            actual = service.task_store.read_current

            def without_notice(*args, **kwargs):
                task = actual(*args, **kwargs)
                if task:
                    task['tool_calls'] = [row for row in task['tool_calls'] if row.get('id') != 'accepted']
                return task

            monkeypatch.setattr(service.task_store, 'read_current', without_notice)
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages',
             {'request_key': 'doc', 'text': '把上轮结论写进 target.md，不要读取 other.py'})
        url = f'/angelos/api/conversations/{cid}/turns/doc'
        try:
            if not withhold_persisted:
                assert entered.wait(7)
                turn = client.get(url).json()['turn']
                notices = [row for row in turn['live_progress']['updates']['rows']
                           if row.get('source') == 'host_task_checkpoint']
                assert len(notices) == 1
                notice = notices[0]['text']
                assert '目标说明缺少默认模式' in notice and 'source.py 第 3–4 行' in notice and '停止条件' in notice
                saved = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
                assert any(row['id'] == 'accepted' for row in saved['tool_calls'])
                assert [row['id'] for row in saved['inflight']] == ['exact']
        finally:
            release.set()
        result = wait(client, cid)['turns'][0]['result']
        assert result['execution']['status'] == 'completed', result['execution']
        turn = client.get(url).json()['turn']
        stored = service.task_store.get(result['task_id'], requester=host.requester, session='angelos:' + cid)
        calls = {row['id']: row for row in stored['tool_calls']}
        assert 'wrong-source' in calls and calls['wrong-source']['status'] == 'error'
        assert calls['other-read']['executed'] is False
        if withhold_persisted:
            assert reads == ['source.py'] and calls['exact']['executed'] is False
            assert target.read_text() == 'draft\n'
        else:
            assert reads == ['source.py', 'source.py'] and target.read_text() == '默认模式为 1\n'
            assert calls['duplicate']['status'] == 'error'
            assert calls['preview']['checkpoint_closeout'] and calls['apply']['checkpoint_closeout']
            assert notices[0] in turn['live_progress']['updates']['rows']
            assert_client_rendering(turn, notices[0]['text'])


def test_batch_cannot_cross_checkpoint_then_user_can_still_get_final(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    monkeypatch.setattr(task_checkpoint, 'first_limit', lambda context: 3)

    def respond(payload, count):
        if count == 1:
            assert not any('"task_checkpoint":' in row['content'] for row in payload['messages'])
            return native_batch(('first', 'info', {'path': 'a.md'}), ('second', 'info', {'path': 'b.md'}))
        if count == 2:
            assert not any('本批不要超过' in row['content']
                       for row in payload['messages'] if row['role'] == 'user')
            return native_batch(('third', 'info', {'path': 'c.md'}), ('fourth', 'info', {'path': 'd.md'}))
        assert '拆分提交' in latest_receipt(payload)
        return native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'task', 'text': '调查目前的配置。'})
        result = wait(client, cid)['turns'][0]['result']
        saved = service.task_store.get(result['task_id'], requester=host.requester, session='angelos:'+cid)
        assert [row['executed'] for row in saved['tool_calls']] == [True, True, False, False]
        assert saved['budget']['tools'] == 2 and result['execution']['status'] == 'completed'


def test_checkpoint_does_not_suggest_extension_if_host_blocks_it(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'a.py').write_text('existing\n')
    (root / 'b.py').write_text('unread\n')
    monkeypatch.setattr(task_checkpoint, 'first_limit', lambda context: 1)

    def respond(payload, count):
        assert_extension_visibility(payload, available=False)
        if count == 1:
            return native_batch(('first', 'read_lines', {'path': 'a.py'}))
        if count == 2:
            assert not any('当前任务没有额外定点读取入口' in row['content']
                       for row in payload['messages'] if row['role'] == 'user')
            return native_batch(('blocked', 'read_lines', {'path': 'b.py'}))
        receipt = latest_receipt(payload)
        assert 'task_checkpoint_required' in receipt and task_checkpoint.EXTENSION_TOOL not in receipt
        return native_final()

    with checkpoint_sdk(respond) as (runtime, requests), workbench(
            tmp_path, None, runtime=runtime, blocked=[task_checkpoint.EXTENSION_TOOL]) as (client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'task', 'text': '调查目前的配置。'})
        result = wait(client, cid)['turns'][0]['result']
        saved = service.task_store.get(result['task_id'], requester=host.requester, session='angelos:' + cid)
        assert result['execution']['status'] == 'completed' and len(requests) == 3
        assert [row['executed'] for row in saved['tool_calls']] == [True, False]


def test_cached_ranges_and_retained_material_remain_usable_at_checkpoint(tmp_path, monkeypatch):
    from test_working_context import unknown_window
    unknown_window(monkeypatch)
    root = tmp_path / 'project'
    root.mkdir()
    lines = [f'# fixture {i:03d}\n' for i in range(1, 549)]
    (root / 'reader.py').write_text(''.join(lines))
    (root / 'other.py').write_text('# initially unread\n')
    monkeypatch.setattr(task_checkpoint, 'first_limit', lambda context: 3)
    from shinku.tools.workspace import WorkspaceAccess
    original_read = WorkspaceAccess.read
    scans = []

    def observe_disk(access, path):
        if access.root == root:
            scans.append(path)
        return original_read(access, path)

    monkeypatch.setattr(WorkspaceAccess, 'read', observe_disk)
    coverage = None

    def read(ident, start, count, path='reader.py'):
        return native_batch((ident, 'read_lines', {'path': path, 'start_line': start, 'line_count': count}))

    def respond(payload, count):
        nonlocal coverage
        if count == 1:
            return read('page-1', 1, 400)
        if count == 2:
            return read('page-2', 400, 400)
        if count == 3:
            assert '"text_projection": "new_lines_only"' in latest_receipt(payload)
            assert '# fixture 401' in latest_receipt(payload) and '# fixture 400' not in latest_receipt(payload)
            from shinku.llm.context_compaction import ContextCompactor
            from shinku.llm.work_notes import WorkState, work_delta
            from test_context_compaction import Summarizer, bundle, payload as compaction_payload
            from test_working_context import native_group, working_policy
            from work_state_fixture import visible_work_state
            coverage = visible_work_state(payload['messages'])['workspace_read_coverage']
            view = coverage['files'][0]
            assert view['ranges'] == [[1, 548]] and len(view['source_pages']) == 2
            assert not coverage['text_in_index'] and '# fixture' not in json.dumps(coverage)
            # 把这次真实读取产生的导航放在摘要边界内，后续用重组仍可见的引用补读。
            base = WorkState('')
            current = WorkState.from_fields({'workspace_read_coverage': coverage})
            old = WorkState.from_fields({'status': 'old'})
            original = compaction_payload(11200)
            original['messages'].extend([{'role': 'user', 'content': work_delta(base, base, old)},
                                         {'role': 'user', 'content': work_delta(base, old, current)},
                                         *native_group(1, 'read')])
            summarizer = Summarizer()
            compactor = ContextCompactor(summarizer, aware=True, working_policy=working_policy())
            try:
                output = compactor.project(original, bundle(), 2, 'fixture')
                assert summarizer.calls and {'role': 'user', 'content': old} not in output['messages']
                coverage = visible_work_state(output['messages'])['workspace_read_coverage']
                assert coverage == current.fields()['workspace_read_coverage']
            finally:
                compactor.db.close()
            return read('reuse', 157, 250)
        if count == 4:
            assert '还剩 1 次' not in '\n'.join(row['content'] or '' for row in payload['messages'] if row['role'] == 'user')
            assert '"reused_read": true' in latest_receipt(payload)
            assert scans == ['reader.py', 'reader.py']
            return read('fresh', 1, 1, 'other.py')
        if count == 5:
            assert '已达到首段 3 次' not in '\n'.join(row['content'] or '' for row in payload['messages'] if row['role'] == 'user')
            return read('reused-after-limit', 158, 250)
        if count == 6:
            assert '"reused_read": true' in latest_receipt(payload)
            ref = coverage['files'][0]['source_pages'][0]['reference']
            message, finish = native_batch(('saved-body', 'material_read', {'reference': ref, 'length': 6000}))
            message['tool_calls'][0]['function']['name'] = 'task_material_read'
            return message, finish
        if count == 7:
            assert '# fixture 400' in latest_receipt(payload) and '# fixture 401' in latest_receipt(payload)
            return read('new-file-after-limit', 1, 1, 'not-read.py')
        assert 'task_checkpoint_required' in latest_receipt(payload)
        # 最终交付还会独立核验文件，前置计数只量读取调度。
        assert scans == ['reader.py', 'reader.py', 'other.py']
        return native_final()

    with checkpoint_sdk(respond) as (runtime, requests), workbench(
            tmp_path, None, runtime=runtime) as (client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'task', 'text': '核对项目来源。'})
        result = wait(client, cid)['turns'][0]['result']
        saved = service.task_store.get(result['task_id'], requester=host.requester, session='angelos:' + cid)
        assert result['execution']['status'] == 'completed' and len(requests) == 8
        assert saved['budget']['tools'] == 6 and task_checkpoint.tool_count(saved) == 3


@pytest.mark.parametrize(('text', 'expected'), [
    ('修改 settings.py 的默认值', 8),
    ('把已有结论写进 docs/usage.md', 16),
    ('调查服务为何失联，然后更新 docs/usage.md', 32),
])
def test_first_budget_uses_original_request(text, expected):
    task = {'requests': [{'message_id': 'original', 'text': text},
                         {'message_id': 'latest', 'text': '继续'}]}
    assert task_checkpoint.first_limit({'agent_task_state': task}) == expected


def test_old_notice_can_be_read_after_restart_but_is_not_a_valid_permit():
    context = {'agent_authority_revision': 'auth', 'agent_work_id': 'work', 'agent_work_attempt': 1,
               'angelos_workspace_binding': {'root': '/fixture'}}
    task = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 1,
            'requests': [{'message_id': 'message', 'text': '调查'}]}
    data = {'reference': 'receipt', 'read': {'path': 'source.py', 'start_line': 8, 'line_count': 4},
            'text': '公开的续跑说明', 'created': 2, 'authority': task_checkpoint._authority_id('auth'), 'input': 'message'}
    binding = {key: task[key] for key in ('task_id', 'requester', 'session')} | {
        'attempt': 1, 'work_id': 'work', 'work_attempt': 1}
    task['tool_calls'] = [{'id': 'notice', 'name': task_checkpoint.EXTENSION_TOOL, 'status': 'ok',
        'executed': True, 'execution_binding': binding, 'data': {'state_updates': {'task_extension': data}}}]
    assert task_checkpoint._pending_extension(task, context) == data
    task['execution_attempt'] = 2
    assert task_checkpoint._pending_extension(task, context) is None
    assert task_checkpoint.extension_updates(task)[0]['text'] == '公开的续跑说明'


def test_finish_allowance_cannot_convert_read_request_to_write():
    context = {'angelos_workspace_binding': {'root': '/fixture'}}
    task = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 1,
            'requests': [{'message_id': 'q', 'text': '读取 existing.md。'}]}
    read = ToolInvocation('workspace_read_lines', {'path': 'existing.md'})
    preview = ToolInvocation('workspace_preview_patch', {'path': 'existing.md'})
    assert task_checkpoint._closing_call(task, context, read)
    assert not task_checkpoint._closing_call(task, context, preview)


def test_read_reuse_exception_respects_excluded_paths(monkeypatch):
    from shinku.agent_runtime import reply_delivery

    task = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 2,
            'requests': [{'message_id': 'q', 'text': '继续核对，别读 old.py。'}]}
    task['tool_calls'] = [{'id': 'observed', 'name': 'workspace_read_lines', 'status': 'ok', 'executed': True,
        'execution_binding': {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'attempt': 1},
        'data': {'state_updates': {'path': 'old.py'}},
        'material_reference': {'reference': 'material', 'complete': True}}]
    context = {'agent_task_state': task, 'angelos_workspace_binding': {'root': '/fixture'}}
    turn = SimpleNamespace(admitted_tool_names={'workspace_read_lines', 'task_material_read'},
        handlers={'workspace_read_lines': SimpleNamespace(agent_cached_read_available=lambda *_: True)})
    monkeypatch.setattr(reply_delivery, 'delivery_turn', lambda _: turn)
    for call in (ToolInvocation('workspace_read_lines', {'path': 'old.py'}),
                 ToolInvocation('task_material_read', {'reference': 'material'})):
        assert not task_checkpoint._cached_batch(context, (call,))
    assert not task_checkpoint._cached_batch(context, (ToolInvocation('task_material_read', {'reference': []}),))


def test_anchor_accepts_prior_attempt_read_receipts_and_still_respects_exclusions():
    context = {'angelos_workspace_binding': {'root': '/fixture'}}
    binding = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'attempt': 1}
    task = {
        'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 2,
        'requests': [{'message_id': 'q', 'text': '继续核对，不要读取 blocked.py'}],
        'tool_calls': [
            {'id': 'read-1', 'name': 'workspace_read_lines', 'status': 'ok', 'executed': True,
             'execution_binding': binding,
             'data': {'state_updates': {'path': 'src/mod.py', 'start_line': 1, 'end_line': 120, 'total_lines': 300}}},
            {'id': 'info-1', 'name': 'workspace_info', 'status': 'ok', 'executed': True,
             'execution_binding': binding,
             'data': {'state_updates': {'path': 'src/info_only.py', 'kind': 'file'}}},
            {'id': 'read-blocked', 'name': 'workspace_read_lines', 'status': 'ok', 'executed': True,
             'execution_binding': binding,
             'data': {'state_updates': {'path': 'blocked.py', 'start_line': 1, 'end_line': 10, 'total_lines': 50}}},
            {'id': 'foreign-read', 'name': 'workspace_read_lines', 'status': 'ok', 'executed': True,
             'execution_binding': {**binding, 'task_id': 'other-task'},
             'data': {'state_updates': {'path': 'src/mod.py', 'start_line': 1, 'end_line': 120, 'total_lines': 300}}},
        ],
    }
    assert task_checkpoint._anchor(task, context, 'read-1', {'path': 'src/mod.py', 'start_line': 121, 'line_count': 80})
    assert task_checkpoint._anchor(task, context, 'info-1', {'path': 'src/info_only.py', 'start_line': 1, 'line_count': 40})
    assert not task_checkpoint._anchor(task, context, 'read-blocked', {'path': 'blocked.py', 'start_line': 11, 'line_count': 10})
    assert not task_checkpoint._anchor(task, context, 'foreign-read', {'path': 'src/mod.py', 'start_line': 121, 'line_count': 80})


def test_cached_batch_allows_completed_task_materials_from_non_read_tools(monkeypatch):
    from shinku.agent_runtime import reply_delivery

    binding = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'attempt': 1}
    task = {
        'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 2,
        'requests': [{'message_id': 'q', 'text': '继续核对，别读 old.py。'}],
        'tool_calls': [
            {'id': 'shell-fail', 'name': 'private_shell', 'status': 'error', 'executed': True,
             'execution_binding': binding, 'data': {'state_updates': {'returncode': 1}},
             'material_reference': {'reference': 'tm:shell-fail', 'complete': True}},
            {'id': 'search-ok', 'name': 'workspace_search', 'status': 'ok', 'executed': True,
             'execution_binding': binding, 'data': {'state_updates': {'total_matches': 12}},
             'material_reference': {'reference': 'tm:search-1', 'complete': True}},
            {'id': 'not-executed', 'name': 'private_shell', 'status': 'error', 'executed': False,
             'execution_binding': binding, 'data': {'state_updates': {}},
             'material_reference': {'reference': 'tm:unexecuted', 'complete': True}},
            {'id': 'foreign', 'name': 'private_shell', 'status': 'ok', 'executed': True,
             'execution_binding': {**binding, 'task_id': 'other-task'}, 'data': {'state_updates': {}},
             'material_reference': {'reference': 'tm:foreign', 'complete': True}},
            {'id': 'read-excluded', 'name': 'workspace_read_lines', 'status': 'ok', 'executed': True,
             'execution_binding': binding, 'data': {'state_updates': {'path': 'old.py'}},
             'material_reference': {'reference': 'tm:excluded', 'complete': True}},
        ],
    }
    context = {'agent_task_state': task, 'angelos_workspace_binding': {'root': '/fixture'}}
    turn = SimpleNamespace(
        admitted_tool_names={'workspace_read_lines', 'task_material_read'},
        handlers={'workspace_read_lines': SimpleNamespace(agent_cached_read_available=lambda *_: True)},
    )
    monkeypatch.setattr(reply_delivery, 'delivery_turn', lambda _: turn)

    shell_read = ToolInvocation('task_material_read', {'reference': 'tm:shell-fail'})
    search_read = ToolInvocation('task_material_read', {'reference': 'tm:search-1'})
    cached_file_read = ToolInvocation('workspace_read_lines', {'path': 'ok.py'})
    assert task_checkpoint._cached_batch(context, (shell_read,))
    assert task_checkpoint._cached_batch(context, (shell_read, search_read, cached_file_read))
    # 即使未开放 workspace_read_lines，纯 task_material_read 仍可读取本任务已完成工具产出的材料。
    material_only_turn = SimpleNamespace(admitted_tool_names={'task_material_read'}, handlers={})
    monkeypatch.setattr(reply_delivery, 'delivery_turn', lambda _: material_only_turn)
    assert task_checkpoint._cached_batch(context, (shell_read,))
    monkeypatch.setattr(reply_delivery, 'delivery_turn', lambda _: turn)

    for bad_ref in ('tm:unexecuted', 'tm:foreign', 'tm:excluded', 'tm:unknown'):
        bad_call = ToolInvocation('task_material_read', {'reference': bad_ref})
        assert not task_checkpoint._cached_batch(context, (bad_call,))
        assert not task_checkpoint._cached_batch(context, (shell_read, bad_call))


def test_anchor_supports_workspace_search_and_non_adjacent_line_jumps():
    """单元测试验证 P1-5：workspace_search 命中路径锚定与已读文件非相邻未覆盖行段跳读。"""
    context = {'angelos_workspace_binding': {'root': '/fixture'}}
    binding = {'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'attempt': 1}
    task = {
        'task_id': 'task', 'requester': 'who', 'session': 'angelos:topic', 'execution_attempt': 2,
        'requests': [{'message_id': 'q', 'text': '继续核对源码，不要读取 blocked.py'}],
        'tool_calls': [
            {'id': 'search-summary', 'name': 'workspace_search', 'status': 'ok', 'executed': True,
             'execution_binding': binding,
             'data': {'state_updates': {'matched_paths': ['src/hit.py', 'blocked.py']}}},
            {'id': 'search-raw', 'name': 'workspace_search', 'status': 'ok', 'executed': True,
             'execution_binding': binding,
             'data': {'state_updates': {'matches': [
                 {'path': 'src/pkg', 'kind': 'directory'},
                 {'path': 'src/raw_hit.py', 'kind': 'file'},
             ]}}},
            {'id': 'read-head', 'name': 'workspace_read_lines', 'status': 'ok', 'executed': True,
             'execution_binding': binding,
             'data': {'state_updates': {'path': 'src/long.py', 'start_line': 1, 'end_line': 100, 'total_lines': 300}}},
            {'id': 'read-mid', 'name': 'workspace_read_lines', 'status': 'ok', 'executed': True,
             'execution_binding': binding,
             'data': {'state_updates': {'path': 'src/long.py', 'start_line': 120, 'end_line': 180, 'total_lines': 300}}},
            {'id': 'read-full', 'name': 'workspace_read_lines', 'status': 'ok', 'executed': True,
             'execution_binding': binding,
             'data': {'state_updates': {'path': 'src/small.py', 'start_line': 1, 'end_line': 20, 'total_lines': 20,
                                        'read_complete': True}}},
        ],
    }
    # workspace_search 命中文件可作为锚点；目录项、未命中文件与用户排除路径仍被拒绝。
    assert task_checkpoint._anchor(task, context, 'search-summary', {'path': 'src/hit.py', 'start_line': 1, 'line_count': 40})
    assert not task_checkpoint._anchor(task, context, 'search-summary', {'path': 'blocked.py', 'start_line': 1, 'line_count': 40})
    assert not task_checkpoint._anchor(task, context, 'search-summary', {'path': 'src/miss.py', 'start_line': 1, 'line_count': 40})
    assert task_checkpoint._anchor(task, context, 'search-raw', {'path': 'src/raw_hit.py', 'start_line': 1, 'line_count': 40})
    assert not task_checkpoint._anchor(task, context, 'search-raw', {'path': 'src/pkg', 'start_line': 1, 'line_count': 40})

    # 已读文件支持向后与向前非相邻跳读；重叠行段、超界行号与已全文读完文件被拒绝。
    assert task_checkpoint._anchor(task, context, 'read-head', {'path': 'src/long.py', 'start_line': 220, 'line_count': 50})
    assert task_checkpoint._anchor(task, context, 'read-mid', {'path': 'src/long.py', 'start_line': 1, 'line_count': 40})
    assert not task_checkpoint._anchor(task, context, 'read-head', {'path': 'src/long.py', 'start_line': 80, 'line_count': 40})
    assert not task_checkpoint._anchor(task, context, 'read-head', {'path': 'src/long.py', 'start_line': 301, 'line_count': 10})
    assert not task_checkpoint._anchor(task, context, 'read-full', {'path': 'src/small.py', 'start_line': 1, 'line_count': 10})


def test_extension_accepts_persisted_workspace_search_anchor_and_non_adjacent_jump(tmp_path, monkeypatch):
    """端到端验证 P1-5：真实 workspace_search 持久化 matched_paths 锚定补读与已读文件非相邻跳读。"""
    monkeypatch.setattr(task_checkpoint, 'first_limit', lambda context: 8)
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'target.py').write_text('VALUE = 1\n')
    (root / 'hit_mod.py').write_text('MARKER_ALPHA = 42\nSECOND = 2\n')
    (root / 'long_mod.py').write_text(''.join(f'line_{i} = {i}\n' for i in range(1, 21)))
    for i in range(6):
        (root / f'pad{i}.txt').write_text('pad\n')

    def req_ext(ident, reference, path, start_line, line_count):
        msg, finish = native_batch((ident, 'request_task_extension', {
            'missing': f'补读 {path} 关键片段',
            'reference': reference,
            'path': path,
            'start_line': start_line,
            'line_count': line_count,
            'stop_when': '核对后即可交付',
        }))
        msg['tool_calls'][0]['function']['name'] = task_checkpoint.EXTENSION_TOOL
        return msg, finish

    def respond(payload, count):
        if count == 1:
            return native_batch(
                ('search-1', 'search', {'query': 'MARKER_ALPHA', 'mode': 'content'}),
                ('read-long', 'read_lines', {'path': 'long_mod.py', 'start_line': 1, 'line_count': 3}),
                ('info-0', 'info', {'path': 'pad0.txt'}),
                ('info-1', 'info', {'path': 'pad1.txt'}),
            )
        if count == 2:
            return native_batch(*((f'info-{i}', 'info', {'path': f'pad{i}.txt'}) for i in range(2, 6)))
        if count == 3:
            return req_ext('ext-search', 'search-1', 'hit_mod.py', 1, 2)
        if count == 4:
            return native_batch(('read-hit', 'read_lines', {'path': 'hit_mod.py', 'start_line': 1, 'line_count': 2}))
        if count == 5:
            assert 'MARKER_ALPHA = 42' in latest_receipt(payload)
            return req_ext('ext-jump', 'read-long', 'long_mod.py', 15, 4)
        if count == 6:
            return native_batch(('read-jump', 'read_lines', {'path': 'long_mod.py', 'start_line': 15, 'line_count': 4}))
        assert 'line_15 = 15' in latest_receipt(payload) and 'line_18 = 18' in latest_receipt(payload)
        return native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'p1-5', 'text': '修改 target.py 前先核对相关实现'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        rows = {row['id']: row for row in task['tool_calls']}
        search_updates = task_checkpoint._updates(rows['search-1'])
        assert search_updates.get('matched_paths') == ['hit_mod.py']
        assert 'matches' not in search_updates
        assert rows['ext-search']['status'] == 'ok' and rows['read-hit']['status'] == 'ok'
        assert rows['ext-jump']['status'] == 'ok' and rows['read-jump']['status'] == 'ok'
        assert turn['view']['status'] == 'completed'


@pytest.mark.parametrize(('managed', 'remaining', 'expected'), [
    (True, None, 64), (True, 10, 32), (True, 0, 32), (False, None, 32),
])
def test_general_limit_requires_unlimited_managed_budget(monkeypatch, managed, remaining, expected):
    budget = SimpleNamespace(managed=managed, tool_remaining=lambda: remaining)
    monkeypatch.setattr(task_checkpoint, 'current_task_budget', lambda: budget)
    for text, limit in [('核对项目来源', expected), ('修改 settings.py 的默认值', 8), ('把已有结论写进 docs/usage.md', 16)]:
        assert task_checkpoint.first_limit({'agent_task_state': {'requests': [{'text': text}]}}) == limit


def test_navigation_discount_is_bound_capped_and_soft_only(monkeypatch):
    binding = {'task_id': 't', 'requester': 'owner', 'session': 's', 'attempt': 1}
    task = {**binding, 'execution_attempt': 2, 'tool_calls': []}
    rows = task['tool_calls']
    budget = SimpleNamespace(tool_usage=lambda: {'tools': len(rows)})
    monkeypatch.setattr(task_checkpoint, 'current_task_budget', lambda: budget)
    row = {'name': 'read_work_context', 'status': 'ok', 'executed': True, 'execution_binding': binding}
    rows.extend([row | {'status': 'error'}, row | {'executed': False}, row | {'name': 'workspace_info'},
                 row | {'execution_binding': binding | {'session': 'other'}}])
    for name in ('read_task_records', 'read_work_context', 'update_work_plan', 'link_prior_request', 'task_material_read'):
        rows.append(row | {'name': name})
        assert task_checkpoint.tool_count(task) == 4
    rows.extend([row] * 5)
    assert task_checkpoint.tool_count(task) == 6 and budget.tool_usage()['tools'] == 14


@pytest.mark.parametrize('limit', [3, 4])
def test_three_read_extension_uses_one_visible_reason_and_no_countdown(tmp_path, monkeypatch, limit):
    """三个旧申请同批被拒后，可直接在原读取上补一份理由，含整批跨线情况。"""
    root = tmp_path / 'project'
    root.mkdir()
    files = ('sessions.js', 'turn-view.js', 'activity.js')
    for path in files:
        (root / path).write_text('one\ntwo\nthree\nfour\n')
    monkeypatch.setattr(task_checkpoint, 'first_limit', lambda ctx: limit)
    reason = {'gap': '列表和活动状态是否同步', 'impact': '决定是否报告渲染缺陷'}

    def respond(payload, count):
        inputs = '\n'.join(r.get('content') or '' for r in payload['messages'] if r['role'] == 'user')
        assert '"task_checkpoint":' not in inputs and '本批不要超过' not in inputs
        if count == 1:
            return native_batch(*[(f'loc-{i}', 'info', {'path': path}) for i, path in enumerate(files)])
        if count == 2:
            return {'role': 'assistant', 'content': '', 'tool_calls': [
                extension(f'ext-{i}', f'loc-{i}', path=path)[0]['tool_calls'][0]
                for i, path in enumerate(files)]}, 'tool_calls'
        if count == 3:
            assert '单独' in latest_receipt(payload) and 'investigation_reason' in latest_receipt(payload)
        if count == 4:
            assert 'investigation_reason_required' in latest_receipt(payload)
        if count in (3, 4):
            return native_batch(*[(f'read-{count}-{i}', 'read_lines', dict(
                path=path, start_line=3, line_count=2,
                **({'investigation_reason': reason} if count == 4 and i == 1 else {})))
                for i, path in enumerate(files)])
        assert count == 5 and 'three' in latest_receipt(payload)
        return native_final()

    with checkpoint_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'bulk', 'text': '调查前端显示。'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.get(turn['task_id'], requester=host.requester, session='angelos:'+cid)
        assert [r['executed'] for r in task['tool_calls']] == [True]*3 + [False]*6 + [True]*3
        assert task['budget']['tools'] == 6
        assert not task['progress'].get('checkpoint_denials')
        updates = [u for u in task['progress']['investigation_updates'] if u.get('extension')]
        assert len(updates) == 1 and reason['gap'] in updates[0]['text']
        assert all(path in updates[0]['text'] for path in files)
        assert_client_rendering(turn, updates[0]['text'])
        facts = turn['live_progress']['snapshot']['checkpoint']
        assert facts['limit'] == limit and facts['used'] == 6 and facts['extensions'] == 1
        assert facts['latest_reason'] == updates[0]['text']


def test_direct_extension_rechecks_receipts_binding_and_authority(monkeypatch):
    """同一批可共用说明，调用参数、输入、授权、尝试与落盘回执都不能偷换。"""
    from shinku.angelos import checkpoint_reads
    from shinku.agent_runtime.contracts import AgentBoundaryError
    task = {'task_id': 'task', 'execution_attempt': 1, 'requester': 'u', 'session': 'angelos:x',
            'requests': [{'message_id': 'msg', 'text': '检查 a.py 和 b.py，不要读取 blocked.py'}], 'progress': {}}
    context = {'angelos_investigation_guidance': True, 'agent_task_state': task,
               'angelos_workspace_binding': {'root': '/project'}}
    allowed = {'workspace_read_lines', task_checkpoint.EXTENSION_TOOL}
    policy = SimpleNamespace(accepts=allowed.__contains__, requires_approval=lambda name: False)
    grant = SimpleNamespace(allowed_tools=allowed, policy=policy, authorization_ref='v1')
    store = SimpleNamespace(read_current=lambda *a, **k: task)
    turn = SimpleNamespace(current=lambda ctx: (task, grant), admitted_tool_names=allowed, task_id='task',
                           service=SimpleNamespace(task_store=store), scope=SimpleNamespace(requester='u', session='angelos:x'))
    monkeypatch.setattr(checkpoint_reads, 'delivery_turn', lambda ctx: turn)

    def admit(*paths):
        calls = [ToolInvocation('workspace_read_lines', {'path': path}, id=str(i)) for i, path in enumerate(paths)]
        return checkpoint_reads.admit_reads(turn, context, calls, 0)

    blocked = admit('a.py', 'unknown.py', 'a.py', 'blocked.py')
    assert not blocked.kind and list(blocked.read_issues) == [2, 3, 4]
    assert blocked.rejection_receipt(1, 'task_checkpoint_required')[1]['batch_disposition'] == 'skipped'
    scope = admit('a.py', 'b.py').extension
    assert scope and not checkpoint_reads.recorded(context, scope)
    task['progress']['investigation_updates'] = [{'extension': scope, 'reasons': [{'gap': 'a', 'impact': 'b'}]}]
    assert checkpoint_reads.recorded(context, scope)
    assert not checkpoint_reads.recorded(context, admit('b.py', 'a.py').extension)
    context['angelos_workspace_binding']['id'] = 'different'
    assert not checkpoint_reads.recorded(context, admit('a.py', 'b.py').extension)
    context['angelos_workspace_binding'].pop('id')
    task['requests'][-1]['message_id'] = 'changed'
    assert not checkpoint_reads.recorded(context, scope)
    task['requests'][-1]['message_id'] = 'msg'
    grant.authorization_ref = 'v2'
    assert not checkpoint_reads.recorded(context, admit('a.py', 'b.py').extension)
    task['execution_attempt'] += 1
    assert not checkpoint_reads.recorded(context, scope)
    allowed.remove(task_checkpoint.EXTENSION_TOOL)
    assert not admit('a.py').kind
    allowed.add(task_checkpoint.EXTENSION_TOOL)

    def revoked(ctx):
        raise AgentBoundaryError('conversation_authorization_changed')
    turn.current = revoked
    assert not admit('a.py').kind


def test_protocol_corrections_have_a_separate_bounded_counter(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'source.py').write_text('fixture\n')
    monkeypatch.setattr(task_checkpoint, 'first_limit', lambda ctx: 1)

    def respond(payload, count):
        if count == 1:
            return native_batch(('loc', 'info', {'path': 'source.py'}))
        if count == 3:
            return native_batch(('unbound', 'read_lines', {'path': 'unknown.py'}))
        return {'role': 'assistant', 'content': '', 'tool_calls': [
            extension(f'bad-{count}-{i}', 'loc')[0]['tool_calls'][0] for i in range(2)]}, 'tool_calls'

    with checkpoint_sdk(respond) as (runtime, requests), workbench(tmp_path, None, runtime=runtime, level='aleph') as (
            client, service, host, _):
        cid = conversation(client, root)
        post(client, f'/conversations/{cid}/messages', {'request_key': 'bad', 'text': '调查显示逻辑'})
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.get(turn['task_id'], requester=host.requester, session='angelos:'+cid)
        assert task['stop_reason'] == 'task_checkpoint_required' and len(requests) == 5
        assert task['progress']['checkpoint_denials'] == 1
        assert task['progress']['checkpoint_corrections'] == 3
        assert task['budget']['tools'] == 1 and not any(r['executed'] for r in task['tool_calls'][1:])
