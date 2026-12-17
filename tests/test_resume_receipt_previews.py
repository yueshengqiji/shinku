"""恢复首轮通过真实工作台、文件工具和隔离 SDK；不访问生产任务或供应商。"""
import json
from dataclasses import replace

from test_agent_reply_delivery import native_sdk
from test_angelos import post, wait
from test_angelos_tool_batches import native_batch, native_final
from test_angelos_workspace_tools import conversation, send, workbench


def test_answer_restores_question_distinct_lines_and_real_page(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    body = ''.join(f'RETAINED_LINE_{n:03d}\n' for n in range(8))
    (root / 'sample.txt').write_text(body)
    captured = []
    question = '选择方案：' + '说明。' * 2100 + ' A 保留精确行，B 仅列数量。'
    def respond(wire, index):
        captured.append(wire)
        if index in {1, 2, 3}:
            start, count = [(1, 5), (4, 5), (2, 2)][index-1]
            return native_batch((f'read-{index}', 'read_lines', {
                'path': 'sample.txt', 'start_line': start, 'line_count': count}))
        if index == 4:
            return {'role': 'assistant', 'content': json.dumps({
                'kind': 'wait', 'text': question, 'reason': 'human_action_required'})}, 'stop'
        if index == 5:
            return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'page', 'type': 'function',
                'function': {'name': 'task_material_read', 'arguments': json.dumps({
                    'reference': ref, 'offset': 0, 'length': 64})}}]}, 'tool_calls'
        return native_final()

    with native_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        service.recovery_enabled = True
        service.materials.policy = replace(service.materials.policy, read_deadline_seconds=5)
        original_clock = service.task_store.clock
        shift = [0]
        service.task_store.clock = lambda: original_clock() + shift[0]
        cid = conversation(client, root)
        send(client, cid)
        turn = wait(client, cid)['turns'][0]
        assert turn['view']['status'] == 'waiting_user', turn['view']['reason']
        def task():
            return service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
        ref = task()['tool_calls'][0]['material_reference']['reference']
        from shinku.agent_runtime.contracts import AgentBoundaryError
        import pytest
        service.materials.read(ref, task=task(), still_authorized=lambda: True, offset=0, length=16)
        before = service.materials.limits(task())
        assert before['reads'] == 1
        shift[0] = 15
        with pytest.raises(AgentBoundaryError, match='material_read_deadline'):
            service.materials.read(ref, task=task(), still_authorized=lambda: True, offset=0, length=64)
        data = {k: turn['view'][k] for k in ('attempt', 'version')}
        data.update(question_id=turn['question']['id'], text='执行方案 A')
        post(client, f'/conversations/{cid}/turns/turn/answer', data)
        done = wait(client, cid)['turns'][0]
        assert done['view']['status'] == 'completed', done['view']['reason']
        assert len(captured) == 6
        messages = captured[4]['messages']
        contents = [r['content'] for r in messages if r['role'] == 'user']
        assert any('B 仅列数量' in s and '执行方案 A' in s for s in contents)
        root_message = next(s for s in contents if s.startswith('[Host task ledger and source data]'))
        ledger, _ = json.JSONDecoder().raw_decode(root_message.split('\n', 1)[1])
        assert ref in {r['reference'] for r in ledger['task_materials']['older_optional_tool_index']}
        assert ref not in {r['reference'] for r in ledger['information']['sources']}
        # 首次恢复应能区分上轮报告、用户刚选的方案和本轮尚为空的工具回执。
        from shinku.llm.work_notes import FULL
        start = next(content for content in contents if FULL in content)
        work_state, _ = json.JSONDecoder().raw_decode(start.split(FULL, 1)[1])
        report = work_state['resume_report']
        assert report['previous_report_source_id'] == 'prior-agent-report:' + turn['result']['result_hash']
        assert report['subsequent_user_input_ids'] == ['supplement:answer:' + turn['question']['id']]
        assert report['recent_successful_receipt_ids'] == []
        previews = [s for s in contents if s.startswith('[此前工具回执')]
        assert len(previews) >= 2
        text = ''.join(previews)
        for line in body.splitlines():
            assert text.count(line) == 1
            assert all(line not in s for s in contents if s not in previews)
        calls = task()['tool_calls']
        assert [c['name'] for c in calls] == ['workspace_read_lines'] * 3 + ['task_material_read']
        assert calls[-1]['status'] == 'ok'
        snapshot = client.get(f'/angelos/api/conversations/{cid}/turns/turn').json()['turn']['live_progress']['snapshot']
        measured = snapshot['receipt_projection']
        assert measured['included_previews'] == len(previews) and measured['duplicate_lines'] > 0
        assert measured['input_tokens_estimate'] >= measured['preview_tokens_estimate'] > 0
        after = service.materials.limits(task())
        assert after['deadline'] > before['deadline'] and after['reads'] == before['reads'] + 1
        service.materials.start_read_window(task())
        assert service.materials.limits(task()) == after
        with pytest.raises(AgentBoundaryError, match='material_attempt_conflict'):
            service.materials.start_read_window({**task(), 'execution_attempt': 3})
        assert service.materials.limits(task()) == after


def test_resume_receipts_and_report_are_distinct_on_wire(tmp_path):
    """普通继续没有新用户补充。真实文件观察进账后，模型才收到当前尝试对应的回执编号。"""
    from shinku.llm.work_notes import FULL
    captured = []
    def respond(wire, index):
        captured.append(wire)
        if index == 1:
            return {'role': 'assistant', 'content': json.dumps({'kind': 'final',
                    'text': '路由是可能原因，需要通话观测。', 'task_outcome': 'partial'})}, 'stop'
        if index == 2:
            return native_batch(('route-check', 'read_lines', {'path': 'route.txt'}))
        return native_final()

    (tmp_path / 'route.txt').write_text('通话观测：输出实际连接到 HDMI。')
    with native_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        service.recovery_enabled = True
        cid = conversation(client, tmp_path)
        send(client, cid)
        turn = wait(client, cid)['turns'][0]
        post(client, f'/conversations/{cid}/turns/turn/resume', {'attempt': turn['view']['attempt'],
             'version': turn['view']['version'], 'request_key': 'verify-route'})
        done = wait(client, cid)['turns'][0]
        assert done['view']['status'] == 'completed' and len(captured) == 3
        def texts(wire):
            return '\n'.join(str(m.get('content', '')) for m in wire['messages'])
        nav, _ = json.JSONDecoder().raw_decode(texts(captured[1]).split(FULL, 1)[1])
        nav = nav['resume_report']
        assert nav['subsequent_user_input_ids'] == nav['recent_successful_receipt_ids'] == []
        assert nav['previous_report_is_evidence'] is False
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:' + cid)
        [receipt] = task['tool_calls']
        assert receipt['execution_binding']['attempt'] == 2
        after = texts(captured[2])
        assert receipt['id'] in after and '通话观测' in after
        # 在宿主导航字段内核对编号，工具原生消息本身也有同一编号。
        import re
        assert re.search(r'recent_successful_receipt_ids[^\n]{0,48}"' + re.escape(receipt['id']) + '"', after)


def test_optional_previews_use_remaining_calibrated_target():
    from shinku.agent_runtime.resume_previews import select_previews
    budget = {'working_mode': 'enforce', 'working_target_tokens': 48000, 'estimated_tokens': 47975,
              'estimate_multiplier': 1.2}
    rows, cost = select_previews(['a' * 400, '短预览'], budget)
    assert [r['content'] for r in rows] == ['短预览'] and 0 < cost <= 25
    assert select_previews(['正文'], {**budget, 'estimated_tokens': 50000}) == ([], 0)


def test_thirty_prior_receipts_bound_versions_and_unavailable_originals(record_property):
    """保留三十个真实形状的调用定位，验证新旧文件、重叠、到期、其他作用域及 shell 的选择。"""
    import copy
    from shinku.agent_runtime.resume_previews import project_receipts
    from shinku.agent_runtime.information import content_hash, source_text
    from shinku.agent_runtime.task_activity import read_coverage_navigation
    from shinku.llm.context_budget import estimate_text_tokens

    scope = {'task_id': 'task', 'session': 'angelos:test', 'requester': 'owner'}
    rows, calls, originals = [], [], {}
    wrong, expired = 18, 19
    for i in range(30):
        ref, call_id = f'tm:{i:032x}', f'call-{i}'
        version = 'b' * 64 if i else 'a' * 64
        group = 'shell' if i >= 22 else 'read'
        name = 'private_shell' if group == 'shell' else 'workspace_read_lines'
        # 当前版本前四页覆盖 16 行，其后模拟切片复用；旧版只留可追溯定位。
        lo = 1 + (i % 4) * 4
        updates = {'path': 'sample.py', 'sha256': version, 'start_line': lo, 'end_line': lo + 3,
                   'reused_read': i >= 5,
                   'text': ''.join(f'{version[:1]}_LINE_{n:02d}' + '文' * 1400 + '\n' for n in range(lo, lo+4))}
        if group == 'shell':
            updates = {'stdout': f'CONTENTS_{i:02d}' + '长' * 6000, 'stderr': '', 'returncode': 0}
        original = {'execution_status': 'ok', 'feedback': json.dumps(updates, ensure_ascii=False), 'state_updates': updates}
        digest = content_hash(original)
        location = {'reference': ref, 'version': digest, 'content_sha256': digest, 'complete': True}
        full = source_text(original)
        content = full[:6000]
        rows.append({**location, 'kind': 'executor_result', 'required': False, 'content': content,
            'content_chars': len(full), 'omitted_chars': len(full)-len(content), 'source_id': 'tool:' + call_id,
            'provenance': {'invocation_id': call_id}, 'retrieval': 'available'})
        calls.append({'id': call_id, 'name': name, 'execution_binding': {**scope, 'attempt': 1},
                      'status': 'ok', 'executed': True, 'data': {'state_updates': updates}, 'material_reference': location})
        if i != expired:
            originals[ref] = original
    calls[wrong]['execution_binding']['session'] = 'foreign'
    task = {**scope, 'execution_attempt': 2, 'tool_calls': calls, 'material_package': {'items': rows}}
    payload = {'task_materials': {'items': copy.deepcopy(rows), 'read_limits': {'page_chars': 4096}},
               'information': {'sources': [{'reference': r['reference'], 'provided_complete': True} for r in rows],
                   'gaps': [{'reason': 'material_source_expired_or_revoked', 'reference': rows[expired]['reference']}],
                   'read_usage': {'reads': 1, 'max_reads': 16, 'chars': 20, 'max_read_chars': 96000}}}
    before = estimate_text_tokens(json.dumps(payload, ensure_ascii=False))
    coverage = read_coverage_navigation(task, {'angelos_workspace_binding': {'root': '/workspace'}}, include_references=True)
    messages, repeated = project_receipts(task, payload, originals, coverage, (), can_read=True)
    projected = payload['task_materials']['items']
    assert len(projected) == 30 and all(not r['content'] for r in projected) and all(r['content'] for r in rows)
    assert projected[expired]['retrieval'] == 'material_source_expired_or_revoked'
    assert all(not s['provided_complete'] for s in payload['information']['sources'])
    assert all(s['reference'] != rows[expired]['reference'] for f in coverage['files'] for s in f['source_pages'])
    text = '\n'.join(messages)
    assert 'a_LINE' not in text and projected[0]['observation']['sha256'] == 'a'*64
    assert repeated > 0 and all(text.count(f'b_LINE_{n:02d}') == 1 for n in range(1,17))
    assert 'CONTENTS_29' in text and 'CONTENTS_28' not in text
    assert not any(f'"call_id": "call-{i}"' in text for i in [wrong,expired])
    assert sum(estimate_text_tokens(r['content']) for r in rows) > 96000
    after = estimate_text_tokens(json.dumps(payload, ensure_ascii=False) + text)
    record_property('material_view_before_tokens', before)
    record_property('material_view_after_tokens', after)
    assert after < 48000


def test_running_worker_reads_new_page_after_window_then_reports_real_budget(tmp_path):
    """同次模型往返跨过分页期限，上一页用量仍在，额度耗尽原因为真实工具回执。"""
    root = tmp_path / 'workspace'
    root.mkdir()
    (root / 'notes.txt').write_text('合成文件正文。' * 50)
    shift = [0]

    def respond(wire, index):
        if index == 1:
            return native_batch(('read', 'read_lines', {'path': 'notes.txt', 'start_line': 1, 'line_count': 1}))
        if index in (2, 3, 4):
            task = service.task_store.candidates(requester=host.requester, session='angelos:' + cid)[0]
            reference = task['tool_calls'][0]['material_reference']['reference']
            if index > 2:
                shift[0] += 10
            return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': f'p{index}', 'type': 'function',
                'function': {'name': 'task_material_read', 'arguments': json.dumps({
                    'reference': reference, 'offset': (index-2)*16, 'length': 16})}}]}, 'tool_calls'
        return native_final()

    with native_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        service.materials.policy = replace(service.materials.policy, max_reads=2, read_deadline_seconds=5)
        clock = service.task_store.clock
        service.task_store.clock = lambda: clock() + shift[0]
        cid = conversation(client, root)
        send(client, cid)
        turn = wait(client, cid)['turns'][0]
        task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
        calls = task['tool_calls']
        assert [(c['name'], c['status']) for c in calls] == [('workspace_read_lines', 'ok'),
            ('task_material_read', 'ok'), ('task_material_read', 'ok'), ('task_material_read', 'error')]
        assert calls[-1]['data']['state_updates']['material_read_error'] == 'material_read_budget_exhausted'
        assert service.materials.limits(task)['reads'] == 2
        assert turn['view']['status'] == 'completed'


def test_resume_after_no_progress_gets_fresh_streak_and_keeps_read_evidence(tmp_path):
    root = tmp_path/'workspace'
    root.mkdir()
    (root/'notes.txt').write_text('line\n' * 80)
    (root/'next.txt').write_text('next step\n')
    resumed = []

    def respond(wire, index):
        if resumed:
            resumed.append(index)
            if len(resumed) == 2:
                return native_batch(('cached', 'read_lines', {'path': 'notes.txt', 'start_line': 46, 'line_count': 1}))
            if len(resumed) == 3:
                # 第一轮累计的调查检查点仍有效；本用例要验证两次真实读取都进入账本。
                return native_batch(('next', 'read_lines', {'path': 'next.txt', 'investigation_reason':
                    {'gap': '下一步的具体要求尚未读取', 'impact': '决定继续哪项工作'}}))
            return native_final()
        return native_batch((f'r{index}', 'read_lines', {'path': 'notes.txt', 'start_line': index,
                            'line_count': 75 if index == 1 else 1}))

    with native_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        service.recovery_enabled = True
        cid = conversation(client, root)
        send(client, cid)
        turn = wait(client, cid)['turns'][0]
        def current():
            return service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
        before = current()
        assert before['stop_reason'] == 'no_progress'
        resumed.append(True)
        post(client, f'/conversations/{cid}/turns/turn/resume', {'attempt': turn['view']['attempt'],
             'version': turn['view']['version'], 'request_key': 'resume-stalled'})
        done = wait(client, cid)['turns'][0]
        after = current()
        assert done['view']['status'] == 'completed', (done['view'], len(resumed))
        assert after['recovery_history'][-1]['prior_stalled'] == before['progress']['stalled'] > 0
        assert set(before['progress']['fingerprints']) <= set(after['progress']['fingerprints'])
        assert after['budget']['tools'] == before['budget']['tools'] + 2
