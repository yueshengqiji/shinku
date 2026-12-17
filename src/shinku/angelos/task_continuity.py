"""同会话连续性投影历史任务，执行和授权由当前任务入口负责。

最近任务是候选，不是“用户一定指它”的判决。所有资料绑定原输入的工作区
快照；工作区变更后拒绝旧绑定。原任务过期时显式列缺口，不清理原件。
"""
import json

from shinku.agent.work_state import input_binding, read as read_work_state
from shinku.agent_runtime.contracts import AgentScope, canonical_hash, AgentBoundaryError
from shinku.agent_runtime.information import safe_text
from shinku.agent_runtime.result_events import TERMINAL
from shinku.agent_runtime.task_memory import task_memory


def workspace_fingerprint(workspace):
    # 接续资料也按登记的扩展范围隔离；无扩展的历史工作区保留原有摘要。
    values = {k: workspace.get(k, '') for k in ('id', 'path', 'description')}
    if workspace.get('extra_write_roots'):
        values['extra_write_roots'] = workspace['extra_write_roots']
    return canonical_hash(values)


def workspace_binding(store, session):
    if not session.startswith('angelos:'):
        raise AgentBoundaryError('agent_memory_scope_invalid')
    conversation = store.read('conversation', session[len('angelos:'):])
    workspace = store.read('workspace', conversation['workspaceId'])
    return conversation, workspace_fingerprint(workspace)


def turn_workspace(turn):
    snapshot = turn.get('workspace_snapshot')
    if not isinstance(snapshot, dict) or not snapshot.get('id'):
        return None
    return workspace_fingerprint(snapshot)


def task_turn(conversation, task):
    """submit 可先启动 worker；用已落盘输入绑定，不能因 task_id 展示指针迟到丢首轮。"""
    requests = task.get('requests') or []
    if not requests:
        return None
    key = requests[0].get('message_id')
    expected = 'agent:' + canonical_hash([task['requester'], task['session'], key])[:32]
    return next((t for t in conversation['turns'] if t.get('task_id') == task['task_id'] or
        (t.get('task_id') is None and expected == task['task_id'] and t.get('id') == key
         and t.get('text') == requests[0]['text'])), None)


class TaskContinuity:
    def __init__(self, service, workbench, requester):
        self.service, self.workbench, self.requester = service, workbench, requester
        from .work_items import WorkItems
        self.work_items = WorkItems(self)

    def read_task(self, session, task_id):
        page = self.service.task_store.read_scoped_page(
            requester=self.requester, session=session, task_id=task_id, limit=1)
        if not page['items']:
            raise AgentBoundaryError('agent_memory_source_unavailable')
        task = page['items'][0]
        self.service._grant(AgentScope(self.requester, session), task, 'inspect')
        return task

    def execution_candidates(self, current, context):
        """按任务状态提供少量同工作区候选，是否接续交由本轮模型理解。"""
        # 与实际查询共用上限；候选窗口描述的是可接续线索，不能据此统计项目待办。
        window, limit = 16, 2
        candidates = []
        result = {'previous_task': None, 'coverage': {
            'scope': 'same_conversation_and_workspace', 'purpose': 'execution_handoff_candidates',
            'history_window_limit': window, 'candidate_limit': limit, 'provides_task_total': False,
            'lookup': 'unavailable'}, 'candidates': candidates}
        session = current['session']
        if current['requester'] != self.requester or not session.startswith('angelos:'):
            return result
        cid = session.removeprefix('angelos:')
        bound = context.get('angelos_workspace_binding') or {}
        if not bound.get('root'):
            return result
        turn_id = current['requests'][0]['message_id']
        with self.workbench.reading() as db:
            this_turn = self.workbench.turn(cid, turn_id, db=db)
            conversation = self.workbench.conversation_meta(cid, db=db)
            workspace = self.workbench.get(db, 'workspace', conversation['workspaceId'])
            binding = turn_workspace(this_turn)
            if (not binding or binding != turn_workspace({'workspace_snapshot': workspace})
                    or workspace['id'] != bound.get('id') or workspace['path'] != bound['root']):
                return result
            sources = self.workbench.turn_window(cid, db=db, selector='with_task', reverse=True,
                                                 before_turn=turn_id, limit=window)['items']
        store = self.service.task_store
        memory = getattr(self.service, 'agent_memory', None)
        result['coverage']['lookup'] = 'available'
        for position, source in enumerate(sources):
            if turn_workspace(source) != binding:
                continue
            old = store.read_current(source['task_id'], requester=self.requester, session=session)
            if not old or old.get('status') not in TERMINAL or old['status'] == 'completed':
                continue
            if memory is not None and memory.store.source_forgotten(self.requester, binding, session, old['task_id']):
                continue
            plan_record = None
            if old.get('work_state'):
                with store.reading() as db:
                    plan_record = read_work_state(db, old)
            plan = (plan_record['plan'] if plan_record and plan_record.get('attempt') == old.get('execution_attempt')
                    and plan_record.get('binding') == input_binding(old) else {})
            files = _recent_file_locations(old)
            # 相邻失败可能发生在第一次读文件前；更早的任务仍需有已读文件或计划线索。
            previous_failure = position == 0 and old['status'] == 'failed'
            if not previous_failure and not files and not plan.get('next_action'):
                continue
            try:
                self.service._grant(AgentScope(self.requester, session), old, 'inspect')
            except AgentBoundaryError:
                continue
            objective = plan.get('objective') or {}
            # 上一项以工作台位置为准；被过滤的相邻任务不能让更早候选冒名。
            # 指针只在显式 handoff 时给出，可进入短回执，文件和原文仍按需读取。
            if position == 0:
                result['previous_task'] = {'task_id': old['task_id'], 'turn_id': source['id']}
            candidates.append({'task_id': old['task_id'], 'turn_id': source['id'], 'status': old['status'],
                'stop_reason': safe_text(str(old.get('stop_reason') or ''))[:160],
                'original_request': safe_text(old['requests'][0]['text'])[:640],
                'target': safe_text(str(objective.get('target') or ''))[:400],
                'expected_result': safe_text(str(objective.get('expected_result') or ''))[:640],
                'entrypoint': safe_text(str(objective.get('entrypoint') or ''))[:400],
                'next_action': safe_text(str(plan.get('next_action') or ''))[:400], 'files': files,
                'retrieval': {'tool': 'read_task_records', 'mode': 'detail', 'task_id': old['task_id']}})
            if len(candidates) == limit:
                break
        return result

    def recent(self, current, *, limit=2):
        conversation, binding = workspace_binding(self.workbench, current['session'])
        current_turn = task_turn(conversation, current)
        if current_turn is None or turn_workspace(current_turn) != binding:
            raise AgentBoundaryError('agent_memory_workspace_changed')
        rows, gaps = [], []
        preceding = conversation['turns'][:conversation['turns'].index(current_turn)]
        query = current['requests'][-1]['text']
        explicit = [t for t in preceding if t.get('task_id') and t['task_id'] in query]
        # 明确ID优先，只选同会话绑定；字面出现ID只是读取导航，不是恢复授权。
        selected = list(reversed(explicit)) if explicit else list(reversed(preceding[-8:]))
        for turn in selected:
            if len(rows) + len(gaps) >= limit:
                break
            if not turn.get('task_id') or turn_workspace(turn) != binding:
                continue
            try:
                old = self.read_task(current['session'], turn['task_id'])
            except AgentBoundaryError as exc:
                gaps.append({'task_id': turn['task_id'], 'reason': exc.code})
                continue
            if (old.get('execution_result', {}).get('verification', {}).get('layers', {}).get('policy')
                    == 'conversation_reply' and not explicit):
                continue
            memory = task_memory(old, max_calls=4)
            # 旧任务的工作计划不在普通聊天答复里；有界附上已有进度，避免“继续”重新设计。
            # 原任务inspect已校验；仅提供资料，不恢复旧授权、执行器或任何副作用。
            record = self.service.task_store.get_work_state(old['task_id'],
                requester=old['requester'], session=old['session'])
            if record:
                from shinku.agent_runtime.information import safe_text
                plan = record.get('plan') or {}
                memory['prior_work'] = {'revision': record['revision'], 'is_execution_evidence': False,
                    'current_step': plan.get('current_step'),
                    'next_action': safe_text(str(plan.get('next_action', '')))[:480],
                    'findings': [safe_text(str(v))[:240] for v in plan.get('findings', [])[-4:]],
                    'steps': [{'id': s['id'], 'status': s['status'], 'goal': safe_text(s['goal'])[:240]}
                              for s in plan.get('steps', [])[:8]],
                    'omitted_steps': max(0, len(plan.get('steps', []))-8),
                    'retrieval': memory['original_retrieval']}
            rows.append(memory)
        return {'candidates': rows, 'gaps': gaps, 'selection': 'explicit_same_conversation_ids' if explicit
                    else 'recent_same_conversation_candidates_only',
                'scanned_turn_limit': None if explicit else 8,
                'automatic_resume': False, 'workspace_binding': binding}

    def focused_history(self, raw, policy):
        """只改变输入投影，不改原历史；语义不确定时保留最近轮次和原件回读导航。"""
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            return raw  # 旧纯文本协议由原 history_messages 处理，不能猜测其结构。
        if not isinstance(value, dict) or not isinstance(value.get('messages'), list):
            return raw
        messages = value['messages']
        selected = messages[-policy.max_history_turns:]
        projected, shortened = [], 0
        for index, row in enumerate(selected):
            # 最近三轮保留原答复；更早轮次只给原文摘录及回读导航，避免旧解释
            # 占满输入。按位置投影不声称语义无关，不重写或删除原会话。
            if (index < len(selected) - 3 and isinstance(row, dict)
                    and isinstance(row.get('assistant'), str) and len(row['assistant']) > 320):
                row = {**row, 'assistant': row['assistant'][:320],
                       'assistant_omitted_chars': len(row['assistant']) - 320,
                       'assistant_excerpt_only': True}
                shortened += 1
            projected.append(row)
        if len(messages) <= policy.max_history_turns and not shortened:
            return raw
        return json.dumps({**value, 'messages': projected,
            'history_projection': {'mode': 'agent_recent_dialogue',
                'omitted_turns': max(0, len(messages)-policy.max_history_turns),
                'shortened_assistant_turns': shortened,
                'full_history_retained': True,
                'retrieval': {'tool': 'read_task_records', 'mode': 'inputs'},
                'note': '较早答复只作原文摘录，不能因省略判定不存在或否认旧结论；'
                        '需要旧答复细节时按turn_id用read_task_records(mode=input)回读。'
                        '最新状态取当前回执，历史助手判断不等于已验证事实。'}}, ensure_ascii=False)


def _recent_file_locations(task):
    """取同次尝试的历史成功回执定位。等模型选中目标后，再按需核对文件。"""
    found = {}
    for call in reversed(task.get('tool_calls', [])):
        binding = call.get('execution_binding') or {}
        if (call.get('name') != 'workspace_read_lines' or call.get('status') != 'ok' or call.get('executed') is not True
                or binding.get('task_id') != task['task_id'] or binding.get('session') != task['session']
                or binding.get('attempt') != task.get('execution_attempt')):
            continue
        data = (call.get('data') or {}).get('state_updates') or {}
        if isinstance(data.get('path'), str) and isinstance(data.get('sha256'), str):
            start = (call.get('arguments') or {}).get('start_line', 1)
            if type(start) is not int or start < 1:
                continue
            found.setdefault(data['path'], {'path': safe_text(data['path'])[:360], 'prior_sha256': data['sha256'],
                                            'start_line': start, 'prior_call_id': call['id']})
            if len(found) >= 4:
                break
    return list(found.values())
