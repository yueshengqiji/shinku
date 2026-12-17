"""会话中的工作目标。每轮贡献一个持久化版本，与任务用同一事务保存。

同一 id 的版本按工作台轮次组成 WorkItem；不另存会话全文、模型回复或工具正文。
用户新输入默认独立。模型选择旧轮次才共享目标，不恢复旧执行、预算或权限。
"""
from dataclasses import asdict, dataclass, replace

from shinku.agent.work_state import input_binding, read as read_work_state
from shinku.agent_runtime.contracts import AgentBoundaryError, AgentScope, canonical_hash
from shinku.agent_runtime.information import safe_text
from shinku.agent_runtime.result_events import TERMINAL
from .task_continuity import turn_workspace, workspace_fingerprint


STATES = ('active', 'paused', 'completed', 'abandoned')


@dataclass(frozen=True)
class WorkItem:
    id: str
    objective: str
    status: str = 'active'
    progress: str = ''
    pending: str = ''
    previous_task_id: str = ''
    evidence_task_id: str = ''
    revision: int = 1

    @classmethod
    def from_task(cls, task):
        # 旧账本可直接读取，不为迁移而回写历史任务。
        if task.get('work_item'):
            return cls(**task['work_item'])
        return cls('wi:' + canonical_hash([task['session'], task['task_id']])[:32],
                   safe_text(task['requests'][0]['text'])[:480])


def _allowed(grant, name):
    return name in grant.allowed_tools and grant.policy.accepts(name)


class WorkItems:
    """当前会话的工作目标视图。实际读取总是重新验证，不把提示里的 ID 当凭据。"""

    def __init__(self, continuity):
        self.continuity = continuity
        self.service = continuity.service
        self.store = continuity.workbench

    def _sources(self, current, grant, *, prior_turn=None, owner=None):
        bound = grant.tool_context.get('angelos_workspace_binding') or {}
        if (current['requester'] != self.continuity.requester or not current['session'].startswith('angelos:')
                or not _allowed(grant, 'read_task_records')
                or (bound.get('root') and not _allowed(grant, 'workspace_read_lines'))
                or not grant.policy.accepts('read_work_context')):
            raise AgentBoundaryError('work_context_not_authorized')
        cid = current['session'].removeprefix('angelos:')
        tid = current['requests'][0]['message_id']
        with self.store.reading() as db:
            meta = self.store.conversation_meta(cid, db=db)
            workspace = self.store.get(db, 'workspace', meta['workspaceId'])
            binding = workspace_fingerprint(workspace)
            here = self.store.turn(cid, tid, db=db)
            if (bound.get('root') != workspace['path'] or bound.get('id') != workspace['id']
                    or turn_workspace(here) != binding or here.get('task_id') not in (None, '', current['task_id'])):
                raise AgentBoundaryError('work_item_workspace_changed')
            if prior_turn or owner:
                # 指定旧轮可越过自动候选窗口，但不能引用当前轮或未来轮。
                key, value = ('tid', prior_turn) if prior_turn else ('task_id', owner)
                rows = db.execute(f'SELECT tid FROM workbench_turns WHERE cid=? AND {key}=? AND position < '
                                  '(SELECT position FROM workbench_turns WHERE cid=? AND tid=?) LIMIT 2',
                                  (cid, value, cid, tid)).fetchall()
                turns = [self.store.turn(cid, rows[0][0], db=db)] if len(rows) == 1 else []
            else:
                turns = self.store.turn_window(cid, db=db, selector='with_task', before_turn=tid,
                                               reverse=True, limit=16)['items']
        memory = getattr(self.service, 'agent_memory', None)
        for row in turns:
            task_id = row.get('task_id')
            if not task_id or turn_workspace(row) != binding:
                continue
            if memory and memory.store.source_forgotten(current['requester'], binding, current['session'], task_id):
                continue
            old = self.service.task_store.read_current(task_id, requester=current['requester'], session=current['session'])
            if (not old or old['status'] not in TERMINAL or old['requests'][0]['message_id'] != row['id']
                    or old.get('cancel_requested') or old['status'] == 'canceled'):
                continue
            try:
                self.service._grant(AgentScope(old['requester'], old['session']), old, 'inspect')
            except AgentBoundaryError:
                continue
            yield old

    def bind(self, current, grant, *, prior_turn=None, **changes):
        """只改当前轮的目标版本；原任务的终态和回执不动。"""
        item = WorkItem.from_task(current)
        if prior_turn:
            old = next(self._sources(current, grant, prior_turn=prior_turn), None)
            if not old:
                raise AgentBoundaryError('work_item_source_unavailable')
            # 讨论、关联和分页不产生新的外部观察。只传递来源 ID，不能把原文
            # 或先前授权复制给下一轮。每次展示仍要重查工作区、撤销和有效期。
            if item.previous_task_id != old['task_id']:
                previous = WorkItem.from_task(old)
                observed = any(shareable(c, old, grant) for c in old.get('tool_calls', ()))
                item = replace(previous, previous_task_id=old['task_id'], status='active',
                               evidence_task_id=old['task_id'] if observed else previous.evidence_task_id)
            elif item.status == 'paused':
                item = replace(item, status='active')
        current['work_item'] = asdict(replace(item, revision=item.revision + 1, **changes))
        return current['work_item']

    def _snapshot(self, old, grant, *, details):
        item = WorkItem.from_task(old)
        plan = {}
        if old.get('work_state'):
            with self.service.task_store.reading() as db:
                record = read_work_state(db, old)
            if record and record['attempt'] == old['execution_attempt'] and record['binding'] == input_binding(old):
                plan = record['plan']
        view = {**asdict(item), 'task_id': old['task_id'], 'turn_id': old['requests'][0]['message_id'],
                'execution_status': old['status'], 'stop_reason': safe_text(str(old.get('stop_reason') or ''))[:120],
                'tool_count': len(old.get('tool_calls', [])), 'current_step': plan.get('current_step'),
                'pending': item.pending or safe_text(plan.get('next_action') or plan.get('blocker') or '')[:320]}
        if len(old['requests']) > 1:
            view['last_supplement'] = safe_text(old['requests'][-1]['text'])[:320]
        if not details:
            # 次要候选只展示定位和简短目标，不携带执行细节。
            return {k: view[k] for k in ('id', 'status', 'turn_id', 'task_id', 'execution_status')} | {
                'objective': item.objective[:160], 'pending': view['pending'][:120]}
        view['observations'] = observations(old, grant, self.service.materials)
        view['uncertain_actions'] = len(old.get('uncertain_attempts', [])) + len(old.get('inflight', []))
        return view

    def snapshot(self, current, grant, *, prior_turn=None):
        candidates, seen = [], set()
        for old in self._sources(current, grant, prior_turn=prior_turn):
            item = WorkItem.from_task(old)
            if item.id in seen:
                continue
            seen.add(item.id)
            # 普通闲聊不自动带入更早的上下文；显式查询仍可按轮次取回。
            if not prior_turn:
                if item.status in ('completed', 'abandoned'):
                    continue
                if item.revision == 1 and not old.get('work_state') and old['status'] not in ('failed', 'blocked'):
                    if not old.get('tool_calls') or old['status'] == 'completed':
                        continue
            view = self._snapshot(old, grant, details=not candidates)
            if not candidates and not view['observations']['items'] and item.evidence_task_id:
                source = next(self._sources(current, grant, owner=item.evidence_task_id), None)
                if source and WorkItem.from_task(source).id == item.id:
                    view['observations'] = observations(source, grant, self.service.materials)
                else:
                    view['observations']['gap'] = 'work_item_source_unavailable'
            candidates.append(view)
            if len(candidates) == 3:
                break
        if prior_turn and not candidates:
            raise AgentBoundaryError('work_item_source_unavailable')
        return {'candidates': candidates, 'automatic_resume': False, 'is_execution_evidence': False,
                'grants_permissions': False, 'selection': 'explicit_turn' if prior_turn else 'recent_distinct_goals',
                'detail_view': 'read_work_context(view=work_items, turn_id=...)'}

    def prepare(self, turn, state, material_session, *, resumed, native):
        """复用原生前缀。工作目标只在初始请求加入候选，接续后由工作笔记提供增量。"""
        from functools import partial
        if material_session is not None:
            material_session.shared_lookup = partial(self.material_source, turn, state.context)
        if (resumed or not hasattr(state, 'progress')
                or native and getattr(state, 'native_tool_history', None) is not None):
            return None
        try:
            task, grant = turn.current(state.context, read_only=True)
            snapshot = self.snapshot(task, grant)
            if not snapshot['candidates']:
                return None
            # 查询期间权限变化则不展示历史候选。
            turn.current(state.context, read_only=True)
        except ValueError as exc:
            state.progress['work_item_gap'] = getattr(exc, 'code', 'work_item_unavailable')
            return None
        selected = snapshot['candidates'][0]['observations']
        state.progress['work_item_projection'] = {
            'attempt': turn.attempt, 'selection': selected['selection'],
            'candidates': [v['id'] for v in snapshot['candidates']],
            'source_task_id': selected['source_task_id'],
            'references': [r['reference'] for r in selected['items'] if 'reference' in r],
            'omitted': selected['omitted'],
            'gaps': [selected['gap']] if 'gap' in selected else [
                r['omitted'] for r in selected['items'] if 'omitted' in r]}
        return snapshot

    def material_source(self, turn, context, reference):
        """材料来源与消费方分离。仅共享原宿主生成、当前仍可访问的历史工具结果。"""
        current, grant = turn.current(context, read_only=True)
        materials = self.service.materials
        if (not bound_to_project(grant) or 'task_material_read' not in turn.admitted_tool_names or not grant.policy.accepts('task_material_read')
                or not isinstance(reference, str)):
            raise AgentBoundaryError('material_reference_not_in_task')
        with self.service.task_store.reading() as db:
            row = db.execute('SELECT task_id FROM agent_task_materials WHERE reference=? AND scope=?',
                             (reference, materials.scope(current))).fetchone()
        if not row or row[0] == current['task_id']:
            raise AgentBoundaryError('material_reference_not_in_task')
        old = next(self._sources(current, grant, owner=row[0]), None)
        if old:
            for call in old.get('tool_calls', []):
                if ((call.get('material_reference') or {}).get('reference') == reference
                        and shareable(call, old, grant)):
                    return old, call
        raise AgentBoundaryError('material_reference_not_in_task')


def bound_to_project(grant):
    return bool((grant.tool_context.get('angelos_workspace_binding') or {}).get('root'))


def shareable(call, old, grant):
    binding = call.get('execution_binding') or {}
    return (call.get('executed') is True and _allowed(grant, call.get('name'))
            and all(binding.get(k) == old[k] for k in ('requester', 'session', 'task_id'))
            and binding.get('attempt') == old['execution_attempt'])


def observations(old, grant, materials):
    """只投影过往定位、版本和进程结果。历史正文按需读取；不向模型重复发送旧工具消息。"""
    # 未登记目录的日常会话也可以切换目标，但不随之开放旧工具原文。
    calls = [c for c in old.get('tool_calls', []) if shareable(c, old, grant)] if bound_to_project(grant) else []
    selected = calls[-2:]
    for call in reversed(calls[:-2]):
        data = (call.get('data') or {}).get('state_updates') or {}
        if data.get('changed') or data.get('execution_session') or call.get('status') == 'error':
            selected.insert(0, call)
            if len(selected) >= 4:
                break
    rows = []
    for call in selected:
        data = (call.get('data') or {}).get('state_updates') or {}
        row = {'call_id': call['id'], 'tool': call['name'], 'status': call['status']}
        for key in ('path', 'start_line', 'end_line', 'sha256', 'changed'):
            if key in data:
                row[key] = safe_text(data[key])[:256] if isinstance(data[key], str) else data[key]
        if data.get('execution_session'):
            session = data['execution_session']
            row['process'] = {k: session.get(k) for k in ('session_id', 'status', 'returncode')}
        ref = (call.get('material_reference') or {}).get('reference')
        if ref and materials and grant.policy.accepts('task_material_read'):
            try:
                record = materials._record(ref, old)
                if record['complete'] and record['kind'] == 'executor_result':
                    row['reference'] = ref
                    row['reader'] = 'task_material_read'
                else:
                    row['omitted'] = 'incomplete_source'
            except AgentBoundaryError as exc:
                row['omitted'] = exc.code
        rows.append(row)
    return {'source_task_id': old['task_id'], 'items': rows, 'omitted': len(calls) - len(selected),
            'selection': 'recent_and_effects', 'historical_only': True}
