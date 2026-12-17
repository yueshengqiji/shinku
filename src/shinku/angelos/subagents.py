"""显式只读子代理的宿主账本；任务和执行仍由原 AgentService/协调器拥有。

工作台登记用户选择，工具只创建绑定父任务的子目标；授权在每次调用重新取交集。
关系和交接原文持久化，进程重启不重放工具。普通任务不注册模型可见入口。
"""
from dataclasses import replace
import json

from shinku.agent_runtime.contracts import AgentBoundaryError, AgentScope, AgentTurnRequest, canonical_hash
from shinku.tools.execution import ExecutionPolicy


READ_TOOLS = frozenset({'workspace_info', 'workspace_search', 'workspace_read_lines'})
CONTROL_TOOLS = frozenset({'subagent_start', 'subagent_read', 'subagent_cancel', 'subagent_review'})
CHILD_LIMITS = dict(max_requests=8, max_tokens=1000000, max_tools=24, max_active_seconds=300)
DONE = frozenset({'completed', 'partial', 'failed', 'canceled', 'blocked', 'waiting_user'})


class Subagents:
    def __init__(self, service, requester, usage_view=None):
        self.service, self.requester = service, requester
        self.enabled = True
        self.usage_view = usage_view
        with service.task_store._transaction() as db:
            db.execute('CREATE TABLE IF NOT EXISTS angelos_subagent_parents '
                       '(parent_id TEXT PRIMARY KEY, requester TEXT, session TEXT, goal_hash TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS angelos_subagent_children '
                       '(child_id TEXT PRIMARY KEY, parent_id TEXT, child_key TEXT, payload TEXT, '
                       'UNIQUE(parent_id,child_key))')
            # 跟随父任务原有保留期清理交接资料。失去绑定的子任务必须拒绝执行，不能升级成普通任务。
            db.execute('CREATE TRIGGER IF NOT EXISTS angelos_subagent_parent_cleanup '
                'AFTER DELETE ON agent_conversation_tasks BEGIN '
                'DELETE FROM angelos_subagent_children WHERE parent_id=old.task_id; '
                'DELETE FROM angelos_subagent_parents WHERE parent_id=old.task_id; END')
            db.execute('DELETE FROM angelos_subagent_children WHERE parent_id NOT IN '
                       '(SELECT task_id FROM agent_conversation_tasks)')
            db.execute('DELETE FROM angelos_subagent_parents WHERE parent_id NOT IN '
                       '(SELECT task_id FROM agent_conversation_tasks)')

    def enable(self, scope, task_id, text):
        """仅由本机工作台的显式选项调用；重复登记不能改变原任务授权。"""
        if not self.enabled or scope.requester != self.requester:
            raise AgentBoundaryError('subagents_unavailable')
        value = (task_id, scope.requester, scope.session, canonical_hash(text))
        with self.service.task_store._transaction() as db:
            old = db.execute('SELECT * FROM angelos_subagent_parents WHERE parent_id=?', (task_id,)).fetchone()
            if old and tuple(old) != value:
                raise AgentBoundaryError('subagent_parent_conflict')
            db.execute('INSERT OR IGNORE INTO angelos_subagent_parents VALUES (?,?,?,?)', value)

    def link(self, task_id):
        with self.service.task_store.reading() as db:
            row = db.execute('SELECT payload FROM angelos_subagent_children WHERE child_id=?', (task_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def parent_enabled(self, scope, task):
        with self.service.task_store.reading() as db:
            row = db.execute('SELECT requester,session,goal_hash FROM angelos_subagent_parents WHERE parent_id=?',
                             (task['task_id'],)).fetchone()
        return bool(row and tuple(row) == (scope.requester, scope.session,
                    canonical_hash(task['requests'][0]['text'])) and self.enabled and not self.link(task['task_id']))

    def parent(self, scope, link):
        parent = self.service._get(scope, link['parent_id'])
        if (parent['execution_attempt'] != link['parent_attempt'] or parent.get('cancel_requested')
                or parent['status'] in DONE):
            raise AgentBoundaryError('subagent_parent_inactive')
        record = self.service.coordinator.get(parent['task_id'], profile_user_id=scope.requester, session_id=scope.session)
        if not record or record['status'] in {'failed', 'canceled', 'completed'}:
            raise AgentBoundaryError('subagent_parent_inactive')
        return parent

    def restrict(self, grant, scope, task, operation):
        """在权限包装之后收紧子任务；父任务原授权仍独立复验，不接受模型权限字段。"""
        if not task.get('task_id'):
            return grant  # 宿主能力探测可使用空任务，不应产生子代理状态或改变旧授权。
        link = self.link(task['task_id'])
        if not link:
            if (task.get('requests') or [{}])[0].get('message_id', '').startswith('subagent:'):
                raise AgentBoundaryError('subagent_binding_missing')
            if operation == 'resume' and self.pending(scope, task['task_id']):
                raise AgentBoundaryError('subagent_children_still_active')
            if (self.parent_enabled(scope, task) and grant.tool_context.get('angelos_permission_level') != 'zayin'):
                names = frozenset(n for n in CONTROL_TOOLS if n not in grant.policy.blocked)
                return replace(grant, allowed_tools=grant.allowed_tools | names,
                    policy=replace(grant.policy, allowed=(grant.policy.allowed | names) if grant.policy.allowed else frozenset()))
            return grant
        if (scope.requester, scope.session) != (link['requester'], link['session']):
            raise AgentBoundaryError('subagent_scope_denied')
        if operation == 'resume':
            raise AgentBoundaryError('subagent_resume_requires_parent')
        parent = self.service._get(scope, link['parent_id']) if operation == 'cancel' else self.parent(scope, link)
        parent_grant = self.service._grant(scope, parent, 'cancel' if operation == 'cancel' else 'inspect')
        allowed = grant.allowed_tools & parent_grant.allowed_tools & READ_TOOLS
        allowed = frozenset(n for n in allowed if grant.policy.accepts(n) and parent_grant.policy.accepts(n))
        context = dict(grant.tool_context)
        # 子任务只借用同一父轮次的工作区边界，权限层已收紧为精确读取白名单。
        if isinstance(context.get('angelos_workspace_binding'), dict):
            context['angelos_workspace_binding'] = {**context['angelos_workspace_binding'], 'access': 'read_only'}
        if not (context.get('angelos_workspace_binding') or {}).get('root'):
            allowed = frozenset()
        def current():
            try:
                return (grant.still_authorized() and (operation == 'cancel' or
                        self.enabled and parent_grant.still_authorized() and bool(self.parent(scope, link))))
            except AgentBoundaryError:
                return False
        return replace(grant, allowed_tools=allowed, permission_mode='readonly',
            policy=ExecutionPolicy(allowed=allowed or frozenset({'__no_child_tools__'}),
                blocked=grant.policy.blocked | parent_grant.policy.blocked,
                approval_required_by_risk=grant.policy.approval_required_by_risk, default_risk='low'), tool_context=context,
            budget_limits=CHILD_LIMITS, still_authorized=current,
            authorization_ref=grant.authorization_ref + ':child:' + link['parent_id'])

    def rows(self, parent_id):
        with self.service.task_store.reading() as db:
            return [json.loads(r[0]) for r in db.execute(
                'SELECT payload FROM angelos_subagent_children WHERE parent_id=? ORDER BY child_key', (parent_id,))]

    def start(self, scope, parent, *, key, goal, reason, context):
        """服务锁内先写关系再提交；稳定键重试不会创建第二个任务。最多两个名额。"""
        with self.service._lock:
            parent = self.service._get(scope, parent['task_id'])
            if not self.parent_enabled(scope, parent) or parent.get('cancel_requested') or parent['status'] in DONE:
                raise AgentBoundaryError('subagents_not_enabled')
            grant = self.service._grant(scope, parent, 'inspect')
            if 'subagent_start' not in grant.allowed_tools or not grant.policy.accepts('subagent_start'):
                raise AgentBoundaryError('subagents_not_authorized')
            request_key = 'subagent:' + canonical_hash([parent['task_id'], key])
            child_id = 'agent:' + canonical_hash([scope.requester, scope.session, request_key])[:32]
            request = AgentTurnRequest(request_key, '只读调查子任务：' + goal,
                constraints=tuple(parent.get('confirmed_constraints', ())),
                sources=tuple([{'id': 'parent-request', 'content': parent['requests'][0]['text']},
                    *([{'id': 'selected-handoff', 'content': context}] if context else [])]))
            payload = request.payload()
            link = dict(child_id=child_id, parent_id=parent['task_id'], parent_attempt=parent['execution_attempt'],
                requester=scope.requester, session=scope.session, key=key, goal=goal, reason=reason,
                context=context, digest=canonical_hash(payload), created=self.service.task_store.clock())
            old = self.link(child_id)
            if old:
                if any(old[k] != link[k] for k in ('digest', 'parent_attempt', 'reason')):
                    raise AgentBoundaryError('subagent_key_conflict')
            else:
                if len(self.rows(parent['task_id'])) >= 2:
                    raise AgentBoundaryError('subagent_limit')
                with self.service.task_store._transaction() as db:
                    db.execute('INSERT INTO angelos_subagent_children VALUES (?,?,?,?)',
                        (child_id, parent['task_id'], key, json.dumps(link, ensure_ascii=False)))
            # 提交未知时仍保留关系，查询/同键重试可定位；不得改键绕过两个名额。
            self.service.bind(scope).submit(request)
            return child_id

    def pending(self, scope, parent_id):
        pending = []
        for row in self.rows(parent_id):
            record = self.service.coordinator.get(row['child_id'], profile_user_id=scope.requester, session_id=scope.session)
            if record and (record['worker_active'] or record['status'] == 'queued'
                           or record['status'] == 'blocked' and record.get('metadata', {}).get('model_wait')):
                pending.append(row['child_id'])
        return pending

    def cancel_children(self, scope, parent_id):
        with self.service._lock:
            for row in self.rows(parent_id):
                child = self.service.task_store.read_current(row['child_id'], requester=scope.requester, session=scope.session)
                record = self.service.coordinator.get(row['child_id'], profile_user_id=scope.requester, session_id=scope.session)
                active = record and (record['worker_active'] or record['status'] == 'queued' or
                    record['status'] == 'blocked' and record.get('metadata', {}).get('model_wait'))
                # 已退出的待答/失败子报告保留原文；只停止仍可能继续执行的任务。
                if child and active:
                    try:
                        self.service._cancel(scope, self.service._handle(child))
                    except AgentBoundaryError as exc:
                        if not exc.code.startswith('task_already_'):
                            raise

    def snapshot(self, scope, parent_id, *, child_id=None):
        """只读结构化事实；正文分页由工具/API 调用方裁切，报告保持未核验标签。"""
        self.service._get(scope, parent_id)
        rows = self.rows(parent_id)
        if child_id and not any(r['child_id'] == child_id for r in rows):
            raise AgentBoundaryError('subagent_scope_denied')
        result = []
        for link in rows:
            if child_id and link['child_id'] != child_id:
                continue
            task = self.service.task_store.read_current(link['child_id'], requester=scope.requester, session=scope.session)
            view = self.service._status(scope, link['child_id']) if task else {}
            report = (task or {}).get('execution_result', {}).get('execution_report', {}).get('text', '')
            calls = (task or {}).get('tool_calls', [])
            from .usage_view import summarize
            try:
                usage = self.usage_view.read([link['child_id']]) if self.usage_view is not None else []
                provider_usage = {**summarize(usage), 'available': bool(usage)}
            except Exception:
                # 计量缺口只标记未知，不能遮住已有执行报告或触发重复模型请求。
                provider_usage = {'available': False, 'reason': 'usage_unavailable'}
            result.append({**{k: link[k] for k in ('child_id', 'goal', 'reason', 'context', 'created')},
                'status': view.get('status', 'submission_unknown'), 'worker_active': view.get('worker_active', False),
                'budget': (task or {}).get('budget'), 'provider_usage': provider_usage,
                'report': report,
                'report_source': 'child_model_unverified', 'parent_review': link.get('review', 'not_reviewed'),
                'receipts': [{'id': c.get('id'), 'tool': c.get('name'), 'status': c.get('status'),
                              'data': c.get('data')} for c in calls],
                'error': view.get('reason') or (task or {}).get('stop_reason', ''),
                'updated': (task or {}).get('updated'),
                'last_receipt': ({k: calls[-1].get(k) for k in ('id', 'name', 'status')} if calls else None)})
        return {'parent_id': parent_id, 'children': result, 'max_children': 2}

    def tools(self, turn):
        if (not CONTROL_TOOLS <= turn.grant.allowed_tools
                or not self.parent_enabled(turn.scope, self.service._get(turn.scope, turn.task_id))):
            return []
        from .subagent_tools import SubagentTool
        return [SubagentTool(self, turn, action) for action in ('start', 'read', 'cancel', 'review')]

    def report(self, scope, parent_id, child_id):
        row = self.snapshot(scope, parent_id, child_id=child_id)['children'][0]
        # 模型读取结果正文和回执索引；完整交接与原始工具数据由详情接口提供。
        value = {k: row[k] for k in ('child_id', 'goal', 'status', 'report', 'report_source', 'error', 'budget')}
        value['receipt_index'] = [{k: r[k] for k in ('id', 'tool', 'status')} for r in row['receipts']]
        body = json.dumps(value, ensure_ascii=False)
        return body, canonical_hash(value)

    def review(self, scope, task, args):
        _, version = self.report(scope, task['task_id'], args['child_id'])
        if args['version'] != version:
            raise AgentBoundaryError('subagent_report_changed')
        if args['verdict'] == 'checked' and not self.read_complete(scope, task, args['child_id'], task.get('tool_calls', [])):
            raise AgentBoundaryError('subagent_report_read_required')
        ids = args.get('receipt_ids', [])
        calls = {r.get('id'): r for r in task.get('tool_calls', [])
                 if r.get('name') not in CONTROL_TOOLS and r.get('status') == 'ok'
                 and r.get('execution_binding', {}).get('attempt') == task['execution_attempt']}
        if any(i not in calls for i in ids) or args['verdict'] == 'checked' and not ids:
            raise AgentBoundaryError('subagent_review_receipt_required')
        link = self.link(args['child_id'])
        link['review'] = {'verdict': args['verdict'], 'summary': args['summary'], 'version': version,
            'parent_receipt_ids': ids, 'source': 'parent_model_review', 'semantic_certified': False}
        with self.service.task_store._transaction() as db:
            db.execute('UPDATE angelos_subagent_children SET payload=? WHERE child_id=? AND parent_id=?',
                (json.dumps(link, ensure_ascii=False), args['child_id'], task['task_id']))
        return link['review']

    def read_complete(self, scope, task, child_id, calls):
        body, version = self.report(scope, task['task_id'], child_id)
        ranges = []
        for call in calls:
            row = (call.get('data') or {}).get('state_updates', {})
            if (call.get('name') == 'subagent_read' and call.get('status') == 'ok'
                    and row.get('child_id') == child_id and row.get('version') == version
                    and call.get('execution_binding', {}).get('attempt') == task['execution_attempt']):
                ranges.append((row['offset'], row['offset'] + row['provided_chars']))
        end = 0
        for lo, hi in sorted(ranges):
            if lo <= end:
                end = max(end, hi)
        return end >= len(body)

    def delivery_gap(self, scope, task, calls):
        """要求主代理取齐当前结果并登记复核；工具回执约束不能证明模型理解正确。"""
        for link in self.rows(task['task_id']):
            _, version = self.report(scope, task['task_id'], link['child_id'])
            if not self.read_complete(scope, task, link['child_id'], calls):
                return 'subagent_report_read_required'
            if link.get('review', {}).get('version') != version:
                return 'subagent_parent_review_required'
        return ''

    def budget(self, scope, task, budget):
        link = self.link(task['task_id'])
        if link:
            parent = self.service._sessions.get(link['parent_id'])
            if parent is None or parent.attempt != link['parent_attempt']:
                raise AgentBoundaryError('subagent_parent_session_missing')
            from .subagent_budget import LinkedBudget
            budget = LinkedBudget(budget, parent.budget, lambda: self.service._write(scope,
                link['parent_id'], parent.attempt, lambda row: row.update(budget=parent.budget.snapshot())))
        return budget
