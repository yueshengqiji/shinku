"""当前步骤的资料投影与可回读导航；不拥有授权、原稿或完成状态。

顺序：ConversationTurn校验绑定 -> 已保存计划的当前步/依赖引用 -> 可回读
工具预览投影。原材料、读取账本、模型原生消息都不写回；不完整/过期计划
只展示待复核导航，不据它省略资料。相关性不等于证据有效或任务已验收。
"""
from collections.abc import Mapping
import copy
from types import SimpleNamespace

from shinku.agent.work_state import digest
from shinku.agent.task_state import TaskContractError
from shinku.tools.workspace import tool_result
from .contracts import AgentBoundaryError


def focused_steps(work):
    plan = work.get('plan') or {}
    rows = {s['id']: s for s in plan.get('steps', [])}
    selected = set()
    def visit(key):
        if key in rows and key not in selected:
            selected.add(key)
            for dep in rows[key]['depends']:
                visit(dep)
    visit(plan.get('current_step'))
    return selected


def navigation(work, *, direct=False):
    """只缩短模型的导航声明；完整修订由read_work_context随时回读。"""
    if direct and (work.get('input_changed') is True or work.get('prior_turn_unavailable') is True):
        # 用户输入更新后不自动展示旧对象、发现和引用。旧修订仍可显式回读，
        # 也不触碰恢复门用于识别已发生副作用的原始回执。
        return {'revision': work['revision'], 'status': 'requires_review',
            'input_changed': work.get('input_changed') is True, 'is_execution_evidence': False,
            'instruction': '任务输入已更新或旧轮不可用。按当前用户要求重新定位目标与入口；旧计划仅供追溯。',
            'full_plan_retrieval': {'tool': 'read_work_context', 'view': 'plan', 'revision': work['revision']}}
    view = copy.deepcopy(work)
    if not view.get('plan'):
        return view
    selected = focused_steps(work)
    plan = view['plan']
    for row in plan['steps']:
        if row['id'] not in selected:
            row['goal_omitted_chars'] = max(0, len(row['goal']) - 160)
            row['goal'] = row['goal'][:160]
    for key in ('findings', 'hypotheses', 'decisions', 'ruled_out'):
        if key not in plan:
            continue
        values = plan[key]
        plan[key] = [s[:240] for s in values[:4]]
        view[key + '_omitted_items'] = max(0, len(values) - 4)
        view[key + '_omitted_chars'] = sum(map(len, values)) - sum(map(len, plan[key]))
    view['references'] = [r for r in view.get('references', []) if r['step_id'] in selected]
    view['full_plan_retrieval'] = {'tool': 'read_work_context', 'view': 'plan', 'revision': work['revision']}
    return view


def add_read_feedback(view, task, coverage):
    """把本尝试最近的行读取回执放回当前计划步骤，供模型在下一轮自行选择动作。

    只补模型导航。已有读取索引负责工作区与版本过滤，原回执负责正文及其截断说明。
    不修改保存的计划，也不替模型认定旧材料与当前假设相关。
    """
    if view.get('status') != 'active' or not task.get('tool_calls'):
        return
    calls = task['tool_calls']
    # 刚登记计划时仍可接住前一条读取；已有其他操作后不再反复提示旧观察。
    call = calls[-2] if len(calls) > 1 and calls[-1].get('name') == 'update_work_plan' else calls[-1]
    binding = call.get('execution_binding') or {}
    if (call.get('name') != 'workspace_read_lines' or call.get('executed') is not True
            or call.get('status') != 'ok' or binding.get('attempt') != task['execution_attempt']
            or any(binding.get(key) != task[key] for key in ('task_id', 'requester', 'session'))):
        return
    data = (call.get('data') or {}).get('state_updates') or {}
    start, end = data.get('start_line'), data.get('end_line')
    if type(start) is not int or type(end) is not int or not 1 <= start <= end:
        return
    covered = any(file['path'] == data.get('path') and file['sha256'] == data.get('sha256')
                  and any(lo <= start and end <= hi for lo, hi in file['ranges'])
                  for file in coverage['files'])
    if not covered:
        return
    step = view['plan']['current_step']
    if step:
        # 与模型填写的 plan 并列，避免模型下次更新时把宿主字段抄进步骤 schema。
        view['step_observation'] = {'step_id': step, 'tool_call_id': call['id'],
            'path': data['path'], 'sha256': data['sha256'], 'lines': [start, end],
            'reused_read': data.get('reused_read') is True,
            'guidance': '对照当前步骤和待核实的问题。依据够用就执行下一项修改、验证或交付；'
                        '若缺具体原文，按需补取那一段。'}


def focused_tool_ids(work, task):
    """只引用当前有效计划已绑定的原回执；旧尝试、变化的输入和伪造引用不保留正文。"""
    if work.get('status') != 'active':
        return ()
    selected = focused_steps(work)
    calls = {row.get('id'): row for row in task.get('tool_calls', [])}
    return tuple(dict.fromkeys(ref['id'] for ref in work.get('references', [])
        if ref.get('step_id') in selected and ref.get('kind') == 'tool_call'
        and ref.get('id') in calls and digest(calls[ref['id']]) == ref.get('receipt_sha256')))[:32]


def focus_payload(payload, transcript, work, task):
    """只投影有真实保留引用的可选工具预览；最近反馈和无回读入口的原文保留。"""
    data, history = copy.deepcopy(payload), copy.deepcopy(transcript)
    if work.get('status') != 'active' or not focused_steps(work):
        return data, history
    package = data.get('task_materials') or {}
    items = {r['reference']: r for r in package.get('items', [])}
    selected, missing = set(), []
    calls = {r.get('id'): r for r in task.get('tool_calls', [])}
    invalid = {g.get('reference') for g in data.get('information', {}).get('gaps', [])
        if g.get('reason') not in {'material_read_pending', 'material_media_input_pending'}}
    for ref in work.get('references', []):
        if ref['step_id'] not in focused_steps(work):
            continue
        if ref['kind'] == 'material':
            row = items.get(ref['id'])
            valid = bool(row and row.get('version') == ref.get('version')
                and row.get('content_sha256') == ref.get('content_sha256'))
            target = ref['id']
        else:
            call = calls.get(ref['id'])
            valid = bool(call and digest(call) == ref.get('receipt_sha256'))
            original_ref = (call or {}).get('material_reference', {})
            target = original_ref.get('reference')
            row = items.get(target)
            valid = bool(valid and row and row.get('provenance', {}).get('invocation_id') == ref['id']
                and row.get('version') == original_ref.get('version')
                and row.get('content_sha256') == original_ref.get('content_sha256'))
        # 信息包由原材料门实时重验；过期/撤销/上游不完整只回退预览选择，
        # 不清除缺口，不把“计划引用过它”当作新的可用凭据。
        valid = bool(valid and target not in invalid and row.get('retrieval') == 'available'
            and row.get('complete') is True)
        if valid:
            selected.add(target)
        else:
            missing.append(ref['id'])
    # 计划未选到可回读来源时不猜相关性；引用有缺口则保留全部预览供复核。
    if not selected or missing:
        return data, history
    recent = {r.get('material_reference', {}).get('reference') for r in task.get('tool_calls', [])[-2:]}
    selected |= recent
    omitted = []
    for row in package.get('items', []):
        if (row.get('kind') != 'executor_result' or row.get('required') is not False
                or row.get('retrieval') != 'available' or row['reference'] in selected):
            continue
        if isinstance(row.get('content'), str):
            row['content'] = ''
            row['omitted_chars'] = row['content_chars']
            omitted.append(row['reference'])
    for row in history[:-2]:
        if not isinstance(row, Mapping) or row.get('role') != 'tool':
            continue
        ref = row.get('material_reference') or {}
        if ref.get('reference') in omitted:
            original = str(row.get('content') or '')
            row['content'] = '[当前步骤外的工具预览；原文可按 material_reference 回读]'
            row['feedback_information'] = {'full_source_retained': True, 'omitted_chars': len(original),
                'reason': 'outside_current_step', 'prior_projection': row.get('feedback_information')}
    data['step_focus'] = {'mode': 'host_bound_plan_navigation', 'revision': work['revision'],
        'current_step': work['plan']['current_step'], 'selected_references': sorted(r for r in selected if r),
        'omitted_previews': omitted, 'full_sources_retained': True, 'read_records_unchanged': True,
        'is_execution_evidence': False, 'native_protocol_messages_unchanged': True}
    # 索引会重复携带旧用户背景，原请求/补充/原始历史仍在原包，按需回读。
    data.pop('answer_context', None)
    return data, history


class WorkContextTool:
    """同一任务内的导航读取；不执行外部操作，读取不重置停滞计数。"""
    tool_type = 'read_work_context'
    agent_permission_class = 'read'
    agent_progress_class = 'change'
    agent_execution_evidence = False
    agent_observation_receipt_fields = ('view', 'coverage', 'previous_task', 'revision', 'workflow', 'guide_sha256', 'is_execution_evidence')

    def __init__(self, turn):
        self.turn = turn

    def build_prompt_instruction(self):
        navigation = ('已知计划路径和条目时直接在该文件内定位；核对当前版本或运行状态时读取当前工作区或宿主。'
                      '需要核对上轮原话时用 view=dialogue，可选 turn_id；更早或更长原文用 read_task_records。'
                      'view=work_items 查看工作目标与材料定位，可指定 turn_id。view=handoff 查更多接续线索。'
                      if self.turn.reply_delivery else '')
        return (navigation + '按需读取完整计划（view=plan，revision取当前导航修订号）或可调整工作参考'
                '（view=workflow，workflow为diagnosis/project_analysis/modify_validate）。简单任务无需调用。')

    def tool_metadata(self):
        from .workflows import GUIDES
        views = ['plan', 'workflow']
        props = {'view': {'type': 'string', 'enum': views}, 'revision': {'type': 'integer', 'minimum': 1},
                 'workflow': {'type': 'string', 'enum': list(GUIDES)}}
        if self.turn.reply_delivery:
            views.extend(['dialogue', 'handoff', 'work_items'])
            props['turn_id'] = {'type': 'string', 'minLength': 1, 'maxLength': 128}
        return SimpleNamespace(input_schema={'type': 'object', 'additionalProperties': False,
            'properties': props, 'required': ['view']})

    def normalize_call(self, call):
        if not isinstance(call, Mapping):
            return None
        args = {k: v for k, v in call.items() if k != 'type' and not str(k).startswith('_tool_') and k != '_native_tool_call'}
        if self.turn.reply_delivery:
            if args == {'view': 'handoff'}:
                return args
            if args.get('view') in ('dialogue', 'work_items') and set(args) <= {'view', 'turn_id'}:
                if 'turn_id' not in args or isinstance(args['turn_id'], str) and 0 < len(args['turn_id']) <= 128:
                    return args
        if (args.get('view') == 'plan' and set(args) <= {'view', 'revision'}
                and ('revision' not in args or type(args['revision']) is int and args['revision'] >= 1)):
            return args
        from .workflows import GUIDES
        if (set(args) == {'view', 'workflow'} and args['view'] == 'workflow'
                and isinstance(args['workflow'], str) and args['workflow'] in GUIDES):
            return args
        return None

    def _history_view(self, args, context, task, grant):
        """回读只产生导航回执。执行候选沿用原工作区和双工具授权，IO 后重验绑定。"""
        from .conversation_history import prior_user_input
        handoff = args['view'] in ('handoff', 'work_items')
        required = ('read_task_records', 'workspace_read_lines') if handoff else ()
        if args['view'] == 'work_items' and not (context.get('angelos_workspace_binding') or {}).get('root'):
            required = ('read_task_records',)

        def check(current):
            if (not current.policy.accepts(self.tool_type)
                    or any(name not in current.allowed_tools or not current.policy.accepts(name) for name in required)
                    or current.tool_context.get('angelos_workspace_binding') != context.get('angelos_workspace_binding')):
                raise AgentBoundaryError('work_context_not_authorized')

        check(grant)
        if handoff:
            continuity = getattr(self.turn.service, 'angelos_task_continuity', None)
            if args['view'] == 'work_items' and continuity:
                value = continuity.work_items.snapshot(task, grant, prior_turn=args.get('turn_id'))
                value['current'] = task.get('work_item')
            else:
                value = (continuity.execution_candidates(task, context) if continuity else
                         {'candidates': [], 'coverage': {'lookup': 'unavailable', 'provides_task_total': False}})
        else:
            value = {'exchange': prior_user_input(self.turn, context, task, args.get('turn_id'), include_reply=True)}
        _, fresh = self.turn.current(context, read_only=True)
        check(fresh)
        return tool_result(self.tool_type, {'view': args['view'], **value,
            'grants_permissions': False, 'is_execution_evidence': False})

    def execute(self, *, call, context):
        try:
            task, fresh = self.turn.current(context)
            if not fresh.policy.accepts(self.tool_type):
                raise AgentBoundaryError('work_context_not_authorized')
            args = self.normalize_call(call)
            if args is None:
                raise AgentBoundaryError('work_context_arguments_invalid')
            if args['view'] in {'dialogue', 'handoff', 'work_items'}:
                return self._history_view(args, context, task, fresh)
            if args['view'] == 'workflow':
                from .workflows import workflow_reference
                return tool_result(self.tool_type, workflow_reference(args['workflow'], self.turn.handlers, fresh))
            work = self.turn.work_plan.snapshot(context)
            # 修订号同时约束快照与调用签名；计划更新后可读取新修订，既不开放
            # 无界重复读取，也不把内部导航冒充业务进展来重置原停滞保护。
            if 'revision' in args and args['revision'] != work['revision']:
                raise AgentBoundaryError('work_context_revision_conflict')
            return tool_result(self.tool_type, {'view': 'plan', **work})
        except (AgentBoundaryError, TaskContractError) as exc:
            return tool_result(self.tool_type, {'code': str(exc)}, error=str(exc))
