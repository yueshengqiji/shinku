"""同一执行循环的调查提醒和续查说明；宿主核对批次绑定，模型解释证据缺口。

宿主只知道调用/笔记发生过，不把新日志当作目标进展，也不替模型断定证据
足够。状态随原任务progress保存；原生请求仅在阶段变化时追加，保持旧前缀。
"""
from collections.abc import Mapping
from dataclasses import replace
import copy
import time

from shinku.agent_runtime.information import safe_text


FIELD = 'investigation_reason'
GUIDE = ('收到调查提醒或补读要求时，本批填写一份 investigation_reason，'
         '说明 gap（缺什么）和 impact（如何影响交付）。可沿用有效计划，'
         'scope_reason 不替代续查理由，private_shell 的 poll/cancel 不需要。')
_NAVIGATION = {'update_work_plan', 'link_prior_request', 'read_work_context', 'request_context_compaction',
               'declare_task_contract', 'request_task_extension', 'prepare_task_closeout', 'task_material_read',
               'read_self_state', 'discover_tools'}


def reason_specs(specs, handlers):
    """工具定义在整轮内稳定；理由属于宿主协议，执行适配器只接收业务参数。"""
    result = []
    for spec in specs:
        fn = spec['function']
        name = fn['name']
        handler = handlers.get(name)
        if (name in _NAVIGATION or name != 'private_shell' and
                getattr(handler, 'agent_progress_class', '') == 'change' and
                not callable(getattr(handler, 'agent_progress_class_for_call', None))):
            result.append(spec)
            continue
        schema = fn['parameters']
        # 条件要求不能变成全轮必填字段，否则首次读取和普通轮询也会被误挡。
        prop = {'type': 'object', 'description': GUIDE,
                'properties': {
                    'gap': {'type': 'string', 'minLength': 1, 'description': '尚缺、需要本批工具核实的具体事实。'},
                    'impact': {'type': 'string', 'minLength': 1, 'description': '核对结果将怎样改变答复或下一步决定。'}},
                'required': ['gap', 'impact'], 'additionalProperties': False}
        result.append({**spec, 'function': {**fn, 'parameters': {**schema,
            'properties': {**schema.get('properties', {}), FIELD: prop}}}})
    return result


def split_reasons(calls):
    reasons, clean = {}, []
    for call in calls:
        if FIELD in call.arguments:
            args = dict(call.arguments)
            reasons[call.id] = args.pop(FIELD)
            call = replace(call, arguments=args)
        clean.append(call)
    return reasons, clean


def _reason_text(value):
    if not isinstance(value, str):
        return ''
    visible = ''.join(c if c.isprintable() else ' ' for c in value)
    text = safe_text(' '.join(visible.split()))
    return text if len(text) <= 1000 else text[:999] + '…'


def _plan_reason(state, checkpoint):
    """只借用已提交、当前有效的计划，同一修订不能反复为后续提醒放行。"""
    context = state.context
    task = context['agent_task_state']
    revision = (task.get('work_state') or {}).get('revision', 0)
    if revision <= checkpoint.get('used_plan', 0):
        return None
    from shinku.agent_runtime.reply_delivery import delivery_turn
    turn = delivery_turn(context)
    if not turn or 'update_work_plan' not in turn.admitted_tool_names:
        return None
    snapshot = turn.work_plan.snapshot(context)
    if snapshot['status'] != 'active' or snapshot['revision'] != revision:
        return None
    plan = snapshot['plan']
    gap = plan.get('blocker') or next(iter(reversed(plan.get('hypotheses', []))), '')
    impact = next(iter(reversed(plan.get('decisions', []))), '')
    gap, impact = _reason_text(gap), _reason_text(impact)
    if not (plan.get('next_action') and gap and impact):
        return None
    return {'gap': gap, 'impact': impact}, revision


def continuation_targets(state, calls, checkpoint_kind, progress_class):
    """常规派发与批准恢复共用范围判定；缓存读取只在禁止回退读盘时豁免。"""
    if checkpoint_kind == 'read_extension':
        return checkpoint_kind, [call.id for call in calls]
    if (checkpoint_kind != 'normal' or state.context.get('angelos_investigation_guidance') is not True
            or not state.progress.get('investigation_checkpoint', {}).get('pending')):
        return checkpoint_kind, []
    from .budget import current_task_budget
    budget = current_task_budget()
    if budget is not None and budget.tool_remaining() == 0:
        return checkpoint_kind, []  # 耗尽时由硬预算入口报告，理由不能放行。
    from shinku.angelos.task_checkpoint import _cached_batch
    if _cached_batch(state.context, calls):
        return 'cache_only', []
    targets = []
    for call in calls:
        if call.name == 'private_shell':
            # 只看操作类型，轮询与取消已有进程无需为同一命令再次说明。
            investigates = call.arguments.get('action', 'start') == 'start'
        else:
            investigates = call.name not in _NAVIGATION and progress_class(call) == 'observe'
        if investigates:
            targets.append(call.id)
    return checkpoint_kind, targets


def check_continuation(state, calls, targets, reasons, *, extension=None):
    """完整理由覆盖整批；保留各自的调用来源，计划仅补足显式说明中的缺口。"""
    # 批量补读可先于周期整理发生。共用一份说明，不伪造 pending 或重置原调查计数。
    task = state.context['agent_task_state']
    if 'investigation_checkpoint' not in state.progress:
        state.progress['investigation_checkpoint'] = {
            'calls': 0, 'since_note': 0, 'plan_revision': (task.get('work_state') or {}).get('revision', 0),
            'input': task['requests'][-1]['message_id']}
    record = state.progress['investigation_checkpoint']
    fields = ('gap', 'impact')
    complete, partial, issues = {}, {}, []
    for ident, reason in reasons.items():
        values = {k: _reason_text(reason.get(k)) for k in fields} if isinstance(reason, dict) else {}
        missing = [k for k in fields if not values.get(k)]
        if missing:
            partial[ident] = values
            issues.append({'call_id': ident, 'missing_fields': missing,
                           'kind': 'missing_fields' if isinstance(reason, dict) else 'invalid_type'})
        else:
            complete[ident] = values

    revision = None
    if not complete:
        plan = _plan_reason(state, record)
        if plan is None:
            record['denials'] = record.get('denials', 0) + 1
            if issues:
                detail = '；'.join(f"{item['call_id']} 缺少 {', '.join(item['missing_fields'])}" for item in issues)
            else:
                detail = '本批没有提交续查说明'
            # 拒绝是整批执行前校验；明确允许原业务参数补理由重提，避免误报权限不足。
            return (detail + '。本批所有工具均未执行，当前没有可沿用的完整计划理由。'
                    '保留原业务参数，在本批任一支持该字段的工具上补齐说明后重新提交；执行权限仍由宿主另行核验。' + GUIDE,
                    {'code': 'investigation_reason_required', 'reason_count': len(reasons), 'issues': issues,
                     'batch_executed': False, 'retry_with_reason': True,
                     'required_fields': ['gap', 'impact'], 'target_call_ids': list(targets)})
        fallback, revision = plan
        # 无显式理由时计划覆盖目标调用；有部分说明时保留原字段，只补缺项。
        for ident in partial or targets:
            values = partial.get(ident, {})
            complete[ident] = {k: values.get(k) or fallback[k] for k in fields}

    groups = {}
    for ident, values in complete.items():
        supplied = partial.get(ident, {})
        filled = tuple(k for k in fields if revision and not supplied.get(k))
        key = (values['gap'], values['impact'], filled)
        groups.setdefault(key, []).append(ident)
    entries, lines = [], []
    labels = {call.id: f'{i}. {call.name}' for i, call in enumerate(calls, 1)}
    for (gap, impact, filled), ids in groups.items():
        entries.append({'gap': gap, 'impact': impact, 'calls': ids, 'fields_from_plan': list(filled)})
        label = '、'.join(labels[i] for i in ids) + ' · ' if len(groups) > 1 else ''
        origin = f"（计划 v{revision} 提供 {', '.join(filled)}）" if filled else ''
        lines.append(f'{label}继续核实 · {gap}。对答复的影响 · {impact}{origin}')

    if extension:
        ranges = [f"{_reason_text(r['path'])} 第 {r['start_line']}–{r['start_line'] + r['line_count'] - 1} 行"
                  for r in extension['reads']]
        lines.insert(0, '定点补读 · ' + '、'.join(ranges))
    if revision:
        record['used_plan'] = revision
    checkpoint = record.get('pending', 'extension')
    record['admitted_ids'] = targets
    record.pop('denials', None)
    state.progress.setdefault('investigation_updates', []).append({
        'id': f"investigation:{task['execution_attempt']}:{checkpoint}:{calls[0].id}",
        'created': time.time(), 'source': 'host_investigation', 'is_fact_evidence': False,
        'calls': [call.id for call in calls], 'plan_revision': revision, 'reasons': entries,
        **({'extension': extension} if extension else {}),
        'text': '\n'.join(lines)})
    return None


def restore_investigation(state, prior):
    """持久化恢复保留已公开说明；只有同一请求继续使用原提醒和计数。"""
    if not isinstance(state.context, Mapping) or state.context.get('angelos_investigation_guidance') is not True:
        return
    if prior.get('investigation_updates'):
        state.progress['investigation_updates'] = copy.deepcopy(prior['investigation_updates'])
    requests = state.context['agent_task_state'].get('requests') or [{}]
    record = prior.get('investigation_checkpoint', {})
    if record.get('input') and record['input'] == requests[-1].get('message_id'):
        for key in ('investigation_checkpoint', 'investigation_seen', 'investigation_advisory'):
            if key in prior:
                state.progress[key] = copy.deepcopy(prior[key])



def note_investigation(state, invocation, event, *, executed=False):
    context = state.context if isinstance(state.context, Mapping) else {}
    if context.get('angelos_investigation_guidance') is not True:
        return
    # 只有本批实际启动的调查动作可以消费提醒。无效、重复或未获授权的提议不能替下一批放行。
    record = state.progress.get('investigation_checkpoint', {})
    if executed and getattr(invocation, 'id', None) in record.get('admitted_ids', ()):
        record.pop('pending', None)
        record.pop('admitted_ids', None)
        state.progress.pop('investigation_advisory', None)
    if event.get('waiting') or invocation.name in {
        'update_work_plan', 'link_prior_request', 'read_work_context', 'request_context_compaction', 'declare_task_contract'}:
        return
    # 同一回执被重复poll/回读不构成新的调查动作，也不应提前触发整理提醒。
    # 只用宿主进度账本的指纹去重；不读命令关键词、不判断业务结论。
    fingerprint = event.get('fingerprint')
    if isinstance(fingerprint, str) and fingerprint:
        seen = state.progress.setdefault('investigation_seen', [])
        if fingerprint in seen:
            return
        seen.append(fingerprint)
        del seen[:-128]
    task = context.get('agent_task_state', {})
    revision = task.get('work_state', {}).get('revision', 0)
    record = state.progress.setdefault('investigation_checkpoint', {'calls': 0, 'since_note': 0, 'plan_revision': revision})
    record['input'] = (task.get('requests') or [{}])[-1].get('message_id')
    if revision != record['plan_revision']:
        record.update(since_note=0, plan_revision=revision)
    record['calls'] += 1
    record['since_note'] += 1
    if record['since_note'] % 8:
        return
    record.pop('admitted_ids', None)
    record['pending'] = record['calls']
    state.progress['investigation_advisory'] = (
        "【调查阶段整理建议】核对已有证据和仍影响结论的具体缺口。"
        "此提醒不是调用次数上限或验收条件。" + GUIDE)


def investigation_advisory(state):
    context = state.context if isinstance(state.context, Mapping) else {}
    return state.progress.get('investigation_advisory', '') if context.get('angelos_investigation_guidance') is True else ''
