"""首段之后的定点补读。宿主从真实回执定位文件，理由与范围一同记入原调查账本。

准入只绑定本次调用，不铸造可跨轮消费的权限。正常派发和审批恢复都要核对落盘
记录，最终读文件仍经原工作区适配器的即时授权、版本、路径及硬预算检查。
"""
from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.agent_runtime.reply_delivery import delivery_turn
from .task_checkpoint import (BatchAdmission, EXTENSION_TOOL, _anchor, _authority_id, _bound, _excluded_paths,
                              _pending_extension, _read_spec, _updates, _used_or_covered, checkpoint_feedback)
from .tool_batches import MAX_TOOL_CALLS_PER_BATCH


def _basis(task, context, spec):
    """模型无需抄写回执 ID，只接受原单项扩展也会认可的定位依据。"""
    for row in reversed(task['requests']):
        if _anchor(task, context, row['message_id'], spec):
            return row['message_id']
    for row in reversed(task.get('tool_calls', ())):
        if row.get('name') != 'workspace_search' and _updates(row).get('path') != spec['path']:
            continue
        ref = row.get('id')
        if ref and _anchor(task, context, ref, spec):
            return ref
    return None


def _overlap(a, b):
    return (a['path'] == b['path'] and a['start_line'] < b['start_line'] + b['line_count']
            and b['start_line'] < a['start_line'] + a['line_count'])


def admit_reads(turn, context, calls, ordinary):
    """批次越线时只对超出首段的部分要求定位依据，整批只问一次理由。"""
    if (not context.get('angelos_investigation_guidance')
            or EXTENSION_TOOL not in turn.admitted_tool_names
            or 'workspace_read_lines' not in turn.admitted_tool_names):
        return BatchAdmission('', checkpoint_feedback(turn))
    try:
        task, grant = turn.current(context)
    except AgentBoundaryError:
        return BatchAdmission('', '任务或授权已变化，本批未执行。')
    if (not grant.policy.accepts(EXTENSION_TOOL) or grant.policy.requires_approval(EXTENSION_TOOL)
            or 'workspace_read_lines' not in grant.allowed_tools or not grant.policy.accepts('workspace_read_lines')):
        return BatchAdmission('', '当前授权不允许直接补读。请沿用原有审批流程。')
    if _pending_extension(task, context):
        return BatchAdmission('', '已单独登记读取范围，请先按原参数执行该项。', correction=True)
    if len(calls) > MAX_TOOL_CALLS_PER_BATCH or len({c.id for c in calls}) != len(calls):
        return BatchAdmission('', '请使用唯一调用 ID，按批次上限拆分补读。', correction=True)
    seen = {row['id'] for row in task.get('tool_calls', ()) if row.get('executed') and _bound(row, task)}
    excluded = _excluded_paths(task, context)
    issues, reads = {}, []
    for i, call in enumerate(calls, 1):
        spec = _read_spec(call.arguments, context)
        if not spec or spec['path'] in excluded or call.id in seen:
            issues[i] = '目标、行范围或调用 ID 不可用，请核对排除项和已执行记录。'
        elif any(_overlap(spec, prev) for prev in reads) or _used_or_covered(task, context, spec):
            issues[i] = '范围与本批或已读页重叠，请复用已有材料，或仅提交未覆盖行。'
        else:
            ref = _basis(task, context, spec) if i > ordinary else None
            if i > ordinary and not ref:
                issues[i] = '缺少本任务中定位该文件的成功回执或明确指定它的用户请求。'
            reads.append(dict(spec, id=call.id, reference=ref))
    if issues:
        return BatchAdmission('', '本批未执行。' + ' '.join(f'第{i}项：{v}' for i, v in issues.items()), issues)
    workspace = context['angelos_workspace_binding']
    scope = {'attempt': task['execution_attempt'], 'input': task['requests'][-1]['message_id'],
             'workspace': _authority_id((workspace.get('id'), workspace['root'])),
             'authority': _authority_id(grant.authorization_ref), 'work_id': str(context.get('agent_work_id') or ''),
             'work_attempt': context.get('agent_work_attempt', 0), 'reads': reads}
    return BatchAdmission('read_extension', extension=scope)


def recorded(context, scope):
    """审批恢复不能只相信模型提供的调用 ID；缺少原件或任何范围变化都不派发。"""
    turn = delivery_turn(context)
    task = turn.service.task_store.read_current(turn.task_id, requester=turn.scope.requester, session=turn.scope.session)
    if (not task or task.get('cancel_requested') or task.get('status') == 'canceled'
            or task['execution_attempt'] != scope['attempt']
            or task['requests'][-1]['message_id'] != scope['input']):
        return False
    updates = task.get('progress', {}).get('investigation_updates', ())
    return bool(updates and updates[-1].get('extension') == scope and updates[-1].get('reasons'))
