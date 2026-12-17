"""TaskView 到 Angelos 的只读展示协议 v1。

阅读顺序：project_task_presentation 校对身份/版本，再分别投影执行、核验、
送达与按钮。TaskViewReader 持有跨账本读取规则；本模块无缓存、I/O 或授权。
旧 version 与新 revision 同义，两个字段同时存在时必须相等。调用方可通过
expected 绑定 task_id/attempt/revision/scope，禁止把两次刷新拼成同一张卡。

question 必须来自同一作用域的 port.question，action_blocks 只接收宿主已经
查明的拒绝码（权限、工作区、模型、会话忙等）。二者都不是浏览器输入；拒绝码
只能收紧按钮。allowed_actions 仅表示当前快照可尝试该操作，执行入口仍须重新
核对最新句柄、问题、权限、预算和恢复门。读取本协议不调用那些有副作用的门。
等待任务省略 question 表示尚未读取；显式 None 才表示已核实没有待答问题。
"""
from collections.abc import Mapping
import re

from shinku.agent_runtime.information import safe_text


SCHEMA_VERSION = 1
ACTIVE = frozenset({'running', 'queued', 'planning', 'yielded', 'waiting_background'})
STATES = ACTIVE | {'completed', 'failed', 'canceled', 'blocked', 'partial',
                   'waiting_user', 'unverified', 'interrupted', 'unknown', 'conflict'}
ACTIONS = ('cancel', 'resume', 'supplement', 'answer', 'defer', 'undefer')
_QUESTION_UNREAD = object()
_REPLY_POLICIES = {'conversation_reply', 'agent_reply_delivery'}
_ANALYSIS_POLICIES = {'ordinary_readonly_analysis', 'ordinary_analysis'}
_ERROR_CATEGORIES = {
    'input': {'host_scope_required', 'invalid_request_key', 'unknown_action',
              'question_answer_required', 'task_not_submitted'},
    'conflict': {'task_attempt_conflict', 'task_version_conflict', 'task_changed_during_read',
                 'task_binding_conflict', 'execution_binding_conflict', 'execution_state_conflict',
                 'delivery_binding_conflict', 'question_not_current', 'question_answer_conflict',
                 'question_canceled', 'task_already_active', 'conversation_busy',
                 'task_model_changed', 'task_workspace_changed', 'task_not_resumable',
                 'material_supplement_not_allowed', 'cancellation_pending', 'question_deferred',
                 'question_not_deferred', 'task_already_completed', 'task_already_failed',
                 'task_already_canceled'},
    'permission': {'host_authorization_denied', 'resume_permission_expansion',
                   'resume_budget_expansion', 'resume_effects_unconfirmed', 'resume_via_host_required'},
    'planner': {'planner_error', 'invalid_decision', 'context_summary_failed', 'context_summary_insufficient',
                'context_summary_input_too_large', 'context_compaction_canceled', 'native_tool_receipt_missing'},
    'execution': {'execution_rejected', 'execution_runtime_unavailable', 'no_progress',
                  'direct_reply_unverified'},
}
_ERROR_TEXT = {'input': '操作输入需要补充或修正。', 'conflict': '任务状态已变化，请刷新后重试。',
               'permission': '当前授权或恢复条件不允许此操作。',
               'planner': '任务规划或模型调用遇到异常。',
               'execution': '任务执行或模型响应中断。',
               'unavailable': '暂时无法核对任务状态，请稍后刷新。'}


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _text(value, limit=120):
    return safe_text(value)[:limit] if isinstance(value, str) else ''


def _texts(value):
    return [_text(v, 400) for v in value[:24] if isinstance(v, str)] if isinstance(value, (list, tuple)) else []


def project_task_error(code, *, diagnostic_id=''):
    """保留机器码并分类；不把异常正文、路径或供应商响应带到公开错误文本。"""
    code = code if isinstance(code, str) and re.fullmatch(r'[a-z][a-z0-9_:-]{0,95}', code) else 'task_state_unavailable'
    if code.startswith(('planner_error:', 'local_analysis_planner_error:')):
        category = 'planner'
    elif code.startswith(('model_', 'conversation_')):
        category = 'execution'
    else:
        category = next((kind for kind, codes in _ERROR_CATEGORIES.items() if code in codes), 'unavailable')
    diagnostic_id = diagnostic_id if isinstance(diagnostic_id, str) and re.fullmatch(r'[a-f0-9]{32}', diagnostic_id) else ''
    return {'code': code, 'category': category, 'message': _ERROR_TEXT[category],
            'diagnostic_id': diagnostic_id}


def _actions(view, status, *, unavailable='', question=_QUESTION_UNREAD, deferred_question=False, action_blocks=None):
    worker = view.get('worker_active')
    worker = worker if type(worker) is bool else None
    execution = _mapping(view.get('execution'))
    coordinator_status = execution.get('coordinator_status')
    coordinator_status = coordinator_status if isinstance(coordinator_status, str) else 'unknown'
    facts = _mapping(view.get('action_facts'))
    stopping = view.get('cancel_requested') is True and not (status == 'canceled' and worker is False)
    restarted_stopped = (status == 'failed' and worker is False and coordinator_status == 'failed'
                         and execution.get('coordinator_recovered_after_restart') is True)
    # 核验后、结果封存前崩溃会留下 finalization_pending。只有当前尝试的
    # 协调器已确认重启失败且 worker 退出时，它才是历史标记；不要改写原账本。
    # 这里只允许提示尝试恢复，真实 resume 仍核对版本、权限和未确认副作用。
    finalizing = execution.get('finalization_pending') is True and not restarted_stopped
    # 协调器排队但 worker 尚未进入时仍禁止重入；终态协调器也不再接受取消。
    busy = (worker is True or status in ACTIVE or coordinator_status in {'queued', 'running'}
            or finalizing)
    q = _mapping(question)
    question_current = bool(q and status == 'waiting_user' and q.get('attempt') == view.get('attempt')
                            and type(q.get('version')) is int and 1 <= q['version'] <= view['revision']
                            and isinstance(q.get('id'), str) and re.fullmatch(r'q:[a-f0-9]{64}', q['id']))
    reasons = {}
    for action in ACTIONS:
        reason = unavailable
        if not reason and status in {'unknown', 'conflict', 'unverified', 'interrupted'}:
            reason = view.get('reason') or 'task_state_unavailable'
        if not reason and stopping:
            reason = 'cancellation_pending'
        if not reason and action == 'cancel':
            if status in {'completed', 'failed', 'canceled'}:
                reason = 'task_already_' + status
            elif coordinator_status in {'completed', 'failed', 'canceled'}:
                reason = 'task_already_' + coordinator_status
            elif worker is None:
                reason = 'execution_owner_unavailable'
        elif not reason:
            if busy:
                reason = 'task_already_active'
            elif worker is not False:
                reason = 'execution_owner_unavailable'
            elif action == 'resume':
                if not facts:
                    reason = 'action_context_unavailable'
                elif facts.get('resume_via_host_required') is True:
                    reason = 'resume_via_host_required'
                elif status == 'waiting_user' and question is _QUESTION_UNREAD:
                    reason = 'question_state_unavailable'
                elif question is not None and question is not _QUESTION_UNREAD:
                    reason = 'question_answer_required' if question_current else 'question_not_current'
                elif status not in {'failed', 'blocked', 'waiting_user', 'partial', 'canceled'}:
                    reason = 'task_not_resumable'
            elif action == 'supplement':
                count = facts.get('material_supplement_count')
                supplement_states = {'waiting_user', 'partial', 'blocked', 'failed'}
                if type(count) is not int or count < 0:
                    reason = 'action_context_unavailable'
                # 重启投影的 failed 不会回写业务账本；原账本仍 running 时，
                # 真实 supplement 不接受输入，不能借“可恢复”顺带开放补充。
                elif (status not in supplement_states or count >= 16
                      or restarted_stopped and execution.get('ledger_status') not in supplement_states):
                    reason = 'material_supplement_not_allowed'
            elif not question_current:
                reason = 'question_not_current'
            elif action == 'answer' and facts.get('resume_via_host_required') is True:
                reason = 'resume_via_host_required'
            elif action in {'answer', 'defer'} and deferred_question:
                reason = 'question_deferred'
            elif action == 'undefer' and not deferred_question:
                reason = 'question_not_deferred'
        # 宿主拒绝只能进一步收紧；绝不能用一个 UI capability 绕过执行器授权。
        blocked = _mapping(action_blocks).get(action)
        reason = reason or (project_task_error(blocked)['code'] if blocked else '')
        reasons[action] = reason
    return [{'action': action, 'allowed': not reasons[action],
             'reason': project_task_error(reasons[action])['code'] if reasons[action] else '',
             'requires_revalidation': True} for action in ACTIONS]


def _unavailable(reason, view):
    return {'schema_version': SCHEMA_VERSION, 'available': False, 'source': 'task_presentation',
            'is_authority': False, 'task_id': None, 'attempt': None, 'revision': None, 'version': None,
            'status': 'unknown', 'reason': project_task_error(reason)['code'],
            'execution': {'status': 'unknown', 'worker_active': None, 'cancel_requested': False},
            'delivery': {'status': 'unknown', 'sent': False},
            'verification': {'status': 'unknown', 'verified': False, 'accepted': False,
                             'current_attempt': False, 'policy': '', 'satisfied': [], 'missing': []},
            'allowed_actions': _actions({}, 'unknown', unavailable=reason),
            'error': project_task_error(reason, diagnostic_id=view.get('diagnostic_id'))}


def project_task_presentation(view, *, expected=None, question=_QUESTION_UNREAD, deferred_question=False, action_blocks=None):
    """纯函数返回 v1 展示数据；不一致快照清空结果，禁止回退到上一尝试的成功。"""
    view = _mapping(view)
    if view.get('available') is not True:
        return _unavailable(view.get('reason') or 'task_state_unavailable', view)
    if type(view.get('schema_version')) is not int or view['schema_version'] != 1:
        return _unavailable('task_view_schema_unsupported', view)
    revision = view.get('revision', view.get('version'))
    if (not isinstance(view.get('task_id'), str) or not view['task_id']
            or type(view.get('attempt')) is not int or view['attempt'] < 1
            or type(revision) is not int or revision < 1):
        return _unavailable('task_view_identity_unavailable', view)
    if 'version' in view and (type(view['version']) is not int or view['version'] != revision):
        return _unavailable('task_version_conflict', view)
    view = {**view, 'revision': revision}
    for key, code in (('task_id', 'task_binding_conflict'), ('scope', 'task_binding_conflict'),
                      ('attempt', 'task_attempt_conflict'), ('revision', 'task_version_conflict')):
        if key in _mapping(expected) and view.get(key) != expected[key]:
            return _unavailable(code, view)
    status = view.get('status')
    status = status if isinstance(status, str) and status in STATES else 'unknown'
    execution = _mapping(view.get('execution'))
    worker = view.get('worker_active')
    worker = worker if type(worker) is bool else None
    cancel = view.get('cancel_requested') is True
    raw = _mapping(view.get('verification'))
    current = raw.get('current_attempt') is True
    layers = _mapping(raw.get('layers')) if current else {}
    policy = _text(layers.get('policy'), 80)
    accepted = current and raw.get('accepted') is True
    verified = (current and raw.get('verified') is True and accepted and status == 'completed'
                and not raw.get('missing') and policy not in _REPLY_POLICIES)
    verdict = 'not_verified' if current else 'pending'
    if status in {'unknown', 'conflict'}:
        verdict = 'unknown'
    elif accepted and policy in _REPLY_POLICIES and status not in ACTIVE:
        verdict = 'reply_only'
    elif verified:
        verdict = 'analysis_delivered' if policy in _ANALYSIS_POLICIES else 'verified'
    elif accepted and status == 'partial':
        verdict = 'partial'
    delivery = _mapping(view.get('delivery'))
    delivery_status = delivery.get('status', 'unknown')
    if not isinstance(delivery_status, str) or delivery_status not in {
            'not_recorded', 'not_sent', 'pending', 'sending', 'sent',
            'failed', 'uncertain', 'dry_run', 'unknown', 'suppressed'}:
        delivery_status = 'unknown'
    # 核验可通过而发送失败；正文被接受也不等于已经送达。
    if delivery_status == 'sent' and delivery.get('sent') is not True:
        delivery_status = 'uncertain'
    reason = project_task_error(view['reason'])['code'] if view.get('reason') else ''
    return {'schema_version': SCHEMA_VERSION, 'available': True, 'source': 'task_presentation',
            'is_authority': False, 'task_id': view['task_id'], 'attempt': view['attempt'],
            'revision': revision, 'version': revision, 'status': status, 'reason': reason,
            'execution': {'status': 'canceling' if cancel and worker is True else status,
                          'ledger_status': _text(execution.get('ledger_status'), 40),
                          'coordinator_status': _text(execution.get('coordinator_status'), 40),
                          'worker_active': worker, 'cancel_requested': cancel,
                          'finalization_pending': execution.get('finalization_pending') is True,
                          'recovered_after_restart': execution.get('coordinator_recovered_after_restart') is True},
            'delivery': {'status': delivery_status, 'sent': delivery_status == 'sent' and delivery.get('sent') is True,
                         'source': _text(delivery.get('source'), 80), 'reason': _text(delivery.get('reason')),
                         'error': project_task_error(delivery.get('reason') or 'delivery_state_unavailable',
                                                    diagnostic_id=delivery.get('diagnostic_id'))
                                  if delivery_status == 'unknown' else None},
            'verification': {'status': verdict, 'verified': verified, 'accepted': accepted,
                             'current_attempt': current, 'policy': policy,
                             'answer_evidence': _text(layers.get('answer_evidence'), 60),
                             'satisfied': _texts(raw.get('satisfied')) if current else [],
                             'missing': _texts(raw.get('missing')) if current else []},
            'allowed_actions': _actions(view, status, question=question,
                                       deferred_question=deferred_question, action_blocks=action_blocks),
            'error': project_task_error(reason or 'task_state_unavailable', diagnostic_id=view.get('diagnostic_id'))
                     if status in {'unknown', 'conflict'} else None}
