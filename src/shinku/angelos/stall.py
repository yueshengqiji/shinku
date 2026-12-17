"""Angelos 决策轮的停滞提醒与收尾取回。只解释进展，不改变工具准入或硬预算。"""
import json

from .task_checkpoint import _path
from .task_closeout import NAME, READ, _readable_paths, _registered_scope, active_plan

NOTICE = '连续调用未推进任务。请根据刚收到的回执执行下一步，或指出仍缺的具体依据。'


def _command_locator(call, session):
    hint = {'tool_call_id': call['id'], 'returncode': session.get('returncode')}
    material = call.get('material_reference')
    if isinstance(material, dict) and material.get('reference'):
        hint.update(material_reference=material['reference'], reader='task_material_read')
    return hint


def remember_command_result(history, call, updates, kind):
    """收到执行器核验的终态才更新线索，包括宿主自动 poll；只保留当前原生历史内的最近结果。"""
    if kind in ('command_completed', 'artifact_changed'):
        history.last_failed_command = None
    elif kind == 'execution_error':
        hint = _command_locator(call, updates['execution_session'])
        for key in ('stdout', 'stderr'):
            output = updates.get(key)
            if isinstance(output, str) and output.strip():
                hint[key + '_tail'] = output.rstrip()[-480:]
        history.last_failed_command = hint


def read_redirect(history, call, envelope):
    """只改变首次发送的工具消息，重读的每一段都标范围，同批只引用一次失败输出。"""
    updates = (envelope.data or {}).get('state_updates')
    if not isinstance(updates, dict):
        return ''
    if call['name'] == 'private_shell':
        session = updates.get('execution_session')
        if (envelope.executed is True and envelope.status == 'error' and isinstance(session, dict)
                and session.get('status') == 'failed' and type(session.get('returncode')) is int):
            return '[失败命令回执] ' + json.dumps(_command_locator(call, session), ensure_ascii=False)
        return ''
    if (call['name'] != READ or envelope.status != 'ok' or not envelope.executed
            or updates.get('reused_read') is not True):
        return ''
    scope = {k: updates[k] for k in ('path', 'start_line', 'end_line') if k in updates}
    note = '此版本的以下行已返回过，本次没有新增行。' + json.dumps(scope, ensure_ascii=False)
    if history.last_failed_command and not history.failure_hint_shown:
        history.failure_hint_shown = True
        note += ('\n可从最近一次失败命令的具体输出继续定位。原回执和输出节选：'
                 + json.dumps(history.last_failed_command, ensure_ascii=False))
    return note


def observe_decision_input(state, payload):
    """只借用产生本轮决策的最后一份 SDK 正文；摘要调用由原观察器排除。"""
    history = state.native_tool_history
    messages = payload.get('messages', ()) if payload else ()
    history.decision_observed = bool(messages)
    history.decision_contents = ()
    # 只在本轮确实要读取已登记文件时借用请求正文，其他任务及决定只需送达标记。
    if READ in history.pending.values() and active_plan(state.context['agent_task_state'], state.context):
        history.decision_contents = tuple(m['content'] for m in messages if isinstance(m.get('content'), str))
    if state.progress.get('stall_notice') == 'pending' and {'role': 'user', 'content': NOTICE} in messages:
        state.progress['stall_notice'] = 'delivered'


def _closeout_readable_paths(plan, context):
    """返回当前生效收尾计划允许读取的路径集合（含动态登记写入目标与测试文件，兼容旧 CLI6-A2 回执）。"""
    if plan is None:
        return ()
    return _readable_paths(_registered_scope(plan, context))


def repeatable_closeout_read(state, invocation):
    """调用方已确认整批仅取缓存；允许原参数再次取回，实际回执决定是否计停滞。"""
    if invocation.name != READ or not getattr(state.native_tool_history, 'decision_contents', ()):
        return False
    plan = active_plan(state.context['agent_task_state'], state.context)
    return plan is not None and _path(invocation.arguments, state.context) in _closeout_readable_paths(plan, state.context)


def _returned_prefix(receipt, updates):
    """读取宿主给本次调用实际编码的正文前缀。截断标记或不完整末行不计入已取回。"""
    _, marker, encoded = receipt.rpartition('\n[host receipt]\n')
    if not marker:
        return ''
    try:
        packet = json.loads(encoded)
        shown = packet['data']['state_updates']
        text = shown['text']
        if any(shown.get(key) != updates.get(key) for key in ('path', 'sha256', 'start_line')):
            return ''
        span = packet.get('evidence_view', {}).get('field_ranges', {}).get('text')
        if span is not None:
            text = text[:span['end']]
        return text if isinstance(text, str) and updates['text'].startswith(text) else ''
    except (KeyError, ValueError, TypeError):
        return ''


def neutral_observation(state, invocation, envelope):
    """首次收尾登记、首次取回缺失行不加也不清零。只保存绑定与行号，不复制源码到账本。"""
    history = state.native_tool_history
    visible = getattr(history, 'decision_contents', ())
    if invocation.name not in (NAME, READ) or envelope.status != 'ok' or envelope.executed is False:
        return ''
    updates = (envelope.data or {}).get('state_updates') or {}
    if invocation.name == READ and (not visible or updates.get('reused_read') is not True):
        return ''
    task = state.context['agent_task_state']
    plan = active_plan(task, state.context)
    if plan is None:
        return ''
    binding = plan['data']['state_updates']['task_closeout']['binding']
    identity = [task['execution_attempt'], binding['scope']]
    record = state.progress.get('closeout_readback') or {}
    if record.get('binding') != identity:
        record = {'binding': identity, 'ranges': {}}
        state.progress['closeout_readback'] = record
    if invocation.name == NAME:
        if plan['id'] == invocation.id and not record.get('registered'):
            record['registered'] = True
            return 'closeout_registered'
        return ''
    path, version = updates.get('path'), updates.get('sha256')
    if path not in _closeout_readable_paths(plan, state.context) or not isinstance(version, str) or len(version) != 64:
        return ''
    start, end = updates.get('start_line'), updates.get('end_line')
    lines = (updates.get('text') or '').splitlines(keepends=True)
    if type(start) is not int or type(end) is not int or start < 1 or len(lines) != end - start + 1:
        return ''
    # 用实际已组装的工具回执核对正文；被工具预览裁掉的行不能算取回。
    returned = _returned_prefix(history.receipts.get(invocation.id, ''), updates)
    if not returned:
        return ''
    key = path + '@' + version
    ranges = record['ranges'].get(key, [])
    missing = []
    offset = 0
    for n, line in enumerate(lines, start):
        offset += len(line)
        if offset > len(returned):
            break
        line = line.rstrip('\r\n')
        if not line.strip() or any(lo <= n <= hi for lo, hi in ranges):
            continue
        # 原文也可能内嵌在用户补充或摘要里；逐字可见的行保守按重复处理。
        escaped = json.dumps(line, ensure_ascii=False)[1:-1]
        if not any(line in body or (line != escaped and escaped in body) for body in visible):
            missing.append([n, n])
    if not missing:
        return ''
    merged = []
    for lo, hi in sorted([*ranges, *missing]):
        if merged and lo <= merged[-1][1] + 1:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    record['ranges'][key] = merged
    return 'restored_source_lines'
