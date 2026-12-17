"""命令回执的只读提示；不解析输出、不启动进程、不升级业务验收结论。"""
from collections.abc import Mapping


def shell_receipt_guidance(updates):
    """只用执行器元数据说明下一步；游标属于该会话，不能回退到初次轮询。"""
    session = updates.get('execution_session')
    if not isinstance(session, Mapping) or not session.get('session_id') or not session.get('command_sha256'):
        return None
    status, cursor = session.get('status'), session.get('cursor')
    terminal = status in {'completed', 'failed', 'timed_out', 'cancelled', 'interrupted'}
    if (status != 'running' and not terminal) or type(cursor) is not int or cursor < 0:
        return None
    # 历史压缩回执可能没保存 has_more，未知不能当作“输出已读完”。
    has_more = updates.get('has_more')
    action = ('read_remaining_output' if has_more is True else
              'poll' if not terminal else 'stop_polling' if has_more is False else 'inspect_output_receipt')
    return {'session_id': session['session_id'], 'status': status,
            'returncode': session.get('returncode'),
            'next_cursor': cursor,
            'next_action': action,
            'process_succeeded': (status == 'completed' and session.get('returncode') == 0) if terminal else None,
            'business_verification': 'not_inferred_from_process_exit',
            'guidance': ('续读只使用本会话最新 next_cursor；终态且没有剩余输出时停止轮询，不重启命令。'
                         '退出码仅代表外层进程，不能证明每个子命令或构建通过。'
                         '构建与诊断应分开调用，或显式传播关键步骤失败及管道退出码；另行核对产物与验收条件。')}


def latest_shell_poll_receipt(calls, invocation):
    """重复保护只引用当前任务已记录的同会话回执；不跨任务读取私用执行器。"""
    if invocation.name != 'private_shell' or invocation.arguments.get('action') != 'poll':
        return None
    ident = invocation.arguments.get('session_id')
    if not isinstance(ident, str) or not ident:
        return None
    for call in reversed(calls):
        if call.get('name') != invocation.name or call.get('executed') is not True:
            continue
        updates = (call.get('data') or {}).get('state_updates') or {}
        session = updates.get('execution_session')
        if isinstance(session, Mapping) and session.get('session_id') == ident:
            receipt = shell_receipt_guidance(updates)
            return {**receipt, 'source_call_id': call.get('id')} if receipt else None
    return None
