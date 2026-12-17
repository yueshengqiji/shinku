"""统一会话历史的可见边界；计划引用与模型输入共享撤销和范围过滤。"""
import json


def visible_history(turn, context, raw):
    memory = getattr(turn.service, 'agent_memory', None) if turn is not None else None
    if memory is None or memory.continuity is None:
        return raw
    try:
        return memory.focused_history(context, raw)
    except Exception:
        # 原件仍在账本；过滤失败时不能退回原历史，尤其不能恢复已撤销的自动供给。
        return '[Agent历史投影不可用；需要时通过read_task_records按原授权读取，勿推断旧内容。]'


def _messages(raw):
    try:
        history = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(history, dict) or not isinstance(history.get('messages'), list):
        return []
    return [row for row in history['messages'] if isinstance(row, dict)]


def _user_excerpt(row, limit):
    text = row.get('user')
    if row.get('memory_withdrawn') or not isinstance(text, str) or not text.strip():
        return None
    return {'turn_id': row.get('turn_id'), 'user_excerpt': text[:limit],
            'omitted_chars': max(0, len(text) - limit)}


def prior_user_input(turn, context, task, turn_id=None, *, include_reply=False):
    """按需取同会话一轮问答。无 ID 时只读相邻轮，过滤失败或已撤回时不猜别轮。"""
    raw = visible_history(turn, context, task.get('history_context', ''))
    rows = _messages(raw)
    if not rows:
        return None
    if turn_id is None:
        turn_id = rows[-1].get('turn_id')
    if turn_id is not None and (not isinstance(turn_id, str) or not 0 < len(turn_id) <= 128):
        return None
    if turn_id in {row['message_id'] for row in task.get('requests', [])}:
        return None
    matches = [row for row in rows if row.get('turn_id') == turn_id]
    # 旧工作台可能没有轮次 ID，只允许读取末轮，不能据此绑定工作计划。
    if turn_id is None:
        matches = [rows[-1]]
    excerpt = _user_excerpt(matches[0], 1200) if len(matches) == 1 else None
    if excerpt is None:
        return None
    result = {**excerpt, 'source': 'prior_user_input', 'is_execution_evidence': False,
              'grants_permissions': False}
    if include_reply and turn_id != 'compacted_history':
        row = matches[0]
        supplements = row.get('supplements')
        if isinstance(supplements, list) and supplements:
            # 最近的补充可能纠正了主问题；仅取最后两条并公开省略量。
            recent = [text for text in supplements if isinstance(text, str)]
            result['supplements'] = [{'text': text[:600], 'omitted_chars': max(0, len(text) - 600)}
                                     for text in recent[-2:]]
            result['omitted_supplements'] = max(0, len(recent) - 2)
        reply = row.get('assistant')
        if isinstance(reply, str) and reply.strip():
            omitted = row.get('assistant_omitted_chars', 0)
            omitted = omitted if type(omitted) is int and omitted > 0 else 0
            omitted += max(0, len(reply) - 3200)
            result['assistant_reply'] = {'turn_id': turn_id, 'text': reply[:3200], 'omitted_chars': omitted,
                'excerpt_only': row.get('assistant_excerpt_only') is True or omitted > 0,
                'source': 'prior_assistant_reply', 'is_execution_evidence': False, 'grants_permissions': False}
    return result
