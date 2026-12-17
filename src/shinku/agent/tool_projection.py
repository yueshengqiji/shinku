"""工作区读取的有界模型副本；原envelope及材料原件仍负责执行核验。

仅适配已知JSON结果：先无损消除feedback/state_updates重复，再在实际原件
可分页补读时缩短正文。观察保留来源版本，模型解释不在此生成或升级为事实。
"""
import copy
import json
import math

from shinku.llm.context_budget import estimate_text_tokens

_TOOLS = frozenset({'workspace_read_lines', 'workspace_search', 'workspace_info'})
_PATCH_TOOLS = frozenset({'workspace_preview_patch', 'workspace_apply_patch'})
_BODIES = frozenset({'text', 'matches', 'entries', 'source_candidates'})
PREVIEW_TOKENS = 2000
# 按行工具已限定范围，允许一页以内的正文完整供给，减少为取回已请求范围而翻页。
# 完整消息仍受6k估算额度及SDK工作预算约束；过大观察继续使用2k预览。
INLINE_BODY_CHARS = 12000
INLINE_TOKENS = 6000
_PREVIEW_PREFIX = '[工具结果；正文为预览]\n\n[host receipt]\n'


def _json(value):
    return json.dumps(value, ensure_ascii=False, default=str)


def structured_tool_content(envelope, call, material_session):
    """返回展示字符串或None；None交回原适配器，不改变原始回执和读取记录。"""
    data = envelope.data
    if not isinstance(data, dict):
        return None
    updates = data.get('state_updates')
    if not isinstance(updates, dict):
        return None
    if data.get('tool_type') in _PATCH_TOOLS:
        # 补丁工具把同一份 diff 或写入凭据同时放在反馈和结构化回执里。
        # 逐字相等才只发送完整回执；不做预览、不删字段，额外的反馈仍走原路径。
        if envelope.model_feedback == _json(updates):
            return '[工具结果]\n\n[host receipt]\n' + _json({'status': envelope.status, 'data': data})
        return None
    if data.get('tool_type') not in _TOOLS:
        return None
    try:
        # Python会把True与1判为相等，回执去重必须保留JSON值类型。
        feedback = json.loads(envelope.model_feedback)
        comparable = updates
        if isinstance(feedback, dict) and 'scope_audit' not in feedback and 'scope_audit' in updates:
            # 跨目录工具单独附加审计记录；完整审计仍在下面的结构化回执中。
            comparable = {key: value for key, value in updates.items() if key != 'scope_audit'}
        if json.dumps(feedback, sort_keys=True, ensure_ascii=False) != json.dumps(comparable, sort_keys=True, ensure_ascii=False):
            return None
    except (ValueError, TypeError):
        return None
    # 只去重已核实的正文，执行审计完整保留在结构化回执中。
    receipt = {'status': envelope.status, 'data': copy.deepcopy(data)}
    lossless = '[工具结果]\n\n[host receipt]\n' + _json(receipt)
    new_lines = updates.get('new_line_ranges') if data['tool_type'] == 'workspace_read_lines' else None
    if not new_lines and estimate_text_tokens(lossless) <= PREVIEW_TOKENS:
        return lossless
    if (not new_lines and data['tool_type'] == 'workspace_read_lines' and isinstance(updates.get('text'), str)
            and len(updates['text']) <= INLINE_BODY_CHARS
            and estimate_text_tokens(lossless) <= INLINE_TOKENS):
        return lossless
    lookup = getattr(material_session, 'retained_tool_output', None)
    try:
        retained = lookup(envelope, call.get('material_reference')) if callable(lookup) else None
    except Exception:
        retained = None
    if not retained:
        return lossless
    # 按规范JSON整份回查，避免把字符偏移误作行号；保留已有累计补读限额。
    size = len(retained['text'])
    if (size > retained['remaining_chars']
            or math.ceil(size / retained['page_chars']) > retained['remaining_reads']):
        return lossless
    receipt['evidence_view'] = {
        'kind': 'tool_observation', 'observed_state': 'at_call_time',
        'material_reference': retained['reference'], 'reader': 'task_material_read',
        # source_range 是原件总范围。单次允许的字符数还受实际反馈预算约束。
        'source_range': {'offset': 0, 'length': size}, 'page_chars': retained['page_chars'],
        'provided_complete': False, 'lookup': 'find 按原词定位保留正文',
        'omitted_fields': [],
        'field_ranges': {},
    }
    view = receipt['data']['state_updates']
    if new_lines:
        # 保留全文原件的引用，避免把有间隔的新行伪装成原连续片段。
        text = view['text']
        lines = text.splitlines(keepends=True)
        start = view['start_line']
        view['new_line_fragments'] = [
            {'start_line': lo, 'end_line': hi, 'text': ''.join(lines[lo-start:hi-start+1])}
            for lo, hi in new_lines]
        view['text'] = ''
        receipt['evidence_view']['omitted_fields'] = ['text']
        receipt['evidence_view']['text_projection'] = 'new_lines_only'
        if _size(receipt) <= PREVIEW_TOKENS:
            return _PREVIEW_PREFIX + _json(receipt)
        del view['new_line_fragments']
        view['text'] = text
        receipt['evidence_view'].pop('text_projection')
    bodies = {key: view[key] for key in sorted(_BODIES)
              if isinstance(view.get(key), (str, list)) and view[key]}
    proof = receipt['evidence_view']
    # 先登记全部元数据并清空候选正文，再分配剩余额度；多个大字段不能互相阻止收敛。
    # 试算包含最终前缀、范围和提示，避免正文刚好填满后补字段导致退回完整输出。
    proof['omitted_fields'] = list(bodies)
    for key, original in bodies.items():
        _set_prefix(receipt, key, original, 0)
    if _size(receipt) > PREVIEW_TOKENS:
        return lossless
    for index, (key, original) in enumerate(bodies.items()):
        used = _size(receipt)
        allowance = used + (PREVIEW_TOKENS - used) // (len(bodies) - index)
        _shrink_body_field(receipt, key, original, allowance)
    proof['omitted_fields'] = [key for key, original in bodies.items()
        if proof['field_ranges'][key]['end'] < len(original)]
    if not proof['omitted_fields'] or _size(receipt) > PREVIEW_TOKENS:
        return lossless
    return _PREVIEW_PREFIX + _json(receipt)


def _size(receipt):
    return estimate_text_tokens(_PREVIEW_PREFIX + _json(receipt))


def _set_prefix(receipt, key, original, end, *, lines=None):
    """范围按该字段的解码字符或条目计；无字段的 source_range 沿用原件 JSON 偏移。"""
    view = receipt['data']['state_updates']
    prefix = original[:end]
    span = {'unit': 'characters' if isinstance(original, str) else 'entries',
            'start': 0, 'end': end, 'total': len(original)}
    if lines is not None:
        span['provided_lines'] = lines
        if key == 'text' and type(view.get('start_line')) is int:
            span['source_start_line'] = view['start_line']
            span['next_line'] = view['start_line'] + lines
    if key == 'text' and isinstance(original, str) and end < len(original):
        span['next_read'] = {'field': key, 'offset': end}
    if key in {'entries', 'matches', 'source_candidates'} and isinstance(original, list) and end < len(original):
        span['next_read'] = {'field': f'{key}.{end}', 'offset': 0}
    if isinstance(original, str) and end < len(original):
        prefix += ('' if prefix.endswith(('\n', '\r')) else '\n') + '[后续正文按材料引用补读]'
    view[key] = prefix
    receipt['evidence_view']['field_ranges'][key] = span


def _largest_prefix(receipt, maximum, apply, allowance):
    """只在可见前缀上搜索；结束后恢复最佳候选，不能留下最后一次失败试算。"""
    apply(maximum)
    if _size(receipt) <= allowance:
        return maximum
    low, high, best = 0, maximum - 1, 0
    while low <= high:
        middle = (low + high) // 2
        apply(middle)
        if _size(receipt) <= allowance:
            best, low = middle, middle + 1
        else:
            high = middle - 1
    apply(best)
    return best


def _shrink_body_field(receipt, key, original, allowance=PREVIEW_TOKENS):
    """优先保留完整行/条目；连首行也放不下时才提供明确标记的字符前缀。"""
    if isinstance(original, str):
        lines = original.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        count = _largest_prefix(receipt, len(lines),
            lambda n: _set_prefix(receipt, key, original, offsets[n], lines=n), allowance)
        if count:
            return
    _largest_prefix(receipt, len(original),
        lambda n: _set_prefix(receipt, key, original, n), allowance)
