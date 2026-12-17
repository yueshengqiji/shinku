"""直接交付的尾部结束协议兼容；不从任意正文提取决策或执行字段。

只拆掉完整、独立成段的final外壳，前面的用户正文保持原样。供应商原文由
调用方先行归档；此投影不接纳完成声明、工具、授权或契约，也不触发修复请求。
"""
import json

from .final_json import _unique


def without_trailing_final_envelope(text):
    """无法明确判为结束外壳时原样返回；代码块、引用及说明性示例不处理。"""
    if len(text.encode('utf-8')) > 256 * 1024:
        return text
    offset, fence = 0, ''
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(('```', '~~~')):
            marker = stripped[:3]
            fence = '' if fence == marker else marker if not fence else fence
        if not fence and not line.startswith(('    ', '\t')) and stripped.startswith('{'):
            prefix = text[:offset].rstrip()
            # 要求独立段落及已有答复，排除“示例：{...}”等用户资料。
            prior = prefix.rsplit('\n\n', 1)[-1].casefold()
            if (prefix and text[:offset].endswith('\n\n')
                    and not prefix.endswith((':', '：', '?', '？'))
                    and not any(word in prior for word in ('示例', '例如', 'example', '如下'))):
                try:
                    value = json.loads(text[offset:], object_pairs_hook=_unique)
                except (ValueError, RecursionError):
                    value = None
                if _final_envelope(value):
                    return prefix
        offset += len(line)
    return text


def _final_envelope(value):
    if (not isinstance(value, dict)
            or set(value) - {'kind', 'text', 'task_outcome', 'handoff'}
            or value.get('kind') != 'final'
            or not isinstance(value.get('text'), str) or not value['text'].strip()
            or value.get('task_outcome') not in ('completed', 'partial', 'failed', 'blocked')):
        return False
    if 'handoff' in value:
        handoff = value['handoff']
        if (not isinstance(handoff, dict) or set(handoff) != {'mode', 'text'}
                or handoff['mode'] != 'summary' or not isinstance(handoff['text'], str)):
            return False
    return True
