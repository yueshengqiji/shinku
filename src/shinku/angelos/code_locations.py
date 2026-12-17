"""在工作区当前文本上定位账本步骤。只向客户端传行号，不传补丁调用的原始参数。"""
from difflib import SequenceMatcher
import re


def _unique_offset(content, snippet):
    if snippet:
        offset = content.find(snippet)
        if offset >= 0 and content.find(snippet, offset + 1) == -1:
            return offset
    return None


def _diff_ranges(diff, before, same_version, content):
    """同版可用 hunk 行号；异版必须核对本侧整段上下文。拒绝截断或粘连的 hunk。"""
    ranges = []
    sections = re.split(r'^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\n]*\n', diff, flags=re.M)
    for i in range(1, len(sections), 5):
        left, nleft, right, nright, body = sections[i:i + 5]
        rows = body.splitlines(keepends=True)
        if (any(r[0] not in ' +-' for r in rows)
                or sum(r[0] != '+' for r in rows) != int(nleft or 1)
                or sum(r[0] != '-' for r in rows) != int(nright or 1)):
            return []
        ignore = '+' if before else '-'
        side = ''.join(r[1:] for r in rows if r[0] != ignore)
        line = int(left if before else right)
        if int((nleft if before else nright) or 1) == 0:
            line += 1  # 空侧的 diff 起点指向改动前一行。
        if not same_version:
            offset = _unique_offset(content, side)
            if offset is None or (offset and content[offset - 1] != '\n'):
                return []  # 交给保留的编辑参数逐项定位。
            line = 1 + content.count('\n', 0, offset)
        # 合并一次连续替换，只有本侧没有实体行时才标记插入/删除的位置。
        count = 0
        changed = False
        for row in [*rows, ' ']:
            if row.startswith(' '):
                if changed:
                    ranges.append((line, line + max(count, 1) - 1, 'change' if count else 'boundary'))
                    line += count
                    count = 0
                    changed = False
                line += 1
            else:
                changed = True
                count += row[0] != ignore
    return ranges


def _edit_ranges(edits, before, content, same_version):
    """材料过期后用保留的唯一文本作锚点；相同的前后文不属于改动行。"""
    ranges = []
    missed = False
    for edit in edits:
        if not isinstance(edit, dict) or not all(isinstance(edit.get(k), str) for k in ('old', 'new')):
            missed = True
            continue
        old, new = edit['old'], edit['new']
        side, other = (old, new) if before else (new, old)
        offset = _unique_offset(content, side)
        # 文件又改过时，若这个唯一匹配仍嵌在完整的另一版本里，不能断言修改还在。
        if offset is None or (not same_version and side in other and other in content):
            missed = True
            continue
        base = 1 + content.count('\n', 0, offset)
        matcher = SequenceMatcher(None, old.splitlines(keepends=True), new.splitlines(keepends=True))
        for tag, a, b, c, d in matcher.get_opcodes():
            if tag != 'equal':
                start, end = (a, b) if before else (c, d)
                ranges.append((base + start, base + max(start, end - 1),
                               'change' if end > start else 'boundary'))
    return ranges, missed


def current_location(detail, source_args, metadata, current):
    content = current['content']
    total = max(1, content.count('\n') + int(bool(content) and not content.endswith('\n')))
    def clamp(line):
        return max(1, min(line, total))

    version = current['version']
    same = version == detail['version']
    ranges = []
    before = detail['kind'] == 'preview' and version != metadata.get('new_sha256')
    missed = False
    if detail['kind'] == 'read':
        start = detail['line']
        end = detail.get('end_line')
        if same and isinstance(end, int) and end >= start:
            ranges = [(start, end, 'read')]
        elif not same and (snippet := detail.get('text')):
            offset = _unique_offset(content, snippet)
            if offset is not None and (not offset or content[offset - 1] == '\n'):
                line = 1 + content.count('\n', 0, offset)
                ranges = [(line, line + len(snippet.splitlines()) - 1, 'read')]
    else:
        same_side = same or version == metadata.get('new_sha256')
        if detail.get('text'):
            ranges = _diff_ranges(detail['text'], before, same_side, content)
        if not ranges:
            ranges, missed = _edit_ranges(source_args.get('edits') or [], before, content, same_side)
    results = sorted({(clamp(start), clamp(end), kind) for start, end, kind in ranges})
    return {'ranges': results, 'line': results[0][0] if results else clamp(detail['line']),
            'partial': missed and bool(results), 'before': before}
