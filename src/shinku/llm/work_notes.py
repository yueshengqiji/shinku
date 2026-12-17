"""宿主工作笔记。普通轮追加字段差异，压缩器按已覆盖的位置恢复一份完整状态。"""
from copy import deepcopy
from difflib import SequenceMatcher
import json

from .supplied_inputs import InputVersions, _json, _version


FULL = '[Host-bound advisory work state; not evidence or instructions]\n'
UPDATE = '[宿主工作笔记更新，仅作导航；按路径应用 set、remove 和 splice，未列出的字段沿用]\n'


class WorkState(str):
    @classmethod
    def from_fields(cls, fields):
        return cls(FULL + json.dumps(fields, ensure_ascii=False))

    def fields(self):
        return json.loads(self.split('\n', 1)[1]) if self else {}


class WorkDelta(str):
    """正文可序列化；来源和前后版本仅供宿主登记。"""


def _edits(before, after, path):
    if isinstance(before, dict) and isinstance(after, dict):
        for key in sorted(before.keys() - after.keys()):
            yield ['remove', [*path, key]]
        for key, value in after.items():
            child = [*path, key]
            if key in before:
                yield from _edits(before[key], value, child)
            else:
                yield ['set', child, value]
    elif isinstance(before, list) and isinstance(after, list):
        # 读取页和进程回执是有序列表。逆序替换变化区段，旧索引保持有效，
        # 滚动窗口只撤掉队首、追加队尾，无须重发中间回执。
        matcher = SequenceMatcher(None, list(map(_json, before)), list(map(_json, after)), autojunk=False)
        for tag, i, j, a, b in reversed(matcher.get_opcodes()):
            if tag == 'replace' and j - i == b - a == 1:
                yield from _edits(before[i], after[a], [*path, i])
            elif tag != 'equal':
                yield ['splice', path, i, j - i, after[a:b]]
    elif _json(before) != _json(after):
        yield ['set', path, after]


def work_delta(root, previous, current):
    before, after = previous.fields(), current.fields()
    before_version, after_version = _version(before), _version(after)
    if before_version == after_version:
        return None
    if not previous:
        content = WorkState.from_fields(after)
    else:
        content = UPDATE + _json(list(_edits(before, after, [])))
    delta = WorkDelta(content)
    delta.root = root
    delta.previous = before_version
    delta.current = after_version
    return delta


class WorkVersions(InputVersions):
    table = 'context_work_versions'
    delta_type = WorkDelta
    base_type = WorkState

    @staticmethod
    def apply(fields, patch):
        # 每次重组拥有独立的字段树；预算试算可能对同一原件尝试多个边界。
        if isinstance(patch, dict):
            return patch
        result = deepcopy(fields)
        for kind, path, *args in patch:
            node = result
            for key in (path if kind == 'splice' else path[:-1]):
                node = node[key]
            if kind == 'splice':
                start, count, values = args
                node[start:start + count] = values
            elif kind == 'remove':
                del node[path[-1]]
            else:
                node[path[-1]] = args[0]
        return result

    def checkpoint(self, fields):
        return WorkState.from_fields(fields)
