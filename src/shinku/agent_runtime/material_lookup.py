"""只在同一份已核验的保留材料中定位；字符位置始终相对于回执指定的字段。"""
from dataclasses import dataclass
import json
import re

from .contracts import AgentBoundaryError
from .information import source_text


_LINE_END = re.compile(r"\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]")


@dataclass(frozen=True)
class _Field:
    name: str
    text: str
    turn: str = ""
    first_line: int = 0
    representation: str = ""

    def anchor(self, offset):
        anchor = {"field": self.name, "offset": offset}
        if self.turn:
            anchor["turn_id"] = self.turn
        if self.representation:
            anchor["representation"] = self.representation
        if self.first_line:
            # 与 workspace_read_lines 的 splitlines(keepends=True) 行边界一致。
            anchor["line"] = self.first_line + sum(1 for end in _LINE_END.finditer(self.text)
                                                    if end.end() <= offset)
        return anchor


def _fields(value, record):
    if record["source_id"] == "conversation-history" and record["kind"] == "related_message":
        try:
            history = json.loads(value) if isinstance(value, str) else value
        except (ValueError, RecursionError):
            history = None
        if isinstance(history, dict) and isinstance(history.get("messages"), list):
            messages = history["messages"]
            for index in reversed(range(len(messages))):
                row = messages[index]
                if not isinstance(row, dict) or row.get("memory_withdrawn"):
                    continue
                turn = row.get("turn_id")
                turn = turn if isinstance(turn, str) and turn.isprintable() and len(turn) <= 128 else ""
                for key in ("user", "supplements", "assistant"):
                    body = row.get(key)
                    name = f"messages.{index}.{key}"
                    if key == "supplements" and isinstance(body, list):
                        for i, supplement in enumerate(body):
                            if isinstance(supplement, str):
                                yield _Field(f"{name}.{i}", supplement, turn)
                    elif isinstance(body, str):
                        representation = ""
                        if turn == "compacted_history":
                            representation = "summary"
                        elif key == "assistant" and (row.get("assistant_excerpt_only") or row.get("assistant_omitted_chars")):
                            representation = "excerpt"
                        yield _Field(name, body, turn, representation=representation)
            return
    if record["kind"] == "executor_result" and isinstance(value, dict):
        updates = value.get("state_updates")
        if isinstance(updates, dict):
            has_fields = False
            for key in ("text", "stdout", "stderr"):
                body = updates.get(key)
                if not isinstance(body, str):
                    continue
                has_fields = True
                first = updates.get("start_line") if key == "text" else None
                # 工具脱敏可能改变行数，此时只报告保留字段中的字符位置。
                if type(first) is not int or updates.get("end_line") != first + len(body.splitlines()) - 1:
                    first = 0
                yield _Field(key, body, first_line=first)
            for key in ("matches", "entries", "source_candidates"):
                entries = updates.get(key)
                if isinstance(entries, list):
                    has_fields = True
                    for index, entry in enumerate(entries):
                        yield _Field(f"{key}.{index}", source_text(entry))
            if has_fields:
                return
    yield _Field("source", source_text(value))


def locate_page(value, record, *, field, find, offset, length, limit):
    """首个匹配直接给上下文，其余匹配只给位置；无需为搜索建立另一份索引。"""
    selected = None
    matches = []
    started = False
    searched_chars = 0
    for current in _fields(value, record):
        if not started and field is not None and field != current.name:
            continue
        start_offset = 0 if started else offset
        started = True
        if start_offset > len(current.text):
            raise AgentBoundaryError("material_read_range_invalid")
        if find is None:
            anchor = current.anchor(start_offset)
            anchor.pop("offset")
            return current.text, start_offset, anchor
        searched_chars += len(current.text) - start_offset
        position = current.text.find(find, start_offset)
        while position >= 0:
            if len(matches) == limit:
                cursor = {"field": current.name, "offset": position}
                return (*selected, {"field": matches[0]["field"], "matches": matches, "next_match": cursor})
            matches.append(current.anchor(position))
            if selected is None:
                # 留出匹配后的上下文；短行从行首开始，超长行仍保证覆盖匹配。
                left = max(start_offset, position - min(length // 4, length - len(find)))
                start = current.text.rfind("\n", left, position) + 1
                selected = current.text, max(left, start)
            position = current.text.find(find, position + len(find))
    if field is not None and not started:
        raise AgentBoundaryError("material_field_unavailable")
    if selected is None:
        return "", 0, {"matches": [], "next_match": None, "searched_chars": searched_chars}
    return (*selected, {"field": matches[0]["field"], "matches": matches, "next_match": None})
