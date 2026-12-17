"""群聊公开查询的证据复核。模型判断事实支持关系，宿主提供可逐字核对的片段编号。"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping

from shinku.agent.planner import LLMPlanner


def _parts(text):
    """编号只在本次输入有效；每段取自原文，且符合证据台账的 240 字符、25 词限制。"""
    parts = []
    for sentence in re.split(r"(?<=[。！？；])|(?<=[.!?;])\s+|\n\s*\n", text):
        sentence = sentence.strip()
        while sentence and len(parts) < 16:
            excerpt = sentence[:240]
            words = list(re.finditer(r"\S+", excerpt))
            if len(words) > 25:
                excerpt = excerpt[:words[25].start()]
            elif len(sentence) > 240 and len(words) > 1 and not sentence[240].isspace():
                excerpt = excerpt[:words[-1].start()]
            parts.append(excerpt.strip())
            sentence = sentence[len(excerpt):].lstrip()
        if len(parts) == 16:
            break
    return parts


def _indexed_claim(claim, answer, sources):
    if not isinstance(claim, Mapping) or not ({"answer_part", "source_part"} & claim.keys()):
        return claim
    source_id = claim.get("source_id")
    pages = sources.get(source_id, []) if isinstance(source_id, str) else []
    resolved = dict(claim)
    for key, field, parts in (("answer_part", "answer_fragment", answer), ("source_part", "quote", pages)):
        index = claim.get(key)
        if type(index) is not int or not 0 <= index < len(parts):
            return None
        if field in claim and claim[field] != parts[index]:
            return None
        resolved[field] = parts[index]
    return resolved


class PublicQueryReviewer(LLMPlanner):
    def _call_research_answer_review(self, state, **options):
        """沿用同一次模型复核、原始覆盖条件与验收器。编号只解决转抄错误，不证明结论。"""
        payload = json.loads(options["user_prompt"])
        answer = _parts(payload["answer"])
        sources = {row["id"]: _parts(row["text"]) for row in payload["read_sources"]}
        payload["answer_parts"], payload["source_parts"] = answer, sources
        options["user_prompt"] = json.dumps(payload, ensure_ascii=False)
        options["system_extra_blocks"] = [*options["system_extra_blocks"],
            '本次复核优先用编号定位。claims 每项写 {"answer_part":整数,"source_id":"实际来源ID",'
            '"source_part":整数,"date_kind":"unknown","date_text":""}。两个编号分别是 answer_parts '
            '和该来源 source_parts 数组的零基位置，无需转抄文字。逐条判断正文是否确实支持事实，'
            '不同事实可分别引用；没有依据就标缺口。日期、覆盖和限制仍按上述规则。'
            '没有合适编号时可改用原文短片段格式；两种定位方式任选一种。']
        value = super()._call_research_answer_review(state, **options)
        if isinstance(value, Mapping) and isinstance(value.get("claims"), list) and len(value["claims"]) <= 20:
            return {**value, "claims": [_indexed_claim(claim, answer, sources) for claim in value["claims"]]}
        return value
