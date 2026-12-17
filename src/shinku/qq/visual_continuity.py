"""图片指称提示供候选排序、注意力、选图准入和失败回退使用。

词项匹配既不选中来源，也不结束话题；选图与消歧仍由模型判断，宿主负责校验来源。
"""

from __future__ import annotations

import re


VISUAL_REACTION_WINDOW_SECONDS = 60.0
VISUAL_QUESTION_WINDOW_SECONDS = 30.0
_VISUAL_FOLLOWUP_RE = re.compile(
    r"(?:(?:这|那|上一|前一|刚才(?:的)?)(?:一)?(?:张|幅)?(?:图片|照片|截图|图(?!书|谋|灵|案|鉴)|画面)"
    r"|(?:图片|照片|截图|画面|图)(?:里|中|上|内)"
    r"|(?:看|看看|看清|描述)(?:一下)?[，,\s]*(?:这|那)(?:是|个是|里面|里边)"
    r"|同一(?:张|幅)(?:继续|再))",
    re.IGNORECASE,
)
_VISUAL_REQUEST_RE = re.compile(
    r"^\s*(?:(?:请|帮我|麻烦你?)\s*)?(?:说明|描述|分析|翻译|识别|辨认)"
    r"(?:一下)?\s*(?:画面|图片|照片|截图)",
)
_ADDRESS_RE = re.compile(r"^(?:二阶堂真红|nikaidoushinku|shinku|真红|老婆)[，,：:、]*", re.IGNORECASE)
_REACTION_RE = re.compile(
    r"(?:"
    r"(?:(?:这|那)(?:个)?(?:也)?)?"
    r"(?:真的?|也太|太|很|好|挺|蛮|非常|特别|超级|确实|有点|还)?"
    r"(?:好看|可爱|漂亮|不错|棒|赞|好笑|搞笑|有趣|丑|奇怪|吓人|帅)"
    r"|(?:我)?(?:真的?|也太|太|很|好|挺|非常|特别|超级)?(?:喜欢|爱了)(?:这个|那个)?"
    r"|(?:你)?(?:给|送|发)(?:我)?的(?:真|太|很|挺)?(?:好|不错|好看|可爱)"
    r"|(?:那|这)?(?:我)?(?:要|选|拿)(?:大|小|左边|右边|左|右)(?:的|那个|这个)?"
    r"|哈{2,8}|笑死(?:我)?"
    r")(?:了|啊|呀|诶|哇|吧|呢|耶|哦|喔)*",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(
    r"(?:这|那)(?:个|些|两个|两种)?(?:要|应该|该)?"
    r"(?:怎么(?:分辨|区分|辨别|判断|认出)|如何(?:分辨|区分|辨别|判断)"
    r"|是(?:什么|谁)|有什么(?:区别|不同)|哪个(?:是|才是)(?:真的|假的|对的|正确的))"
    r"(?:呢|啊|呀|吗)?",
    re.IGNORECASE,
)
_CONTINUATION_RE = re.compile(
    r"(?:[这那](?:个|处|部分)(?:细节)?[呢吗]|[左右](?:边|侧)(?:那个)?呢"
    r"|细节能展开吗|换(?:一)?种说法|(?:再|继续)(?:详细|具体)(?:一点|些)?)"
)


def has_explicit_visual_reference(text: str) -> bool:
    """复用图片指称词项；有匹配也只提供当前回合的图像线索。"""
    return bool(_VISUAL_FOLLOWUP_RE.search(text))


def explicitly_requests_visual_content(text: str) -> bool:
    """保护明确指称及「说明画面」等操作的缺图提示。"""
    return has_explicit_visual_reference(text) or bool(_VISUAL_REQUEST_RE.match(text))


def is_short_visual_reaction(text: str, *, aliases=None) -> bool:
    value = re.sub(r"\s+", "", str(text or "")).strip("。，、！？!?；;：:…~～")
    if not value or len(value) > 28:
        return False
    pattern = _ADDRESS_RE if aliases is None else re.compile(
        "^(?:" + "|".join(re.escape(re.sub(r"\s+", "", name)) for name in sorted(aliases, key=len, reverse=True)) + ")[，,：:、]*", re.IGNORECASE)
    value = pattern.sub("", value, count=1)
    # Every clause must be a reaction; "好看，不过今晚吃什么" is a topic switch.
    clauses = re.split(r"[，,。！!？?；;]+", value)
    return bool(clauses) and all(_REACTION_RE.fullmatch(clause) for clause in clauses)


def is_short_visual_question(text: str, *, aliases=None, include_continuations=False) -> bool:
    """识别短问；省略对象的追问只由能核对相邻图片的宿主入口启用。"""
    value = re.sub(r"\s+", "", str(text or "")).strip("。，、！？!?；;：:…~～")
    if not value or len(value) > 28:
        return False
    pattern = _ADDRESS_RE if aliases is None else re.compile(
        "^(?:" + "|".join(re.escape(re.sub(r"\s+", "", name)) for name in sorted(aliases, key=len, reverse=True)) + ")[，,：:、]*", re.IGNORECASE)
    value = pattern.sub("", value, count=1)
    return bool(_QUESTION_RE.fullmatch(value)
                or include_continuations and _CONTINUATION_RE.fullmatch(value))
