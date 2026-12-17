"""普通聊天出口的查询证据边界；查询执行与来源核验仍属于已有只读/委托链路。

这里只识别明确查询要求和当前查询自述，拒绝把零执行的正文当成查证结果。
它不选择工具、不授予权限，也不以历史助手正文或模型填写的状态作为回执。
兼容文本检查不是完整语义分类器；未匹配的表达仍受主生成的依据提示约束。
"""
from __future__ import annotations

import re
from collections.abc import Mapping

from shinku.agent.request_intent import assertion_text, is_reply_composition
from shinku.agent.request_scope import RequestScope
from shinku.agent.reply_body import is_silence_marker


QUERY_GUIDANCE = (
    "【本轮查询依据】用户明确要求搜索、联网查证时，应使用当前获准的查询能力或提交完整查证目标；"
    "历史记忆、旧助手回复、未执行的工具建议都不能代替本轮实际查证。"
    "不认识名称或用户纠正你时，保留原名称和不确定性，不把没有记起说成官方不存在。"
    "没有实际查询结果时，不说查过、搜到、翻过或根据搜索结果；缺少对象可澄清，"
    "缺少能力或查询失败就如实说明尚未核实。选择工具和权限仍遵循本轮接口。"
)
QUERY_REPAIR = (
    "【查询尚未执行】上一份只是普通正文，本轮没有查询回执，不能直接结束明确的查询要求，"
    "也不能声称已经查过。仅问权限或额度时可直接选择本轮宿主核定的权限说明；确需查证时使用获准接口；"
    "缺少必要对象可返回等待澄清，无法执行则报告未核实。只有这一次纠正机会，不扩大权限。"
)
QUERY_NOT_EXECUTED_REPLY = "这次还没有实际执行查询，暂时不能确认结果。"

# 只拦截明确的执行表述；不根据产品名、来源数量或步骤数替模型选择任务路线。
_REQUESTED_LOOKUP = r"(?:请|帮我|替我|麻烦你)(?:再|先|直接|上网|联网|去|\s)*(?:搜索|搜搜|搜一下|查一下|查查|查询|查证|检索|核实)"
_QUERY_REQUEST = re.compile(
    _REQUESTED_LOOKUP + r"|(?:^|[，,：:]|你)(?:请|麻烦|帮我|替我|先|再|直接|上网|联网|到网上|去|\s)*"
    r"(?:搜搜|搜一下|搜索|检索|(?:上网|联网|到网上)(?:查|核实)|查证一下)"
    r"|(?:上网|联网|到网上)(?:帮我|替我|去|再|\s)*(?:查查|查一下|查询|核实)", re.I)
# 旧正则会在分句中间只命中“你联网查”。裸动词作问句对象时不能独立证明执行意图；
# 明确请托与“查一下”等动词形式仍受原检查，不靠权限问句词表分类。
_BARE_ONLINE_VERB = re.compile(r"你?(?:联网|上网|到网上)(?:查询?|核实)")
_LOOKUP_DIRECTIVE = re.compile(_REQUESTED_LOOKUP + r"|(?:搜搜|搜一下|查一下|查查|查证一下)")
_NEGATED_OR_DISCUSSION = re.compile(
    r"不要|不用|不必|无需|别|禁止|怎么|如何|为什么|(?:他说|她说|提到|这句话|这段话)|"
    r"^(?:如果|假如|假设|要是|等你|待你)")
_QUERY_CLAIM = re.compile(
    r"^(?:(?:嗯|好|好的|唔)[…\s]*)?(?:我\s*)?(?:(?:刚才|刚刚|现在|已经|又|去|也|确实)\s*)*"
    r"(?:查(?:了|过|到)|搜(?:了|过|到)|搜索(?:了|过|到)|查阅(?:了|过)|翻(?:了|过))"
    r"|^(?:根据|依据)(?:我)?(?:刚才|本轮|刚刚)?(?:的)?(?:搜索|检索|查询)(?:结果|到的)")
# 只认完整的具体页面可达断言；问句、条件句、一般权限和被引用的内容不构成读页回执。
_PAGE_AVAILABLE = re.compile(
    r"(?:^|[，,。！!；;\n])\s*(?:这个|该|刚才那个)(?:网页|网站|链接)(?:现在|刚才)?"
    r"(?:能打开|可以打开|已经打开)(?:了)?\s*(?=$|[，,。！!；;\n])")



def _clauses(text):
    # 复用既有断言视图处理引用与代码；这里只匹配分句开头的当前查询自述。
    value = assertion_text(text)
    value = re.sub(r"‘[^’\n]*’", "", value)
    for sentence in re.split(r"[。！？!?；;\n]+", value):
        if sentence.lstrip().startswith(">"):
            continue
        yield from (part.strip(" \t…~～") for part in re.split(r"[，,：:]+", sentence))


def claims_current_query(text: str) -> bool:
    return bool(_PAGE_AVAILABLE.search(assertion_text(text))) or any(_QUERY_CLAIM.search(part) for part in _clauses(text))


def requires_query(text: str, *, capability_reply: bool = False) -> bool:
    if is_reply_composition(text):
        return False
    from shinku.agent.request_intent import is_document_or_note_share
    if is_document_or_note_share(text):
        return False
    for part in _clauses(text):
        for match in _QUERY_REQUEST.finditer(part):
            prefix = part[:match.start()]
            # 条件成立后明确要求查找时，只检查主句的否定；转述或假设中的查询仍不算执行要求。
            if re.fullmatch(r"(?:如果|要是)[^，,。；;]*(?:的话|那就|就)", prefix) and re.match(_REQUESTED_LOOKUP, match.group()):
                prefix = ""
            if _NEGATED_OR_DISCUSSION.search(prefix):
                continue
            if (capability_reply and _BARE_ONLINE_VERB.fullmatch(match.group())
                    and ("问" in part[:match.start()] or part.endswith(("吗", "么", "呢")))
                    and not _LOOKUP_DIRECTIVE.search(part)):
                continue
            # 讨论搜索引擎不能吞掉同一分句里另一项明确的查找要求。
            if part[match.start():].startswith(("搜索引擎", "搜索功能", "搜索工具", "搜索是什么意思")):
                continue
            return True
    return False


def retain_history_request(context, response, decision):
    """记录模型已选的历史核对意图，不能让兼容解析或第二次改写将它丢掉。"""
    if decision is None or decision.kind != "final" or not isinstance(response, Mapping):
        return
    # 通用解析器会把 history_answer 归一为 final。旧入口还允许在契约中声明同一目标。
    kind = str(response.get("kind") or response.get("action") or "").strip().lower()
    contract = decision.task_contract
    requirements = contract.get("requirements") if isinstance(contract, Mapping) else None
    if kind == "history_answer" or isinstance(requirements, list) and any(
        isinstance(item, Mapping) and item.get("effect") == "history_answer" for item in requirements
    ):
        context["qq_history_verification_requested"] = True


def query_repair_prompt(reason, available):
    """保留原工具范围，缺少记忆读取能力时不引导改用外部搜索。"""
    if reason == "chat_history_read_required":
        if "memory_search" not in available:
            return ""
        return (
            "本轮选择了核对聊天记录，尚未取得查询回执。请通过本轮提供的 memory_search "
            "读取相关原话，按对话选择主题或记录范围。"
        )
    return QUERY_REPAIR if available else ""


def unverified_query_reason(context, decision) -> str:
    """仅供尚未执行工具的直复路径使用；成功查询走原有证据核验出口。

    请求只取宿主绑定的当前主消息，不把群聊背景或引用消息提升为要求。
    失败/澄清可以结束等待，但其正文同样不能伪造本轮查询事实。
    """
    if decision.kind in {"final", "wait"} and is_silence_marker(decision.text):
        return ""
    if context.get("qq_history_verification_requested") is True:
        calls = decision.invocations
        if not (decision.kind == "tool" and len(calls) == 1 and calls[0].name == "memory_search"):
            return "chat_history_read_required"
    if decision.kind not in {"final", "wait"}:
        return ""
    scope = context.get("agent_request_scope")
    current = next((text for key, text in scope.requests if key == scope.primary_message_id), "") if isinstance(scope, RequestScope) else ""
    if is_reply_composition(current):
        return ""
    if claims_current_query(decision.text):
        return "chat_query_claim_without_evidence"
    if not isinstance(scope, RequestScope):
        return ""
    capability_reply = bool(decision.text and decision.text == context.get("qq_public_query_capability_reply"))
    if (decision.kind == "final" and decision.outcome not in {"failed", "blocked"}
            and requires_query(current, capability_reply=capability_reply)):
        return "chat_query_not_executed"
    return ""
