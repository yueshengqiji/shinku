"""日常读取的显式宿主目录：只声明边界，不创建网络、浏览器或私用工具。

可信启动器先拥有真实适配器及其生命周期，再用本模块发布有界 schema。
真红可以提出要验证的公开地址。DNS、重定向与每次实际网络请求的检查
仍由网页适配器执行，目录声明本身不授予登录、任意 HTTP、路径或命令权限。
"""
from __future__ import annotations

from collections.abc import Mapping
from ipaddress import ip_address
from urllib.parse import urlsplit

from shinku.agent.request_scope import RequestScope
from shinku.agent.research import source_url

from .interaction_tools import ChatReadCapability


# 访客只能进入这两个匿名适配器。新登记的 public_query 能力不会自动对外开放。
GUEST_PUBLIC_READS = frozenset({"private_web_search", "private_browser_open"})


def context_reply(arguments):
    """查前拟好的接话也交给已有群聊归属审查，查后只可发布同一句。"""
    if arguments.get("lookup_purpose") != "chat_context":
        return ""
    return str(arguments.get("reply_if_unresolved", "")).strip() or "这个说法我还不太熟。"


GUEST_QUERY_GUIDANCE = (
    "普通聊天可以直接接话。对方问到公开事实，或你需要弄清群聊中提到的公开信息时，可使用本轮提供的公开搜索和匿名网页读取。"
    "可以直接试读你认为相关的公开网址，也可以搜索、换词、换来源。看过工具结果后自行决定何时答复；调用范围和额度以本轮宿主提供的说明为准。"
    "缺少来源或权限时说明实际缺口。本轮不能提交、续接或委托任务。"
)


def public_query_capability_reply(available, capabilities, limit):
    """只陈述本轮前台查询权限；用实际下发目录和工具各自的限制计算共同上限。"""
    labels = {"private_web_search": "搜索公开资料", "private_browser_open": "匿名读取公开网页"}
    reads = [cap for name, cap in capabilities.items() if name in available and cap.route == "public_query"]
    if not reads:
        return "这轮聊天没有开放前台联网查询。"
    actions = "、".join(labels.get(cap.name, cap.name) for cap in reads)
    if all(cap.max_calls is not None for cap in reads):
        total = sum(cap.max_calls for cap in reads)
        limit = min(limit, total) if limit is not None else total
    if limit is None:
        return f"这轮聊天我可以{actions}，按问题需要继续查询或结束，受本轮时间和资源预算约束。"
    return f"这轮聊天我可以{actions}，每轮合计最多调用 {limit} 次。"


def _object(properties=None, required=()):
    return {"type": "object", "properties": properties or {}, "required": list(required),
            "additionalProperties": False}


def _public_page(arguments, context):
    """接受本轮模型选择的公开 HTTP(S) 地址；实际解析地址及跳转仍由匿名读取器逐次验证。"""
    url = source_url(arguments.get("url"))
    if not url or not isinstance(context.get("agent_request_scope"), RequestScope):
        return False
    parsed = urlsplit(url)
    host = parsed.hostname.rstrip(".").lower()
    if (parsed.port not in (None, 80, 443) or "@" in parsed.netloc or not host
            or host == "localhost" or host.endswith((".localhost", ".local", ".internal"))):
        return False
    try:
        address = ip_address(host)
    except ValueError:
        return "." in host
    return address.is_global and not address.is_multicast


def daily_read_capabilities(*, search: str, page: str, clock: str, browser_status: str,
                            processes: str, network: str) -> dict[str, ChatReadCapability]:
    """发布宿主明确选中的六种读取；名称不会反向触发导入或注册工具。"""
    names = (search, page, clock, browser_status, processes, network)
    if len(set(names)) != len(names):
        raise ValueError("daily_read_names_must_be_distinct")
    capabilities = [
        ChatReadCapability(search,
            "检索公开资料、最新消息和日常事实。用户把查询交给当前角色或未指定执行者时，可直接查证。"
            "搜索卡片只是候选，相关事实须继续读取来源正文；保留原问题的对象、时间和站点。",
            _object({"query": {"type": "string", "minLength": 1, "maxLength": 300},
                "limit": {"type": "integer", "minimum": 1, "maximum": 5},
                "lookup_purpose": {"type": "string", "enum": ["answer", "chat_context", "diagnostics"], "maxLength": 16,
                    "description": "群聊首次搜索时选择。answer 回答对方的问题、解释词义或查出处；chat_context 仅为自己理解谈话；diagnostics 是对方明确询问搜索故障。默认 answer。"},
                "reply_if_unresolved": {"type": "string", "minLength": 1, "maxLength": 400,
                    "description": "仅用于 chat_context。事先写一句只凭群聊上文就成立的接话，不解释未知词义、不声称查到了事实。"},
                "site": {"type": "string", "minLength": 1, "maxLength": 253},
                "provider": {"type": "string", "enum": ["auto", "anysearch", "bing", "duckduckgo"], "maxLength": 16}}, ["query"]),
            route="public_query", max_calls=None, max_result_bytes=64000, max_seconds=30),
        ChatReadCapability(page,
            "匿名读取与当前问题相关的公开 URL，可直接试读官方页面或打开搜索结果。"
            "不使用持久登录或 Cookie；正文过长可用 offset 接续，来源拒绝或缺失时说明缺口。",
            _object({"url": {"type": "string", "minLength": 1, "maxLength": 2000},
                "max_chars": {"type": "integer", "minimum": 256, "maximum": 8000},
                "offset": {"type": "integer", "minimum": 0, "maximum": 1000000},
                "selector": {"type": "string", "maxLength": 500},
                "find_text": {"type": "string", "minLength": 1, "maxLength": 160},
                "wait_ms": {"type": "integer", "minimum": 0, "maximum": 3000}}, ["url"]),
            route="public_query", max_calls=None, max_result_bytes=64000, max_seconds=30,
            argument_guard=_public_page),
        ChatReadCapability(clock, "读取当前聊天宿主的本机时间和时区，不调用模型。", _object(),
            max_result_bytes=8000, max_seconds=2),
        ChatReadCapability(browser_status,
            "只读核对当前聊天宿主的浏览器依赖和代理路由配置；不能证明网站或模型服务可用，缺依赖只报告。",
            _object(), max_result_bytes=16000, max_seconds=15),
        ChatReadCapability(processes,
            "只读查看本机进程摘要，不读取任意文件或执行命令，不停止进程。limit 必填，最多40项。",
            _object({"limit": {"type": "integer", "minimum": 1, "maximum": 40}}, ["limit"]),
            max_result_bytes=32000, max_seconds=15),
        ChatReadCapability(network,
            "只读检查本机到固定国内／海外 HTTPS 目标的响应与耗时；不接受自定义目标。"
            "结果不代表网速、所有网站或模型服务健康。", _object(), max_result_bytes=16000, max_seconds=10),
    ]
    return {cap.name: cap for cap in capabilities}
