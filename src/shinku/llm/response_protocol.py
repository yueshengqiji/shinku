"""Call-local parser observations and an explicit plain-reply candidate policy.

No model text, prompt, credentials or reasoning is retained in observations.
Only the QQ host opts in, and a recovered candidate still needs its reply gate.
"""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass
class ResponseObservation:
    chat_content: bool = False  # 普通聊天正文；工具只能来自供应商原生通道。
    allow_plain_reply: bool = False
    allow_final_text_json: bool = False
    discard_final_task_metadata: bool = False
    classify_invalid_output: bool = False
    # 宿主声明本次决策只接受单调用；默认关闭，不改变独立执行器的批量工具策略。
    single_tool_call: bool = False
    # 选图等中间协议只接受完整JSON对象，不能套用聊天正文恢复或隐式重写。
    structured_only: bool = False
    # 内部摘要只收完整正文，由宿主封装字段，避免代码引号破坏模型生成的JSON。
    summary_text: bool = False
    events: list[dict] = field(default_factory=list)
    finish_reason: str = "unknown"
    call_failure: dict = field(default_factory=dict)
    # 仅持有本次响应的结构元数据；正文和工具参数始终留在原调用中。
    response_shape: dict = field(default_factory=dict)
    native_finish_reason: str = "unknown"
    # 只有带视觉上下文的查询订阅派发回执。None 表示没有实际派发，0 表示请求中没有图片。
    watch_image_input: bool = False
    request_image_count: int | None = None


_observation = ContextVar("response_protocol_observation", default=None)


@contextmanager
def observe_response(*, chat_content=False, allow_plain_reply=False, allow_final_text_json=False, discard_final_task_metadata=False,
                     classify_invalid_output=False, single_tool_call=False, structured_only=False, summary_text=False,
                     watch_image_input=False):
    observation = ResponseObservation(chat_content=chat_content is True, allow_plain_reply=allow_plain_reply is True,
        allow_final_text_json=allow_final_text_json is True,
        discard_final_task_metadata=discard_final_task_metadata is True,
        classify_invalid_output=classify_invalid_output is True,
        single_tool_call=single_tool_call is True, structured_only=structured_only is True,
        summary_text=summary_text is True, watch_image_input=watch_image_input is True)
    token = _observation.set(observation)
    try:
        yield observation
    finally:
        _observation.reset(token)


def chat_content_enabled():
    observation = _observation.get()
    return observation is not None and observation.chat_content


def chat_content_reply(content, finish_reason):
    """只交付明确结束的正文；只兼容旧 final/wait 回包，从不从正文提取工具。"""
    if finish_reason != "stop" or not isinstance(content, str) or not content.strip():
        note_response("parse_invalid")
        return None
    raw = content.strip()
    if raw.startswith("{") and raw.endswith("}"):
        # 仅检查完整根对象（旧正文可能含字面换行）。未知字段原样交给宿主校验；
        # 任何含调用字段的对象仍是用户可见文本，不能被 planner 转成行动。
        from shinku.tools.invocation import NATIVE_TOOL_CALL_FIELD
        envelope = structured_object(raw, strict=False)
        if (envelope and envelope.get("kind") in ("final", "wait") and isinstance(envelope.get("text"), str)
                and not {"tool_call", "tool_calls", "invocation", NATIVE_TOOL_CALL_FIELD}.intersection(envelope)):
            note_response("json_object")
            return envelope
    note_response("chat_content")
    return {"kind": "final", "text": content}


def plain_reply_enabled():
    observation = _observation.get()
    return observation is not None and observation.allow_plain_reply


def structured_only_enabled():
    observation = _observation.get()
    return observation is not None and observation.structured_only


def note_dispatched_images(payload):
    """只数此次派发的最后一条用户消息里的图片，避免把历史图片、来源标签或解码失败的附件算进去。"""
    observation = _observation.get()
    if observation is None or not observation.watch_image_input:
        return
    current = next((m for m in reversed(payload.get("messages", []))
                    if isinstance(m, dict) and m.get("role") == "user"), {})
    parts = current.get("content")
    parts = parts if isinstance(parts, list) else []
    observation.request_image_count = sum(isinstance(p, dict) and p.get("type") == "image_url" for p in parts)


def note_image_stream_failure(exc, *, response_received):
    observation = _observation.get()
    if observation is not None and observation.watch_image_input:
        note_call_failure("service_call", exc, response_received=response_received)


def summary_text_enabled():
    observation = _observation.get()
    return observation is not None and observation.summary_text


def structured_object(content, *, strict=True):
    """只解析完整根对象；拒绝重复键、围栏、截断和附加正文，不修工具或选择字段。"""
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate_structured_field")
            value[key] = item
        return value
    def invalid_constant(value):
        raise ValueError("non_finite_structured_value")
    try:
        value = json.loads(content, object_pairs_hook=unique, parse_constant=invalid_constant, strict=strict)
    except (TypeError, ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def single_tool_call_required():
    """只读取当前宿主调用的协议约束；不从模型响应或全局环境扩大/改变策略。"""
    observation = _observation.get()
    return observation is not None and observation.single_tool_call


def recover_final_text(content):
    """仅由当前宿主观察范围开启；无额外模型调用，不扩大工具解析范围。"""
    observation = _observation.get()
    if observation is None or not observation.allow_final_text_json:
        return None
    from .final_json import recover_final_text_json
    value = recover_final_text_json(content, discard_task_metadata=observation.discard_final_task_metadata)
    if value is not None:
        observation.events.append({'stage': 'wait_text_json_recovered' if value['kind'] == 'wait' else 'final_text_json_recovered'})
    return value


def response_diagnostics():
    """只读当前调用的安全诊断，不嵌套观察器，避免吞掉外层解析/截断信号。"""
    import copy
    observation = _observation.get()
    if observation is None:
        return {'failure': '', 'finish_reason': 'unknown', 'call_failure': {}}
    return {'failure': response_failure_kind(observation), 'finish_reason': observation.finish_reason,
            'call_failure': copy.deepcopy(observation.call_failure), 'events': copy.deepcopy(observation.events),
            'response_shape': copy.deepcopy(observation.response_shape),
            'native_finish_reason': observation.native_finish_reason}


def note_response(stage):
    if stage not in {"chat_content", "native_call", "json_object", "partial_object", "plain_reply_candidate",
                     "parse_invalid", "empty_response", "transport_error", "output_incomplete",
                     "trailing_final_envelope_removed"}:
        raise ValueError("response_observation_stage_invalid")
    observation = _observation.get()
    if observation is not None:
        observation.events.append({"stage": stage})


def note_finish_reason(reason, native_reason=None):
    """保存供应商实际结束标志；空白响应不能再只留下 unknown，亦不推断原因。"""
    observation = _observation.get()
    if observation is not None:
        observation.finish_reason = bounded_finish_reason(reason)
        observation.native_finish_reason = bounded_finish_reason(native_reason)


def bounded_finish_reason(reason):
    """只保存协议枚举；未知供应商字符串不把响应原文带进诊断。"""
    value = reason.strip().lower() if isinstance(reason, str) else 'unknown'
    return value if value in {'stop', 'tool_calls', 'length', 'content_filter', 'max_tokens',
        'malformed_function_call', 'unexpected_tool_call', 'safety', 'recitation',
        'blocklist', 'prohibited_content', 'spii', 'other'} else 'unknown'


def incomplete_finish_reason(reason, native_reason=None):
    """原生过滤/截断不能被反代的stop掩盖；工具格式错误仍交原生调用解析器。"""
    values = {bounded_finish_reason(reason), bounded_finish_reason(native_reason)}
    if values.intersection({'content_filter', 'safety', 'recitation', 'blocklist', 'prohibited_content', 'spii'}):
        return 'content_filter'
    if values.intersection({'length', 'max_tokens'}):
        return 'length'
    return ''


def note_response_shape(content, *, transport, native_call=None, response=None):
    """记录有界长度与固定形态，空正文但有原生调用时不能误报模型空返回。"""
    observation = _observation.get()
    if observation is None:
        return
    body = content.strip() if isinstance(content, str) else ""
    shape = ("empty" if content is None or isinstance(content, str) and not body else
             "object" if body.startswith("{") else "array" if body.startswith("[") else
             "fenced" if body.startswith("```") else "text" if isinstance(content, str) else "other")
    observation.response_shape.update({
        "transport": "stream" if transport == "stream" else "json",
        "body_shape": shape,
        "body_chars": min(len(content), 2**31 - 1) if isinstance(content, str) else 0,
        "native_call": "malformed" if isinstance(native_call, dict) and native_call.get("_malformed") is True
                       else "present" if native_call is not None else "none",
    })
    if response is not None:
        def value(item, key, default=None):
            return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)
        choices = value(response, 'choices', []) or []
        message = value(choices[0], 'message', {}) if choices else {}
        reasoning = value(message, 'reasoning_content')
        tools = value(message, 'tool_calls')
        # 只存结构计数，供自然任务区分“只有思考/没有候选/没有工具”；无正文、参数或凭据。
        observation.response_shape.update(choice_count=min(len(choices), 1024),
            reasoning_chars=min(len(reasoning), 2**31-1) if isinstance(reasoning, str) else 0,
            tool_call_count=min(len(tools), 1024) if isinstance(tools, list) else 0)
    calls = native_call.get('tool_calls') if isinstance(native_call, dict) else None
    if isinstance(calls, list):
        # 无工具的旧形态保持兼容；只有实际调用列表才有可验证的数量。
        observation.response_shape['native_call_count'] = len(calls)


def note_incomplete_response(finish_reason):
    """Keep a fixed termination signal without changing existing parser events."""
    note_response("output_incomplete")
    observation = _observation.get()
    if observation is not None:
        observation.finish_reason = finish_reason if isinstance(finish_reason, str) and finish_reason in {"length", "content_filter"} else "unknown"


def call_failure_metadata(phase, exc, *, response_received=False, finish_reason="unknown", usage=None):
    """只投影阶段、异常类型、HTTP安全类别与已报告用量，不把服务正文带入任务。"""
    from .provider_failure import provider_failure
    provider = provider_failure(exc)
    if not isinstance(phase, str) or phase not in {"configuration", "payload", "dispatch", "response_usage", "cache", "response", "parse",
                     "context_usage", "service_call", "service_result", "host_wait"}:
        phase = "service_call"
    allowed = {"TimeoutError", "EOFError", "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
               "PermissionError", "ConnectionError", "APIConnectionError", "APITimeoutError",
               "APIError", "APIStatusError", "BadRequestError", "AuthenticationError",
               "PermissionDeniedError", "NotFoundError", "ConflictError", "RateLimitError",
               "InternalServerError", "UnprocessableEntityError", "APIResponseValidationError",
               "HTTPStatusError", "TransportError", "TimeoutException", "ConnectTimeout",
               "ReadTimeout", "WriteTimeout", "PoolTimeout", "ConnectError", "ReadError",
               "WriteError", "CloseError", "NetworkError", "ProtocolError", "LocalProtocolError",
               "RemoteProtocolError", "ProxyError", "UnsupportedProtocol", "DecodingError"}
    types, seen = [], set()
    for _ in range(8):
        if exc is None or id(exc) in seen:
            break
        seen.add(id(exc))
        name = type(exc).__name__
        types.append(name if name in allowed else "OtherError")
        exc = exc.__cause__ or exc.__context__
    counts = {k: v for k, v in (usage or {}).items()
              if k in {"input_tokens", "output_tokens", "total_tokens"} and type(v) is int and v >= 0}
    return {"schema_version": 1, "phase": phase, "exception_types": types, **provider,
            "response_received": response_received is True,
            "finish_reason": finish_reason if isinstance(finish_reason, str) and finish_reason in {"stop", "tool_calls", "length", "content_filter"} else "unknown",
            "reported_usage": counts, "secondary_failures": [], "diagnostic_only": True}


def note_call_failure(phase, exc, *, response_received=False, finish_reason="unknown", usage=None, secondary=False):
    observation = _observation.get()
    if observation is None:
        return
    metadata = call_failure_metadata(phase, exc, response_received=response_received,
                                     finish_reason=finish_reason, usage=usage)
    if not observation.call_failure:
        observation.call_failure = metadata
        return metadata
    elif secondary and len(observation.call_failure["secondary_failures"]) < 2:
        # An exception raised in cleanup implicitly chains the primary failure,
        # which is already retained above. Keep only the cleanup class here.
        observation.call_failure["secondary_failures"].append({"phase": metadata["phase"],
            "exception_types": metadata["exception_types"][:1]})


def response_failure_kind(observation):
    """Classify the first host-observed failure without inspecting model prose."""
    if observation is None:
        return ""
    for event in observation.events:
        if event["stage"] == "output_incomplete":
            return {"length": "output_length", "content_filter": "output_filtered"}.get(
                observation.finish_reason, "output_incomplete")
        if event["stage"] == "transport_error":
            timed_out = {"TimeoutError", "APITimeoutError", "TimeoutException", "ConnectTimeout",
                         "ReadTimeout", "WriteTimeout", "PoolTimeout"}
            return ("call_timeout" if timed_out.intersection(
                observation.call_failure.get("exception_types", [])) else "call_failed")
    # Agent 决策不得把运行时 fallback 当成模型主动失败。其他结构化消费者
    # 维持原兼容策略；不改变 QQ 自有格式修复或为此增加模型调用。
    if observation.classify_invalid_output:
        stages = {event['stage'] for event in observation.events}
        if 'empty_response' in stages:
            if {observation.finish_reason, observation.native_finish_reason}.intersection(
                    {'malformed_function_call', 'unexpected_tool_call'}):
                return 'output_tool_protocol'
            return 'output_empty'
        if 'parse_invalid' in stages:
            return 'output_invalid'
    return ""


def parse_reply_object(content, *, fallback, legacy_parser):
    """公开查询用空兜底表示「整条决定或正文」。保留有专用兜底的调用方的原解析协议。"""
    if not plain_reply_enabled() or fallback:
        return legacy_parser(content)
    if not isinstance(content, str):
        return None
    text = content.strip()
    if text.startswith("```"):
        # 兼容单独成块的旧 JSON 包装；带说明的代码示例只能随整段正文交付。
        fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", text, re.I | re.S)
        if fence is None:
            return None
        text = fence[1].strip()
    return structured_object(text) if text.startswith("{") else None


def recover_plain_reply(content, *, finish_reason="stop"):
    if not plain_reply_enabled() or finish_reason != "stop" or not isinstance(content, str):
        return None
    text = content.strip()
    if not text or len(content) > 4000:
        return None
    if text.startswith("{"):
        # “{} 是空字典”是正文；残缺对象、重复对象或多出的闭括号不构成说明。
        try:
            _, end = json.JSONDecoder().raw_decode(text)
        except (ValueError, RecursionError):
            return None
        suffix = text[end:].lstrip()
        if not suffix or suffix[0] in '{}[],:':
            return None
    # 开头的 [1] 引用或 [文档](链接) 可以引出正文；孤立或残缺的数组仍交协议错误处理。
    if text.startswith("["):
        label = re.match(r'\[[^\[\]{}"\r\n]+\]', text)
        if not label or not text[label.end():].strip(" \t\r\n[]{}:,"):
            return None
    if text.startswith("```"):
        # 只有独占一行的结束标记才闭合围栏，JSON 字符串里的三个反引号不算。
        opening, _, body = text.partition("\n")
        closing = re.search(r'(?m)^[ \t]*```[ \t]*\r?$', body)
        if closing is None:
            return None
        if opening.strip().lower() in {"```", "```json"} and not body[closing.end():].strip():
            return None
    note_response("plain_reply_candidate")
    return {"kind": "final", "text": content}
