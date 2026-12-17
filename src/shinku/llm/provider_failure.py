"""从真实HTTP异常提取安全错误类别；不保存服务正文、地址、请求头或凭据。

这里只解释调用为何中断，不改变重试、预算或任务完成判定。模型生成的错误
文字不会经过本入口；未知服务错误保留通用分类，不用自由文本猜测账户状态。
"""
from collections.abc import Mapping


def _stream_failure(exc):
    """HTTP 200 后网关仍可发送 SSE error。SDK 把 error 对象放在 APIError.body。"""
    if isinstance(exc, EOFError):
        return {'category': 'stream_interrupted'}
    if type(exc).__name__ != 'APIError':
        return {}
    body = getattr(exc, 'body', None)
    error = body.get('error', body) if isinstance(body, Mapping) else {}
    if not isinstance(error, Mapping):
        return {}
    code = error.get('code') or error.get('type')
    # 优先信具体错误码；只接受明确的服务错误或网关传来的 EOF 标记。
    message = error.get('message', getattr(exc, 'message', ''))
    server_codes = ('internal_server_error', 'server_error', 'service_unavailable')
    if code == 'unexpected_eof' or (code in (None, '', 'upstream_error', *server_codes)
            and isinstance(message, str) and message.strip().casefold() == 'unexpected eof'):
        return {'category': 'stream_interrupted'}
    if code in server_codes:
        return {'category': 'service_unavailable', 'provider_code': code}
    return {}


def provider_failure(exc):
    seen = set()
    for _ in range(8):
        if exc is None or id(exc) in seen:
            break
        seen.add(id(exc))
        response = getattr(exc, 'response', None)
        status = getattr(exc, 'status_code', None) or getattr(response, 'status_code', None)
        if type(status) is int and 400 <= status <= 599:
            body = getattr(exc, 'body', None)
            if not isinstance(body, Mapping) and response is not None:
                try:
                    body = response.json() if len(response.content) <= 65536 else None
                except (ValueError, AttributeError, RuntimeError):
                    body = None
            error = body.get('error', body) if isinstance(body, Mapping) else {}
            error = error if isinstance(error, Mapping) else {}
            # 网关常同时返回具体 code 与通用 type，展示时保留这个优先级。
            reported_codes = [v.casefold() for k in ('code', 'type')
                              if isinstance(v := error.get(k), str) and len(v) <= 100]
            codes = set(reported_codes)
            category = ''
            if codes & {'insufficient_balance', 'insufficient_balance_error', 'balance_not_enough'}:
                category = 'insufficient_balance'
            elif codes & {'insufficient_quota', 'quota_exceeded', 'quota_exhausted'}:
                category = 'quota_exhausted'
            elif codes & {'context_length_exceeded', 'context_window_exceeded', 'max_context_length_exceeded'}:
                category = 'context_limit'
            elif 'model_not_found' in codes:
                category = 'model_not_found'
            # 识别网关上游凭据未就绪/不可用，保留精准机器分类
            elif codes & {'auth_unavailable', 'credentials_unavailable', 'upstream_authentication_required'}:
                category = 'auth_unavailable'
            # 兼容只在HTTP错误message中给出固定前缀的路由；不回传原文。
            elif isinstance(error.get('message'), str) and error['message'].casefold().startswith('insufficient balance'):
                category = 'insufficient_balance'
            if not category:
                category = ({401: 'authentication', 403: 'access_denied', 402: 'billing_required',
                             408: 'request_timeout', 429: 'rate_limit', 413: 'request_too_large'}.get(status)
                            or ('service_unavailable' if status >= 500 else 'request_rejected'))
            import re
            provider_code = ''
            for c in reported_codes:
                if re.fullmatch(r'[a-z0-9_-]{1,64}', c) and not c.startswith('http'):
                    provider_code = c
                    break
            result = {'category': category, 'http_status': status}
            if provider_code:
                result['provider_code'] = provider_code
            # 只保留标准等待时长，不把响应正文、地址或请求头交给恢复器。
            from email.utils import parsedate_to_datetime
            import math
            import time
            raw = (getattr(response, 'headers', {}) or {}).get('retry-after')
            if raw:
                try:
                    delay = float(raw)
                except ValueError:
                    try:
                        delay = parsedate_to_datetime(raw).timestamp() - time.time()
                    except (ValueError, TypeError, OverflowError):
                        delay = -1
                if math.isfinite(delay) and delay >= 0:
                    result['retry_after_seconds'] = delay
            return result
        stream = _stream_failure(exc)
        if stream:
            return stream
        exc = exc.__cause__ or exc.__context__
    return {}


def failure_explanation(metadata, failure='call_failed'):
    """只渲染宿主白名单类别；不能将供应商或模型原文直接放入用户答复。"""
    category = metadata.get('category') if isinstance(metadata, Mapping) else None
    status = metadata.get('http_status') if isinstance(metadata, Mapping) else None
    code = metadata.get('provider_code') if isinstance(metadata, Mapping) else ''
    status_suffix = f'（HTTP {status}）' if status else ''

    # 也适用于升级前已保存为 service_unavailable 的任务，按网关明确的错误码展示。
    if code == 'upstream_authentication_required':
        return f'模型网关要求重新授权{status_suffix}。请重新登录有权使用当前模型的供应商账号，再继续任务。'
    if category == 'auth_unavailable' or code == 'auth_unavailable':
        return f'模型网关上游凭据未就绪或不可用（auth_unavailable{f"，HTTP {status}" if status else ""}），请检查网关认证与账号状态。'
    if category == 'insufficient_balance':
        return f'模型服务返回余额不足{status_suffix}，未能继续生成答复。请检查当前模型服务的余额。'
    if category == 'quota_exhausted':
        return f'模型服务返回账户额度不足{status_suffix}，未能继续生成答复。请检查当前模型服务的额度。'
    if category == 'billing_required':
        return f'模型服务要求处理计费状态{status_suffix}，未能继续生成答复。'
    if category == 'authentication':
        return f'模型服务拒绝了身份认证{status_suffix}{f" [{code}]" if code else ""}，请检查当前连接的凭据。'
    if category == 'access_denied':
        return f'模型服务拒绝访问{status_suffix}{f" [{code}]" if code else ""}，请检查账户的模型访问权限。'
    if category == 'stream_interrupted':
        return '上游响应流提前结束，未取得完整答复。'
    if category == 'request_timeout':
        return f'模型网关等待请求超时{status_suffix}。'
    if category == 'rate_limit':
        return f'模型服务触发限流{status_suffix}，本次未取得完整答复。'
    if category == 'context_limit':
        return f'模型服务拒绝了超出上下文长度的请求{status_suffix}，本次未取得完整答复。'
    if category == 'request_too_large':
        return f'模型服务拒绝了过大的请求{status_suffix}，本次未取得完整答复。'
    if category == 'service_unavailable':
        detail = f' [{code}]' if code else ''
        return f'模型服务暂时不可用{status_suffix}{detail}，本次未取得完整答复。'
    if category == 'model_not_found':
        guidance = {
            'withdrawn': '已刷新供应商目录，所选模型已不在目录中。请为当前会话选择其他模型。',
            'unknown': '供应商目录未能确认，模型可用性未知。请刷新目录后再试。',
            'listed': '已刷新目录，所选模型仍在列表中，但本次生成被拒绝。请核对供应商路由。',
        }.get(metadata.get('catalog_status'))
        if guidance:
            return f'模型服务返回 model_not_found{status_suffix}。{guidance}'
        return f'当前模型服务找不到所选模型{status_suffix} [model_not_found]，请核对该连接的模型目录和模型 ID。'
    if category == 'request_rejected':
        detail = f' [{code}]' if code else ''
        return f'模型服务拒绝了本次请求{status_suffix}{detail}，具体类别尚未识别。'
    if failure == 'call_timeout':
        return '模型请求超时（APITimeoutError），未取得完整答复。请检查模型服务响应与网络状况。'
    return f'模型请求连接或传输失败{status_suffix}，未取得完整答复。'
