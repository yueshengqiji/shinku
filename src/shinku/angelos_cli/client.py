"""本机 HTTP 客户端：进程令牌仅在内存，写请求绝不自动重试。

远端模型凭据留在宿主。禁用代理和重定向，避免本机令牌/任务正文被环境配置带往外部。
读超时和写结果未知分开报告；提交恢复由 session 使用稳定 request_key 只读核对。
"""
import json
import math
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class CLIError(Exception):
    def __init__(self, code, message='', *, exit_code=1, details=None):
        self.code, self.exit_code, self.details = code, exit_code, details or {}
        super().__init__(message or code)


def retryable_observation(error):
    """两种终端共用的只读重连条件。写回执未知必须留给原请求核对。"""
    if error.code.startswith('submission_'):
        return False
    status = error.details.get('http_status', 0)
    # 工作台的 failure() 也会把暂时的内部读异常封装为 409/request_failed。
    return (error.code in {'connection_failed', 'read_timeout', 'timeout', 'watch_timeout'}
            or (status == 409 and error.code == 'request_failed')
            or status in {408, 429} or 500 <= status < 600)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise CLIError('redirect_refused', '本机接口发生重定向，已停止请求。')


def component(value):
    if not isinstance(value, str) or not value or len(value) > 256 or value in {'.', '..'}:
        raise CLIError('invalid_identifier')
    return quote(value, safe='')


class Client:
    def __init__(self, endpoint='http://127.0.0.1:8770', *, timeout=15):
        try:
            url = urlsplit(endpoint)
            port = url.port if url.port is not None else 80
        except ValueError as exc:
            raise CLIError('invalid_endpoint') from exc
        if (url.scheme != 'http' or url.hostname not in {'127.0.0.1', 'localhost', '::1'}
                or url.username is not None or url.password is not None
                or url.path not in ('', '/') or url.query or url.fragment or not 1 <= port <= 65535):
            raise CLIError('local_endpoint_required', '仅支持明确的本机 HTTP 地址，例如 http://127.0.0.1:8770。')
        if not math.isfinite(timeout) or timeout <= 0:
            raise CLIError('invalid_timeout')
        host = '[::1]' if url.hostname == '::1' else url.hostname
        self.endpoint = f'http://{host}:{port}'
        self.timeout, self.token = timeout, None
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def bootstrap(self):
        data = self.get('/bootstrap', compact='true')
        if (not isinstance(data.get('token'), str) or not data['token']
                or not isinstance(data.get('agent'), dict) or not isinstance(data.get('workspaces'), list)):
            raise CLIError('unsupported_server', '该服务没有提供 Angelos 本机接口。')
        self.token = data.pop('token')
        return data

    def get(self, path, **query):
        return self.request(path + ('?' + urlencode(query) if query else ''))

    def post(self, path, payload):
        if self.token is None:
            self.bootstrap()
        return self.request(path, payload=payload)

    def request(self, path, *, payload=None, binary=False):
        if not path.startswith('/') or path.startswith('//'):
            raise CLIError('invalid_api_path')
        headers = {'Accept': 'application/octet-stream' if binary else 'application/json'}
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            headers.update({'Content-Type': 'application/json', 'X-Angelos-Token': self.token})
        request = Request(self.endpoint + '/angelos/api' + path, data=data, headers=headers)
        limit = 32 * 1024 * 1024 if binary else 16 * 1024 * 1024
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    # 旧接口可能在接收后返回整段长会话；超限不意味着提交没发生。
                    raise CLIError('submission_unknown' if payload is not None else 'response_too_large', exit_code=4)
                if binary:
                    return raw
                result = json.loads(raw)
        except HTTPError as exc:
            try:
                result = json.loads(exc.read(4096))
                reason = result.get('reason', '')
            except (ValueError, AttributeError):
                reason = ''
            # 服务端异常文本不回显：可能包含请求正文、令牌或本机绝对路径。
            code = reason if isinstance(reason, str) and reason.replace('_', '').isalnum() else f'http_{exc.code}'
            if payload is not None and (exc.code >= 500 or code == 'request_failed'):
                raise CLIError('submission_unknown', '宿主未能确认写请求结果；请按原定位查询。',
                               exit_code=4, details={'http_status': exc.code}) from None
            message = ('当前会话所选模型已不在可用目录中。请用 /models 查看，再用 /model 选择替代模型。'
                       if code == 'selected_model_unavailable' else '')
            raise CLIError(code, message, details={'http_status': exc.code}) from None
        except (URLError, TimeoutError, OSError, ValueError, HTTPException):
            code = 'submission_unknown' if payload is not None else 'connection_failed'
            raise CLIError(code, '无法确认写请求结果；请查询原任务，不要重新提交。' if payload is not None
                           else '无法读取 Angelos；请检查服务地址和运行状态。', exit_code=4) from None
        if not isinstance(result, dict) or result.get('ok') is not True:
            raise CLIError('submission_unknown' if payload is not None else 'invalid_response', exit_code=4)
        return result
