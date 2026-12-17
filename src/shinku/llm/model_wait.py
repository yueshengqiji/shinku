"""决策发送前的本机入口探测和可持久化的等待记录。探测不带凭据、不发推理。"""
import errno
import ipaddress
import socket
import time
from urllib.parse import urlsplit

from .native_messages import NativeProtocolError


class ModelWait(NativeProtocolError):
    def __init__(self, record):
        super().__init__('model_wait')
        self.record = record


def local_endpoint(client):
    """只主动探测明确绑定的本机代理；远端/代理隧道不能由本机端口状态推断。"""
    try:
        url = urlsplit(str(getattr(client, 'base_url', '')))
        host = url.hostname
        if url.scheme not in {'http', 'https'} or not host:
            return None
        if host != 'localhost' and not ipaddress.ip_address(host).is_loopback:
            return None
        port = url.port
        if port == 0:
            return None
        return [host, port if port is not None else (443 if url.scheme == 'https' else 80)]
    except ValueError:
        # 未知域名或无效配置沿用原调用分类，不能因此永久等待某个端口。
        return None


def reachable(endpoint):
    try:
        with socket.create_connection(tuple(endpoint), timeout=.5):
            return True
    except OSError as exc:
        # 超时可能是拥塞；只有明确不能建连时才绕过推理请求次数。
        return exc.errno not in {errno.ECONNREFUSED, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN}


def parked(session, kind, delay, endpoint=None):
    now = time.time()
    return ModelWait(dict(kind=kind, since=now, due=now + delay, endpoint=endpoint,
                          used=session.used, maximum=session.policy.max_attempts,
                          empty_count=session.empty_retry_count, reason=session.last_failure,
                          model=session.model, failures=list(session.failures)))
