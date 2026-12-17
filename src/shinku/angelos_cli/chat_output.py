"""命令输出归属于调用它的聊天页。逐行客户端仍使用调用者原有的输出流。"""
from contextlib import contextmanager
from contextvars import ContextVar
from io import StringIO

_destination = ContextVar("angelos_command_output", default=None)


@contextmanager
def collect_output():
    """只捕获当前命令，工作线程不会替换整个进程的 stdout/stderr。"""
    output = StringIO()
    token = _destination.set(output)
    try:
        yield output
    finally:
        _destination.reset(token)


def write_line(*values, file=None, **kwargs):
    destination = _destination.get()
    print(*values, file=destination if destination is not None else file, **kwargs)
