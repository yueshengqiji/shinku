"""纯标准库行编辑器。这里独占终端模式、预读缓冲与光标重绘，结束时恢复终端。"""
import fcntl
import os
import re
import select
import shutil
import signal
import sys
import termios
import tty
import unicodedata


# 自管行编辑器：readline 的「不可见段」标记在本机实测同样失效（连纯 ASCII 提示符
# 退格也只会回删整行、不重画提示符），继续把光标控制交给它，提示符会在每次编辑后
# 从屏幕上消失。这里改为自己读键、自己重绘：提示符永远作为一行前缀重画，退格只动
# 正文；左右移动、Home/End、Ctrl-U/Ctrl-W、Ctrl-A/Ctrl-E、Delete 都在本模块内处理。
ESC = '\x1b'
_PENDING = []
_KEYMAP = {
    '\x7f': 'backspace', '\x08': 'backspace',
    '\x15': 'kill_before', '\x01': 'home', '\x05': 'end',
    '\x17': 'kill_word', '\x04': 'eof', '\x03': 'interrupt',
}


def _wait_readable(fd, timeout=0.2):
    """等 fd 可读；Ctrl-C 的信号会在 select 里到达，捕获后当作普通返回，不吞掉下一个字节。

    固定短超时：信号打断 select 时 Python 会先跑 handler 再抛出，这里统一吞掉，
    主循环每 0.2 秒回看一次标志，既不会忙等，也不会让 Ctrl-C 之后多读走一个字节。
    """
    try:
        return select.select([fd], [], [], timeout)[0]
    except InterruptedError:
        return []


def _eof(fd):
    """fd 是否真的结束：非阻塞读一次，有数据就先存起来，空串才是 EOF。"""
    saved = fcntl.fcntl(fd, fcntl.F_GETFL)
    try:
        fcntl.fcntl(fd, fcntl.F_SETFL, saved | os.O_NONBLOCK)
        data = os.read(fd, 1)
    except (BlockingIOError, OSError):
        data = None
    finally:
        fcntl.fcntl(fd, fcntl.F_SETFL, saved)
    if data:
        _PENDING.append(data)
        return False
    return data == b''


def _read_byte(fd):
    """读一个字节；优先消费 _eof 预读缓存，被信号打断继续读，空串表示真正 EOF。"""
    if _PENDING:
        return _PENDING.pop(0)
    while True:
        try:
            data = os.read(fd, 1)
        except InterruptedError:
            continue
        return data


def _read_key(fd):
    """读一个键；转义序列按 CSI 收齐，多字节 UTF-8 按首字节长度收齐。"""
    first = _read_byte(fd)
    if not first:
        return ''
    if first != ESC.encode():
        need = 3 if first[0] >= 0xf0 else 2 if first[0] >= 0xe0 else 1 if first[0] >= 0xc0 else 0
        if not need:
            return first.decode('utf-8', 'replace')
        rest = b''
        while len(rest) < need:
            more = _read_byte(fd)
            if not more:
                break
            rest += more
        return (first + rest).decode('utf-8', 'replace')
    seq = first
    while True:
        if not _wait_readable(fd, 0.05):
            return ''
        nxt = _read_byte(fd)
        if not nxt:
            return ''
        seq += nxt
        if 0x40 <= nxt[0] <= 0x7e and len(seq) > 1 and nxt not in b'[O':
            return seq.decode('utf-8', 'replace')


_ANSI = re.compile(r'\x1b\[[0-9;]*[A-Za-z]')


def _cells(text):
    """按终端列宽估算：CJK 与全角字符占两列，其余占一列。

    提示符带颜色转义（38;5;88m…0m），转义字节不占列；不剥离会把提示符
    算成二十来列，行数随之偏大，跨行重画就会多退或少退一行。
    """
    return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in _ANSI.sub('', text))


def _rows(prompt, body):
    """提示符+正文在终端里折成几行（0 表示仍占当前一行）。

    终端写满最后一列时是延迟换行：N 个字符占 (N-1)//宽 行，用 N//宽 会在
    刚好写满时多算一行，重画时上移过头、盖掉上一行正文。
    """
    width = max(shutil.get_terminal_size((80, 24)).columns, 1)
    total = _cells(prompt) + _cells(body)
    return max(0, (total - 1) // width) if total else 0


def _draw(prompt, body, cursor, shown):
    """重画提示符行：提示符固定在最前，正文跟在后面，光标停回插入点。

    正文超过终端宽度会折行，所以每次重画都必须先退回本次输入占用的首行：
    光标平时停在插入点（常常是折行后的末行），只发 \r 会在末行重画，正文
    再折一次行，整段输入就被重复打印一行；按键越多重复越多。shown 记录上
    一次画完占用的额外行数，退回首行后用 ESC[J 清掉自己占过的区域，避免
    正文变短时留下残影。
    """
    end_row = _rows(prompt, body)
    cur_row = _rows(prompt, body[:cursor])
    out = ''
    if shown[0]:
        out += ESC + '[%dA' % shown[0]
    out += '\r' + ESC + '[J'
    out += prompt + body
    if end_row > cur_row:
        out += ESC + '[%dA' % (end_row - cur_row)
    back = _cells(body) - _cells(body[:cursor])
    if back:
        out += ESC + '[%dD' % back
    shown[0] = end_row
    sys.stdout.write(out)
    sys.stdout.flush()


def _insert(body, cursor, chunk):
    """插入文本，保持插入点；超出单行容量时不再接收，避免提示符行折行错乱。"""
    if len(body) + len(chunk) > 4096:
        return body, cursor
    return body[:cursor] + chunk + body[cursor:], cursor + len(chunk)


def _edit_line(prompt):
    """自己实现的一行读取；返回 (正文, 结束原因)，不依赖 readline 的重绘。"""
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    old_sigint = signal.getsignal(signal.SIGINT)
    ctrl_c = [False]
    body, cursor = '', 0
    # 上一次画完占用的额外行数：跨行输入时重画要先退回这么多行才回到首行。
    shown = [0]
    try:
        # 使用 TCSADRAIN 而非默认 TCSAFLUSH，避免进入 cbreak 时刷丢已缓冲的预输入或 PTY 粘贴字节
        tty.setcbreak(fd, termios.TCSADRAIN)
        # 输入期间 Ctrl-C 只表示「清空这一行」，由本函数按键处理，不交给默认信号处理器
        # 置位后只置标志，等按下「清空」这一行时再恢复默认，避免打断读写
        signal.signal(signal.SIGINT, lambda signum, frame: ctrl_c.__setitem__(0, True))
        sys.stdout.write(prompt)
        sys.stdout.flush()
        while True:
            if ctrl_c[0]:
                ctrl_c[0] = False
                body, cursor = '', 0
                _draw(prompt, body, cursor, shown)
            if not _wait_readable(fd):
                # 空闲超时只是给信号 handler 一个回主循环的机会，不是输入结束
                if _eof(fd):
                    sys.stdout.write('\n')
                    return body, 'eof'
                continue
            key = _read_key(fd)
            if not key:
                if _eof(fd):
                    sys.stdout.write('\n')
                    return body, 'eof'
                continue
            if key in ('\r', '\n'):
                # 光标停在折行中间时直接换行，后续输出会插进正文中间；
                # 先重画一次把光标放到末尾，再换行。
                if cursor != len(body):
                    _draw(prompt, body, len(body), shown)
                sys.stdout.write('\n')
                return body, 'line'
            if key in _KEYMAP:
                action = _KEYMAP[key]
                if action == 'interrupt':
                    if cursor != len(body):
                        _draw(prompt, body, len(body), shown)
                    sys.stdout.write('\n')
                    return '', 'interrupt'
                if action == 'eof':
                    if not body:
                        sys.stdout.write('\n')
                        return '', 'eof'
                    continue
                if action == 'backspace' and cursor:
                    body = body[:cursor - 1] + body[cursor:]
                    cursor -= 1
                elif action == 'kill_before':
                    body, cursor = body[cursor:], 0
                elif action == 'home':
                    cursor = 0
                elif action == 'end':
                    cursor = len(body)
                elif action == 'kill_word':
                    cut = cursor
                    while cut and body[cut - 1] == ' ':
                        cut -= 1
                    while cut and body[cut - 1] != ' ':
                        cut -= 1
                    body = body[:cut] + body[cursor:]
                    cursor = cut
                _draw(prompt, body, cursor, shown)
                continue
            if key.startswith(ESC):
                if key in ('\x1b[D', '\x1bOD') and cursor:
                    cursor -= 1
                elif key in ('\x1b[C', '\x1bOC') and cursor < len(body):
                    cursor += 1
                elif key in ('\x1b[H', '\x1bOH', '\x1b[1~'):
                    cursor = 0
                elif key in ('\x1b[F', '\x1bOF', '\x1b[4~'):
                    cursor = len(body)
                elif key == '\x1b[3~' and cursor < len(body):
                    body = body[:cursor] + body[cursor + 1:]
                _draw(prompt, body, cursor, shown)
                continue
            body, cursor = _insert(body, cursor, key)
            _draw(prompt, body, cursor, shown)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        signal.signal(signal.SIGINT, old_sigint)


def prompt_line(text):
    """显示提示符并读入一行；提示符是固定前缀，永远不被退格或清行删掉。

    行编辑在本模块完成：提示符与正文分开保存，每次改动只重画正文段，退格退不到
    提示符上，Ctrl-U 只清正文、提示符仍在。输入不是 tty 或提示符为空时退回先写
    stdout 再读入，行为与旧实现一致。
    """
    if not text or not sys.stdin.isatty():
        sys.stdout.write(text)
        sys.stdout.flush()
        return input('')
    while True:
        body, reason = _edit_line(text)
        if reason == 'interrupt':
            # 输入中 Ctrl-C 只清空这一行，回到提示符，不抛出、不留 traceback
            continue
        if reason == 'eof':
            raise EOFError
        return body
