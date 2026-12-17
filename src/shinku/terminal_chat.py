"""真红的本机终端客户端。画面与草稿由前端持有，会话和记忆由真红宿主持有。"""

from __future__ import annotations

import asyncio
import os
import re
import sqlite3
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import sys
import time
import uuid
import unicodedata
from urllib.parse import urlsplit

import httpx
from PIL import Image
from prompt_toolkit.application import Application
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import Dimension, FormattedTextControl, HSplit, Layout, Window
from prompt_toolkit.output import ColorDepth, create_output
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea

from .expression_state import (
    TERMINAL_EXPRESSION_LABELS,
    resolve_terminal_expression,
)
from .terminal_portrait import portrait_frames, portrait_pose


_PORTRAIT_NAME = Path('.local/share/shinku/portrait.png')
_MAX_INPUT = 12000
_ACCENT = '#C57A93'
_STYLE = Style.from_dict({
    '': 'bg:#171823 #F1E9DF',
    'name': 'bold #F1E9DF',
    'accent': _ACCENT,
    'muted': '#ABA6B5',
    'divider': '#575063',
    'speaker-shinku': 'bold #D6A0AD',
    'speaker-user': 'bold #A8BEE4',
    'error': '#FF817D',
    'entry': 'bg:#242533 #F1E9DF',
})
# 端侧能力降级表（顶栏中文情绪提示），补齐 annoyed / helpless / blank，与统一表现协议对齐。
_EXPRESSIONS = dict(TERMINAL_EXPRESSION_LABELS)


class ChatError(RuntimeError):
    """面向终端的受控错误，避免把响应原文当作状态或错误信息。"""


def local_endpoint(value: str) -> str:
    """聊天正文只交给本机真红。规范化地址后，HTTP 层也关闭系统代理与重定向。"""
    try:
        url = urlsplit(value)
        port = 80 if url.port is None else url.port
    except ValueError:
        raise ChatError('聊天地址格式无效。') from None
    if (url.scheme != 'http' or url.hostname not in {'127.0.0.1', 'localhost', '::1'}
            or url.username is not None or url.password is not None or not 1 <= port <= 65535
            or url.path not in {'', '/'} or url.query or url.fragment):
        raise ChatError('请使用真红的本机 HTTP 地址，例如 http://127.0.0.1:9998。')
    host = '[::1]' if url.hostname == '::1' else '127.0.0.1'
    return f'http://{host}:{port}'


@dataclass(frozen=True)
class ChatReply:
    text: str
    expression: str
    failed: bool
    reason: str = ''
    presentation: dict | None = None
    terminal_action: dict | None = None
    branch_handles: dict | None = None


class PetChatClient:
    """复用桌面聊天入口。一次提交对应一次 POST，断线后由用户决定下一条消息。"""

    def __init__(self, http: httpx.AsyncClient, session: str):
        self.http = http
        self.conversation_id = 'terminal:' + session
        self.turn_protocol = False
        self.branches = None
        self.workbench_scope = ''

    async def _request(self, method, path, **options):
        try:
            response = await self.http.request(method, '/api/pet/' + path, **options)
        except httpx.TimeoutException:
            if method == 'POST':
                raise ChatError('等待回复超时，暂时无法确认这条消息的处理结果。') from None
            raise ChatError('连接真红超时。') from None
        except httpx.RequestError:
            raise ChatError('连接中断，请检查真红后端。') from None
        try:
            data = response.json()
        except ValueError:
            raise ChatError('本机服务没有返回有效的聊天响应。') from None
        if not isinstance(data, dict):
            raise ChatError('本机服务没有返回有效的聊天响应。')
        if not response.is_success or data.get('ok') is not True:
            if data.get('reason') == 'invalid_attachment':
                raise ChatError('附件未发送：' + terminal_text(str(data.get('detail', '附件无效'))))
            if data.get('reason') == 'terminal_duplicate':
                raise ChatError('这次发送后台已接收，可用 /history 查看已送达的回复。')
            if data.get('reason') == 'worker_finished_without_reply':
                raise ChatError('后台任务结束时没有取得回复，状态为 ' + terminal_text(str(data.get('worker_status') or '未知')))
            if data.get('reason') == 'desktop_owner_identity_ambiguous':
                raise ChatError('真红后端无法确定本地会话使用的主人账号。')
            reason = data.get('reason')
            code = terminal_text(reason)[:100] if isinstance(reason, str) else ''
            raise ChatError('真红暂时无法处理这条消息。' + (' ' + code if code else ''))
        return data

    async def ready(self) -> bool:
        status = await self._request('GET', 'status', timeout=4.0)
        self.turn_protocol = status.get('terminal_turn_protocol') == 1
        self.branches = None
        self.workbench_scope = ''
        if self.turn_protocol and status.get('terminal_workbench_protocol') == 1:
            from .terminal_branches import Branches
            from .angelos_cli.client import CLIError
            try:
                data = await self._request('GET', 'workbench-scope', params={'session': self.conversation_id[9:]}, timeout=4)
                scope = data.get('scope')
                if isinstance(scope, str) and re.fullmatch(r'desktop:[0-9a-f]{32}', scope):
                    self.branches = Branches(str(self.http.base_url) + scope,
                        endpoint=os.environ.get('ANGELOS_URL', 'http://127.0.0.1:8770'))
                    self.workbench_scope = scope
            except (ChatError, CLIError, OSError, sqlite3.Error):
                self.branches = None
        return status.get('agent_ready') is True

    async def history(self, before=None):
        params = {'session': self.conversation_id.removeprefix('terminal:')}
        if before is not None:
            params['before'] = before
        data = await self._request('GET', 'history', params=params, timeout=5.0)
        entries, cursor = data.get('items'), data.get('before')
        try:
            if (not isinstance(entries, list) or len(entries) > 20 or 'before' not in data
                    or cursor is not None and (type(cursor) is not int or cursor <= 0
                                              or before is not None and cursor >= before or not entries)):
                raise ValueError
            messages = []
            for entry in entries:
                role = {'assistant': 'shinku', 'user': 'user'}[entry['role']]
                stamp = datetime.fromtimestamp(entry['created_at']).strftime('%Y-%m-%d %H:%M')
                messages.append((role, terminal_text(entry['content']), stamp))
        except (KeyError, TypeError, ValueError, OverflowError, OSError, AttributeError):
            raise ChatError('历史响应无法读取。') from None
        return messages, cursor

    async def progress(self, request_id):
        data = await self._request('GET', f'turn/{request_id}/progress', timeout=3,
                                   params={'session': self.conversation_id[9:]})
        return data.get('label') if isinstance(data.get('label'), str) else ''

    async def send(self, text: str, *, request_id=None, attachments=()) -> ChatReply:
        body = {'text': text, 'conversation_id': self.conversation_id}
        handles = {}
        if self.branches is not None and not attachments:
            body.update(workbench=self.branches.catalogue(handles=handles), workbench_scope=self.workbench_scope)
        if attachments and not self.turn_protocol:
            raise ChatError('当前后端尚未提供终端附件接口。')
        if self.turn_protocol:
            if attachments:
                body['attachments'] = [item.wire() for item in attachments]
            data = await self._request('POST', 'turn', json=body, headers={'X-Shinku-Turn': request_id or uuid.uuid4().hex},
                                       timeout=httpx.Timeout(None, connect=4, write=30, pool=4))
        else:
            data = await self._request('POST', 'chat', json=body)
        action = data.get('terminal_action')
        if action is not None:
            from .terminal_branch_protocol import checked_action
            if 'workbench' not in body or not request_id or data.get('request_id') != request_id:
                raise ChatError('无法核对工作台操作所属的请求。')
            try:
                checked_action(action, body['workbench'], text)
            except ValueError as exc:
                raise ChatError('工作台操作与本次请求不匹配。') from exc
        reply = data.get('reply')
        if not isinstance(reply, str) or not reply.strip():
            raise ChatError('真红没有返回可显示的回复。')
        # 优先消费后端统一表现指令 presentation，旧版后端响应自动兼容顶层 expression。
        presentation = data.get('presentation') if isinstance(data.get('presentation'), dict) else None
        canonical, _, _ = resolve_terminal_expression(data)
        raw_expression = data.get('expression')
        expression = canonical or (raw_expression if isinstance(raw_expression, str) else '')
        reason = data.get('reason')
        return ChatReply(reply, expression,
                         data.get('agent_status') in ('failed', 'blocked', 'canceled', 'rejected'),
                         terminal_text(reason)[:100] if isinstance(reason, str) else '',
                         presentation=presentation, terminal_action=action, branch_handles=handles)


def terminal_text(text: str) -> str:
    # 模型正文和会话名作为文字绘制，不能携带移动光标等终端控制码。
    text = text.replace('\r\n', '\n').replace('\r', '\n').replace('\t', '    ')
    return ''.join(char for char in text if char == '\n' or unicodedata.category(char) != 'Cc')


def wrap_cells(text: str, width: int):
    """按终端列宽换行，中文占两列，组合音标留在前面的字形上。"""
    row, used = [], 0
    for char in text:
        if char == '\n':
            yield ''.join(row)
            row, used = [], 0
            continue
        columns = get_cwidth(char)
        if columns > width:
            char, columns = '?', 1
        if used + columns > width:
            yield ''.join(row)
            row, used = [], 0
        row.append(char)
        used += columns
    yield ''.join(row)


def load_portrait(path: Path | None) -> Image.Image | None:
    source = path if path is not None else Path.home() / _PORTRAIT_NAME
    try:
        with Image.open(source) as portrait:
            if portrait.width * portrait.height > 4_000_000:
                raise ChatError('头像图片过大。')
            return portrait.convert('RGBA')
    except (OSError, Image.DecompressionBombError):
        if path is not None:
            raise ChatError('无法读取指定的头像图片。') from None
        return None


def _portrait_colours(source: Image.Image, columns: int, max_rows: int):
    """透明像素沿用终端底色，两个原图像素行合并为一行半格字符。"""
    columns = min(columns, max(1, round(max_rows * 2 * source.width / source.height)))
    rows = min(max_rows, max(1, round(columns * source.height / source.width / 2)))
    scaled = source.resize((columns, rows * 2), Image.Resampling.NEAREST)
    pixels = scaled.load()

    def colour(col, row):
        red, green, blue, alpha = pixels[col, row]
        return f'#{red:02x}{green:02x}{blue:02x}' if alpha >= 128 else ''

    result = []
    for row in range(rows):
        cells = []
        for col in range(columns):
            upper, lower = colour(col, row * 2), colour(col, row * 2 + 1)
            if upper == lower:
                cell = (f'fg:{upper}', '█') if upper else ('', ' ')
            elif upper:
                cell = (f'fg:{upper}' + (f' bg:{lower}' if lower else ''), '▀')
            else:
                cell = (f'fg:{lower}', '▄')
            cells.append(cell)
        result.append(cells)
    return result


@lru_cache(maxsize=4)
def _transcript_lines(messages, width):
    indent = '  ' if width >= 10 else ''
    lines = []
    for speaker, text, *stamp in messages:
        label, style = {'shinku': ('真红', 'class:speaker-shinku'),
                        'branch': ('Angelos', 'class:accent'), 'user': ('你', 'class:speaker-user'), 'error': ('连接', 'class:error')}[speaker]
        lines.append((style, indent + label + ('  ' + stamp[0] if stamp else '')))
        lines.extend(('', indent + line) for line in wrap_cells(text, max(1, width - len(indent))))
        lines.append(('', ''))
    return lines


@dataclass
class HistoryView:
    """每次进入独立持有翻页状态；Esc 后迟到的请求不能覆盖新的画面。"""
    messages: tuple = ()
    end: int | None = None
    before: int | None = None
    loading: bool = False
    error: bool = False
    new_reply: bool = False


class TerminalChat:
    """全屏布局的三个区域独立绘制。网络协程只更新状态，历史滚动只改变中间窗口。"""

    def __init__(self, client, session, portrait, *, input=None, output=None):
        self.client, self.session, self.portrait = client, terminal_text(session), portrait
        self.portrait_frames = portrait_frames(portrait)
        self.opened_at = time.monotonic()
        self.replied_at: float | None = None
        self.output = output or create_output()
        self.messages = deque(maxlen=100)
        self.view_end: int | None = None
        self.history_view: HistoryView | None = None
        self.attachments = []
        self.attachment_busy = False
        self.progress_label = ''
        self.state, self.expression, self.expression_tag = '正在连接', '', ''
        self.sent_at: float | None = None
        self.entry = TextArea(prompt=FormattedText([('class:accent', ' › ')]), height=2,
                              multiline=True, wrap_lines=True, style='class:entry')
        self.app = Application(
            layout=Layout(HSplit([
                self._window(self.header, self.header_height),
                self._window(self.divider, self.divider_height),
                self._window(self.transcript),
                self._window(self.divider, self.divider_height),
                self._window(self.attachment_preview, self.attachment_height),
                self.entry,
                self._window(self.footer, self.footer_height),
            ]), focused_element=self.entry),
            key_bindings=self.bindings(), style=_STYLE, full_screen=True,
            color_depth=ColorDepth.TRUE_COLOR, input=input, output=self.output,
            refresh_interval=0.7,
        )

    @staticmethod
    def _window(control, height=None):
        return Window(FormattedTextControl(control), always_hide_cursor=True, wrap_lines=False,
                      height=(lambda: Dimension.exact(height())) if height else None)

    def _size(self):
        return self.output.get_size()

    @lru_cache(maxsize=20)
    def _avatar(self, columns, max_rows, pose):
        return _portrait_colours(self.portrait_frames.get(pose, self.portrait), columns, max_rows)

    def _portrait_pose(self):
        # 回复已在协议边界归一化，所有端侧姿势共用同一套接收、停留和眨眼时钟。
        return portrait_pose(time.monotonic(), opened_at=self.opened_at, sent_at=self.sent_at,
                             replied_at=self.replied_at, expression=self.expression_tag)

    def avatar(self):
        size = self._size()
        if self.portrait is None or size.rows < 13 or size.columns < 25:
            return []
        columns = 18 if size.columns >= 55 else 10
        pose = self._portrait_pose() if self.portrait_frames else 'still'
        return self._avatar(columns, min(10, max(3, size.rows - 10)), pose)

    def header_height(self):
        avatar = self.avatar()
        return len(avatar) + 2 if avatar else 2

    def divider_height(self):
        return int(self._size().rows >= 9)

    def footer_height(self):
        return int(self._size().rows >= 11)

    def body_height(self):
        return max(1, self._size().rows - self.header_height() - 2 * self.divider_height() - 2
                   - self.footer_height() - self.attachment_height())

    def attachment_height(self):
        return 0 if self.history_view else len(self.attachments) + int(self.attachment_busy)

    def attachment_preview(self):
        lines = [f'  [{index}] {item.label}' for index, item in enumerate(self.attachments, 1)]
        if self.attachment_busy:
            lines.append('  正在读取附件…')
        return FormattedText([('class:accent', '\n'.join(lines))])

    async def add_attachment(self, path=None):
        from .desktop_attachments import MAX_FILES
        from .terminal_attachments import clipboard_images, open_file
        try:
            if path is None:
                items = await asyncio.to_thread(clipboard_images, slots=MAX_FILES - len(self.attachments))
                self.attachments.extend(items)
            else:
                self.attachments.append(await asyncio.to_thread(open_file, path))
        except (ValueError, OSError, RuntimeError) as exc:
            self.messages.append(('error', '添加附件失败：' + terminal_text(str(exc))))
        finally:
            self.attachment_busy = False
            self.app.invalidate()

    def choose_attachment(self, path=None):
        from .desktop_attachments import MAX_FILES
        if self.attachment_busy:
            return
        if not self.client.turn_protocol:
            self.messages.append(('error', '终端附件接口尚未就绪，请先检查后端版本。'))
        elif len(self.attachments) >= MAX_FILES:
            self.messages.append(('error', f'每条消息最多 {MAX_FILES} 份附件，用 /detach 编号 移除。'))
        else:
            self.attachment_busy = True
            self.app.create_background_task(self.add_attachment(path))

    def header(self):
        avatar = self.avatar()
        status = self.state if self.sent_at is None else f'{self.progress_label}  {int(time.monotonic() - self.sent_at)} 秒'
        details = [
            ('class:name', '真红'),
            ('class:error' if self.state == '未连接' else 'class:accent', '● ' + status),
            ('class:muted', '会话  ' + self.session),
        ]
        if self.expression and self.sent_at is None and len(avatar) >= 4:
            details.append(('class:muted', self.expression))
        fragments = FormattedText()
        if not avatar:
            fragments.extend([('class:name', '  真红'), ('class:accent', '  ' + status)])
            if self._size().rows >= 8:
                fragments.append(('class:muted', '\n  会话  ' + self.session))
            return fragments
        fragments.append(('', '\n'))
        start = max(0, (len(avatar) - len(details)) // 2)
        for index, cells in enumerate(avatar):
            fragments.extend([('', '  '), *cells, ('', '   ')])
            if start <= index < start + len(details):
                fragments.append(details[index - start])
            if index < len(avatar) - 1:
                fragments.append(('', '\n'))
        return fragments

    def divider(self):
        return FormattedText([('class:divider', '─' * self._size().columns)])

    def footer(self):
        if self.history_view is not None:
            view = self.history_view
            note = ('历史暂时读不到 · PgUp 重试' if view.error else
                    '正在读取…' if view.loading else 'PgUp/PgDn 翻页')
            title = '历史 · 有新回复' if view.new_reply else '历史'
            return FormattedText([('class:muted', '  ' + title + ' · Esc 返回 · ' + note)])
        scrolling = '  ·  正在回看' if self.view_end is not None else ''
        controls = '  Enter 发送 · /tasks 分支 · /angelos 工作台 · /attach 文件 · F3 贴图 · /history 历史 · ^Q 退出'
        if self._size().columns < 50:
            controls = '  回车发送 · /history 历史 · ^Q 退出'
        return FormattedText([('class:muted', controls + scrolling)])

    def transcript(self):
        view = self.history_view
        if view is not None and not view.messages:
            message = ('历史暂时读不到 · PgUp 重试' if view.error else '正在读取历史…'
                       if view.loading else '没有可回看的历史')
            return FormattedText([('class:muted', message)])
        lines = _transcript_lines(tuple(self.messages) if view is None else view.messages, self._size().columns)
        position = self.view_end if view is None else view.end
        end = len(lines) if position is None else min(position, len(lines))
        visible = lines[max(0, end - self.body_height()):end]
        return FormattedText([(style, text + ('\n' if i + 1 < len(visible) else ''))
                              for i, (style, text) in enumerate(visible)])

    def scroll(self, direction):
        view = self.history_view
        if view is not None:
            if not view.messages:
                if direction < 0 and view.error:
                    self.request_history(view)
                return
            length = len(_transcript_lines(view.messages, self._size().columns))
            end = length if view.end is None else view.end
            if direction < 0 and (view.error or end <= self.body_height() and view.before is not None):
                self.request_history(view)
            else:
                view.end = min(length, max(self.body_height(), end + direction * max(1, self.body_height() - 1)))
            return
        length = len(_transcript_lines(tuple(self.messages), self._size().columns))
        end = length if self.view_end is None else self.view_end
        page = max(1, self.body_height() - 1)
        end = max(self.body_height(), min(length, end + direction * page))
        self.view_end = end if end < length else None

    def request_history(self, view):
        if not view.loading:
            view.loading, view.error = True, False
            self.app.create_background_task(self.load_history(view))

    async def load_history(self, view):
        try:
            page, cursor = await self.client.history(view.before)
            if self.history_view is not view:
                return
            if view.before is not None:
                width, height = self._size().columns, self.body_height()
                end = view.end if view.end is not None else len(_transcript_lines(view.messages, width))
                added = len(_transcript_lines(tuple(page), width))
                # 等待上一页时用户可能已向下翻；仅在原页顶继续向上翻动。
                view.end = added + end
                if end <= height:
                    view.end = max(height, view.end - max(1, height - 1))
            view.messages = tuple(page) + view.messages
            view.before = cursor
        except ChatError:
            view.error = True
        finally:
            view.loading = False
            self.app.invalidate()

    def bindings(self):
        keys = KeyBindings()

        @keys.add('enter', eager=True)
        def send(event):
            text = self.entry.text.strip()
            if self.history_view is not None:
                return
            if text == '/tasks' or text == '/angelos' or text.startswith('/angelos '):
                if self.sent_at is not None:
                    return
                self.entry.text = ''
                self.sent_at = time.monotonic()
                self.app.create_background_task(self.branch_command(text))
                return
            if text == '/history':
                self.entry.text = ''
                self.history_view = HistoryView()
                self.request_history(self.history_view)
                return
            if text == '/attach' or text.startswith('/attach '):
                path = text[7:].strip()
                if path:
                    self.entry.text = ''
                    self.choose_attachment(path)
                else:
                    self.state = '用 /attach 文件路径 添加附件'
                return
            if text == '/detach' or text.startswith('/detach '):
                value = text[7:].strip()
                if value in {str(i) for i in range(1, len(self.attachments) + 1)}:
                    self.attachments.pop(int(value) - 1)
                    self.entry.text = ''
                else:
                    self.state = '用 /detach 编号 移除附件'
                return
            if (not text and not self.attachments) or self.sent_at is not None or self.attachment_busy:
                return
            if len(text) > _MAX_INPUT:
                self.state = '消息超过 12000 字'
                return
            self.entry.text = ''
            self.view_end = None
            attachments, self.attachments = tuple(self.attachments), []
            displayed = '\n'.join(filter(None, [text, *(f'〔附件 · {item.name}〕' for item in attachments)]))
            self.messages.append(('user', terminal_text(displayed)))
            self.sent_at = time.monotonic()
            self.progress_label = '等待后端回复'
            self.replied_at = None
            event.app.create_background_task(self.reply(text, attachments))

        @keys.add('f3', filter=Condition(lambda: self.history_view is None))
        def paste_image(_event):
            self.choose_attachment()

        @keys.add('pageup')
        def back(_event):
            self.scroll(-1)

        @keys.add('pagedown')
        def forward(_event):
            self.scroll(1)

        @keys.add('escape', filter=Condition(lambda: self.history_view is not None))
        def leave_history(_event):
            self.history_view = None

        @keys.add('c-q')
        def quit_chat(event):
            event.app.exit(result=0)

        @keys.add('c-c')
        def interrupt(event):
            event.app.exit(result=130)

        return keys

    async def connect(self):
        try:
            state = '等你说话' if await self.client.ready() else '宿主未就绪'
        except ChatError:
            state = '未连接'
        if self.state == '正在连接' and self.sent_at is None:
            self.state = state
            self.app.invalidate()

    async def workbench_view(self, target=None):
        """暂停当前全屏绘制，把同一个 TTY 交给 Angelos；返回后聊天对象和草稿仍在。"""
        from prompt_toolkit.application import in_terminal
        tree = getattr(self.client, 'branches', None)
        if not tree:
            raise ChatError('当前真红终端尚未连接到工作台分支接口。')
        command = [sys.executable, '-m', 'shinku.angelos_cli', '--endpoint', tree.endpoint, 'chat']
        if target:
            branch = tree.row(target)
            command.extend(['--session', branch['cid']])
            if branch['tid']:
                command.extend(['--turn', branch['tid']])
        async with in_terminal():
            from . import angelos_cli
            package_root = str(Path(angelos_cli.__file__).resolve().parents[2])
            pythonpath = os.pathsep.join(filter(None, (package_root, os.environ.get('PYTHONPATH'))))
            proc = await asyncio.create_subprocess_exec(*command,
                env={**os.environ, 'PYTHONPATH': pythonpath, 'PYTHONSAFEPATH': '1', 'SHINKU_PARENT_TERMINAL': '1'})
            code = await proc.wait()
        if code not in (0, 130):
            raise ChatError(f'工作台已返回，退出码 {code}。')

    async def branch_command(self, command):
        from .angelos_cli.client import CLIError
        try:
            if command == '/tasks':
                tree = getattr(self.client, 'branches', None)
                if not tree:
                    raise ChatError('当前真红终端尚未连接到工作台分支接口。')
                rows = await asyncio.to_thread(tree.report)
                self.show_branches(rows or ['当前对话还没有工作台分支。'])
            else:
                await self.workbench_view(command.removeprefix('/angelos').strip().lstrip('#') or None)
        except (ChatError, CLIError, OSError, sqlite3.Error) as exc:
            self.show_branches([str(exc)])
        finally:
            self.sent_at = None
            self.app.invalidate()

    def show_branches(self, rows):
        for line in rows:
            self.messages.append(('branch', terminal_text(line)))
        if rows and self.history_view is not None:
            self.history_view.new_reply = True
        self.app.invalidate()

    async def watch_branches(self):
        """离开视图不会停止宿主。只读跟踪变化，关闭终端后由下次启动接回。"""
        from .angelos_cli.client import CLIError
        first = True
        last_full = 0.0
        while True:
            tree = getattr(self.client, 'branches', None)
            if tree:
                try:
                    refresh = time.monotonic() - last_full >= 60
                    rows = await asyncio.to_thread(tree.report, changes=not first, refresh_finished=refresh)
                    if refresh:
                        last_full = time.monotonic()
                    self.show_branches(rows)
                    first = False
                except (CLIError, sqlite3.Error, OSError):
                    pass
            await asyncio.sleep(4)

    async def follow_progress(self, request_id):
        while True:
            await asyncio.sleep(1)
            try:
                label = await self.client.progress(request_id)
            except ChatError:
                continue
            if label:
                self.progress_label = terminal_text(label)
                self.app.invalidate()

    async def reply(self, text, attachments=()):
        from .angelos_cli.client import CLIError
        request_id = uuid.uuid4().hex
        poll = asyncio.create_task(self.follow_progress(request_id)) if self.client.turn_protocol else None
        try:
            reply = await self.client.send(text, request_id=request_id, attachments=attachments)
            if reply.terminal_action is None:
                self.messages.append(('shinku', terminal_text(reply.text)))
            elif reply.terminal_action['operation'] == 'open':
                await self.workbench_view(reply.terminal_action['target'])
            else:
                rows = await asyncio.to_thread(self.client.branches.execute, reply.terminal_action, text, request_id,
                                               handles=reply.branch_handles)
                self.show_branches(rows)
            if self.history_view is not None:
                self.history_view.new_reply = True
            canonical, label, _ = resolve_terminal_expression(
                {'presentation': reply.presentation, 'expression': reply.expression}
            )
            self.expression_tag = canonical
            self.expression = label
            self.state = ('回复中断 · ' + (reply.reason or '原因未提供')) if reply.failed else '等你说话'
            self.replied_at = time.monotonic() if canonical or not reply.failed else None
        except (ChatError, CLIError, OSError, ValueError, sqlite3.Error) as exc:
            self.messages.append(('error', terminal_text(str(exc))))
            self.expression_tag = ''
            self.expression = ''
            self.replied_at = None
            self.state = '连接或回复中断'
        finally:
            if poll is not None:
                poll.cancel()
                await asyncio.gather(poll, return_exceptions=True)
            self.sent_at = None
            self.app.invalidate()

    async def _animate_portrait(self):
        # 仅换帧时请求差分重绘。任务由全屏应用持有，退出时随应用取消。
        previous = self._portrait_pose()
        while True:
            await asyncio.sleep(.08)
            pose = self._portrait_pose()
            if pose != previous:
                previous = pose
                self.app.invalidate()

    async def run(self):
        def start():
            self.app.create_background_task(self.connect())
            self.app.create_background_task(self.watch_branches())
            if self.portrait_frames:
                self.app.create_background_task(self._animate_portrait())

        return await self.app.run_async(pre_run=start)


def run_chat(endpoint, session, portrait=None) -> int:
    try:
        address = local_endpoint(endpoint)
        session = session.strip()
        if not session or len(session) > 128 or terminal_text(session) != session or '\n' in session:
            raise ChatError('请输入 1 至 128 个字符的会话名。')
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise ChatError('真红聊天需要在终端里打开。')
        avatar = load_portrait(Path(portrait).expanduser() if portrait else None)

        async def chat():
            async with httpx.AsyncClient(base_url=address, trust_env=False, follow_redirects=False,
                                         timeout=httpx.Timeout(300.0, connect=4.0)) as http:
                return await TerminalChat(PetChatClient(http, session), session, avatar).run()

        return asyncio.run(chat())
    except ChatError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
