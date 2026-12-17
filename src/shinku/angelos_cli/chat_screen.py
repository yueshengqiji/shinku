"""交互终端的固定布局。整个聊天共用一次 Application，只有选择器和外部编辑器临时接管终端。"""
from collections import deque
import os

from prompt_toolkit import Application
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.data_structures import Point
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import ANSI, to_formatted_text
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import Float, FloatContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl, UIContent, UIControl
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import TextArea

from .chat_dispatch import ChatDispatch
from .prompt_input import match_slash_commands


class _Transcript(UIControl):
    def __init__(self):
        self.lines = deque(maxlen=4000)
        self.offset = 0

    def append(self, text):
        for line in text.splitlines():
            self.lines.append(to_formatted_text(ANSI(line)))
            if self.offset:
                self.offset = min(self.offset + 1, len(self.lines) - 1)

    def create_content(self, width, height):
        count = max(1, len(self.lines) - self.offset)
        row = count - 1
        fragments = self.lines[row] if self.lines else []
        return UIContent(get_line=lambda i: self.lines[i] if self.lines else [],
                         line_count=count, show_cursor=False,
                         cursor_position=Point(x=sum(len(f[1]) for f in fragments), y=row))


class _Commands(Completer):
    def get_completions(self, document, complete_event):
        prefix = document.text_before_cursor
        for command, desc in match_slash_commands(prefix, document.text):
            yield Completion(command, start_position=-len(prefix), display_meta=desc)


class ChatScreen:
    def __init__(self):
        self.pasted = False
        self.dispatch = ChatDispatch(self, _Transcript)
        self.log_window = Window(self.page.transcript, wrap_lines=True)
        self.editor = TextArea(multiline=True, height=2, prompt='你> ', completer=_Commands(),
                               complete_while_typing=True, history=InMemoryHistory(), wrap_lines=True)
        toolbar = Window(FormattedTextControl(self.toolbar_content), height=1, style='class:hint')
        panel = HSplit([self.log_window, Window(height=1, char='─', style='class:edge'), self.editor, toolbar])
        menu = Float(content=CompletionsMenu(max_height=6), xcursor=True, ycursor=True)
        self.app = Application(
            layout=Layout(FloatContainer(panel, [menu]), focused_element=self.editor),
            key_bindings=self._bindings(), full_screen=True,
            style=Style.from_dict({'edge': 'ansibrightblack', 'hint': 'ansibrightblack',
                                  'attention': 'bold #ffbf5f'}),
            color_depth=ColorDepth.DEPTH_1_BIT if os.environ.get('NO_COLOR') else None,
        )
        self.editor.buffer.on_text_changed += self._edited

    def _edited(self, buffer):
        if not buffer.text:
            self.pasted = False

    @property
    def page(self):
        return self.dispatch.page

    def toolbar_content(self):
        """固定底栏持续提示待回答；查看历史时说明怎样回到后续进度。"""
        style = 'class:attention' if (self.page.value or {}).get('question') else 'class:hint'
        text = self.page.toolbar()
        if self.page.transcript.offset:
            text = '正在查看历史 · Ctrl+End 返回最新 | ' + text
        return [(style, text)]

    def select_page(self, destination):
        # 切换发生在事件循环内，同时交换记录与草稿，保留等待加载期间新输入的文字。
        old = self.page
        if old is destination:
            self.restore_failed_input(old)
            return
        if self.editor.text:
            old.draft = self.editor.document, self.pasted
            if old.cid and old.cid == destination.cid:
                destination.draft = old.draft
        self.dispatch.page = destination
        self.log_window.content = destination.transcript
        self.log_window.vertical_scroll = 0
        self.editor.buffer.reset()
        self.restore_failed_input(destination)

    def restore_failed_input(self, page):
        failed = page.drafts.pop(page.cid, None)
        if failed:
            page.draft = failed
        if not page.draft and page.held:
            page.draft = page.held.popleft()
        if page is self.page and not self.editor.text and page.draft:
            document, self.pasted = page.draft
            page.draft = None
            if isinstance(document, str):
                document = Document(document, len(document))
            self.editor.buffer.reset(document=document)

    def _bindings(self):
        kb = KeyBindings()

        @kb.add('enter', eager=True)
        def submit(event):
            buf = self.editor.buffer
            chosen = buf.complete_state.current_completion if buf.complete_state else None
            if chosen and not buf.document.text_before_cursor.endswith(chosen.text):
                buf.apply_completion(chosen)
                return
            self._send(buf.text, pasted=self.pasted)

        @kb.add('c-s')
        def steer(event):
            if self.editor.text.strip():
                self._send(self.editor.text, steer=True, pasted=self.pasted)

        @kb.add('c-o')
        def switch(event):
            if self.editor.text:
                self.page.draft = self.editor.document, self.pasted
                self.editor.buffer.reset()
                self.pasted = False
            self.dispatch.start('/back', False, False)

        @kb.add('escape', 'enter')
        @kb.add('escape', 'c-j')
        @kb.add('c-j')
        def newline(event):
            self.editor.buffer.insert_text('\n')

        @kb.add(Keys.BracketedPaste)
        def paste(event):
            if event.data:
                self.editor.buffer.insert_text(event.data.replace('\r\n', '\n').replace('\r', '\n'))
                self.pasted = True

        @kb.add('c-c')
        def clear(event):
            self.editor.buffer.reset()
            self.pasted = False

        @kb.add('c-d')
        def quit_empty(event):
            if not self.editor.text:
                self._send('/quit')

        @kb.add('pageup')
        @kb.add('pagedown')
        def scroll(event):
            info = self.log_window.render_info
            step = max(1, info.window_height - 1) if info else 1
            offset = self.page.transcript.offset + (step if event.key_sequence[-1].key == Keys.PageUp else -step)
            self.page.transcript.offset = max(0, min(len(self.page.transcript.lines) - 1, offset))

        @kb.add('c-end')
        def latest(event):
            self.page.transcript.offset = 0
            self.log_window.vertical_scroll = 0
        return kb

    def _send(self, text, *, steer=False, pasted=False):
        # 浏览历史时保持原阅读位置；显式发送/回答表示回到对话，不能继续隐藏新输出。
        self.page.transcript.offset = 0
        self.log_window.vertical_scroll = 0
        self.editor.buffer.reset(append_to_history=text == self.editor.text)
        self.pasted = False
        self.dispatch.start(text, pasted, steer)
        self.app.invalidate()

    def run(self, conversation, timeout):
        self.page.conversation = conversation
        self.timeout = timeout
        return self.app.run(pre_run=self.dispatch.entered)
