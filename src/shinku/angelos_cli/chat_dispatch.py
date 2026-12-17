"""全屏 CLI 的会话命令调度。普通命令每页串行；导航只提交最后一次选择。"""
import asyncio
from collections import deque
from contextlib import contextmanager, suppress
from copy import copy

from prompt_toolkit.application import in_terminal

from .chat_output import collect_output
from .client import CLIError
from .display import notice, retain_modal_notices
from .live_input import LiveInput, recover_inputs
from .prompt_input import editor_message


class ChatPage:
    """一个生成器只由本页的单个消费者推进。会话尚未分配 ID 时也有独立草稿和记录。"""

    def __init__(self, transcript, live, invalidate):
        self.transcript = transcript
        self.live = live
        self.invalidate = invalidate
        self.cid = self.value = self.session = self.observer = None
        self.picker_workspace_id = None
        self.toolbar = lambda: ''
        self.selected = self.steer = self.unconfirmed = False
        self.drafts = {}
        self.draft = None
        self.queue = deque()
        self.held = deque()
        self.running = False
        self.reads = 0
        self.conversation = None

    @contextmanager
    def capture(self):
        with collect_output() as output:
            try:
                yield
            finally:
                self.transcript.append(output.getvalue())

    def render(self, write):
        with self.capture():
            write()
        self.invalidate()

    def advance(self, value, error=None):
        # 工作线程仅返回这一段输出。终端绘制、页面选择和异常呈现都由事件循环处理。
        with collect_output() as output:
            try:
                action = self.conversation.throw(error) if error else self.conversation.send(value)
            except StopIteration as done:
                return None, output.getvalue(), done.value
            return action, output.getvalue(), None


class ChatDispatch:
    def __init__(self, screen, transcript):
        self.screen = screen
        self.make_log = transcript
        self.page = ChatPage(transcript(), LiveInput(), lambda: screen.app.invalidate())
        self.pages = {}
        self.navigation = 0
        self.observing = None
        self.writers = set()
        self.closing = False

    def entered(self):
        page = self.page
        if page.cid:
            self.screen.app.create_background_task(self.recover(page, page.session, page.cid))
        self.observe()

    async def recover(self, page, session, cid):
        with collect_output() as output:
            await asyncio.to_thread(recover_inputs, session, cid)
        page.transcript.append(output.getvalue())
        self.screen.app.invalidate()

    def observe(self):
        page = self.page
        if self.observing:
            self.observing.cancel()
        if page.observer and not page.running:
            self.observing = self.screen.app.create_background_task(page.observer())

    async def pause_observation(self, page):
        if self.page is page and self.observing:
            task, self.observing = self.observing, None
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    def start(self, text, pasted, steer):
        page = self.page
        try:
            with page.capture():
                editor_message(text, pasted)
        except CLIError as exc:
            with page.capture():
                notice(str(exc), 'error')
            return
        command = '' if pasted or steer else text.partition(' ')[0]
        if command in {'/quit', '/exit'}:
            if self.writers:
                self.closing = True
                page.render(lambda: notice('正在收取已提交命令的回执，随后退出。'))
            else:
                self.screen.app.exit(result=0)
            return
        # 用户继续输入时撤销尚在等回执的退出，导航与停止同样有效。
        self.closing = False
        if command == '/cancel':
            if not page.value or not (page.value.get('active') or page.value.get('question')):
                page.render(lambda: notice('当前还没有已确认的目标轮次。', 'warn'))
                return
            with page.capture():
                future = page.live.cancel(page.session, page.value)
            self.screen.app.create_background_task(self.cancel_receipt(page, future))
            return
        if command in {'/back', '/attach', '/new', '/workspace', '/workspaces'}:
            self.navigation += 1
            candidate = self.fork(page, self.make_log())
            self.screen.app.create_background_task(self.navigate(page, candidate, text, self.navigation))
            return
        if command in {'/usage', '/history', '/sessions', '/requests'} or (
                command in {'/permissions', '/queue'} and not text.partition(' ')[2].strip()):
            reader = self.fork(page, page.transcript)
            page.reads += 1
            self.screen.app.create_background_task(self.read(page, reader, text))
            return
        # 已知轮次的写操作在按键时绑定；首条提交在途时，后续正文等待真实轮次。
        bound = None
        if page.value and (steer or (not command and page.value.get('active')) or command in {
            '/steer', '/queue', '/approve', '/deny', '/answer', '/supplement', '/resume'
        }):
            bound = self.turn_key(page.value)
        page.queue.append((text, pasted, steer, bound))
        if not page.running:
            page.running = True
            self.writers.add(page)
            self.screen.app.create_background_task(self.drain(page))
        else:
            page.render(lambda: notice('输入已在本终端等待前一条命令的回执。'))

    @staticmethod
    def turn_key(value):
        return value['turn_id'], value.get('attempt') or 1

    async def cancel_receipt(self, page, future):
        # 停止写请求可以越过普通查询，确认和错误由同一个 control_results 消费一次。
        try:
            await asyncio.shield(asyncio.wrap_future(future))
        except CLIError:
            pass
        with page.capture():
            for line in page.live.control_results(page.cid):
                notice(line)
        self.screen.app.invalidate()

    async def execute(self, page, text, pasted, *, navigation=None):
        action, output, exit_code = await asyncio.to_thread(page.advance, (text, pasted))
        page.transcript.append(output)
        while action:
            if navigation is not None and navigation != self.navigation:
                return
            if navigation is None and page is not self.page:
                # 已切走的普通命令不能抢占当前用户正在使用的终端。
                action, output, exit_code = await asyncio.to_thread(
                    page.advance, None, CLIError('terminal_detached', '已暂离此会话。'))
            else:
                function, own_loop = action
                async with in_terminal():
                    try:
                        with retain_modal_notices(page.transcript.append):
                            result = await asyncio.to_thread(function) if own_loop else function()
                    except (Exception, KeyboardInterrupt) as exc:
                        result, error = None, exc
                    else:
                        error = None
                action, output, exit_code = await asyncio.to_thread(page.advance, result, error)
            page.transcript.append(output)
        if exit_code is not None and page is self.page:
            self.screen.app.exit(result=exit_code)

    async def drain(self, page):
        try:
            await self.pause_observation(page)
            while page.queue:
                text, pasted, page.steer, bound = page.queue.popleft()
                if bound and (not page.value or bound != self.turn_key(page.value)):
                    page.held.append((text, pasted))
                    page.render(lambda: notice('目标轮次已变，输入已保留为草稿。', 'warn'))
                    self.screen.restore_failed_input(page)
                    continue
                page.unconfirmed = False
                await self.execute(page, text, pasted)
                if page.cid:
                    self.pages[page.cid] = page
                if page.unconfirmed and page.queue:
                    page.held.extend((body, literal) for body, literal, _, _ in page.queue)
                    page.queue.clear()
                    page.render(lambda: notice('前一条提交结果待核对。后续输入已转为草稿，确认后可逐条发送。', 'warn'))
                self.screen.restore_failed_input(page)
                self.screen.app.invalidate()
        finally:
            page.running = page.steer = False
            self.writers.discard(page)
            if self.closing and not self.writers:
                self.screen.app.exit(result=0)
            elif page is self.page:
                self.observe()
            self.screen.app.invalidate()

    def fork(self, origin, transcript):
        from .interactive import _conversation
        # 在接收按键时冻结会话和已知轮次；查询与导航各自使用独立生成器。
        target = copy(origin.session)
        target.client = copy(target.client)
        target.boot = {**target.boot, 'workspaces': list(target.boot['workspaces'])}
        page = ChatPage(transcript, origin.live, self.screen.app.invalidate)
        page.conversation = _conversation(target, origin.cid, self.screen.timeout, None, page,
                                          origin=(origin.value, origin.picker_workspace_id))
        next(page.conversation)
        return page

    async def read(self, origin, reader, text):
        try:
            await self.execute(reader, text, False)
        finally:
            origin.reads -= 1
            self.screen.app.invalidate()

    async def navigate(self, origin, candidate, text, ticket):
        await self.execute(candidate, text, False, navigation=ticket)
        if ticket != self.navigation:
            candidate.conversation.close()
            return
        if not candidate.selected:
            origin.transcript.lines.extend(candidate.transcript.lines)
            self.screen.restore_failed_input(origin)
            candidate.conversation.close()
        else:
            previous = origin if candidate.cid and candidate.cid == origin.cid else self.pages.get(candidate.cid)
            if previous:
                previous.transcript.lines.extend(candidate.transcript.lines)
                if previous.running or previous.reads or previous.held:
                    # 仍有已接受的命令时继续使用唯一消费者，保留其提交顺序。
                    candidate.conversation.close()
                    candidate = previous
                else:
                    candidate.draft = previous.draft
                    candidate.transcript = previous.transcript
            if origin.cid:
                self.pages[origin.cid] = origin
            if candidate.cid:
                self.pages[candidate.cid] = candidate
            self.screen.select_page(candidate)
            self.entered()
            # 页面缓存只保留少量空闲记录，仍有草稿或操作的页可以接回。
            for cid, old in tuple(self.pages.items()):
                if len(self.pages) <= 8:
                    break
                if old is not self.page and not old.running and not old.reads and not old.draft and not old.held:
                    del self.pages[cid]
        self.screen.app.invalidate()
