"""用合成媒体和本机协议验证终端显示、异步交互和提交次数。"""

import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
import json

import httpx
import pytest

pytest.importorskip('prompt_toolkit')
pytest.importorskip('PIL')

from PIL import Image
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from shinku.cli import main
from shinku.expression_state import CANONICAL_EXPRESSIONS
from shinku.terminal_chat import (
    ChatError, PetChatClient, TerminalChat, load_portrait, local_endpoint, terminal_text, wrap_cells,
)
from shinku.terminal_portrait import portrait_frames, portrait_pose


@pytest.mark.parametrize('address', ['http://example.org', 'http://127.0.0.1:0',
                                     'http://127.0.0.1/other', 'http://user@localhost:9998',
                                     'http://localhost:9998/?next=https://example.org'])
def test_rejects_addresses_outside_loopback_chat_contract(address):
    with pytest.raises(ChatError):
        local_endpoint(address)


def test_chat_subcommand_passes_configuration_to_terminal(monkeypatch):
    seen = []
    monkeypatch.setattr('shinku.cli.load_project_env', lambda: None)
    monkeypatch.setenv('SHINKU_BACKEND_PORT', '17771')
    monkeypatch.setattr('shinku.terminal_chat.run_chat', lambda *args: seen.append(args) or 0)
    assert main(['chat', '--session', '周末', '--portrait', 'pixel.png']) == 0
    assert seen == [('http://127.0.0.1:17771', '周末', 'pixel.png')]


def test_model_text_is_plain_and_chinese_wraps_by_columns():
    assert list(wrap_cells(terminal_text('你好吗\r\n今天\x1b'), 4)) == ['你好', '吗', '今天']


def test_chat_client_does_not_resend_an_uncertain_message():
    requests = []

    def handle(request):
        requests.append(request)
        raise httpx.ReadTimeout('synthetic', request=request)

    async def run():
        async with httpx.AsyncClient(base_url='http://127.0.0.1:9998', transport=httpx.MockTransport(handle)) as http:
            with pytest.raises(ChatError, match='暂时无法确认'):
                await PetChatClient(http, '日常').send('合成消息')

    asyncio.run(run())
    assert len(requests) == 1
    assert requests[0].url.path == '/api/pet/chat'
    assert json.loads(requests[0].content) == {'text': '合成消息', 'conversation_id': 'terminal:日常'}


class SizedOutput(DummyOutput):
    size = Size(rows=24, columns=80)

    def get_size(self):
        return self.size


async def until(predicate):
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(.01)


@asynccontextmanager
async def chat_window(http):
    with create_pipe_input() as keys:
        ui = TerminalChat(PetChatClient(http, '日常'), '日常', None, input=keys, output=SizedOutput())
        app = asyncio.create_task(ui.run())
        try:
            await until(lambda: ui.state == '等你说话')
            yield ui, keys
        finally:
            keys.send_bytes(b'\x11')
            await asyncio.wait_for(app, 3)


def test_history_key_command_after_reopening_chat_and_backend(tmp_path):
    from test_desktop_qq_continuity import setup

    async def run():
        first = setup(tmp_path)
        base = 'http://127.0.0.1:9998'
        async with httpx.AsyncClient(base_url=base, transport=httpx.ASGITransport(app=first.app)) as http:
            async with chat_window(http) as (ui, keys):
                keys.send_text('合成蓝色杯子\r')
                await until(lambda: len(ui.messages) == 2)
                reply = ui.messages[-1][1]
        reopened = setup(tmp_path)
        requests = []
        async def record(request):
            requests.append((request.method, request.url.path))
        async with httpx.AsyncClient(base_url=base, transport=httpx.ASGITransport(app=reopened.app),
                                     event_hooks={'request': [record]}) as http:
            async with chat_window(http) as (ui, keys):
                assert not ui.messages and requests == [('GET', '/api/pet/status')]
                keys.send_text('/history\r')
                await until(lambda: ui.history_view and ui.history_view.messages)
                rows = ui.history_view.messages
                assert [(role, text) for role, text, _ in rows] == [('user', '合成蓝色杯子'), ('shinku', reply)]
                rendered = ''.join(text for _, text in ui.transcript())
                assert '你  ' + rows[0][2] in rendered and '真红  ' + rows[1][2] in rendered
                keys.send_bytes(b'\x1b')
                await until(lambda: ui.history_view is None)
                assert not ui.messages and not ui.transcript()
        assert requests == [('GET', '/api/pet/status'), ('GET', '/api/pet/history')]
        assert not reopened.runtime.calls and not reopened.sends

    asyncio.run(run())


def test_history_keyboard_paging_retry_and_live_reply_keep_position():
    async def run():
        release = asyncio.Event()
        reads, posts = [], []
        def rows(start, end):
            return [{'role': 'user', 'content': f'旧记录{i:02d}', 'created_at': 1800000000}
                    for i in range(start, end)]
        async def handle(request):
            path = request.url.path
            if path == '/api/pet/status':
                return httpx.Response(200, json={'ok': True, 'agent_ready': True})
            if path == '/api/pet/chat':
                posts.append(json.loads(request.content)['text'])
                await release.wait()
                return httpx.Response(200, json={'ok': True, 'reply': '刚到的新回复'})
            assert path == '/api/pet/history' and request.url.params['session'] == '日常'
            cursor = request.url.params.get('before')
            reads.append(cursor)
            if len(reads) == 1:
                return httpx.Response(503)
            items = rows(20, 40) if cursor is None else rows(0, 20)
            return httpx.Response(200, json={'ok': True, 'items': items, 'before': 20 if cursor is None else None})

        async with httpx.AsyncClient(base_url='http://127.0.0.1', transport=httpx.MockTransport(handle)) as http:
            async with chat_window(http) as (ui, keys):
                keys.send_text('正在处理的消息\r')
                await until(lambda: posts)
                keys.send_text('/history\r')
                await until(lambda: ui.history_view and ui.history_view.error)
                assert '历史暂时读不到' in ''.join(text for _, text in ui.transcript())
                keys.send_bytes(b'\x1b[5~')
                await until(lambda: ui.history_view.before == 20)
                for _ in range(6):
                    keys.send_bytes(b'\x1b[5~')
                await until(lambda: len(ui.history_view.messages) == 40)
                before = ui.transcript()
                keys.send_text('下一条草稿')
                await until(lambda: ui.entry.text == '下一条草稿')
                release.set()
                await until(lambda: ui.history_view.new_reply)
                assert ui.transcript() == before and '有新回复' in ''.join(t for _, t in ui.footer())
                keys.send_bytes(b'\x1b[6~')
                await until(lambda: ui.transcript() != before)
                keys.send_bytes(b'\x1b')
                await until(lambda: ui.history_view is None)
                assert '刚到的新回复' in ''.join(t for _, t in ui.transcript()) and ui.entry.text == '下一条草稿'
                assert reads == [None, None, '20'] and posts == ['正在处理的消息']

    asyncio.run(run())


def test_leaving_history_ignores_late_page_from_previous_visit():
    async def run():
        opening, release, delivered = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def handle(request):
            assert request.method == 'GET'
            if request.url.path.endswith('/status'):
                return httpx.Response(200, json={'ok': True, 'agent_ready': True})
            if opening.is_set():
                return httpx.Response(200, json={'ok': True, 'items': [], 'before': None})
            opening.set()
            await release.wait()
            delivered.set()
            return httpx.Response(200, json={'ok': True, 'before': None, 'items': [
                {'role': 'user', 'content': '之前页面的合成原文', 'created_at': 1800000000}]})
        async with httpx.AsyncClient(base_url='http://127.0.0.1', transport=httpx.MockTransport(handle)) as http:
            async with chat_window(http) as (ui, keys):
                keys.send_text('/history\r')
                await asyncio.wait_for(opening.wait(), 3)
                keys.send_bytes(b'\x1b')
                await until(lambda: ui.history_view is None)
                keys.send_text('/history\r')
                await until(lambda: ui.history_view and not ui.history_view.loading)
                release.set()
                await asyncio.wait_for(delivered.wait(), 3)
                assert '没有可回看的历史' in ''.join(text for _, text in ui.transcript())

    asyncio.run(run())


def test_animation_frames_keep_original_art_and_layout(monkeypatch):
    portrait = Image.new('RGBA', (46, 48))
    portrait.paste((252, 232, 219, 255), (15, 15, 31, 29))
    for y in range(19, 24):
        portrait.putpixel((19, y), (232, 72, 96, 255))
        portrait.putpixel((26, y), (232, 72, 96, 255))
    monkeypatch.setattr('shinku.terminal_portrait._SHINKU_PIXELS', sha256(portrait.tobytes()).hexdigest())
    frames = portrait_frames(portrait)
    faces = {name: portrait if name == 'neutral' else frames[name] for name in CANONICAL_EXPRESSIONS}
    assert set(frames) == (set(faces) - {'neutral'}) | {'blink', 'received'}
    for pixels in (10, 18):
        samples = [face.resize((pixels, pixels), Image.Resampling.NEAREST).tobytes() for face in faces.values()]
        assert len(set(samples)) == len(faces)
    assert all(frame.size == portrait.size and frame.tobytes() != portrait.tobytes() for frame in frames.values())
    assert portrait.getpixel((19, 19)) == (232, 72, 96, 255)
    portrait.putpixel((19, 19), (0, 0, 0, 0))
    assert portrait_frames(portrait) == {}


@pytest.mark.parametrize('now,sent_at,replied_at,cheerful,expected', [
    (2.0, None, None, False, 'still'),
    (4.7, None, None, False, 'blink'),
    (5.7, 5.0, None, False, 'thinking'),
    (7.7, 5.0, None, False, 'blink'),
    (7.7, None, 7.5, False, 'received'),
    (7.98, None, 7.5, True, 'received'),
    (8.2, None, 7.5, False, 'still'),
    (8.2, None, 7.5, True, 'smile'),
    (8.2, 8.1, 7.5, True, 'thinking'),
    # 长停留期间穿插自然眨眼，眨完回到 smile，并在 0.5 + 8.0 = 8.5s 后回落到 still。
    (9.5, None, 7.5, True, 'blink'),
    (9.7, None, 7.5, True, 'smile'),
    (14.3, None, 7.5, True, 'blink'),
    (15.8, None, 7.5, True, 'smile'),
    (16.0, None, 7.5, True, 'still'),
])
def test_portrait_clock_follows_single_chat_lifecycle(now, sent_at, replied_at, cheerful, expected):
    assert portrait_pose(now, opened_at=0, sent_at=sent_at, replied_at=replied_at, cheerful=cheerful) == expected


def test_portrait_pose_supports_custom_hold_seconds():
    assert portrait_pose(10.8, opened_at=0, sent_at=None, replied_at=7.5, cheerful=True, hold_seconds=3.0) == 'smile'
    assert portrait_pose(11.1, opened_at=0, sent_at=None, replied_at=7.5, cheerful=True, hold_seconds=3.0) == 'still'
    assert portrait_pose(8.1, opened_at=0, sent_at=None, replied_at=7.5, cheerful=True, hold_seconds=0.0) == 'still'


def test_avatar_redraw_keeps_draft_and_scroll_position(monkeypatch):
    async def run():
        class Client:
            async def ready(self):
                return True

        portrait = Image.new('RGBA', (46, 48), (255, 255, 255, 255))
        blink = Image.new('RGBA', portrait.size, (200, 60, 70, 255))
        monkeypatch.setattr('shinku.terminal_chat.portrait_frames', lambda _: {'blink': blink})
        active_pose = 'still'
        output = SizedOutput()
        with create_pipe_input() as keys:
            ui = TerminalChat(Client(), '日常', portrait, input=keys, output=output)
            ui._portrait_pose = lambda: active_pose
            ui.app.refresh_interval = None
            rendered = asyncio.Event()
            ui.app.after_render += lambda _: rendered.set()
            app = asyncio.create_task(ui.run())
            try:
                async with asyncio.timeout(.6):
                    while ui.state != '等你说话':
                        await asyncio.sleep(.01)
                ui.entry.text = '保留草稿'
                ui.messages.extend([('shinku', f'第 {i} 句') for i in range(40)])
                ui.scroll(-1)
                position, history, height = ui.view_end, ui.transcript(), ui.header_height()
                initial = ui.avatar()
                rendered.clear()
                ui.app.invalidate()
                await asyncio.wait_for(rendered.wait(), .6)
                rendered.clear()
                active_pose = 'blink'
                await asyncio.wait_for(rendered.wait(), .6)
                assert ui.avatar() != initial and ui.header_height() == height
                assert (ui.entry.text, ui.view_end, ui.transcript()) == ('保留草稿', position, history)
                output.size = Size(rows=19, columns=34)
                assert len(ui.avatar()[0]) <= 10
                keys.send_bytes(b'\x11')
                assert await asyncio.wait_for(app, 1) == 0
            finally:
                if not app.done():
                    app.cancel()
                    await asyncio.gather(app, return_exceptions=True)

    asyncio.run(run())


def test_full_screen_chat_keeps_header_and_draft_while_waiting_and_scrolling(tmp_path):
    portrait_path = tmp_path / 'avatar.png'
    Image.new('RGBA', (46, 48), (236, 133, 135, 255)).save(portrait_path)
    portrait = load_portrait(portrait_path)
    output = SizedOutput()
    assert local_endpoint('http://localhost:9998/') == 'http://127.0.0.1:9998'

    async def run():
        started, respond = asyncio.Event(), asyncio.Event()
        received = []

        async def handle(request):
            if request.url.path == '/api/pet/status':
                return httpx.Response(200, json={'ok': True, 'agent_ready': True})
            assert request.url.path == '/api/pet/chat'
            received.append(json.loads(request.content))
            started.set()
            await respond.wait()
            return httpx.Response(200, json={'ok': True, 'reply': '\n'.join(f'回复 {i}' for i in range(35)),
                                            'expression': 'happy', 'agent_status': 'completed'})

        async def until(predicate):
            async with asyncio.timeout(3):
                while not predicate():
                    await asyncio.sleep(.01)

        with create_pipe_input() as keys:
            async with httpx.AsyncClient(base_url='http://127.0.0.1:9998', transport=httpx.MockTransport(handle)) as http:
                ui = TerminalChat(PetChatClient(http, '日常'), '日常', portrait, input=keys, output=output)
                app = asyncio.create_task(ui.run())
                try:
                    await until(lambda: ui.state == '等你说话')
                    header_height = ui.header_height()
                    assert any(text in {'█', '▀', '▄'} for _, text in ui.header())
                    keys.send_text('第一条消息\r')
                    await asyncio.wait_for(started.wait(), 3)
                    assert ui.sent_at is not None and ui.header_height() == header_height
                    keys.send_text('下一条草稿\r')
                    await until(lambda: ui.entry.text == '下一条草稿')
                    assert received == [{'text': '第一条消息', 'conversation_id': 'terminal:日常'}]
                    respond.set()
                    await until(lambda: ui.expression == '带着笑意')
                    assert ui.entry.text == '下一条草稿' and '回复 34' in ''.join(t for _, t in ui.transcript())
                    header = ui.header()
                    keys.send_bytes(b'\x1b[5~')
                    await until(lambda: ui.view_end is not None)
                    assert ui.header() == header and '回复 34' not in ''.join(t for _, t in ui.transcript())
                    keys.send_bytes(b'\x1b[6~')
                    await until(lambda: ui.view_end is None)
                    output.size = Size(rows=19, columns=34)
                    ui.app.invalidate()
                    assert len(ui.avatar()[0]) <= 10 and ui.body_height() > 0
                    assert ui.header_height() < header_height and ui.entry.text == '下一条草稿'
                    keys.send_bytes(b'\x11')
                    assert await asyncio.wait_for(app, 3) == 0
                finally:
                    if not app.done():
                        app.cancel()
                        await asyncio.gather(app, return_exceptions=True)

    asyncio.run(run())


def test_terminal_expression_degradation_and_presentation_priority():
    from shinku.expression_state import resolve_terminal_expression

    # 规范标签和顶栏文案均保留，第三项继续供旧终端判断暖情绪。
    assert resolve_terminal_expression({'expression': 'annoyed'}) == ('annoyed', '有点不耐烦', False)
    assert resolve_terminal_expression({'expression': 'helpless'}) == ('helpless', '有点无奈', False)
    assert resolve_terminal_expression({'expression': 'blank'}) == ('blank', '面无表情', False)

    # 新版协议优先于旧顶层字段。
    assert resolve_terminal_expression({
        'expression': 'neutral',
        'presentation': {'expression': 'shy', 'mood': 'flustered', 'intensity': 0.7, 'motion': 'Pout'},
    }) == ('shy', '有些害羞', True)
    assert resolve_terminal_expression({'expression': 'neutral'}) == ('neutral', '', False)
    assert resolve_terminal_expression({'expression': 'unknown_tag'}) == ('', '', False)


def test_terminal_chat_consumes_presentation_payload_in_header():
    async def run():
        turns = iter([
            {
                'ok': True,
                'reply': '真拿你没办法。',
                'expression': 'neutral',
                'presentation': {'mood': 'resigned', 'expression': 'helpless', 'intensity': 0.68, 'motion': 'Shrug'},
                'agent_status': 'completed',
            },
            {
                'ok': True,
                'reply': '少贫嘴。',
                'expression': 'annoyed',
                'presentation': {'mood': 'displeased', 'expression': 'annoyed', 'intensity': 0.72, 'motion': 'Displeased'},
                'agent_status': 'completed',
            },
        ])

        async def handle(request):
            if request.url.path == '/api/pet/status':
                return httpx.Response(200, json={'ok': True, 'agent_ready': True})
            assert request.url.path == '/api/pet/chat'
            return httpx.Response(200, json=next(turns))

        async with httpx.AsyncClient(base_url='http://127.0.0.1:9998', transport=httpx.MockTransport(handle)) as http:
            async with chat_window(http) as (ui, keys):
                keys.send_text('第一句\r')
                await until(lambda: ui.expression == '有点无奈')
                assert ui.expression_tag == 'helpless'
                # 经过真实 HTTP 响应解析、reply() 和终端选帧，在短闪后查看。
                ui.replied_at -= 1
                assert ui._portrait_pose() == 'helpless'
                keys.send_text('第二句\r')
                await until(lambda: ui.expression == '有点不耐烦')
                assert ui.expression_tag == 'annoyed'
                ui.replied_at -= 1
                assert ui._portrait_pose() == 'annoyed'

    asyncio.run(run())


@pytest.mark.parametrize('expression', [*CANONICAL_EXPRESSIONS, 'not_a_pose', 'received'])
def test_terminal_reply_selects_approved_pixel_pose(expression):
    expected = expression if expression in CANONICAL_EXPRESSIONS and expression != 'neutral' else 'still'
    args = dict(opened_at=0, sent_at=None, replied_at=10, expression=expression)
    assert portrait_pose(10.2, **args) == 'received'
    assert portrait_pose(11, **args) == expected
    assert portrait_pose(14.3, **args) == 'blink'
    assert portrait_pose(14.5, **args) == expected
    assert portrait_pose(19, **args) == 'blink'
    assert portrait_pose(20, **args) == 'still'
    assert portrait_pose(11, **{**args, 'sent_at': 11}) == 'thinking'
