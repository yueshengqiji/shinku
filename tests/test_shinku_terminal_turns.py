"""两个隔离终端、真实桌面 API 和本机独立委托 HTTP 的回归。"""
import asyncio
import hashlib
from io import BytesIO
import json
import os
import re
import shutil
import selectors
import subprocess
import threading
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

pytest.importorskip('PIL')
pytest.importorskip('prompt_toolkit')

from PIL import Image

from shinku.api import create_app
from shinku.api.pet import _desktop_conversation
from shinku.desktop_attachments import snapshot
from shinku.llm.request_ledger import observed_completion
from shinku.terminal_attachments import open_file
from test_agent_delegation import remote
from test_desktop_qq_continuity import setup
from test_qq_remote_delegation import bridge_for, close, submit
from test_shinku_terminal_chat import chat_window, until

BASE = 'http://127.0.0.1'
HEADER = {'X-Shinku-Turn': '7' * 32}
BODY = {'conversation_id': 'terminal:日常', 'text': '合成测试'}
PROGRESS = '/api/pet/turn/' + '7' * 32 + '/progress'


def test_late_reply_and_attachment_shortcuts_in_terminal(tmp_path, monkeypatch):
    from shinku import terminal_attachments
    rig = setup(tmp_path)
    release = threading.Event()
    rig.runtime.before_return = lambda: observed_completion(lambda **_: release.wait(8), {'model':'fixture'})
    file = tmp_path / '有 空格.md'
    file.write_text('原稿在这里', encoding='utf-8')
    def unavailable(**kwargs):
        raise terminal_attachments._GtkUnavailable()
    monkeypatch.setattr(terminal_attachments, 'gtk_images', unavailable)
    monkeypatch.setattr('PIL.ImageGrab.grabclipboard', lambda: Image.new('RGB', (8, 6)))
    async def run():
        async with httpx.AsyncClient(base_url=BASE, transport=httpx.ASGITransport(app=rig.app)) as http:
            async with chat_window(http) as (ui, keys):
                keys.send_text('/attach ' + str(file) + '\r')
                await until(lambda: len(ui.attachments) == 1)
                file.write_text('发送前路径已修改', encoding='utf-8')
                keys.send_bytes(b'\x1bOR')
                await until(lambda: len(ui.attachments) == 2)
                assert '8×6' in str(ui.attachment_preview())
                keys.send_text('/detach 2\r')
                await until(lambda: len(ui.attachments) == 1)
                keys.send_text('请读附件\r')
                try:
                    await until(lambda: ui.progress_label == '等真红回复')
                    prompt = json.dumps(rig.runtime.calls, ensure_ascii=False)
                    assert '原稿在这里' in prompt and '发送前路径已修改' not in prompt
                    keys.send_text('/history\r')
                    await until(lambda: ui.history_view and not ui.history_view.loading)
                finally:
                    release.set()
                await until(lambda: ui.sent_at is None)
                assert ui.history_view.new_reply and not ui.attachments
                assert len(rig.runtime.calls) == 1 and not rig.sends
    asyncio.run(run())


def test_two_scopes_duplicate_restart_and_malformed_upload(tmp_path):
    rig = setup(tmp_path)
    release, entered = threading.Event(), threading.Event()
    def wait(**_):
        entered.set()
        assert release.wait(8)
    rig.runtime.before_return = lambda: observed_completion(wait, {'model':'fixture'})
    async def run():
        async with httpx.AsyncClient(base_url=BASE, transport=httpx.ASGITransport(app=rig.app)) as http:
            pending = asyncio.create_task(http.post('/api/pet/turn', json=BODY, headers=HEADER))
            try:
                await until(entered.is_set)
                async def progress(session):
                    return (await http.get(PROGRESS, params={'session': session})).json()['label']
                assert await progress('日常') == '等真红回复' and await progress('别处') is None
                assert (await http.post('/api/pet/turn', json=BODY, headers=HEADER)).status_code == 409
                bad = snapshot('fixture.txt', b'sample').wire()
                bad['sha256'] = '0' * 64
                assert (await http.post('/api/pet/turn', json={**BODY, 'attachments':[bad]}, headers=HEADER)).status_code == 400
                assert (await http.get(PROGRESS, params={'session':'日常'}, headers={'Origin':'https://example.org'})).status_code == 403
            finally:
                release.set()
            assert (await pending).json()['reply'] == rig.runtime.text and len(rig.runtime.calls) == 1
    asyncio.run(run())
    reopened = setup(tmp_path)
    with TestClient(reopened.app, base_url=BASE) as client:
        assert client.post('/api/pet/turn', json=BODY, headers=HEADER).status_code == 409 and not reopened.runtime.calls


def test_desktop_picture_reaches_model_as_image(tmp_path):
    rig = setup(tmp_path)
    with BytesIO() as buf:
        Image.new('RGB', (5, 7), 'red').save(buf, 'PNG')
        img = snapshot('一张图.png', buf.getvalue())
    with TestClient(rig.app, base_url=BASE) as client:
        result = client.post('/api/pet/turn', headers=HEADER, json={**BODY, 'attachments':[img.wire()]})
        assert result.status_code == 200
        assert any(row['data_url'] == img.content for call in rig.runtime.calls for row in call.get('user_images') or [])
        assert len(rig.runtime.calls) == 1 and not rig.sends
    with pytest.raises(ValueError, match='图片'):
        snapshot('fixture.png', b'not an image')
    with pytest.raises(ValueError, match='不支持'):
        snapshot('fixture.pdf', b'%PDF')


@pytest.mark.skipif(not os.environ.get('DISPLAY') or not shutil.which('/usr/bin/python3'),
                    reason='需要 X11 桌面和系统 Python')
def test_gtk_reads_synthetic_x11_selection_without_touching_clipboard():
    from shinku.terminal_attachments import gtk_image
    selection = 'SHINKU_TEST_' + uuid.uuid4().hex
    owner = """
import sys
try:
    import gi
    gi.require_version('Gtk','3.0')
    gi.require_version('Gdk','3.0')
    from gi.repository import Gdk, GdkPixbuf, Gtk
except (ImportError, ValueError):
    sys.exit(77)
if not Gtk.init_check()[0]:
    sys.exit(77)
clipboard = Gtk.Clipboard.get(Gdk.Atom.intern(sys.argv[1], False))
image = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 11, 9)
image.fill(0xFF3B5EFF)
clipboard.set_image(image)
Gdk.flush()
print('ready', flush=True)
Gtk.main()
"""
    with subprocess.Popen(['/usr/bin/python3', '-I', '-c', owner, selection], stdout=subprocess.PIPE) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                assert selector.select(5)
                if proc.stdout.readline() != b'ready\n':
                    if proc.wait(timeout=2) == 77:
                        pytest.skip('系统 GTK3 不可用')
                    pytest.fail('合成选区建立失败')
            assert gtk_image(selection).dimensions == (11, 9)
        finally:
            proc.terminate()


def test_expression_archive_uses_actual_desktop_delivery(tmp_path, remote):
    from shinku.agent_runtime import AgentScope
    from shinku.config import load_settings
    from shinku.result_expression import ExpressionProfile
    from test_expression_semantic_coverage import semantic_sdk
    with semantic_sdk() as (model, checker, calls):
        profile = ExpressionProfile(model, checker=checker, format_version=2, style_prompt='fixture style')
        bridge, _, sent, store, coordinator = bridge_for(tmp_path, remote, [submit()], asynchronous=True,
                                                        expression=profile)
        try:
            settings = load_settings({'SHINKU_DATA_ROOT': str(tmp_path / 'data')})
            app = create_app(settings, qq_agent_assembly=SimpleNamespace(bridge=bridge))
            with TestClient(app, base_url=BASE) as client:
                response = client.post('/api/pet/turn', headers=HEADER, json={
                    **BODY, 'text':'创建 ' + str(remote[1].path) + ' 并验证结果。'})
            result = response.json()
            assert result['agent_status'] == 'completed' and not sent
            scope = AgentScope('fixture', 'desktop:' + _desktop_conversation('fixture', BODY['conversation_id']))
            (_, publication), = bridge.delegation_publications
            record = bridge.result_expression.archive.get(publication['expression_id'], scope=scope)
            assert [r[0] for r in calls] == ['expression', 'check']
            assert record['delivery'] == {'status':'sent', 'sent':True, 'message_ids':['desktop-http:' + result['trace_id']]}
            assert record['delivered_content']['text'] == result['reply']
        finally:
            close(store, coordinator)


def test_async_delegation_reads_markdown_tail_and_delivers_once(tmp_path, remote):
    from shinku.agent_runtime import AgentScope
    from shinku.config import load_settings
    service, tool, model, _, _, _ = remote
    path = tmp_path / '输入.md'
    original = 'line\n' * 1200 + '末尾合成标记-9741'
    path.write_text(original, encoding='utf-8')
    frozen = open_file(path)
    direct = '另一窗口的合成回答。'
    bridge, _, qq_sends, store, coordinator = bridge_for(tmp_path, remote,
        [submit(), {'kind':'final', 'text':direct}], asynchronous=True)
    settings = load_settings({'SHINKU_DATA_ROOT':str(tmp_path / 'data')})
    app = create_app(settings, qq_agent_assembly=SimpleNamespace(bridge=bridge))
    scope = AgentScope('fixture', 'desktop:' + _desktop_conversation('fixture', BODY['conversation_id']))
    previous = model.call_chat_json
    reached, modified = threading.Event(), threading.Event()
    requested = False
    def decision(**kwargs):
        nonlocal requested
        if model.calls and not requested:
            # 从执行模型真正收到的材料缺口取引用。后续增量提示可能只列新工具回执。
            prompts = '\n'.join(c['user_prompt'] for c in [*model.calls, kwargs])
            ref = re.search(r'"source_id":\s*"desktop-file:[^"]+",\s*"reference":\s*"(tm:[a-f0-9]+)"', prompts)
            assert ref, '模型没有收到附件引用'
            requested = True
            reached.set()
            assert modified.wait(5)
            return {'tool_call': {'type':'task_material_read', 'reference':ref[1],
                                  'offset':len(original) - 32, 'length':32}}
        return previous(**kwargs)
    model.call_chat_json = decision
    async def exercise():
        async with httpx.AsyncClient(base_url=BASE, transport=httpx.ASGITransport(app=app)) as client:
            pending = asyncio.create_task(client.post('/api/pet/turn', headers=HEADER, json={
                **BODY, 'text':'创建 ' + str(tool.path) + ' 并检查资料尾部。', 'attachments':[frozen.wire()]}))
            try:
                await until(lambda: reached.is_set() or pending.done())
                assert reached.is_set(), pending.result().json() if pending.done() else '未进入材料读取'
                path.write_text('任务执行中换成了新版', encoding='utf-8')
                # 独立执行器可能先进入模型，真红随后才收到 submit 的 HTTP 确认。
                async with asyncio.timeout(3):
                    while (await client.get(PROGRESS, params={'session':'日常'})).json()['label'] not in {
                            'Angelos 已接单', 'Angelos 正在处理'}:
                        await asyncio.sleep(.02)
                other = await client.get(PROGRESS, params={'session':'别处'})
                assert other.json()['label'] is None
                async with httpx.AsyncClient(base_url=BASE, transport=httpx.ASGITransport(app=app)) as second:
                    answer = await second.post('/api/pet/turn', headers=HEADER, json={
                        'conversation_id':'terminal:别处', 'text':'先聊聊思路'})
                    assert answer.json()['reply'] == direct and not pending.done()
            finally:
                modified.set()
                response = await pending
            result = response.json()
            assert result['agent_status'] == 'completed', result
            publications = [args[0].primary_message_id for args, _ in bridge.delegation_publications]
            assert publications.count(result['trace_id']) == 1 and len(set(publications)) == 2 and not qq_sends
            task = bridge.delegation._rows(scope)[0]
            stored = service.task_store.get(task['task_id'], requester=scope.requester, session=scope.session)
            evidence = service.materials.read_receipts(stored)
            read = next(r for r in evidence if r['offset'] == len(original) - 32)
            assert read['provided'] and read['content'] == original[-32:]
            assert read['version'] == hashlib.sha256(original.encode()).hexdigest()
            content = service.materials.resolve(read['reference'], task=stored, still_authorized=lambda: True)
            assert hashlib.sha256(content.encode()).hexdigest() == frozen.digest
            attachment = next(i for i in stored['material_package']['items'] if i['reference'] == read['reference'])
            assert attachment['provenance']['filename'] == path.name
            trace = next(r for r in bridge.trace_store.snapshot() if r['message_id'] == result['trace_id'])
            assert trace['sent'] and sum(s['name']=='local_delivery' for s in trace['stages']) == 1
    try:
        asyncio.run(exercise())
    finally:
        modified.set()
        close(store, coordinator)
