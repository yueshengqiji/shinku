"""F3 从文件管理器选区取图，经终端和本机 API 保留同一份图像字节。"""
import asyncio
import base64
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import selectors
import subprocess
import uuid

import httpx
import pytest

Image = pytest.importorskip('PIL.Image')
pytest.importorskip('prompt_toolkit')

from shinku import terminal_attachments as attachments
from shinku.desktop_attachments import decode_attachments, snapshot
from test_desktop_qq_continuity import setup
from test_shinku_terminal_chat import chat_window, until


def encoded(fmt, color='red'):
    with BytesIO() as out:
        Image.new('RGB', (11, 9), color).save(out, fmt)
        return out.getvalue()


@pytest.mark.parametrize('fmt,suffix', [('JPEG', '.jpg'), ('GIF', '.gif'), ('WEBP', '.webp'), ('PNG', '.png')])
def test_byte_format_survives_wire_without_renaming_file(tmp_path, fmt, suffix):
    source = tmp_path / '展示名.png'
    raw = encoded(fmt)
    source.write_bytes(raw)
    item = attachments.open_file(source)
    wire = item.wire()
    assert item.name == source.name and wire['name'] == '展示名' + suffix
    assert wire['sha256'] == sha256(raw).hexdigest() and base64.b64decode(wire['data']) == raw
    checked, = decode_attachments([wire])
    assert checked.content == item.content and checked.content.startswith('data:image/' + fmt.lower() + ';')
    assert source.read_bytes() == raw


def test_disguised_unsupported_image_and_size_limits_remain(tmp_path, monkeypatch):
    from shinku import desktop_attachments as protocol
    with pytest.raises(ValueError, match='图片'):
        snapshot('图片.jpg', encoded('BMP'))
    monkeypatch.setattr(protocol, 'MAX_IMAGE_PIXELS', 10)
    with pytest.raises(ValueError, match='像素'):
        snapshot('图片.png', encoded('JPEG'))
    monkeypatch.setattr(protocol, 'MAX_IMAGE', 10)
    with pytest.raises(ValueError, match='大小'):
        snapshot('图片.png', encoded('JPEG'))


@pytest.mark.parametrize('mime,raw,reason', [
    ('text/uri-list', 'https://example.invalid/a.jpg', '本地图片'),
    ('text/uri-list', 'file://remote/share/a.png', '本地图片'),
    ('text/uri-list', 'file:relative.png', '路径无效'),
    ('text/uri-list', 'file:///tmp/file.txt', '本地图片'),
    ('text/uri-list', 'file:///tmp/one.png\r\nfile:///tmp/two.png', '分批'),
    ('x-special/gnome-copied-files', 'file:///tmp/no-header.png', '列表格式'),
])
def test_file_selection_checks_before_open(monkeypatch, mime, raw, reason):
    result = subprocess.CompletedProcess([], 0, (mime + '\n' + raw).encode())
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: result)
    monkeypatch.setattr(attachments, 'open_file', lambda _: pytest.fail('不应打开文件'))
    with pytest.raises(ValueError, match=reason):
        attachments.gtk_images(slots=1)


@contextmanager
def file_selection(mime, payload):
    """使用随机 X11 atom 提供真实 GTK 数据，用户的 CLIPBOARD 与 PRIMARY 都不参与。"""
    selection = 'SHINKU_FILES_' + uuid.uuid4().hex
    owner = """
import sys
try:
    import gi
    gi.require_version('Gtk', '3.0')
    gi.require_version('Gdk', '3.0')
    from gi.repository import Gtk, Gdk
except (ImportError, ValueError):
    sys.exit(77)
if not Gtk.init_check()[0]:
    sys.exit(77)
atom, target = (Gdk.Atom.intern(key, False) for key in sys.argv[1:3])
payload = sys.argv[3].encode()
widget = Gtk.Invisible()
widget.realize()
widget.connect('selection-get', lambda w, data, info, time: data.set(target, 8, payload))
Gtk.selection_add_target(widget, atom, target, 0)
assert Gtk.selection_owner_set(widget, atom, Gdk.CURRENT_TIME)
Gdk.flush()
print('ready', flush=True)
Gtk.main()
"""
    with subprocess.Popen(['/usr/bin/python3', '-I', '-c', owner, selection, mime, payload],
                          stdout=subprocess.PIPE) as proc:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                assert selector.select(5)
                if proc.stdout.readline() != b'ready\n':
                    if proc.wait(timeout=2) == 77:
                        pytest.skip('系统 GTK3 不可用')
                    pytest.fail('无法建立测试选区')
            yield selection
        finally:
            proc.terminate()


@pytest.mark.skipif(not os.environ.get('DISPLAY') or not Path('/usr/bin/python3').exists(), reason='需要 GTK/X11')
@pytest.mark.parametrize('mime', ['text/uri-list', 'x-special/gnome-copied-files'])
def test_file_manager_selection_to_model_input(tmp_path, monkeypatch, mime):
    paths = [tmp_path / '原始 #1.png', tmp_path / '二.png']
    originals = [encoded('JPEG'), encoded('PNG', 'blue')]
    for path, raw in zip(paths, originals):
        path.write_bytes(raw)
    uris = '\r\n'.join(path.as_uri() for path in paths)
    payload = 'copy\n' + uris if mime.startswith('x-special') else '# Uri list\r\n' + uris
    rig = setup(tmp_path)
    with file_selection(mime, payload) as selection:
        gtk = attachments.gtk_images
        monkeypatch.setattr(attachments, 'gtk_images', lambda *, slots: gtk(selection, slots=slots))
        async def send():
            async with httpx.AsyncClient(base_url='http://127.0.0.1', transport=httpx.ASGITransport(app=rig.app)) as http:
                async with chat_window(http) as (ui, keys):
                    keys.send_bytes(b'\x1bOR')
                    await until(lambda: len(ui.attachments) == 2)
                    assert [a.name for a in ui.attachments] == [p.name for p in paths]
                    paths[0].unlink()  # 发送使用已选定的快照
                    keys.send_text('看看这两张图\r')
                    await until(lambda: rig.runtime.calls and ui.sent_at is None)
        asyncio.run(send())
    call, = rig.runtime.calls
    urls = [row['data_url'] for row in call['user_images']]
    assert [url.partition(',')[0] for url in urls] == ['data:image/jpeg;base64', 'data:image/png;base64']
    assert [base64.b64decode(url.partition(',')[2]) for url in urls] == originals
    assert not rig.sends
