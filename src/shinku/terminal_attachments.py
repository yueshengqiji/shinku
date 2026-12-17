"""显式选择本机文件或剪贴板图片，选择时冻结内容，普通输入不解析为路径。"""
from io import BytesIO
import os
from pathlib import Path
import stat
import subprocess
import sys
from urllib.parse import unquote_to_bytes, urlsplit

from .desktop_attachments import IMAGE_TYPES, MAX_FILES, MAX_IMAGE_PIXELS, byte_limit, snapshot


def open_file(value):
    path = Path(value).expanduser()
    limit = byte_limit(path.name)
    # O_NONBLOCK 避免误选管道时卡住，随后在同一描述符核对文件类型和大小。
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise ValueError('请选择大小限制内的普通文件')
        return snapshot(path.name, stream.read(limit + 1))


def _copied_images(paths, slots):
    """先验整批路径和剩余名额，再逐份冻结；一个文件失败时保留原附件列表。"""
    if not paths:
        raise ValueError('剪贴板里没有可添加的图片')
    if len(paths) > slots:
        raise ValueError(f'选中了 {len(paths)} 个文件，本条消息还可添加 {slots} 份，请分批选择')
    for path in paths:
        if (not path.is_absolute() or path.as_posix().startswith('//')
                or path.suffix.lower() not in IMAGE_TYPES):
            raise ValueError('F3 只接受本地图片文件')
    return tuple(open_file(path) for path in paths)


def _file_uri_path(uri):
    if not uri.isprintable():
        raise ValueError('剪贴板里的文件路径无效')
    parsed = urlsplit(uri)
    if (parsed.scheme != 'file' or parsed.netloc.lower() not in {'', 'localhost'}
            or parsed.query or parsed.fragment):
        raise ValueError('F3 只接受本地图片文件')
    path = os.fsdecode(unquote_to_bytes(parsed.path))
    if not path.startswith('/') or path.startswith('//') or not path.isprintable():
        raise ValueError('剪贴板里的文件路径无效')
    return Path(path)


class _GtkUnavailable(RuntimeError):
    """系统缺少可用的 GTK 桌面会话时，仍可尝试 Pillow 的原生后端。"""


def gtk_images(selection="CLIPBOARD", *, slots=MAX_FILES):
    helper = Path(__file__).with_name('terminal_gtk_clipboard.py')
    try:
        reply = subprocess.run(['/usr/bin/python3', '-I', str(helper), selection], capture_output=True,
                               timeout=8, check=False)
    except OSError as exc:
        raise _GtkUnavailable('无法启动桌面剪贴板读取器') from exc
    except subprocess.TimeoutExpired:
        raise ValueError('读取桌面剪贴板超时，可用 /attach 选择图片文件') from None
    if reply.returncode == 2:
        raise _GtkUnavailable('无法连接 GTK 剪贴板')
    if reply.returncode:
        raise ValueError({3: '剪贴板里没有图片或本地图片文件', 4: '剪贴板图片超过 4 MiB',
                          5: '复制的文件列表过长，请分批选择'}.get(reply.returncode, '桌面剪贴板读取失败'))
    mime, _, raw = reply.stdout.partition(b'\n')
    if mime in (b'text/uri-list', b'x-special/gnome-copied-files'):
        entries = raw.removesuffix(b'\0').decode('utf-8').splitlines()
        if mime == b'x-special/gnome-copied-files':
            if entries[:1] not in (['copy'], ['cut']):
                raise ValueError('剪贴板里的文件列表格式无效')
            entries = entries[1:]
        return _copied_images([_file_uri_path(uri) for uri in entries if uri and not uri.startswith('#')], slots)
    suffix = {b'image/png': '.png', b'image/jpeg': '.jpg', b'image/gif': '.gif', b'image/webp': '.webp'}.get(mime)
    if suffix is None:
        raise ValueError('无法识别剪贴板图片类型')
    return (snapshot('剪贴板' + suffix, raw),)


def clipboard_images(*, slots=MAX_FILES):
    if slots < 1:
        raise ValueError('本条消息的附件已满')
    if sys.platform.startswith('linux'):
        try:
            return gtk_images(slots=slots)
        except _GtkUnavailable:
            pass
    from PIL import Image, ImageGrab
    try:
        image = ImageGrab.grabclipboard()
    except NotImplementedError:
        raise ValueError('无法连接桌面剪贴板，可用 /attach 选择图片文件') from None
    if isinstance(image, list):
        return _copied_images([Path(item) for item in image], slots)
    if not isinstance(image, Image.Image):
        raise ValueError('剪贴板里没有图片')
    with image, BytesIO() as buffer:
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError('图片像素过多')
        image.save(buffer, 'PNG')
        return (snapshot('剪贴板.png', buffer.getvalue()),)


def gtk_image(selection="CLIPBOARD"):
    return gtk_images(selection, slots=1)[0]


def clipboard_image():
    return clipboard_images(slots=1)[0]
