"""终端附件快照。在本机 HTTP 边界复核大小、格式和版本，再送入当前回合。"""
import base64
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from .qq.file_inputs import MAX_BYTES, MAX_CHARS, MAX_FILES, _TEXT_SUFFIXES


IMAGE_TYPES = {'.png': 'PNG', '.jpg': 'JPEG', '.jpeg': 'JPEG', '.webp': 'WEBP', '.gif': 'GIF'}
MAX_IMAGE = 4 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_BODY = MAX_FILES * ((MAX_IMAGE + 2) // 3 * 4) + 128 * 1024


@dataclass(frozen=True)
class Attachment:
    name: str
    size: int
    digest: str
    content: str
    dimensions: tuple = ()
    transfer_name: str = ''

    @property
    def label(self):
        size = f'{self.size} B' if self.size < 1024 else f'{self.size / 1024:.1f} KiB'
        shape = ' · %d×%d' % self.dimensions if self.dimensions else ''
        return self.name + ' · ' + size + shape

    def wire(self):
        data = (self.content.partition(',')[2] if self.dimensions else
                base64.b64encode(self.content.encode('utf-8')).decode('ascii'))
        return {'name': self.transfer_name or self.name, 'data': data, 'sha256': self.digest}


def byte_limit(name):
    if (not isinstance(name, str) or not 0 < len(name) <= 255 or not name.isprintable()
            or '/' in name or '\\' in name):
        raise ValueError('附件名称无效')
    suffix = Path(name).suffix.lower()
    if suffix in IMAGE_TYPES:
        return MAX_IMAGE
    if suffix in _TEXT_SUFFIXES:
        return MAX_BYTES
    raise ValueError('此格式暂不支持，请选择图片或文本文件')


def snapshot(name, raw):
    limit = byte_limit(name)
    if not raw or len(raw) > limit:
        raise ValueError('附件为空或超出大小限制')
    digest = sha256(raw).hexdigest()
    image_format = IMAGE_TYPES.get(Path(name).suffix.lower())
    if not image_format:
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            raise ValueError('文本附件需要使用 UTF-8 编码') from None
        if '\x00' in text:
            raise ValueError('文本附件含二进制内容')
        return Attachment(name, len(raw), digest, text)
    try:
        from PIL import Image
    except ImportError:
        raise ValueError('此端尚未安装图片支持 Pillow') from None
    try:
        # 扩展名决定附件类别，图像字节决定编码。两端仍独立验证、解码原图。
        with Image.open(BytesIO(raw), formats=tuple(IMAGE_TYPES.values())) as im:
            actual_format = im.format
            if im.width * im.height > MAX_IMAGE_PIXELS:
                raise ValueError('图片像素过多')
            shape = im.size
            im.verify()
        with Image.open(BytesIO(raw), formats=[actual_format]) as im:
            im.load()
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError('图片损坏或编码不受支持') from None
    transfer_name = ''
    if image_format != actual_format:
        # 旧后端按传输名校验格式；保留本地预览名、原始字节和摘要。
        suffix = next(ext for ext, fmt in IMAGE_TYPES.items() if fmt == actual_format)
        transfer_name = Path(name).stem[:255 - len(suffix)] + suffix
    content = 'data:image/' + actual_format.lower() + ';base64,' + base64.b64encode(raw).decode('ascii')
    return Attachment(name, len(raw), digest, content, shape, transfer_name)


def decode_attachments(rows):
    if not isinstance(rows, list) or len(rows) > MAX_FILES:
        raise ValueError(f'每条消息最多附 {MAX_FILES} 份文件')
    attachments = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'name', 'sha256', 'data'}:
            raise ValueError('附件数据不完整')
        limit = byte_limit(row['name'])
        if not isinstance(row['data'], str) or len(row['data']) > (limit + 2) // 3 * 4:
            raise ValueError('附件超出大小限制')
        try:
            raw = base64.b64decode(row['data'], validate=True)
        except ValueError:
            raise ValueError('附件编码无效') from None
        item = snapshot(row['name'], raw)
        if item.digest != row['sha256']:
            raise ValueError('附件内容与所选版本不一致')
        attachments.append(item)
    return tuple(attachments)


def prepare_texts(turn, context, requester):
    """聊天预览有界，委托材料保留同一份全文；文件内容不作为执行授权。"""
    from .agent_runtime.materials import MaterialSource
    files, sources = [], []
    for index, item in enumerate(turn.desktop_files):
        reference = f'desktop-file:{turn.primary_message_id}:{index}'
        complete = len(item.content) <= MAX_CHARS
        files.append(dict(name=item.name, reference_id=reference, sha256=item.digest,
                          status='read' if complete else 'partial', read_complete=complete,
                          text=item.content[:MAX_CHARS]))
        sources.append(MaterialSource(reference, 'attachment', item.content, version=item.digest,
            provenance={'message_id': turn.primary_message_id, 'sender_id': requester, 'relation': 'direct',
                        'filename': item.name}))
    context.update(qq_file_context=files, agent_material_sources=tuple(sources))
