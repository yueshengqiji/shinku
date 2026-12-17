"""由本机像素原画生成真红头像帧，按聊天状态选择要显示的帧。"""

from hashlib import sha256

from PIL import Image, ImageDraw

from .expression_state import CANONICAL_EXPRESSIONS


# 眼睛坐标只对应这一版 ShinkuOS 像素画。用解码后的像素核对，
# 同一画换文件名仍可动起来，其他头像照原样显示。
_SHINKU_PIXELS = 'a4e3be471d912abe512e6323be25a83fa1157a06682e09ae2f6b25bd0da18188'
_ROSE = (232, 72, 96, 255)
_SKIN = (252, 232, 219, 255)
_LIGHT = (251, 225, 154, 255)


# 表情点阵以左眼外侧 (17, 17) 为原点，一行就是原图的一行像素。
# 空格保留底图，眼部受发丝和脸部轮廓遮挡。两眼本来一高一低，沿用这个透视。
_FACE_INK = {'r': _ROSE, 'b': (235, 162, 143, 255), 't': (84, 113, 195, 255),
             'w': (241, 238, 249, 255), 'd': (165, 56, 78, 255)}
_FACE_PATTERNS = {
    'happy': (
        '',
        '',
        '         rr',
        '  rr    r  r',
        ' r  r',
        '',
        ' bb        bb',
        '    rrrrrr',
        '     ddddr',
        '      rrr',
    ),
    'shy': (
        '',
        '',
        '         bbb',
        '  bbb    rr',
        '  rr     rr',
        '  rr',
        'bb        bbb',
        ' bb       bb',
        '      rr',
    ),
    'sleepy': (
        '',
        '',
        '',
        '        rrrr',
        ' rrrr    bb',
        '  bb',
        '',
        '',
        '      bb',
    ),
    'annoyed': (
        '',
        '          bb',
        '         bb',
        '  bbb   rrrr',
        '   bb    rr',
        ' rrrr',
        '   rr',
        '          bb',
        '       rrr',
    ),
    'helpless': (
        '',
        '          bb',
        '         b',
        ' bbb    r  r',
        '    b    rr',
        ' r  r',
        '  rr',
        '',
        '      rr',
        '        rr',
    ),
    'sad': (
        '',
        '          b',
        '         bb',
        '   bb    rrr',
        '  bb     rr',
        ' rrr      t',
        '  rr      t',
        '   t      w',
        '   w   rr',
        '   t  r  r',
    ),
    'surprised': (
        '          r',
        '         rwr',
        '         rwr',
        '  rr     rrr',
        ' rwwr     r',
        ' rwwr',
        '  rr',
        '      rr',
        '     r  r',
        '      rr',
    ),
    'angry': (
        '           r',
        '          rr',
        ' r       rr',
        ' rr     rrrr',
        '  rdd    dr',
        '  rdd',
        '   r',
        '',
        '      rrr',
        '     r   r',
    ),
    'blank': (
        '',
        '',
        '',
        '        rrrr',
        '',
        ' rrrr',
        '',
        '',
        '',
        '     bbbb',
    ),
}

# 小窗会跳采样。困意的睡眠符和无奈时的汗滴放在帽檐下方的空处；
# 只在这两个姿势使用侧边符号，其余情绪靠眉眼、脸颊和嘴形表达。
_SIDE_MARKS = {
    'sleepy': (36, 16, ('wwwww', '   ww', '  ww', ' ww', 'wwwww')),
    'helpless': (36, 18, ('  t', ' tt', ' ttw', 'tttw', ' tt')),
}


def _draw_face(cleared: Image.Image, name: str, rows: tuple[str, ...]) -> Image.Image:
    face = cleared.copy()
    for y, row in enumerate(rows, 17):
        for x, ink in enumerate(row, 17):
            if ink != ' ' and cleared.getpixel((x, y)) == _SKIN:
                face.putpixel((x, y), _FACE_INK[ink])
    if name in _SIDE_MARKS:
        left, top, mark = _SIDE_MARKS[name]
        for y, row in enumerate(mark, top):
            for x, ink in enumerate(row, left):
                if ink != ' ' and not cleared.getpixel((x, y))[3]:
                    face.putpixel((x, y), _FACE_INK[ink])
    return face


def portrait_frames(portrait: Image.Image | None) -> dict[str, Image.Image]:
    """在原画的像素网格上画表情，所有帧使用与原画相同的透明画布。"""
    if portrait is None or portrait.size != (46, 48) or sha256(portrait.tobytes()).hexdigest() != _SHINKU_PIXELS:
        return {}
    eyes = [(x, y) for x in range(17, 29) for y in range(16, 24) if portrait.getpixel((x, y)) == _ROSE]
    closed = portrait.copy()
    for point in eyes:
        closed.putpixel(point, _SKIN)

    blink = closed.copy()
    draw = ImageDraw.Draw(blink)
    draw.line((17, 22, 21, 22), fill=_ROSE)
    draw.point((20, 21), fill=_ROSE)
    draw.line((24, 21, 28, 21), fill=_ROSE)
    draw.line((25, 22, 28, 22), fill=_ROSE)

    thinking = closed.copy()
    for x, y in eyes:
        if portrait.getpixel((x, y - 2)) in {_ROSE, _SKIN}:
            thinking.putpixel((x, y - 2), _ROSE)
    # 窄窗里眼睛可能落在采样点之间，用一颗思考像素保留状态差异。
    ImageDraw.Draw(thinking).rectangle((38, 20, 39, 21), fill=_LIGHT)

    received = portrait.copy()
    draw = ImageDraw.Draw(received)
    draw.line((36, 21, 42, 21), fill=_LIGHT, width=2)
    draw.line((39, 18, 39, 24), fill=_LIGHT, width=2)

    smile = portrait.copy()
    draw = ImageDraw.Draw(smile)
    draw.line(((19, 24), (20, 26), (25, 26), (26, 24)), fill=_ROSE)
    draw.line((21, 25, 24, 25), fill=_ROSE)
    frames = {'blink': blink, 'thinking': thinking, 'received': received, 'smile': smile}
    frames.update({name: _draw_face(closed, name, rows) for name, rows in _FACE_PATTERNS.items()})
    return frames


# 收到回复后的闪光提示与情绪停留时长（秒）。
# 收到回复先短闪 received 作为到达提示，再保持约 8 秒情绪余韵并穿插自然眨眼，
# 避免用户读完正文抬头时表情已退回默认帧；发送新消息仍由 sent_at 立即打断。
RECEIVED_FLASH_SECONDS = 0.5
EXPRESSION_HOLD_SECONDS = 8.0
_IDLE_BLINK_PERIOD = 4.8
_IDLE_BLINK_START = 4.6
_THINKING_BLINK_PERIOD = 2.8
_THINKING_BLINK_START = 2.6


def portrait_pose(now: float, *, opened_at: float, sent_at: float | None,
                  replied_at: float | None, expression: str = '', cheerful: bool = False,
                  hold_seconds: float = EXPRESSION_HOLD_SECONDS) -> str:
    """使用前端单调时钟选择头像帧。收到新回复或开始等待时，旧表情自然结束。

    状态优先级：
    1. sent_at 非空：正在等待回复，切入 thinking 并按 2.8s 周期眨眼（立即打断旧表情）。
    2. replied_at 非空且处于到达闪光期（0 ~ 0.5s）：显示 received。
    3. 到达闪光后默认保留 8 秒规范表情，并沿用待机眨眼节拍。
       只传 cheerful 的旧调用仍可显示微笑。平静或未知标签使用原画。
    4. 其余时间：默认 still，按 4.8s 周期穿插 0.2s 眨眼。
    """
    if sent_at is not None:
        return 'blink' if (now - sent_at) % _THINKING_BLINK_PERIOD >= _THINKING_BLINK_START else 'thinking'
    blinking = (now - opened_at) % _IDLE_BLINK_PERIOD >= _IDLE_BLINK_START
    if replied_at is not None:
        age = now - replied_at
        if age < RECEIVED_FLASH_SECONDS:
            return 'received'
        hold = max(0.0, float(hold_seconds))
        if age < RECEIVED_FLASH_SECONDS + hold and not blinking:
            if expression in CANONICAL_EXPRESSIONS and expression != 'neutral':
                return expression
            if not expression and cheerful:
                return 'smile'
    return 'blink' if blinking else 'still'
