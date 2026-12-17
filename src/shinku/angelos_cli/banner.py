"""交互启动横幅。每两行像素合用一个终端字符，画稿与配色独立。"""
import shutil
import sys

from .display import color_enabled
from .landing_theme import load_theme, rgb

_WING = (
    '........................sgg.',
    '........................ggbs',
    '.......................ggsbb',
    '.....................gggssss',
    '..................sggggbbbs.',
    '...............sgggggbbbsbs.',
    '............sggggbbbbbsssbs.',
    '..........sggbbbbbbbbbbsbs..',
    '........sggbbbbbssbbbbbss...',
    '.......ggbbbbbsssbbbsbbs....',
    '.....ggbbsssss.sbbbssbss....',
    '...ggbbssss..sbbbss.bbs.....',
    'ssbssss....sbbbbss.bbs......',
    '.........sbbbsss..bss.......',
    '......sbbbsss...sss.........',
    '.....sssss.....ss...........',
)
_WORDMARK = (
    '▄▀▀▄ █▄ █ ▄▀▀▀ █▀▀▀ █    ▄▀▀▄ ▄▀▀▀',
    '█▄▄█ █▀▄█ █ ▄▄ █▄▄  █    █  █ ▀▄▄',
    '█  █ █ ▀█ █  █ █    █    █  █    █',
    '▀  ▀ ▀  ▀  ▀▀▀ ▀▀▀▀ ▀▀▀▀  ▀▀  ▀▀▀',
)
_RESET = '\033[0m'


def show_banner():
    """仅在交互终端输出一次；窄窗口及无色终端使用单行名称。"""
    if not sys.stderr.isatty() or not sys.stdout.isatty():
        return
    size = shutil.get_terminal_size()
    width = len(_WING[0]) + 3 + max(map(len, _WORDMARK))
    if size.columns < width or not color_enabled():
        print('ANGELOS', file=sys.stderr)
        return

    theme = load_theme()
    palette = {key: rgb(theme[name]) for key, name in
               [('s', 'wing_shadow'), ('b', 'wing_blue'), ('g', 'wing_gold')]}
    rows = []
    for index, (top, bottom) in enumerate(zip(_WING[::2], _WING[1::2])):
        cells = []
        previous = ''
        for upper, lower in zip(top, bottom):
            # 半块的前景色画一侧，背景色只在同格两侧有不同颜色时使用。
            if upper == lower == '.':
                style, glyph = '', ' '
            else:
                foreground = lower if upper == '.' else upper
                style = '0;38;2;' + palette[foreground]
                if upper != lower and '.' not in (upper, lower):
                    style += ';48;2;' + palette[lower]
                glyph = '█' if upper == lower else '▄' if upper == '.' else '▀'
            if style != previous:
                cells.append(('\033[' + style + 'm') if style else _RESET)
                previous = style
            cells.append(glyph)
        cells.append(_RESET)
        if 2 <= index < 2 + len(_WORDMARK):
            cells.extend((f"   \033[38;2;{rgb(theme['wordmark'])}m", _WORDMARK[index - 2], _RESET))
        rows.append(''.join(cells))
    print('\n'.join(rows), file=sys.stderr, flush=True)
