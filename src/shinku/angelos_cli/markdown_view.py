"""将已消毒的答复投影为终端Markdown；不读取会话、不执行正文或判断任务状态。

Rich是可选显示依赖。仅交互终端进入此模块；没有依赖时由display退回原文。
所有ANSI样式由渲染器生成，禁用OSC超链接，模型提供的地址仅作为可见文本。
"""
from io import StringIO
import re


CJK_PUNCTUATION = '，。！？：；、（）【】《》〈〉「」『』“”‘’'


def _chinese_strong(state, silent):
    """补足中文标点紧贴粗体的定界；代码、转义仍先由Markdown解析器处理。

    只调整双星号在中文标点旁的开闭资格，不改原文字节或全局解析器，后续配对仍用
    markdown-it原有emphasis规则。这样`**标签：**正文`可强调，代码里的星号不受影响。
    """
    if silent or not state.src.startswith('**', state.pos):
        return False
    scanned = state.scanDelims(state.pos, True)
    if scanned.length != 2:
        return False
    before = state.src[state.pos - 1] if state.pos else ' '
    after = state.src[state.pos + 2] if state.pos + 2 < state.posMax else ' '
    cjk = lambda char: '\u3400' <= char <= '\u9fff'
    close = before in CJK_PUNCTUATION and cjk(after)
    opening = cjk(before) and after in CJK_PUNCTUATION
    if not (close or opening):
        return False
    from markdown_it.rules_inline.state_inline import Delimiter
    for _ in range(2):
        token = state.push('text', '', 0)
        token.content = '*'
        state.delimiters.append(Delimiter(marker=ord('*'), length=2,
            token=len(state.tokens) - 1, end=-1,
            open=scanned.can_open or opening, close=scanned.can_close or close))
    state.pos += 2
    return True


def render_markdown(body, *, width, color):
    """返回带排版的字符串；缺少可选依赖返回None，不影响基本客户端使用。"""
    try:
        from rich.console import Console
        from rich.markdown import Markdown
        from rich.theme import Theme
    except ImportError:
        return None

    # 普通正文白色；只按显式Markdown标记强调，不用成功/失败关键词猜测状态。
    theme = Theme({
        'markdown.text': 'white', 'markdown.paragraph': 'white',
        'markdown.strong': 'bold bright_yellow', 'markdown.em': 'italic white',
        'markdown.emph': 'italic white', 'markdown.code': 'bold bright_cyan on grey15',
        'markdown.code_block': 'white', 'markdown.block_quote': 'bright_black',
        'markdown.list': 'white', 'markdown.item': 'white',
        'markdown.item.bullet': 'bold bright_yellow', 'markdown.item.number': 'bright_yellow',
        'markdown.h1': 'bold bright_yellow', 'markdown.h2': 'bold bright_yellow',
        'markdown.h3': 'bold bright_yellow', 'markdown.h4': 'bold white',
        'markdown.h5': 'bold white', 'markdown.h6': 'white',
        'markdown.link': 'underline bright_blue', 'markdown.link_url': 'bright_blue',
        'markdown.table.border': 'bright_black', 'markdown.table.header': 'bold bright_yellow',
    })
    buffer = StringIO()
    console = Console(file=buffer, width=max(1, width), force_terminal=color,
                      color_system='256' if color else None, no_color=not color,
                      theme=theme, legacy_windows=False, highlight=False)
    markdown = Markdown(body, style='white', code_theme='monokai', hyperlinks=False)
    if re.search(r'\*\*[' + re.escape(CJK_PUNCTUATION) + r']|[' + re.escape(CJK_PUNCTUATION) + r']\*\*', body):
        from markdown_it import MarkdownIt
        parser = MarkdownIt().enable('strikethrough').enable('table')
        parser.inline.ruler.before('emphasis', 'chinese_strong', _chinese_strong)
        markdown.parsed = parser.parse(body)
    console.print(markdown, end='')
    return buffer.getvalue().rstrip('\n')
