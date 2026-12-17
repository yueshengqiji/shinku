"""聊天输入。统一处理常驻输入框、逐行降级和粘贴语义，返回正文及其是否按字面发送。"""
import os
import sys

from .chat_output import write_line
from .client import CLIError
from .display import agent_block, notice, paint, user_block
from .line_editor import prompt_line


MAX_INPUT_CHARS = 12000

# 交互模式全部已实现的斜杠命令（含 /paste 子模式命令），供首行 / 补全使用。
SLASH_COMMANDS = (
    ('/help', '查看命令帮助'),
    ('/quit', '退出终端（后台任务继续）'),
    ('/exit', '退出终端（后台任务继续）'),
    ('/models', '列出模型或刷新模型目录'),
    ('/model', '查看或切换会话模型'),
    ('/compact', '手动压缩会话历史'),
    ('/compress', '手动压缩会话历史（同 /compact）'),
    ('/new', '新建会话'),
    ('/attach', '按会话 ID 切换会话'),
    ('/back', '返回会话选择'),
    ('/sessions', '列出当前目录会话'),
    ('/workspace', '查看或切换工作区'),
    ('/workspaces', '查看或切换工作区（同 /workspace）'),
    ('/queue', '排队或查看会话输入箱'),
    ('/steer', '插入当前任务'),
    ('/withdraw', '撤回排队消息'),
    ('/release', '放行暂停的队首'),
    ('/approve', '批准当前已展示的调用'),
    ('/deny', '拒绝当前已展示的调用'),
    ('/requests', '查看本机提交定位记录'),
    ('/permissions', '查看或切换共享宿主权限'),
    ('/history', '查看最近对话历史'),
    ('/usage', '查看用量统计'),
    ('/agents', '下一任务子代理开关、分工详情或单独取消'),
    ('/status', '查看当前轮次快照'),
    ('/watch', '接回当前任务观察'),
    ('/resume', '继续原任务，可附当前会话的轮次 ID'),
    ('/cancel', '显式取消当前任务'),
    ('/answer', '回答宿主等待的问题'),
    ('/supplement', '向等待中任务补充要求'),
    ('/artifacts', '查看当前任务文件产物'),
    ('/code', '用 Vim 查看本轮代码或补丁'),
    ('/edit', '用 Vim 编辑该步骤的当前文件'),
    ('/tools', '查看工具调用回执'),
    ('/thinking', '打开当前轮次的模型思考窗口'),
    ('/paste', '进入显式多行粘贴模式'),
    ('/send', '提交 /paste 多行输入'),
    ('/abort', '放弃 /paste 多行输入'),
)

BOTTOM_TOOLBAR_TEXT = 'Enter 发送 · Alt+Enter/Ctrl+J 换行 · / 命令补全 · Ctrl+C 清空 · Ctrl+D 退出'


def echo(kind, body):
    """按聊天记录样式显示已提交的正文，让终端回显与输入框重绘保持独立。"""
    rendered = user_block(body, color=True) if kind == 'user' else agent_block(body, color=True)
    write_line(rendered, flush=True)


def match_slash_commands(text, full_text=None):
    """按首行前缀匹配斜杠命令；仅首行、以 / 开头且尚未出现空白时触发补全。"""
    whole = text if full_text is None else full_text
    if '\n' in whole or '\r' in whole:
        return []
    if not text.startswith('/') or ' ' in text or '\t' in text:
        return []
    prefix = text.lower()
    return [(cmd, desc) for cmd, desc in SLASH_COMMANDS if cmd.startswith(prefix)]


def _load_prompt_toolkit():
    """延迟导入 prompt_toolkit；纯标准库环境缺失时返回 None 以触发无缝降级。"""
    try:
        import prompt_toolkit
    except ImportError:
        return None
    return prompt_toolkit


def use_prompt_toolkit():
    """判断当前终端是否满足内联多行输入箱条件；任一不满足即回退至 _edit_line。

    已知边界：TERM 为空或 dumb 时 prompt_toolkit 的终端查询可能挂起，必须主动降级；
    显式设置 ANGELOS_CLI_PLAIN_INPUT=1 时强制走标准库编辑器，便于脚本或兼容终端使用。
    """
    if os.environ.get('ANGELOS_CLI_PLAIN_INPUT') == '1':
        return False
    term = os.environ.get('TERM', '').strip().lower()
    if term in {'', 'dumb'}:
        return False
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return False
    return _load_prompt_toolkit() is not None


def editor_message(line, pasted):
    """在聊天循环内校验正文；只有手输的 /paste 才会转入逐行粘贴。"""
    if len(line) > MAX_INPUT_CHARS:
        raise CLIError('input_too_large', f'输入内容超过{MAX_INPUT_CHARS}字，已放弃本次输入。')
    if line.strip():
        echo('user', line)
    return line, pasted


def read_message(_box=None):
    """降级终端在前台读取一条消息。"""
    line = prompt_line(paint('你> ', 'user'))
    echo('user', line)
    if line.strip() != '/paste':
        return line, False
    return paste_lines()


def paste_lines():
    notice('多行输入；/send 发送，/abort 放弃。')
    lines = []
    while True:
        line = prompt_line(paint('… ', 'user'))
        echo('user', line)
        if line == '/abort':
            return '', True
        if line == '/send':
            return '\n'.join(lines), True
        lines.append(line)
        if sum(map(len, lines)) + len(lines) > MAX_INPUT_CHARS:
            raise CLIError('input_too_large', f'多行内容超过{MAX_INPUT_CHARS}字，已放弃本次输入。')
