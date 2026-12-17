"""合成答复与真实PTY验证Markdown展示；任务、JSON原件及终端安全边界保持。"""
from io import StringIO
import json
import re
import time
import subprocess
import sys
import unicodedata

import pytest

from shinku.angelos_cli import display


class Screen(StringIO):
    def isatty(self):
        return True


@pytest.fixture
def screen(monkeypatch):
    target = Screen()
    # pytest在setup/call之间切换捕获流；只为排版单测提供显式TTY，实际重定向另测。
    monkeypatch.setattr(display, '_stream', lambda: target)
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.setenv('COLUMNS', '80')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.delenv('CLICOLOR', raising=False)
    return target


def plain(text):
    return re.sub(r'\x1b\[[0-9;]*m', '', text)


def test_white_body_and_explicit_emphasis_have_different_styles(screen):
    pytest.importorskip('rich')
    rendered = display.agent_block('普通正文 **重点结论**，运行 `angelos status`。', color=True)
    assert '\x1b[37m普通正文 ' in rendered
    assert '\x1b[1;93m重点结论' in rendered
    assert '\x1b[1;96;48;5;235mangelos status' in rendered
    assert '**' not in plain(rendered) and '`' not in plain(rendered)
    assert '\x1b[36m普通正文' not in rendered


@pytest.mark.parametrize('setting,value', [('NO_COLOR', '1'), ('CLICOLOR', '0')])
def test_no_color_keeps_layout_without_any_ansi(screen, monkeypatch, setting, value):
    pytest.importorskip('rich')
    monkeypatch.setenv(setting, value)
    text = display.agent_block('**重点**\n\n- 第一项\n- 第二项', color=True)
    assert '\x1b' not in text and '**' not in text
    assert '第一项' in text and '第二项' in text


def test_redirected_stream_keeps_original_markdown_even_when_original_stdout_is_tty(monkeypatch):
    monkeypatch.setattr(sys, '__stdout__', Screen())
    monkeypatch.setattr(sys, 'stdout', StringIO())
    monkeypatch.setenv('TERM', 'xterm-256color')
    assert display.agent_block('**原文** `command`', color=True) == '┃ 我 **原文** `command`'


def test_dumb_terminal_and_missing_rich_keep_readable_fallback(screen, monkeypatch):
    monkeypatch.setenv('TERM', 'dumb')
    assert display.agent_block('**原文**', color=True) == '┃ 我 **原文**'
    monkeypatch.setenv('TERM', 'xterm-256color')
    import builtins
    original = builtins.__import__
    def without_rich(name, *args, **kwargs):
        if name == 'rich' or name.startswith('rich.'):
            raise ImportError('synthetic dependency absence')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_rich)
    assert plain(display.agent_block('**原文**', color=True)) == '┃ 我 **原文**'


def test_untrusted_markdown_cannot_emit_cursor_clipboard_or_hyperlink_controls(screen):
    pytest.importorskip('rich')
    text = '\x1b[2J\x1b]52;c;YQ==\x07\u202e **重点** [网页](https://example.invalid)\n\n```sh\nprintf hello\n```'
    rendered = display.agent_block(text, color=True)
    assert '\x1b' not in plain(rendered)
    assert '\u202e' not in rendered
    assert 'https://example.invalid' in plain(rendered)
    assert 'printf hello' in plain(rendered)


def test_narrow_cjk_terminal_aligns_continuations_and_preserves_code(screen, monkeypatch):
    pytest.importorskip('rich')
    monkeypatch.setenv('COLUMNS', '36')
    sample = '# 合成标题\n\n这是一段用于检查中文自动换行和续行对齐的普通正文。\n\n> 引用内容\n\n```python\nprint("ok")\n```\n\n| 项目 | 状态 |\n| --- | --- |\n| 资料 | 已核对 |'
    lines = plain(display.agent_block(sample, color=True)).splitlines()
    assert lines[0].startswith('┃ 我 ')
    assert all(line.startswith('     ') for line in lines[1:])
    def width(line):
        return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in {'W', 'F'} else 1 for c in line)
    assert all(width(line) <= 36 for line in lines)
    assert 'print("ok")' in '\n'.join(lines) and '已核对' in '\n'.join(lines)


def test_json_on_tty_preserves_markdown_and_original_status(screen, capsys):
    value = {'reference': 'synthetic/turn', 'status': 'partial', 'reply': '**尚未完成** `command`'}
    display.emit(value, as_json=True)
    output = capsys.readouterr().out
    assert json.loads(output) == value
    assert '\x1b' not in output and display.exit_status(value) == 5


@pytest.mark.parametrize('reply', ['', '**待你决定**，请选择 `继续`。', '已核对资料。'])
def test_pending_question_renders_once_with_a_visible_label(screen, capsys, reply):
    pytest.importorskip('rich')
    question = '**待你决定**，请选择 `继续`。'
    value = {'reference': 'synthetic/turn', 'status': 'waiting_user',
             'reply': reply, 'question': {'text': question}}
    display.emit(value)
    rendered = capsys.readouterr().out
    text = plain(rendered)
    assert text.count('待你决定') == 1 and text.count('需要回答：') == 1
    assert '\x1b[1;93m待你决定' in rendered
    assert '**' not in text and '`' not in text
    if reply == '已核对资料。':
        assert text.count(reply) == 1 and text.index(reply) < text.index('需要回答：')


@pytest.mark.parametrize('body,emphasis', [('**尚未验证：**正文', '尚未验证：'),
                                         ('这是**“重点”**说明', '“重点”')])
def test_chinese_punctuation_next_to_strong_is_rendered(screen, body, emphasis):
    pytest.importorskip('rich')
    text = display.agent_block(body, color=True)
    assert '\x1b[1;93m' + emphasis in text and '**' not in plain(text)


def test_chinese_strong_extension_preserves_escaped_markers_and_code(screen):
    pytest.importorskip('rich')
    body = r'\*\*字面：\*\*正文' + '\n\n`**代码：**正文`\n\n```text\n**原样：**正文\n```'
    text = display.agent_block(body, color=True)
    assert '**字面：**正文' in plain(text)
    assert '**代码：**正文' in plain(text) and '**原样：**正文' in plain(text)
    assert '\x1b[1;93m' not in text


def test_real_tty_final_history_and_watch_share_markdown_without_reexecution(tmp_path, monkeypatch):
    pytest.importorskip('rich')
    from test_angelos_cli import FINAL, server_at, invoke, command, environment
    from test_angelos_cli_terminal import terminal
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.setenv('COLUMNS', '80')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.delenv('CLICOLOR', raising=False)
    sample = '普通正文 **重点结论**，运行 `angelos status`。\n\n```python\nprint("ok")\n```'
    decision = {**FINAL, 'text': sample}
    with server_at(tmp_path / 'server', decisions=[decision]) as (url, bench, _, _, runtime):
        with terminal(url, tmp_path) as (process, send, until):
            until('你> ')
            send('合成排版任务\n')
            first = until('重点结论') + until('print') + until('你> ')
            assert '\x1b[1;93m重点结论' in first and '**重点结论**' not in first
            for slash_command in ['/history', '/watch']:
                send(slash_command + '\n')
                text = until('重点结论') + until('print') + until('你> ')
                assert '\x1b[1;93m重点结论' in text and 'angelos status' in text
            send('/quit\n')
            assert process.wait(4) == 0
        assert len(runtime.calls) == 1
        cid = bench.store.conversation_summaries()[0]['id']
        with terminal(url, tmp_path, 'history', cid) as (process, _, until):
            text = until('print')
            assert '\x1b[1;93m重点结论' in text and '**重点结论**' not in text
            assert process.wait(4) == 0
        # JSON 保留归档页原文。实时接口先看到完成时，等待工作台自己的归档观察周期。
        deadline = time.monotonic() + 8
        while True:
            _, history = invoke(url, tmp_path, 'history', cid)
            if history['items'][0]['turn']['stage'] == 'finished':
                break
            assert time.monotonic() < deadline, '工作台未归档已完成的轮次'
            time.sleep(.05)
        redirected = subprocess.run(command(url, tmp_path, 'history', cid), env=environment(),
                                    capture_output=True, text=True, timeout=5, check=True)
        assert json.loads(redirected.stdout)['items'][0]['turn']['id'] == history['items'][0]['turn']['id']
        assert '**重点结论**' in redirected.stdout and '\x1b' not in redirected.stdout
        # 精确任务接口仍交付原Markdown，而非已经着色的终端字符串。
        _, result = invoke(url, tmp_path, 'attach', cid)
        assert result['reply'] == sample and len(runtime.calls) == 1
