"""真实PTY覆盖中文输入、多行、会话选择和中断；不是 --help 代替交互验收。"""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import struct
import subprocess
import termios
import threading
import time

import pytest

from test_angelos_cli import ROOT, server_at, command, environment, invoke, session_for, FINAL, WAIT, write


def _strip_ansi(text):
    """剥离终端 CSI/OSC 转义序列，便于断言可见文本。"""
    text = re.sub(r'\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)', '', text)
    return re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', text)


@contextmanager
def terminal(url, directory, *args, launcher=None, plain_input=True, extra_env=None):
    if os.name != 'posix':
        pytest.skip('PTY interactive checks require POSIX')
    master, slave = os.openpty()
    # 显式设定 PTY 窗口尺寸，避免 0x0 窗口影响 prompt_toolkit 底部栏与多行渲染。
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack('HHHH', 24, 100, 0, 0))
    argv = command(url, directory, *args)
    if launcher is not None:
        argv = [launcher, *argv[3:]]
    env = environment()
    if plain_input:
        # 既有单行 PTY 用例沿用纯标准库输入模式，确保降级路径与历史回归断言稳定覆盖。
        env['ANGELOS_CLI_PLAIN_INPUT'] = '1'
    else:
        env.pop('ANGELOS_CLI_PLAIN_INPUT', None)
        if not env.get('TERM') or env.get('TERM') == 'dumb':
            env['TERM'] = 'xterm-256color'
    if extra_env:
        for key, value in extra_env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
    process = subprocess.Popen(argv, stdin=slave, stdout=slave, stderr=slave,
                               env=env, start_new_session=True)
    os.close(slave)
    buffer = bytearray()
    cpr_buf = b''

    def _reply_cpr(chunk):
        """在 prompt_toolkit 模式下模拟真实终端应答 CPR 光标查询，使底栏与多行渲染即时生效。"""
        nonlocal cpr_buf
        if plain_input:
            return
        merged = cpr_buf + chunk
        parts = merged.split(b'\x1b[6n')
        if len(parts) > 1:
            for _ in range(len(parts) - 1):
                try:
                    os.write(master, b'\x1b[1;1R')
                except OSError:
                    break
            cpr_buf = parts[-1][-3:]
        else:
            cpr_buf = merged[-3:]

    def until(text, timeout=6):
        deadline = time.monotonic() + timeout
        wanted = text.encode()
        while wanted not in buffer and time.monotonic() < deadline:
            if select.select([master], [], [], .1)[0]:
                try:
                    data = os.read(master, 65536)
                except OSError:
                    break
                if not data:
                    break
                _reply_cpr(data)
                buffer.extend(data)
        assert wanted in buffer, buffer.decode(errors='replace')
        index = buffer.index(wanted) + len(wanted)
        consumed = bytes(buffer[:index]).decode(errors='replace')
        del buffer[:index]
        return consumed
    try:
        yield process, lambda text: os.write(master, text.encode()), until
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(4)
        os.close(master)


def test_tty_multiline_question_answer_and_session_picker(tmp_path):
    with server_at(tmp_path, decisions=[WAIT, FINAL]) as (url, bench, host, tool, runtime):
        with terminal(url, tmp_path) as (process, send, until):
            until('你> ')
            send('/paste\n第一行合成要求\n第二行合成要求\n/send\n')
            until('需要回答：')
            until('你> ')
            send('/answer 中文\n')
            until(FINAL['text']); until('你> ')
            send('/quit\n')
            assert process.wait(4) == 0
        assert len(runtime.calls) == 2
        rows = bench.store.conversation_summaries()
        cid = rows[0]['id']
        saved = bench.store.read('conversation', cid)['turns'][0]
        assert saved['text'] == '第一行合成要求\n第二行合成要求'
        with terminal(url, tmp_path) as (process, send, until):
            until('选择会话序号，Enter 新建：'); send('1\n')
            until(FINAL['text']); until('你> ')
            send('/quit\n'); assert process.wait(4) == 0
        assert len(runtime.calls) == 2


@pytest.mark.parametrize('plain_input', [False, True])
def test_question_answer_keeps_following_tool_progress_in_real_terminal(tmp_path, plain_input):
    """真实 HTTP 与 PTY 覆盖待答、翻阅、恢复、工具回执和最终交付；模型为离线夹具。"""
    from test_agent_recovery import write
    with server_at(tmp_path, decisions=lambda tool: [WAIT, write(tool), FINAL]) as (url, bench, host, tool, runtime):
        with terminal(url, tmp_path, plain_input=plain_input) as (process, send, until):
            until('你>')
            send('合成资料整理\r')
            until('需要回答：')
            until('使用 /answer 回答内容')
            if not plain_input:
                send('\x1b[5~')
            send('/answer 中文\r')
            until('回答已收到')
            # 全屏重绘可用光标右移复用相同字符；检查独立回执标记，工具身份另由账本核对。
            until('[tool]', timeout=8)
            until(FINAL['text'])
            send('/quit\r')
            assert process.wait(5) == 0
        assert len(runtime.calls) == 3 and tool.calls == 1
        cid = bench.store.conversation_summaries()[0]['id']
        [turn] = bench.store.read('conversation', cid)['turns']
        assert turn.get('question') is None and turn['view']['attempt'] == 2


def test_tty_ctrl_c_detaches_and_another_terminal_attaches_same_task(tmp_path):
    release = threading.Event(); calls = []
    def responder(**kw):
        calls.append(kw); release.wait(10); return FINAL
    with server_at(tmp_path, responder=responder) as (url, bench, host, tool, runtime):
        try:
            with terminal(url, tmp_path) as (process, send, until):
                until('你> '); send('合成慢任务\n'); until('正在等待模型返回')
                process.send_signal(signal.SIGINT)
                until('已断开观察'); until('你> ')
                send('/quit\n'); assert process.wait(4) == 0
            cid = bench.store.conversation_summaries()[0]['id']
            assert len(calls) == 1
            with terminal(url, tmp_path, 'attach', cid) as (process, send, until):
                until('正在等待模型返回'); release.set()
                until(FINAL['text']); until('你> ')
                send('/quit\n'); assert process.wait(4) == 0
            assert len(calls) == 1
        finally:
            release.set()


def test_tty_explicit_approval_causes_one_real_file_write(tmp_path):
    with server_at(tmp_path, decisions=lambda tool: [write(tool), FINAL], level='waw') as (url, bench, host, tool, runtime):
        with terminal(url, tmp_path) as (process, send, until):
            until('你> '); send('生成合成文件\n')
            until('批准本次调用？')
            assert tool.calls == 0 and not tool.path.exists()
            send('y\n'); until('工具回执'); until(FINAL['text']); until('你> ')
            send('/quit\n'); assert process.wait(4) == 0
        assert tool.calls == 1 and tool.path.read_text() == 'standalone agent verified'


def test_permission_switch_via_terminal_and_command_uses_shared_host_state(tmp_path):
    with server_at(tmp_path, level='he') as (url, bench, host, tool, runtime):
        # 同一宿主的网页控制接口应观察到终端切换；测试无需提交任务。
        from shinku.angelos_cli.client import Client
        observer = Client(url)
        with terminal(url, tmp_path) as (process, send, until):
            until('你> ')
            original = observer.get('/permissions')['permissions']
            send('/permissions\n')
            until('permissions'); until('你> ')
            assert observer.get('/permissions')['permissions']['revision'] == original['revision']
            send('/permissions WAW\n')
            until('宿主权限为 WAW'); until('你> ')
            assert observer.get('/permissions')['permissions']['level'] == 'waw'
            out, value = invoke(url, tmp_path, 'permissions', 'zayin')
            assert out.returncode == 0 and value['permissions']['level'] == 'zayin'
            out, value = invoke(url, tmp_path, 'permissions', 'invalid')
            assert out.returncode == 2 and value['error'] == 'invalid_permission_level'
            send('/permissions aleph\n')
            until('宿主权限为 ALEPH'); until('你> ')
            send('/quit\n')
            assert process.wait(4) == 0
        assert observer.get('/permissions')['permissions']['level'] == 'aleph'
        assert json.loads((tmp_path/'permissions.json').read_text()) == {'level': 'aleph'}
        assert not runtime.calls and not bench.store.conversation_summaries()


def test_pasted_slash_command_is_sent_as_task_text(tmp_path):
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        with terminal(url, tmp_path) as (process, send, until):
            until('你> '); send('/paste\n/cancel\n/send\n')
            until(FINAL['text']); until('你> ')
            send('/quit\n'); assert process.wait(4) == 0
        cid = bench.store.conversation_summaries()[0]['id']
        assert bench.store.read('conversation', cid)['turns'][0]['text'] == '/cancel'
        assert len(runtime.calls) == 1


def test_models_attribution_follows_actual_launcher_across_release_switch(tmp_path):
    """用真实安装器和终端复现版本差异；旧命令为合成夹具，不读取用户安装目录。"""
    from test_angelos_cli_install import installer

    tree = tmp_path/'source'
    package = tree/'src/shinku'
    shutil.copytree(ROOT/'src/shinku/angelos_cli', package/'angelos_cli', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT/'src/shinku/__init__.py', package/'__init__.py')
    entry = package/'angelos_cli/interactive.py'
    baseline = entry.read_text()
    anchor = "            if command == '/help':"
    assert baseline.count(anchor) == 1
    entry.write_text(baseline.replace(anchor, "            if command == '/models':\n"
        "                notice('SYNTHETIC-MODEL-LIST')\n                continue\n" + anchor))
    prefix = tmp_path/'install'
    historical = installer.install(tree, prefix)
    entry.write_text(baseline.replace(anchor, "            if command == '/models':\n"
        "                notice('SYNTHETIC-MODEL-REMOVED')\n                continue\n" + anchor))
    current = installer.install(tree, prefix)
    assert current['release'] != historical['release'] and current['backup']
    assert historical['release'] in Path(current['backup']).read_text()
    assert current['release'] in Path(current['command']).read_text()
    with server_at(tmp_path/'server') as (url, _, _, _, runtime):
        for launcher, expected in ((current['backup'], 'SYNTHETIC-MODEL-LIST'),
                                   (current['command'], 'SYNTHETIC-MODEL-REMOVED')):
            with terminal(url, tmp_path, launcher=launcher) as (process, send, until):
                until('你> '); send('/models\n'); until(expected); until('你> ')
                send('/quit\n'); assert process.wait(4) == 0
        assert not runtime.calls  # 两个版本都未提交任务，差异来自实际 CLI。


def test_startup_picker_attaches_cross_workspace_session(tmp_path):
    """用真实终端选择另一个工作区，且接回本身不执行新任务。"""
    from test_angelos_cli_install import installer

    launcher = installer.install(ROOT, tmp_path/'install')['command']
    other = tmp_path/'other'
    other.mkdir()
    with server_at(tmp_path/'server', decisions=[FINAL, FINAL]) as (url, _, _, _, runtime):
        for root, title in ((tmp_path, '合成本目录会话'), (other, '合成另一目录会话')):
            _, result = invoke(url, root, 'run', title)
            assert result['status'] == 'completed'
        _, listing = invoke(url, tmp_path, 'sessions', '--all')
        assert {r['title'] for r in listing['sessions']} == {'合成本目录会话', '合成另一目录会话'}
        other_id = next(r['id'] for r in listing['sessions'] if r['title'] == '合成另一目录会话')
        with terminal(url, tmp_path, launcher=launcher) as (process, send, until):
            screen = until('选择会话序号，Enter 新建：')
            assert '合成本目录会话' in screen
            choice = re.search(r'(\d+)\. 合成另一目录会话', screen)
            assert choice and '工作区 ' in screen and other_id not in screen
            send(choice[1]+'\n')
            until('会话 ' + other_id)
            until(FINAL['text'])
            until('你> '); send('/quit\n')
            assert process.wait(4) == 0
        own = next(r for r in listing['sessions'] if r['title'] == '合成本目录会话')
        with terminal(url, tmp_path, '--workspace', own['workspaceId']) as (process, send, until):
            screen = until('选择会话序号，Enter 新建：')
            assert '合成本目录会话' in screen and '合成另一目录会话' not in screen
            send('\n'); until('你> '); send('/quit\n')
            assert process.wait(4) == 0
        assert len(runtime.calls) == 2


def test_back_opens_fresh_picker_and_keeps_tasks_on_navigation(tmp_path):
    """从首次新建的会话返回，能找到后来新增的跨工作区会话，取消选择保留原聊天。"""
    other = tmp_path / 'other'
    other.mkdir()
    with server_at(tmp_path/'server', decisions=[FINAL, FINAL]) as (url, bench, _, _, runtime):
        with terminal(url, tmp_path) as (process, send, until):
            until('你> '); send('合成首轮任务\n')
            until(FINAL['text']); until('你> ')
            _, second = invoke(url, other, 'run', '合成另一工作区任务')
            cid = second['conversation_id']
            send('/back\n')
            screen = until('选择会话序号，Enter 新建：')
            assert '合成另一工作区任务' in screen and '合成首轮任务' in screen
            send('\x04'); until('已返回当前聊天。'); until('你> ')
            send('/history\n'); until('合成首轮任务'); until('你> ')
            send('/back\n'); until('选择会话序号，Enter 新建：')
            send('/合成另一工作区任务\n'); until('选择会话序号，Enter 新建：')
            send('1\n'); until('会话 ' + cid); until('你> ')
            send('/history\n'); until('合成另一工作区任务'); until('你> ')
            send('/back\n'); until('选择会话序号，Enter 新建：')
            send('\n'); until('下一条消息将新建会话。'); until('你> ')
            send('/quit\n'); assert process.wait(4) == 0
        assert len(bench.store.conversation_summaries()) == len(runtime.calls) == 2


@pytest.mark.parametrize('at_workspace_picker', [False, True])
def test_ctrl_d_exits_startup_picker_without_creating_or_submitting(tmp_path, at_workspace_picker):
    with server_at(tmp_path/'server') as (url, bench, _, _, runtime):
        client = session_for(url, tmp_path).client
        for name in ('工作区一', '工作区二'):
            client.post('/workspaces', {'name': name, 'path': str(tmp_path)})
        client.post('/conversations', {})
        sessions = bench.store.conversation_summaries()
        workspaces = client.bootstrap()['workspaces']
        with terminal(url, tmp_path) as (process, send, until):
            until('选择会话序号，Enter 新建：')
            if at_workspace_picker:
                send('\n')
                until('同一目录有多个工作区，请选择序号：')
            send('\x04')
            until('已退出终端，后台任务保持原状态。')
            assert process.wait(4) == 0
        assert bench.store.conversation_summaries() == sessions
        assert client.bootstrap()['workspaces'] == workspaces
        assert not runtime.calls


def test_startup_picker_paginates_and_only_resolves_ambiguity_for_new_session(tmp_path):
    """浏览历史不要求选择当前目录，回车新建才消解同目录的多工作区。"""
    with server_at(tmp_path/'server') as (url, _, _, _, runtime):
        client = session_for(url, tmp_path).client
        for name in ('合成工作区一', '合成工作区二'):
            client.post('/workspaces', {'name': name, 'path': str(tmp_path)})
        for number in range(51):
            cid = client.post('/conversations', {})['conversation']['id']
            client.post('/conversations/' + cid, {'title': f'历史会话{number:02}'})
        with terminal(url, tmp_path) as (process, send, until):
            first_page = until('选择会话序号，Enter 新建：')
            assert '历史会话50' in first_page and '历史会话00' not in first_page
            send('a\n')
            assert 'n. 下一页' in until('选择会话序号，Enter 新建：')
            send('n\n')
            second_page = until('选择会话序号，Enter 新建：')
            assert '历史会话40' in second_page and 'p. 上一页' in second_page
            send('p\n')
            assert '历史会话50' in until('选择会话序号，Enter 新建：')
            send('/历史会话00\n')
            assert '1. 历史会话00' in until('选择会话序号，Enter 新建：')
            send('\n')
            until('同一目录有多个工作区，请选择序号：')
            send('1\n'); until('你> '); send('/quit\n')
            assert process.wait(4) == 0
        assert not runtime.calls


@pytest.mark.parametrize('command_name', ['/workspace', '/workspaces'])
def test_workspace_command_selects_new_session_without_moving_old_one(tmp_path, command_name):
    other = tmp_path/'other'
    other.mkdir()
    with server_at(tmp_path/'server') as (url, bench, _, _, runtime):
        session = session_for(url, tmp_path)
        original = session.new_conversation()
        original_workspace = bench.store.conversation_meta(original)['workspaceId']
        selected = session.client.post('/workspaces', {'name': '合成目标工作区', 'path': str(other)})['workspace']
        with terminal(url, tmp_path, 'attach', original) as (process, send, until):
            until('你> ')
            send(command_name+'\n')
            screen = until('选择工作区序号，Enter 取消：')
            choice = re.search(r'(\d+)\. 工作区 合成目标工作区 · '+re.escape(selected['id']), screen)
            assert choice
            send(choice[1]+'\n')
            until('已选择工作区 合成目标工作区')
            until('你> ')
            assert not runtime.calls
            send('合成新工作区任务\n')
            until(FINAL['text']); until('你> ')
            send('/quit\n')
            assert process.wait(4) == 0
        assert bench.store.conversation_meta(original)['workspaceId'] == original_workspace
        assert bench.store.read('conversation', original)['turns'] == []
        newer = [r for r in bench.store.conversation_summaries() if r['id'] != original]
        assert len(newer) == 1 and newer[0]['workspaceId'] == selected['id']
        assert len(runtime.calls) == 1


def test_two_cli_processes_contend_for_write_but_other_session_runs(tmp_path):
    """宿主拥有在途写入门；退出观察不会解锁，结束后同会话可再提交。"""
    started, release = threading.Event(), threading.Event()
    calls = []
    def respond(**kw):
        calls.append(kw)
        if len(calls) == 1:
            started.set()
            assert release.wait(35)
        return FINAL
    # 两个 worker 才能区分会话写入限制与全局队列容量。
    with server_at(tmp_path/'server', responder=respond, max_workers=2) as (url, bench, _, _, _):
        session = session_for(url, tmp_path)
        first, other = session.new_conversation(), session.new_conversation()
        try:
            with subprocess.Popen(command(url, tmp_path, 'run', '--session', first, '--wait-timeout', '0',
                    '合成在途任务', '--json'), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, env=environment()) as owner:
                # 先等真实任务记录，再发竞争请求；不把按键文案或固定 sleep 当作加锁证据。
                try:
                    assert started.wait(5)
                    code, blocked = invoke(url, tmp_path, 'run', '--session', first, '竞争提交')
                    assert code.returncode == 1 and blocked['error'] == 'conversation_busy'
                    _, done = invoke(url, tmp_path, 'run', '--session', other, '独立会话任务')
                    assert done['status'] == 'completed' and len(calls) == 2
                finally:
                    if owner.poll() is None:
                        owner.send_signal(signal.SIGINT)
                    try:
                        stdout, stderr = owner.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        owner.kill()
                        owner.communicate()
                        raise
                assert owner.returncode == 130 and json.loads(stdout)['error'] == 'detached', stderr
            _, still_blocked = invoke(url, tmp_path, 'run', '--session', first, '退出后竞争提交')
            assert still_blocked['error'] == 'conversation_busy' and len(calls) == 2
            release.set()
            _, ended = invoke(url, tmp_path, 'attach', first)
            assert ended['status'] == 'completed'
            _, next_turn = invoke(url, tmp_path, 'run', '--session', first, '任务结束后提交')
            assert next_turn['status'] == 'completed' and len(calls) == 3
            assert len(bench.store.read('conversation', first)['turns']) == 2
        finally:
            release.set()


def test_prompt_toolkit_pty_multiline_paste_ctrl_c_and_ctrl_d(tmp_path):
    """真实 PTY 验收 prompt_toolkit 内联多行输入箱：Enter/Alt+Enter/Ctrl-J/粘贴/Ctrl-C/Ctrl-D。"""
    pytest.importorskip('prompt_toolkit')
    answers = ['收到第一项输入', '多行内容已收到', '已收到字面粘贴内容']
    with server_at(tmp_path, decisions=[{**FINAL, 'text': text} for text in answers]) as (url, bench, host, tool, runtime):
        with terminal(url, tmp_path, plain_input=False) as (process, send, until):
            first_screen = until('你>')
            # prompt_toolkit 底栏可能晚于主提示符逐块写入 PTY，未同时读到时继续等待底栏出现。
            if 'Alt+Enter' not in _strip_ansi(first_screen):
                first_screen += until('Alt+Enter')
            assert 'Alt+Enter' in _strip_ansi(first_screen)
            # 1) 单行 Enter 提交
            send('单行合成消息\r')
            until(answers[0])
            # 2) Alt+Enter 与 Ctrl-J 插入换行，最后 Enter 一次提交三行
            send('第一行\x1b\r第二行\n第三行\r')
            until(answers[1])
            # 3) BracketedPaste 粘贴以 / 开头的多行内容，必须作为正文提交而非执行 /cancel
            send('\x1b[200~/cancel\n第二行正文\x1b[201~\r')
            until(answers[2])
            # 4) Ctrl-C 清空未发送草稿但不退出
            send('将被清空的草稿\x03')
            assert process.poll() is None
            # 5) 非空时 Ctrl-D 忽略（不提交、不退出），随后 Ctrl-C 清空再空输入 Ctrl-D 退出
            send('保留草稿\x04')
            time.sleep(0.25)
            assert process.poll() is None
            send('\x03')
            send('\x04')
            assert process.wait(4) == 0
        cid = bench.store.conversation_summaries()[0]['id']
        texts = [turn['text'] for turn in bench.store.read('conversation', cid)['turns']]
        assert texts == [
            '单行合成消息',
            '第一行\n第二行\n第三行',
            '/cancel\n第二行正文',
        ]
        assert len(runtime.calls) == 3


def test_prompt_toolkit_pty_no_color_and_slash_command_submit(tmp_path):
    """验证 NO_COLOR=1 无色渲染兼容，以及输入完整斜杠命令按 Enter 直接执行。"""
    pytest.importorskip('prompt_toolkit')
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        with terminal(url, tmp_path, plain_input=False, extra_env={'NO_COLOR': '1'}) as (process, send, until):
            screen1 = until('你>')
            # NO_COLOR=1 下走 1-bit 无色深度，不应输出标准/256/真彩前景色 SGR 序列
            assert not re.search(r'\x1b\[(?:3[0-8]|4[0-8]|9[0-7]|10[0-7])(?:;[0-9;]+)?m', screen1)
            send('/permissions\r')
            until('"pending"')
            send('无色合成消息\r')
            until(FINAL['text'])
            send('/quit\r')
            assert process.wait(4) == 0
        cid = bench.store.conversation_summaries()[0]['id']
        assert [t['text'] for t in bench.store.read('conversation', cid)['turns']] == ['无色合成消息']
        assert len(runtime.calls) == 1


def test_prompt_toolkit_fallback_in_dumb_term_and_env_checks(tmp_path, monkeypatch):
    """验证 TERM=dumb、空 TERM、ANGELOS_CLI_PLAIN_INPUT=1 与缺包时自动回退纯标准库输入。"""
    from shinku.angelos_cli import prompt_input

    class _FakeTty:
        def isatty(self):
            return True

    monkeypatch.setattr(prompt_input.sys, 'stdin', _FakeTty())
    monkeypatch.setattr(prompt_input.sys, 'stdout', _FakeTty())
    monkeypatch.delenv('ANGELOS_CLI_PLAIN_INPUT', raising=False)
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.setattr(prompt_input, '_load_prompt_toolkit', lambda: {'dummy': True})
    assert prompt_input.use_prompt_toolkit() is True

    monkeypatch.setenv('ANGELOS_CLI_PLAIN_INPUT', '1')
    assert prompt_input.use_prompt_toolkit() is False
    monkeypatch.delenv('ANGELOS_CLI_PLAIN_INPUT', raising=False)

    monkeypatch.setenv('TERM', 'dumb')
    assert prompt_input.use_prompt_toolkit() is False
    monkeypatch.setenv('TERM', '')
    assert prompt_input.use_prompt_toolkit() is False
    monkeypatch.setenv('TERM', 'xterm-256color')

    monkeypatch.setattr(prompt_input, '_load_prompt_toolkit', lambda: None)
    assert prompt_input.use_prompt_toolkit() is False

    # 真实 PTY 在 TERM=dumb 下不得挂起，应直接回退纯标准库输入并正常完成对话。
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        with terminal(url, tmp_path, plain_input=False, extra_env={'TERM': 'dumb'}) as (process, send, until):
            until('你> ')
            send('降级合成消息\n')
            until(FINAL['text'])
            until('你> ')
            send('/quit\n')
            assert process.wait(4) == 0
        cid = bench.store.conversation_summaries()[0]['id']
        assert [t['text'] for t in bench.store.read('conversation', cid)['turns']] == ['降级合成消息']


def test_slash_commands_in_memory_history_and_read_byte_pending():
    """校验斜杠命令表及补全、InMemoryHistory 不落盘，以及 _read_byte 消费 _PENDING 回归。"""
    from shinku.angelos_cli import line_editor, prompt_input

    commands = [name for name, _ in prompt_input.SLASH_COMMANDS]
    assert len(commands) == len(set(commands))
    assert {'/steer', '/queue', '/withdraw', '/release', '/approve', '/deny'} <= set(commands)
    assert {'/code', '/edit'} <= set(commands)
    assert prompt_input.match_slash_commands('/think')[0][0] == '/thinking'
    assert [name for name, _ in prompt_input.match_slash_commands('/ba')] == ['/back']
    assert all(name.startswith('/') for name in commands)
    assert '/help' in commands and '/permissions' in commands and '/quit' in commands
    matched = [name for name, _ in prompt_input.match_slash_commands('/h')]
    assert '/help' in matched and '/history' in matched
    assert prompt_input.match_slash_commands('hello') == []

    pt = prompt_input._load_prompt_toolkit()
    if pt is not None:
        # 仅核对历史对象类型，不启动终端事件循环
        history = pt.history.InMemoryHistory()
        assert type(history).__name__ == 'InMemoryHistory'
        assert not hasattr(history, 'filename')

    # 验证 _read_byte 先消费 _PENDING 缓冲，再读取文件描述符（防重复定义回归）
    r_fd, w_fd = os.pipe()
    saved_pending = list(line_editor._PENDING)
    try:
        line_editor._PENDING.clear()
        line_editor._PENDING.extend([b'A', b'B'])
        os.write(w_fd, b'C')
        assert line_editor._read_byte(r_fd) == b'A'
        assert line_editor._read_byte(r_fd) == b'B'
        assert line_editor._read_byte(r_fd) == b'C'
    finally:
        line_editor._PENDING.clear()
        line_editor._PENDING.extend(saved_pending)
        os.close(r_fd)
        os.close(w_fd)


def test_thinking_window_follows_bound_turn_and_quit_leaves_task_running(tmp_path):
    """真实 HTTP 与 PTY：打开空窗口，宿主追加后原位可见，关闭只断开观察。"""
    pytest.importorskip('prompt_toolkit')
    started, release = threading.Event(), threading.Event()

    def responder(**kwargs):
        started.set()
        release.wait(20)
        return FINAL

    with server_at(tmp_path, responder=responder) as (url, bench, host, tool, runtime):
        try:
            session = session_for(url, tmp_path)
            cid = session.new_conversation()
            turn = session.submit(cid, '合成任务', request_key='live')
            assert started.wait(5)
            binding = bench.store.turn(cid, 'live')['task_id']
            with terminal(url, tmp_path, 'thinking', turn['reference'], plain_input=False) as (proc, send, until):
                until('等待供应商')
                host.reasoning_view.append(binding, 'VISIBLE-FIXTURE', model='model-fixture')
                until('VISIBLE-FIXTURE')
                send('q')
                assert proc.wait(5) == 0
            assert session.observe(cid, 'live')['active']
            _, data = invoke(url, tmp_path, 'thinking', turn['reference'])
            assert [r['text'] for r in data['reasoning'] if r['text']] == ['VISIBLE-FIXTURE']
        finally:
            release.set()
        session.watch(cid, 'live', timeout=5, interval=.03)
        with terminal(url, tmp_path, 'chat', '--session', cid,
                      extra_env={'TERM': 'xterm-256color'}) as (proc, send, until):
            until('你> ')
            send('/thinking\n')
            until('VISIBLE-FIXTURE')
            send('q')
            until('你> ')
            send('/quit\n')
            assert proc.wait(5) == 0
