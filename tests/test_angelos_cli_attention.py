"""待回答与恢复显示的回归：保留宿主状态，只检查真实 CLI 分派与显示。"""
from types import SimpleNamespace

import pytest

from shinku.angelos_cli.chat_output import collect_output
from shinku.angelos_cli.interactive import _conversation
from shinku.angelos_cli.live_input import LiveInput
from shinku.angelos_cli.session import WatchCursor, render_progress
from test_angelos_cli_markdown import screen, plain


@pytest.mark.parametrize('action', ['answer', 'resume'])
def test_fast_control_result_delivers_progress_before_marking_finished(action):
    waiting = {'reference': 'c/t', 'conversation_id': 'c', 'turn_id': 't', 'attempt': 1,
               'active': False, 'status': 'waiting_user', 'question': {'id': 'q:fixture', 'text': '继续吗？'}}
    completed = {**waiting, 'attempt': 2, 'status': 'completed', 'question': None,
                 'reply': '完成合成输出。', 'progress': {'updates': {'rows': [
                     {'id': 'resumed-update', 'text': '回答后已核对合成资料。'}]}}}
    spoken = []
    session = SimpleNamespace(workspace_id=None, observe=lambda *_: waiting,
        control=lambda *_: completed, say=spoken.append, notify=lambda *_: None)
    live = LiveInput()
    page = SimpleNamespace(live=live, steer=False, render=lambda fn: fn())
    loop = _conversation(session, 'c', 1, None, page, origin=(waiting, None))
    try:
        next(loop)
        with collect_output() as output:
            loop.send(('/' + action + ' 继续', False))
        assert '回答后已核对合成资料。' in spoken
        assert '完成合成输出。' in output.getvalue()
        assert ('c', 't', 2) in live.finished
        again = []
        live.record(session, completed, again)
        assert again == [] and spoken.count('回答后已核对合成资料。') == 1
    finally:
        loop.close()
        live.controls.shutdown(wait=True)


def test_read_and_search_progress_are_visible_once_per_receipt():
    notifications = []
    session = SimpleNamespace(notify=lambda text, **_: notifications.append(text), say=lambda _: None)
    cursor = WatchCursor()
    value = {'active': True, 'status': 'running', 'progress': {'events': [
        {'id': 'read', 'source': 'executor', 'state': 'ok', 'text': '读取代码 · example.py：已取得回执'},
        {'id': 'search', 'source': 'executor', 'state': 'ok', 'text': '搜索项目文件：已取得回执'}]}}
    render_progress(session, value, cursor)
    render_progress(session, value, cursor)
    assert sum('读取代码' in text for text in notifications) == 1
    assert sum('搜索项目文件' in text for text in notifications) == 1


def test_submitting_answer_returns_scrolled_transcript_to_live_output():
    from shinku.angelos_cli.chat_screen import ChatScreen, _Transcript
    transcript = _Transcript()
    transcript.append('\n'.join('history ' + str(i) for i in range(35)))
    transcript.offset = 12
    dispatched = []
    # 直接调用真实输入处理入口，避免测试自身占有用户终端。
    screen = object.__new__(ChatScreen)
    screen.dispatch = SimpleNamespace(page=SimpleNamespace(transcript=transcript),
                                     start=lambda *args: dispatched.append(args))
    screen.editor = SimpleNamespace(text='/answer 继续', buffer=SimpleNamespace(reset=lambda **_: None))
    screen.log_window = SimpleNamespace(vertical_scroll=8)
    screen.app = SimpleNamespace(invalidate=lambda: None)
    screen._send('/answer 继续')
    transcript.append('new progress after answer')
    content = transcript.create_content(80, 20)
    assert transcript.offset == 0 and screen.log_window.vertical_scroll == 0
    assert 'new progress after answer' in ''.join(fragment[1] for fragment in content.get_line(content.line_count - 1))
    assert dispatched == [('/answer 继续', False, False)]


def test_question_block_is_amber_and_explains_answer_command(screen, capsys):
    from shinku.angelos_cli.display import emit
    emit({'reference': 'c/t', 'status': 'waiting_user', 'question': {'text': '请选择输出语言。'}})
    output = capsys.readouterr().out
    assert '\x1b[1;38;5;214m' in output
    assert '┌─ 需要回答：' in plain(output) and '└─ 使用 /answer 回答内容' in plain(output)
    assert plain(output).count('请选择输出语言。') == 1


def test_waiting_toolbar_and_saved_answer_keep_distinct_status():
    from shinku.angelos_cli.interactive import input_toolbar
    from shinku.angelos_cli.chat_screen import ChatScreen
    value = {'question': {'id': 'q:fixture'}}
    screen = object.__new__(ChatScreen)
    page = SimpleNamespace(value=value, toolbar=lambda: input_toolbar(value), transcript=SimpleNamespace(offset=0))
    screen.dispatch = SimpleNamespace(page=page)
    [(style, text)] = screen.toolbar_content()
    assert style == 'class:attention' and '任务已暂停' in text and '/answer 回答内容' in text
    value['question']['answer_received'] = True
    assert '尚未恢复' in input_toolbar(value)
    page.transcript.offset = 1
    assert 'Ctrl+End 返回最新' in screen.toolbar_content()[0][1]
    assert 'Enter 排队' in input_toolbar({'active': True})
