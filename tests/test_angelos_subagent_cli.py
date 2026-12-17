"""真实 HTTP、CLI 和终端模式授权；默认不调用真实模型或生产服务。"""
from types import SimpleNamespace
import pytest

from shinku.angelos_cli.client import CLIError
from shinku.angelos_cli.subagents import agents_command, progress_lines
from test_angelos_cli import server_at, session_for, invoke, FINAL
from test_angelos_cli_terminal import terminal


def test_next_mode_is_consumed_once_and_plain_request_does_not_enroll(tmp_path):
    with server_at(tmp_path, decisions=[FINAL, {**FINAL, 'text': '第二项独立答复。'}]) as (url, bench, host, _, runtime):
        session = session_for(url, tmp_path)
        cid = session.new_conversation()
        agents_command(session, cid, None, 'on')
        value = session.submit(cid, '第一项合成任务')
        session.watch(cid, value['turn_id'], timeout=5, interval=.01)
        first = bench.store.turn(cid, value['turn_id'])
        assert first['subagents_enabled'] is True and not session.next_subagents
        value = session.submit(cid, '第二项合成任务')
        session.watch(cid, value['turn_id'], timeout=5, interval=.01)
        assert not bench.store.turn(cid, value['turn_id']).get('subagents_enabled')
        assert len(runtime.calls) == 2


def test_headless_run_option_enrolls_only_requested_task(tmp_path):
    with server_at(tmp_path, decisions=[FINAL]) as (url, bench, host, _, runtime):
        out, result = invoke(url, tmp_path, 'run', '--agents', '检查合成内容')
        assert out.returncode == 0, result
        cid, tid = result['reference'].split('/')
        assert bench.store.turn(cid, tid)['subagents_enabled'] is True
        assert len(runtime.calls) == 1


@pytest.mark.parametrize('plain', [True, False])
def test_real_terminal_arms_then_clears_mode_after_submission(tmp_path, plain):
    with server_at(tmp_path, decisions=[FINAL, {**FINAL, 'text': '第二项独立答复。'}]) as (url, bench, host, _, runtime):
        with terminal(url, tmp_path, plain_input=plain) as (process, send, until):
            until('你>')
            send('/agents on\r')
            until('下一项直接提交的任务允许使用只读子代理')
            send('第一项合成任务\r')
            until(FINAL['text'])
            send('第二项合成任务\r')
            until('第二项独立答复。')
            send('/quit\r'); assert process.wait(4) == 0
        cid = bench.store.conversation_summaries()[0]['id']
        turns = bench.store.read('conversation', cid)['turns']
        assert turns[0]['subagents_enabled'] is True
        assert not turns[1].get('subagents_enabled')
        assert len(runtime.calls) == 2


def test_mode_cannot_be_enabled_on_busy_task_and_progress_is_sanitized():
    session = SimpleNamespace()
    with pytest.raises(CLIError, match='当前任务'):
        agents_command(session, 'c', {'active': True}, 'on')
    value = {'progress': {'subagents': [{'child_id': 'a', 'status': 'running',
        'goal': '\x1b[31m伪造\n终端', 'budget': {}, 'last_receipt': {'name': 'read', 'status': 'ok'}}]}}
    lines = list(progress_lines(value))
    assert len(lines) == 1 and '\x1b' not in lines[0][2] and '\n' not in lines[0][2]


def test_submit_location_is_not_terminal_task_not_found_during_admission():
    from shinku.angelos_cli.display import snapshot, exit_status
    turn = {'id': 't', 'task_id': 'agent:t', 'stage': 'submitting', 'read_error': 'task_not_found'}
    value = snapshot('c', turn)
    assert value['active'] and exit_status(value) == 7
    assert not value['reply'] and not value['verification']
    # 宿主接纳已结束但任务确实缺失时，保留未知，不无限等待或自动再次提交。
    value = snapshot('c', {**turn, 'stage': 'executing'})
    assert not value['active'] and value['status'] == 'unknown' and exit_status(value) == 4
