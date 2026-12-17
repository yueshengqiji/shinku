"""答复正文不得被静默吞掉：时序竞态要么继续等，要么显式告知缺项并给出恢复入口。

这些用例只驱动公开投影函数，不启动宿主、不写真实会话。
"""
import io
import sys

import pytest

from shinku.angelos_cli import display


TEXT = '主管，这是本轮要显示的答复正文。'


def turn(reply='', *, task_id='agent:t', version=3, attempt=1, stage='completed',
         status='partial', delivery=None, verification=None):
    return {'id': 'turn1', 'task_id': task_id, 'stage': stage, 'model': 'm',
            'reply': reply,
            'view': {'attempt': attempt, 'version': version},
            'result': {'task_id': task_id, 'attempt': attempt, 'version': version,
                       'scope': {'session': 'angelos:cid1'}},
            'presentation': {'available': True, 'status': status, 'attempt': attempt,
                             'version': version,
                             'delivery': delivery or {'sent': False, 'status': 'not_recorded'},
                             'verification': verification or {'status': 'not_verified'}}}


def test_reply_is_kept_when_round_current():
    value = display.snapshot('cid1', turn(TEXT))
    assert value['reply'] == TEXT and not value['active'] and not value['result_pending']
    assert display.reply_missing(value) is False


def test_current_but_empty_reply_keeps_waiting_instead_of_printing_status_only():
    """轮次已结束、正文尚未落盘：必须继续等原件，不能当一个没有正文的完成结果返回。"""
    value = display.snapshot('cid1', turn(''))
    assert value['result_pending'] is True and value['active'] is True


def test_empty_reply_is_never_rendered_as_silent_success():
    captured = io.StringIO()
    real = sys.stdout
    sys.stdout = captured
    try:
        value = display.snapshot('cid1', turn(''))
        value.update(active=False, result_pending=False)  # 模拟观察上限到点后的最终形态
        display.emit(value)
    finally:
        sys.stdout = real
    out = captured.getvalue()
    assert '没有可显示的答复正文' in out and '/watch' in out


def test_reply_missing_excludes_question_and_read_error():
    settled = display.snapshot('cid1', turn(''))
    settled.update(active=False, result_pending=False)
    assert display.reply_missing(settled) is True
    asked = dict(settled, question={'text': '选哪个？'})
    assert display.reply_missing(asked) is False
    failed = dict(settled, reason='read_error')
    assert display.reply_missing(failed) is False


def test_no_reply_terminal_states_are_not_shown_as_still_running():
    """已取消/失败/待答本来就不产生正文：不能被当成「正文未落盘仍在等」。

    回归依据：一旦把 empty_reply 判据扩到所有终态，cancel 的投影 active 变 True，
    exit_status 由 6（已取消）变成 7（仍在进行），CLI 会把已取消任务显示成还在跑。
    """
    for state in ('canceled', 'failed', 'waiting_user'):
        value = display.snapshot('cid1', turn('', status=state))
        assert value['status'] == state
        assert value['active'] is False and value['result_pending'] is False, state
        assert display.exit_status(value) != 7, state
    assert display.exit_status(display.snapshot('cid1', turn('', status='canceled'))) == 6


def test_completed_without_text_still_waits_for_the_original():
    """completed 但正文为空，仍属「正文未落盘」，必须继续等原件而不是静默成功。"""
    value = display.snapshot('cid1', turn('', status='completed'))
    assert value['status'] == 'completed'
    assert value['result_pending'] is True and value['active'] is True
