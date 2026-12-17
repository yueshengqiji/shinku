"""资料恢复拒绝经真实 HTTP 到 CLI；不向正式服务提交任务。"""
from types import SimpleNamespace

import pytest

from shinku.angelos_cli.client import CLIError
from shinku.angelos_cli.display import emit, material_problem
from shinku.angelos_cli.interactive import input_toolbar
from shinku.angelos_cli.live_input import LiveInput
from shinku.agent_runtime.materials import MaterialSource
from test_angelos_cli import WAIT, FINAL, server_at, session_for


def test_expired_external_source_is_named_and_answer_is_saved_over_http(tmp_path, capsys):
    with server_at(tmp_path, decisions=[WAIT, FINAL]) as (url, bench, host, tool, runtime):
        session = session_for(url, tmp_path)
        cid = session.new_conversation()
        initial = session.submit(cid, '合成资料核对。')
        waiting = session.watch(cid, initial['turn_id'], interval=.01)
        service = host.service
        task = service.task_store.read_current(waiting['task_id'], requester=host.requester, session='angelos:' + cid)
        row = service.materials.retain(task, MaterialSource('external-config', 'document', '需重新取得的外部配置'), authorization_ref='fixture')
        task.setdefault('material_package', {}).setdefault('items', []).append(row)
        service.task_store.save(task)
        now = service.task_store.clock() + 7200
        service.task_store.clock = lambda: now
        waiting = session.observe(cid, initial['turn_id'])
        with pytest.raises(CLIError) as failure:
            session.control(waiting, 'answer', '中文')
        assert 'external-config' in str(failure.value) and '重新核验' in str(failure.value)
        current = session.observe(cid, initial['turn_id'])
        assert current['question']['answer_received'] is True
        assert current['material_issues'][0]['source_id'] == 'external-config'
        assert '重新核验' in input_toolbar(current) and '相同答案重试' not in input_toolbar(current)
        emit(current)
        shown = capsys.readouterr().out
        assert 'external-config' in shown and '重复相同回答不会自动修复' in shown
        assert '可重试相同答案' not in shown
        assert len(runtime.calls) == 1 and tool.calls == 0


def test_same_question_diagnostic_change_is_displayed_once():
    live = LiveInput()
    recorder = SimpleNamespace(notify=lambda *_: None, say=lambda *_: None)
    base = {'conversation_id': 'c', 'turn_id': 't', 'attempt': 1, 'status': 'waiting_user', 'active': False,
            'question': {'id': 'q:fixture', 'text': '继续吗？'}}
    try:
        first = []
        live.record(recorder, base, first)
        blocked = {**base, 'question': {**base['question'], 'answer_received': True},
                   'question_error': 'material_source_expired_or_revoked',
                   'material_issues': [{'source_id': 'external-config', 'reason': 'material_source_expired_or_revoked'}]}
        changed = []
        live.record(recorder, blocked, changed)
        assert any(fn is emit for fn, _ in first) and any(fn is emit for fn, _ in changed)
        again = []
        live.record(recorder, blocked, again)
        assert again == []
    finally:
        live.controls.shutdown(wait=True)


def test_material_diagnostic_does_not_turn_source_text_into_terminal_control():
    value = {'material_issues': [{'source_id': '\x1b[2Jexternal-config'}]}
    assert '\x1b' not in material_problem(value)


def test_old_question_error_is_not_projected_onto_a_new_question():
    from shinku.angelos_cli.display import snapshot
    turn = {'id': 't', 'stage': 'waiting_user', 'question': {'id': 'q:new', 'text': '新问题'},
            'question_error_id': 'q:old', 'question_error': 'material_source_expired_or_revoked',
            'question_material_issues': [{'source_id': 'old-source'}]}
    current = snapshot('c', turn)
    assert current['question_error'] == '' and current['material_issues'] == []
