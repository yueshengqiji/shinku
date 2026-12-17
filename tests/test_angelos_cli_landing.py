"""启动页使用合成的宿主快照，不产生任务、授权操作或持久化写入。"""
from types import SimpleNamespace

from shinku.angelos_cli import landing
from shinku.angelos_cli.landing_theme import DEFAULTS, load_theme, theme_path


def test_theme_override_is_local_and_invalid_entries_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    path = theme_path()
    path.parent.mkdir()
    path.write_text('{"accent":"#abcdef","muted":"bad","wing_gold":"#112233"}')
    assert load_theme() == {**DEFAULTS, 'accent': '#abcdef', 'wing_gold': '#112233'}
    path.write_text('{')
    assert load_theme() == DEFAULTS


def test_home_scope_title_status_and_search(monkeypatch, capsys):
    rows = [dict(id=str(i), title=f'主题{i}', workspaceId='other') for i in range(8)]
    rows[-1]['workspaceId'] = 'local'
    rows[0].update(latestTask={'id': 'turn'}, latestPresentation={
        'status': 'partial', 'reason': 'task_checkpoint_required', 'attempt': 2, 'task_id': 'task'})
    snapshots = []
    def read(prompt):
        snapshots.append(capsys.readouterr().err)
        return ['/主题6', '1'][len(snapshots) - 1]
    monkeypatch.setattr('builtins.input', read)
    session = SimpleNamespace(workspace_id=None, boot={'conversations': rows, 'workspaces': []},
                              workspace_matches=lambda: [{'id': 'local'}],
                              history=lambda cid, limit: {'items': [{'turn': {'id': 'turn', 'text': '真实任务标题'}}]})
    assert landing.choose_session(session, []) == '6'
    home, search = snapshots
    assert '最近任务  真实任务标题' in home and '部分完成 · task_checkpoint_required' in home
    assert '1. 主题7' in home and '主题6' not in home and '6. ' not in home
    assert '标题搜索' in search and '1. 主题6' in search
    assert '\x1b' not in home


def test_attention_is_bound_to_current_attempt():
    row = {'id': 'c', 'latestPresentation': {'task_id': 't', 'attempt': 2, 'status': 'partial'}}
    assert landing._state(row, {('c', 't', 1)})[:2] == ('部分完成', 'muted')
    assert landing._state(row, {('c', 't', 2)})[:2] == ('待批准', 'attention')
    row['latestPresentation'].update(status='waiting_user', allowed_actions=[{'action': 'answer', 'allowed': True}])
    assert landing._state(row, set())[:2] == ('待回答', 'attention')
    assert landing._clip('中文标题', 5) == '中文…'
