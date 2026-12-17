"""I1 展示索引的启动升级、查询成本和快照绑定，不读归档或触发执行。"""
import json
import copy
import sqlite3

import pytest

from shinku.angelos.store import WorkbenchStore
from shinku.angelos import workbench_migrations, workbench_queries, live_activity
from shinku.angelos.workbench import Workbench
from shinku.angelos.workbench_presentation import project_turn, present_conversation
from test_angelos_maint_a_queries import record, write
from test_angelos_maint_i1_http import integration, finish


def test_existing_a1_index_upgrades_only_at_startup_preserving_original(tmp_path, monkeypatch):
    store = WorkbenchStore(tmp_path / 'workbench.sqlite3')
    value = record()
    write(store, value)
    with sqlite3.connect(store.path) as db:
        before = db.execute("SELECT payload FROM items WHERE kind='conversation'").fetchone()[0]
        summary = json.loads(db.execute('SELECT summary FROM workbench_conversations').fetchone()[0])
        for field in ('presentation_schema_version', 'latestPresentation', 'taskPresentations'):
            summary.pop(field)
        db.execute('UPDATE workbench_conversations SET summary=?', (json.dumps(summary),))
    rebuilt = []
    original = workbench_migrations.index_conversation
    def rebuild(db, value):
        rebuilt.append(value['id'])
        return original(db, value)
    monkeypatch.setattr(workbench_migrations, 'index_conversation', rebuild)
    reopened = WorkbenchStore(store.path)
    assert rebuilt == ['a']
    assert reopened.conversation_summaries()[0]['presentation_schema_version'] == 1
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT payload FROM items WHERE kind='conversation'").fetchone()[0] == before
    WorkbenchStore(store.path)
    assert rebuilt == ['a']
    with reopened.reading() as db:
        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ and table == 'items':
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        db.set_authorizer(authorize)
        assert workbench_queries.conversation_page(db)['items'][0]['latestPresentation'] is None
        assert workbench_queries.conversation_summaries(db)[0]['latestTask']['status'] == 'completed'
    bench = Workbench(reopened)
    try:
        assert not bench.artifacts.root.exists()
    finally:
        bench.close()


@pytest.mark.parametrize('stage', ['preparing', 'replied', 'failed', 'canceled', 'interrupted'])
def test_pre_task_stage_keeps_legacy_meaning_without_fake_task(tmp_path, stage):
    store = WorkbenchStore(tmp_path / 'preparation.sqlite3')
    value = record(stage=stage)
    value['turns'][0].pop('view')
    write(store, value)
    shown = present_conversation(value)
    summary = store.conversation_summaries()[0]
    assert shown['turns'][0]['stage'] == stage and shown['turns'][0]['presentation'] is None
    assert summary['latestPresentation'] is None
    assert summary['latestTask']['stage'] == summary['latestTask']['status'] == stage
    assert 'presentation' not in value['turns'][0]


def test_activity_does_not_mix_another_revision(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    before = (tool.calls, len(runtime.calls))
    original = live_activity.read_tools
    def later_revision(*args):
        value = original(*args)
        value['revision'] += 1
        return value
    monkeypatch.setattr(live_activity, 'read_tools', later_revision)
    response = client.get(f'/angelos/api/conversations/{cid}/tools/write').json()['activity']
    assert not response['presentation']['available']
    assert response['presentation']['reason'] == 'task_changed_during_read'
    assert not any(row['allowed'] for row in response['presentation']['allowed_actions'])
    assert (tool.calls, len(runtime.calls)) == before


def test_bound_old_revision_cannot_be_shown_as_new_attempt(integration):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    original = turn['presentation']
    altered = {**turn, 'task_binding': {**turn['task_binding'], 'attempt': turn['view']['attempt'] + 1}}
    assert project_turn(altered)['reason'] == 'task_attempt_conflict'
    altered['task_binding'] = {**turn['task_binding'], 'revision': turn['view']['version'] + 1}
    assert project_turn(altered)['reason'] == 'task_version_conflict'
    assert client.get(f'/angelos/api/conversations/{cid}').json()['conversation']['turns'][0]['presentation'] == original


def test_missing_revision_retains_tool_display_but_disables_b_actions(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    cid, turn = finish(integration)
    get = host.service._get
    original = copy.deepcopy(get(host.port(cid)._scope, turn['task_id']))
    calls = tool.calls, len(runtime.calls)
    def legacy(*args):
        task = copy.deepcopy(get(*args))
        task.pop('revision')
        return task
    monkeypatch.setattr(host.service, '_get', legacy)
    response = client.get(f'/angelos/api/conversations/{cid}/tools/write').json()['activity']
    assert response['tools']['available'] and response['tools']['rows']
    assert response['tools']['revision'] is None
    assert response['tools']['task_id'] == turn['task_id']
    assert not response['presentation']['available']
    assert not any(action['allowed'] for action in response['presentation']['allowed_actions'])
    assert get(host.port(cid)._scope, turn['task_id']) == original
    assert (tool.calls, len(runtime.calls)) == calls
