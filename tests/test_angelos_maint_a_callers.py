"""A2实际Workbench/活动/归档入口：观察范围、回调兼容、正文加载与生命周期保持。"""
import copy
from types import SimpleNamespace

import pytest

from shinku.angelos import live_activity
from shinku.angelos.workbench import Workbench
from shinku.angelos.workspace_tools import WorkbenchTools
from shinku.agent_runtime import AgentScope
from test_angelos_maint_a_store_access import fixture_store, decoded_turns
from test_angelos_maint_a_turn_storage import conversation
from test_angelos import new, post
from test_angelos_maint_i1_http import integration
from test_angelos_maint_i1_lifecycle import submitted


def identity_only(reader):
    reader.reads_turn_identity_only = True
    return reader


def test_background_refresh_checks_all_references_but_decodes_only_changed_old_turn(tmp_path, monkeypatch):
    store, original = fixture_store(tmp_path, count=125)
    calls = []
    @identity_only
    def reasoning(cid, turn):
        assert 'result' not in turn and 'unknown' not in turn
        calls.append(turn['id'])
        return [{'text': '更新最旧轮'}] if turn['id'] == 't0' else [{'text': '保留原推理'}]
    bench = Workbench(store, SimpleNamespace(read_reasoning=reasoning))
    try:
        with store.reading() as db:
            before = dict(db.execute('SELECT tid,payload FROM workbench_turns'))
        with decoded_turns(monkeypatch, {'t0'}) as loaded:
            assert bench.refresh('c', include_history=False) is None
        assert loaded == ['t0'] and calls == [t['id'] for t in original['turns']]
        with store.reading() as db:
            after = dict(db.execute('SELECT tid,payload FROM workbench_turns'))
        assert [key for key in before if before[key] != after[key]] == ['t0']
        assert store.turn('c', 't0')['result'] == original['turns'][0]['result']
        calls.clear()
        with decoded_turns(monkeypatch, set()) as loaded:
            bench.refresh('c', include_history=False)
        assert not loaded and len(calls) == 125
        assert len(bench.refresh('c')['turns']) == 125  # 旧公共详情仍完整。
    finally:
        bench.close()


def test_unmarked_override_receives_unknown_fields_and_prior_observation_changes(tmp_path):
    store, _ = fixture_store(tmp_path, count=3)
    class Base:
        @identity_only
        def read_reasoning(self, cid, turn):
            return []
    class Custom(Base):
        def read_reasoning(self, cid, turn):
            assert turn['result']['body'].startswith('preserve-body-')
            return [{'text': '原件索引' + str(turn['unknown']['index'])}]
        def read_outputs(self, cid, turn):
            # 原调用顺序保留：后一个完整回调可看到前一个观察者对本轮的更新。
            return [{'text': turn['reasoning'][0]['text'] + '-输出'}]
    host = Custom(); assert not getattr(host.read_reasoning, 'reads_turn_identity_only', False)
    bench = Workbench(store, host)
    try:
        bench.refresh('c', include_history=False)
        for number, turn in enumerate(store.read('conversation', 'c')['turns']):
            assert turn['reasoning'] == [{'text': f'原件索引{number}'}]
            assert turn['model_outputs'] == [{'text': f'原件索引{number}-输出'}]
            assert turn['unknown'] == {'index': number}
    finally:
        bench.close()


def test_memory_capture_uses_original_last_eight_and_keeps_once_version(tmp_path, monkeypatch):
    store, original = fixture_store(tmp_path, count=20)
    captures = []
    def capture(cid, turn):
        captures.append(turn['id'])
        assert turn['unknown']['index'] >= 12 and turn['result']['body'].startswith('preserve-body-')
        return {'captured': True}
    bench = Workbench(store, SimpleNamespace(capture_memory=capture))
    try:
        allowed = {f't{i}' for i in range(12, 20)}
        with decoded_turns(monkeypatch, allowed):
            bench.refresh('c', include_history=False)
            bench.refresh('c', include_history=False)
        assert captures == [f't{i}' for i in range(12, 20)]
        saved = store.read('conversation', 'c')['turns']
        assert [t['result'] for t in saved] == [t['result'] for t in original['turns']]
        assert all('memory_index_version' not in t for t in saved[:12])
    finally:
        bench.close()


def test_startup_recovery_only_loads_preparation_rows_and_never_replays(tmp_path, monkeypatch):
    store, original = fixture_store(tmp_path, count=205)
    store.change_turn('c', 't0', lambda t: t.update(stage='preparing'))
    store.change_turn('c', 't204', lambda t: t.update(stage='submitting', task_id='synthetic-existing-task'))
    with decoded_turns(monkeypatch, {'t0', 't204'}):
        bench = Workbench(store)
    try:
        assert store.turn('c', 't0')['stage'] == 'interrupted'
        assert store.turn('c', 't204')['stage'] == 'executing'
        assert store.turn('c', 't100') == original['turns'][100]
        assert not bench._input_jobs and not bench._artifact_jobs
    finally:
        bench.close()


def test_activity_and_artifact_lookup_load_only_requested_original(tmp_path, monkeypatch):
    store, _ = fixture_store(tmp_path, count=80)
    bench = Workbench(store)
    try:
        with decoded_turns(monkeypatch, {'t4', 't79'}):
            assert live_activity.turn_snapshot(bench, 'c', 't4')['turnId'] == 't4'
            assert live_activity.turn_snapshot(bench, 'c')['turnId'] == 't79'
            metadata, value = bench.artifacts._turn('c', 't4')
            assert 'turns' not in metadata and value['unknown'] == {'index': 4}
        with pytest.raises(ValueError, match='turn_not_found'):
            live_activity.turn_snapshot(bench, 'c', 'missing')
        with pytest.raises(ValueError, match='record_not_found'):
            live_activity.turn_snapshot(bench, 'missing', 't4')
    finally:
        bench.close()


def test_workspace_removal_and_conversation_delete_need_no_history_bodies(tmp_path, monkeypatch):
    store, original = fixture_store(tmp_path, count=120)
    workspace = store.workspace({'name': '合成待移除区'})
    with store.transaction() as db:
        metadata = store.conversation_meta('c', db=db); metadata['workspaceId'] = workspace['id']
        store.put_meta(db, metadata)
        store.put(db, 'attachment', {'id': 'own', 'conversationId': 'c', 'name': '本会话', 'content': '合成内容'})
        store.put(db, 'attachment', {'id': 'foreign', 'conversationId': 'foreign-cid', 'name': '其他会话', 'content': '保留'})
    bench = Workbench(store)
    try:
        with decoded_turns(monkeypatch, set()):
            result = bench.remove_workspace(workspace['id'])
        assert result['movedConversations'] == 1
        assert store.read('conversation', 'c')['turns'] == original['turns']
        with decoded_turns(monkeypatch, set()):
            assert bench.remove_conversation('c')['workspaceId'] == 'default'
        assert store.read('attachment', 'foreign')['content'] == '保留'
        with pytest.raises(ValueError, match='record_not_found'):
            store.read('attachment', 'own')
        assert store.conversation_summaries() == []
    finally:
        bench.close()


def test_send_still_hands_complete_history_to_original_context_pipeline(tmp_path):
    store, _ = fixture_store(tmp_path, count=60)
    calls = []
    def prepare(text, sources, workspace):
        calls.append(copy.deepcopy(sources))
        return {'reply': '合成回答'}
    host = SimpleNamespace(prepare=prepare, ready=lambda: True, model='synthetic-no-network')
    bench = Workbench(store, host)
    try:
        bench.send('c', {'text': '继续', 'request_key': 'new-turn'})
        assert bench.drain_inputs(timeout=3)
        assert len(calls) == 1
        history = next(s['content'] for s in calls[0] if s['id'] == 'conversation-history')
        assert '合成输入 0' in history and '合成输入 59' in history
        assert len(store.read('conversation', 'c')['turns']) == 61
        assert store.turn('c', 'new-turn')['reply'] == '合成回答'
    finally:
        bench.close()


def test_real_archive_resolver_and_registration_ignore_other_turn_bodies(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    cid = new(client)
    post(client, f'/conversations/{cid}/messages', {'text': '生成合成文件', 'request_key': 'write'})
    submitted(bench, host, cid)
    bench.refresh(cid)
    assert bench.drain_archives(timeout=5)
    complete = bench.store.read('conversation', cid)
    complete['turns'] = conversation(count=105)['turns'] + complete['turns']
    with bench.store.transaction() as db:
        bench.store.put(db, 'conversation', complete)
    original_read = bench.store.read
    def no_complete(kind, key):
        assert kind != 'conversation'
        return original_read(kind, key)
    monkeypatch.setattr(bench.store, 'read', no_complete)
    with decoded_turns(monkeypatch, set()):
        row, claimed = bench.artifacts.register(cid, 'write')
        assert not claimed
        turn = bench.store.turn(cid, 'write')
        reference = bench.artifacts._reference(cid, turn, row['result'], 0)
        assert bench.artifacts.resolve(reference, 'read') is not None
        assert bench.artifacts.manifest(cid, 'write')['items']
    assert tool.calls == 1 and len(runtime.calls) == 3


@pytest.mark.parametrize('mutation', ['none', 'missing_turn', 'wrong_task', 'wrong_requester', 'wrong_session',
    'wrong_workspace_id', 'wrong_snapshot_path', 'missing_directory', 'noncanonical_path'])
def test_workspace_binding_uses_one_target_and_preserves_all_original_refusals(tmp_path, monkeypatch, mutation):
    store, _ = fixture_store(tmp_path, count=110)
    directory = tmp_path / 'project'; directory.mkdir()
    workspace = store.workspace({'name': '合成约束', 'path': str(directory)})
    with store.transaction() as db:
        if mutation == 'noncanonical_path':
            workspace['path'] = str(directory / '..')
            store.put(db, 'workspace', workspace)
        metadata = store.conversation_meta('c', db=db); metadata['workspaceId'] = workspace['id']
        store.put_meta(db, metadata)
        saved = dict(workspace)
        if mutation == 'wrong_workspace_id':
            saved['id'] = 'foreign'
        if mutation == 'wrong_snapshot_path':
            saved['path'] = str(tmp_path)
        store.change_turn('c', 't4', lambda t: t.update(task_id='bound-task', workspace_snapshot=saved), db=db)
    if mutation == 'missing_directory':
        directory.rmdir()
    owner = WorkbenchTools(None, 'synthetic-owner'); owner.store = store
    scope = AgentScope('other' if mutation == 'wrong_requester' else 'synthetic-owner',
                       'other:c' if mutation == 'wrong_session' else 'angelos:c')
    task = {'task_id': 'wrong' if mutation == 'wrong_task' else 'bound-task',
            'requests': [{'message_id': 'missing' if mutation == 'missing_turn' else 't4'}]}
    monkeypatch.setattr(store, 'transaction', lambda: pytest.fail('只读授权定位不得申请写事务'))
    with decoded_turns(monkeypatch, {'t4'}):
        binding = owner.binding(scope, task)
    assert binding == ({'id': workspace['id'], 'root': workspace['path']} if mutation == 'none' else None)
