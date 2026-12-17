"""归一化历史的真实 HTTP 只读接线；完整模型历史与轻量网页查询保持分离。"""
from contextlib import asynccontextmanager
import copy
import json
import shutil
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from shinku.api.angelos import build_angelos_router
from test_angelos_maint_i1_http import integration, finish, task_record


@pytest.fixture
def history_app(tmp_path):
    router, bench = build_angelos_router(SimpleNamespace(data_root=tmp_path))
    @asynccontextmanager
    async def lifespan(app):
        yield
        bench.close()
    app = FastAPI(lifespan=lifespan)
    app.include_router(router)
    with TestClient(app) as client:
        boot = client.get('/angelos/api/bootstrap').json()
        assert boot['agent']['historyPaging'] is True
        client.headers['x-angelos-token'] = boot['token']
        yield client, bench


def seed(bench, count=65):
    c = bench.store.conversation('default')
    c['unknown_metadata'] = {'preserve': True}
    c['turns'] = [{'id': f't{i}', 'text': f'合成输入 {i}', 'stage': 'finished',
        'reply': f'合成答复 {i}', 'unknown': {'original': i}, 'attachments': []}
        for i in range(count)]
    if count:
        c['turns'][0].update(stage='preparing', question={'id': 'pending', 'text': '合成待答'})
    with bench.store.transaction() as db:
        bench.store.put(db, 'conversation', c)
    return c['id']


def get(client, path, **params):
    response = client.get('/angelos/api/conversations/' + path, params=params)
    assert response.status_code == 200, response.text
    assert response.headers['cache-control'] == 'no-store'
    return response.json()


def test_page_and_exact_unloaded_turn_preserve_complete_summary_without_full_history(history_app, monkeypatch):
    client, bench = history_app
    cid = seed(bench)
    original = bench.store.read('conversation', cid)
    def unexpected(*args, **kwargs):
        pytest.fail('read-only paging decoded/refreshed full conversation')
    monkeypatch.setattr(bench, 'refresh', unexpected)
    monkeypatch.setattr(bench.store, 'read', unexpected)
    first = get(client, cid + '/history', limit=2)
    assert [r['turn_id'] for r in first['items']] == ['t64', 't63']
    assert first['summary']['turnCount'] == 65
    assert first['summary']['activeTurn']['turnId'] == 't0'
    assert first['summary']['activeTurnCount'] == 1
    assert first['summary']['waiting'][0]['turnId'] == 't0'
    assert first['summary']['latestTurn']['turnId'] == 't64'
    assert first['conversation']['unknown_metadata'] == {'preserve': True}
    assert 'turns' not in first['conversation']
    assert all(row['turn']['presentation'] is None for row in first['items'])
    exact = get(client, cid + '/turns/t0')['turn']
    assert {k: v for k, v in exact.items() if k != 'presentation'} == original['turns'][0]
    with bench.store.reading() as db:
        assert bench.store.get(db, 'conversation', cid) == original


def test_online_pages_finish_during_writes_and_delta_contains_changed_originals(history_app):
    client, bench = history_app
    cid = seed(bench, 8)
    first = get(client, cid + '/history', limit=2, order='asc')
    bench.store.change_turn(cid, 't0', lambda t: t.update(reply='新回复', unknown={'original': 'changed'}))
    with bench.store.transaction() as db:
        from shinku.angelos.workbench_turns import delete_turn
        delete_turn(db, cid, 't2')
        bench.store.put_turn(db, cid, {'id': 'new', 'text': '新轮', 'stage': 'finished'})
    second = get(client, cid + '/history', limit=2, order='asc', cursor=first['next_cursor'])
    assert second['revision'] == first['revision'] and second['sync_cursor'] == first['sync_cursor']
    assert second['upper_position'] == first['upper_position']
    assert all(row['turn_id'] not in {'t2', 'new'} for row in second['items'])
    changes = get(client, cid + '/history/changes', since=first['sync_cursor'])
    rows = {row['turn_id']: row for row in changes['items']}
    assert rows['t0']['turn']['reply'] == '新回复'
    assert rows['t0']['turn']['unknown'] == {'original': 'changed'}
    assert rows['t2']['operation'] == 'delete' and rows['t2']['turn'] is None
    assert rows['new']['turn']['id'] == 'new'
    assert changes['next_cursor'] is None


@pytest.mark.parametrize('mutation', ['target', 'metadata', 'other', 'recreate'])
def test_exact_observation_version_belongs_to_its_read_not_later_changes(history_app, monkeypatch, mutation):
    """在原文读取后插入真实写入；迟到响应保留原行版本，无关变化不废弃目标。"""
    import shinku.api.angelos as api_module
    client, bench = history_app
    cid = seed(bench, 2)
    before = get(client, cid + '/turns/t0')
    original = api_module.current_turn
    changed = False
    def project_after_write(workbench, owner, turn):
        nonlocal changed
        if not changed:
            changed = True
            if mutation in {'target', 'other'}:
                bench.store.change_turn(cid, 't0' if mutation == 'target' else 't1',
                    lambda row: row.update(reply='并发更新后的原文'))
            else:
                with bench.store.transaction() as db:
                    if mutation == 'metadata':
                        meta = bench.store.conversation_meta(cid, db=db)
                        meta['draft'] = '输入中的新草稿'
                        bench.store.put_meta(db, meta)
                    else:
                        bench.store.delete_conversation(db, cid)
                        bench.store.put(db, 'conversation', {'id': cid, 'workspaceId': 'default',
                            'title': '', 'draft': '', 'created': 0, 'updated': 0,
                            'turns': [{'id': 't0', 'stage': 'finished', 'text': '新的会话实例'}]})
        return original(workbench, owner, turn)
    monkeypatch.setattr(api_module, 'current_turn', project_after_write)
    delayed = get(client, cid + '/turns/t0')
    fresh = get(client, cid + '/turns/t0')
    assert delayed == before  # 不能给旧原文贴上投影后读到的新版本。
    if mutation == 'recreate':
        assert fresh['epoch'] != delayed['epoch']
    else:
        assert fresh['epoch'] == delayed['epoch']
        if mutation == 'target':
            assert fresh['revision'] > delayed['revision']
            assert fresh['turn']['reply'] == '并发更新后的原文'
        else:
            assert fresh['revision'] == delayed['revision'] and fresh['turn'] == delayed['turn']


def test_conditional_exact_read_omits_unchanged_body_but_keeps_deletion_visible(history_app):
    client, bench = history_app
    cid = seed(bench, 1)
    bench.store.change_turn(cid, 't0', lambda row: row.update(reply='合成历史正文' * 40000))
    first = get(client, cid + '/turns/t0')
    params = {'if_epoch': first['epoch'], 'if_revision': str(first['revision'])}
    conditional = get(client, cid + '/turns/t0', **params)
    assert conditional == {'ok': True, 'unchanged': True, 'turn_id': 't0',
        'epoch': first['epoch'], 'revision': first['revision'], 'observation': {
            key: first['turn'].get(key) for key in ('task_id', 'view', 'question',
                'task_binding', 'read_error', 'presentation', 'live_progress')}}
    assert len(json.dumps(conditional).encode()) < len(json.dumps(first).encode()) / 100
    bench.store.change_turn(cid, 't0', lambda row: row.update(reply='新原文'))
    changed = get(client, cid + '/turns/t0', **params)
    assert changed['turn']['reply'] == '新原文' and changed['revision'] > first['revision']
    assert 'unchanged' not in changed
    with bench.store.transaction() as db:
        from shinku.angelos.workbench_turns import delete_turn
        delete_turn(db, cid, 't0')
    missing = client.get('/angelos/api/conversations/' + cid + '/turns/t0', params=params)
    assert missing.status_code == 409 and missing.json()['reason'] == 'turn_not_found'


def test_conditional_exact_read_refreshes_real_host_status_and_clears_observation_errors(integration, monkeypatch):
    """条件命中仍更新宿主观察；这里注入读取故障，授权拒绝另以真实 grant 路径核对。"""
    from shinku.agent_runtime.service import AgentClient
    client, bench, host, tool, runtime = integration
    cid, finished = finish(integration)
    original = copy.deepcopy(task_record(bench, host, cid, finished))
    counts = tool.calls, len(runtime.calls)
    first = get(client, cid + '/turns/write')
    params = {'if_epoch': first['epoch'], 'if_revision': str(first['revision'])}
    progress = {'available': True, 'events': [{'id': 'fresh-observation', 'text': '合成进度'}]}
    monkeypatch.setattr(host, 'read_progress', lambda owner, row: copy.deepcopy(progress))
    seen = get(client, cid + '/turns/write', **params)
    assert seen['unchanged'] and 'turn' not in seen
    # TaskView 每次观察都有新时间；同一任务版本的业务字段保持，不能冻结观察时刻。
    assert {k: v for k, v in seen['observation']['view'].items() if k != 'observed_at'} == {
        k: v for k, v in first['turn']['view'].items() if k != 'observed_at'}
    assert seen['observation']['view']['observed_at'] >= first['turn']['view']['observed_at']
    assert seen['observation']['live_progress'] == progress
    with monkeypatch.context() as scoped:
        def denied(*args):
            raise ValueError('agent_permission_changed')
        scoped.setattr(AgentClient, 'status', denied)
        rejected = get(client, cid + '/turns/write', **params)
        assert rejected['unchanged'] and rejected['observation']['read_error'] == 'agent_permission_changed'
        assert rejected['observation']['presentation']['available'] is False
    recovered = get(client, cid + '/turns/write', **params)
    assert recovered['observation']['read_error'] is None
    assert recovered['observation']['presentation']['available'] is True
    assert task_record(bench, host, cid, finished) == original
    assert (tool.calls, len(runtime.calls)) == counts


def test_conditional_exact_read_keeps_real_inspect_grant_on_each_observation(integration, monkeypatch):
    """通过真实 _grant 与进度适配器核对合成撤权；不是把状态读取异常当作授权测试。"""
    from dataclasses import replace
    client, bench, host, tool, runtime = integration
    cid, finished = finish(integration)
    first = get(client, cid + '/turns/write')
    params = {'if_epoch': first['epoch'], 'if_revision': str(first['revision'])}
    original_task = copy.deepcopy(task_record(bench, host, cid, finished))
    original_authorize = host.service.authorize
    denied, operations = [False], []
    def authorize(scope, task, operation):
        grant = original_authorize(scope, task, operation)
        operations.append(operation)
        return replace(grant, still_authorized=lambda: grant.still_authorized() and not denied[0])
    monkeypatch.setattr(host.service, 'authorize', authorize)
    counts = tool.calls, len(runtime.calls)
    for revoke in (False, True, False):
        denied[0] = revoke
        before = len(operations)
        observation = get(client, cid + '/turns/write', **params)
        assert observation['unchanged'] and operations[before:] == ['inspect']
        assert observation['observation']['live_progress']['available'] is (not revoke)
        assert observation['observation']['presentation']['available'] is True
    assert task_record(bench, host, cid, finished) == original_task
    assert (tool.calls, len(runtime.calls)) == counts


@pytest.mark.parametrize('params', [
    {'if_epoch': 'old'}, {'if_revision': '1'}, {'if_epoch': 'old', 'if_revision': '-1'},
    {'if_epoch': 'old', 'if_revision': '1.2'}, {'if_epoch': 'old', 'if_revision': '１'},
    {'if_epoch': 'e'*129, 'if_revision': '1'}, {'if_epoch': 'old', 'if_revision': '1'*21},
])
def test_invalid_condition_is_not_silently_used_as_a_cache_hit(history_app, params):
    client, bench = history_app
    cid = seed(bench, 1)
    response = client.get('/angelos/api/conversations/' + cid + '/turns/t0', params=params)
    assert response.status_code == 409 and response.json()['reason'] == 'invalid_turn_query'


@pytest.mark.parametrize('mutation', ['target', 'metadata', 'other', 'recreate'])
def test_conditional_observation_never_labels_old_original_as_new_version(history_app, monkeypatch, mutation):
    import shinku.api.angelos as api_module
    client, bench = history_app
    cid = seed(bench, 2)
    first = get(client, cid + '/turns/t0')
    params = {'if_epoch': first['epoch'], 'if_revision': str(first['revision'])}
    original = api_module.current_turn
    def write_during_projection(workbench, owner, turn):
        if mutation in {'target', 'other'}:
            bench.store.change_turn(cid, 't0' if mutation == 'target' else 't1',
                lambda row: row.update(reply='并发变更'))
        else:
            with bench.store.transaction() as db:
                if mutation == 'metadata':
                    meta = bench.store.conversation_meta(cid, db=db)
                    meta['draft'] = '新草稿'; bench.store.put_meta(db, meta)
                else:
                    bench.store.delete_conversation(db, cid)
                    bench.store.put(db, 'conversation', {'id': cid, 'workspaceId': 'default',
                        'title': '', 'draft': '', 'created': 0, 'updated': 0,
                        'turns': [{'id': 't0', 'stage': 'finished', 'text': '新实例'}]})
        return original(workbench, owner, turn)
    with monkeypatch.context() as scoped:
        scoped.setattr(api_module, 'current_turn', write_during_projection)
        delayed = get(client, cid + '/turns/t0', **params)
    assert delayed['unchanged'] and delayed['epoch'] == first['epoch'] and delayed['revision'] == first['revision']
    fresh = get(client, cid + '/turns/t0', **params)
    if mutation in {'target', 'recreate'}:
        assert 'turn' in fresh and 'unchanged' not in fresh
        if mutation == 'target':
            assert fresh['turn']['reply'] == '并发变更' and fresh['revision'] > first['revision']
        else:
            assert fresh['turn']['text'] == '新实例' and fresh['epoch'] != first['epoch']
    else:
        assert fresh['unchanged'] and fresh['epoch'] == first['epoch'] and fresh['revision'] == first['revision']


@pytest.mark.parametrize('suffix', ['/history', '/history/changes', '/turns/t0', '/attachments'])
def test_new_gets_retain_local_origin_guard(history_app, suffix):
    client, bench = history_app
    cid = seed(bench, 1)
    result = client.get('/angelos/api/conversations/' + cid + suffix, headers={'origin': 'https://untrusted.invalid'})
    assert result.status_code == 403 and result.json()['reason'] == 'same_origin_required'


def test_invalid_cross_scope_and_expired_cursors_are_explicit_and_do_not_reset(history_app):
    client, bench = history_app
    cid, other = seed(bench, 3), seed(bench, 1)
    first = get(client, cid + '/history', limit=1)
    for target, params, reason in [
        (other + '/history', {'cursor': first['next_cursor']}, 'invalid_turn_cursor'),
        (cid + '/history', {'cursor': first['next_cursor'], 'order': 'asc'}, 'invalid_turn_cursor'),
        (cid + '/history/changes', {'since': first['sync_cursor'], 'q': 'different'}, 'invalid_turn_cursor'),
        (cid + '/history', {'limit': 101}, 'invalid_turn_query'),
        (cid + '/turns/absent', {}, 'turn_not_found'),
        ('absent/turns/t0', {}, 'record_not_found')]:
        result = client.get('/angelos/api/conversations/' + target, params=params)
        assert result.status_code == 409 and result.json()['reason'] == reason, result.text
    with bench.store.transaction() as db:
        bench.store.delete_conversation(db, cid)
        bench.store.put(db, 'conversation', {'id': cid, 'workspaceId': 'default', 'turns': [],
            'draft': '', 'title': '', 'created': 0, 'updated': 0})
    result = client.get('/angelos/api/conversations/' + cid + '/history', params={'cursor': first['next_cursor']})
    assert result.status_code == 409 and result.json()['reason'] == 'turn_cursor_expired'
    assert bench.store.read('conversation', cid)['turns'] == []


def test_attachment_catalog_keeps_content_out_and_checks_owning_conversation(history_app, monkeypatch):
    client, bench = history_app
    cid, other = seed(bench, 1), seed(bench, 0)
    with bench.store.transaction() as db:
        for owner, name in [(cid, 'mine'), (other, 'other')]:
            bench.store.put(db, 'attachment', {'id': name, 'name': name + '.txt',
                'conversationId': owner, 'content': 'content-must-not-be-loaded' * 1000})
    def no_list(*args, **kwargs):
        pytest.fail('catalog scanned all attachment bodies')
    monkeypatch.setattr(bench.store, 'list', no_list)
    assert get(client, cid + '/attachments')['attachments'] == [{'id': 'mine', 'name': 'mine.txt'}]
    assert get(client, other + '/attachments')['attachments'] == [{'id': 'other', 'name': 'other.txt'}]
    response = client.get('/angelos/api/conversations/absent/attachments')
    assert response.status_code == 409 and response.json()['reason'] == 'record_not_found'


@pytest.mark.parametrize('references_only', [False, True])
def test_usage_identity_contract_preserves_all_turns_and_custom_callback_compatibility(history_app, monkeypatch, references_only):
    client, bench = history_app
    cid = seed(bench, 125)
    seen = []
    def read_usage(owner, value):
        assert owner == cid and value['id'] == cid
        seen.append(copy.deepcopy(value))
        return {'available': True, 'turns': {t['id']: {} for t in value['turns']}}
    if references_only:
        read_usage.reads_turn_references_only = True
        monkeypatch.setattr(bench.store, 'read', lambda *args: pytest.fail('declared identity reader loaded full history'))
    bench.host = SimpleNamespace(read_usage=read_usage)
    result = get(client, cid + '/usage')['usage']
    assert len(result['turns']) == 125 and len(seen[0]['turns']) == 125
    assert seen[0]['unknown_metadata'] == {'preserve': True}
    if references_only:
        assert set(seen[0]['turns'][0]) == {'id', 'task_id', 'stage', 'position'}
    else:
        assert seen[0]['turns'][0]['unknown'] == {'original': 0}
        assert seen[0]['turns'][-1]['reply'] == '合成答复 124'


def test_page_task_projection_and_exact_turn_do_not_repeat_execution(integration, monkeypatch):
    client, bench, host, tool, runtime = integration
    cid, finished = finish(integration)
    before = copy.deepcopy(task_record(bench, host, cid, finished))
    counts = tool.calls, len(runtime.calls)
    def unexpected(*args, **kwargs):
        pytest.fail('history display refreshed/replayed/archive-read a task')
    monkeypatch.setattr(bench, 'refresh', unexpected)
    monkeypatch.setattr(bench.artifacts.archive_store(), 'describe', unexpected)
    shown = get(client, cid + '/history')['items'][0]['turn']
    exact = get(client, cid + '/turns/write')['turn']
    assert shown['presentation'] == exact['presentation'] == finished['presentation']
    assert shown['result'] == exact['result'] == finished['result']
    assert task_record(bench, host, cid, finished) == before
    assert (tool.calls, len(runtime.calls)) == counts


def test_builtin_usage_reads_all_references_without_bodies_and_rechecks_task_scope(integration, monkeypatch):
    """真实宿主累计涵盖页外轮次，跨会话伪造 task_id 仍不能借到原任务用量。"""
    from test_angelos_usage import event
    client, bench, host, tool, runtime = integration
    cid, finished = finish(integration)
    with bench.store.transaction() as db:
        for i in range(124):
            bench.store.put_turn(db, cid, {'id': f'extra{i}', 'stage': 'finished',
                'text': '未加载历史正文' * 1000, 'reply': '合成回复'})
    other = seed(bench, 1)
    bench.store.change_turn(other, 't0', lambda t: t.update(task_id=finished['task_id']))
    host.usage_view(event(finished['task_id'], 'synthetic-task-call'))
    host.usage_view(event('prepare:' + cid + ':extra123', 'synthetic-late-preparation'))
    counts = tool.calls, len(runtime.calls)
    assert host.read_usage.reads_turn_references_only is True
    monkeypatch.setattr(bench.store, 'read', lambda *a, **k: pytest.fail('built-in usage loaded full history'))
    value = get(client, cid + '/usage')['usage']
    assert len(value['turns']) == 125
    assert value['summary']['requests'] == 2 and value['summary']['totalTokens'] == 240
    assert value['turns']['extra123']['requests'] == 1
    foreign = get(client, other + '/usage')['usage']
    assert foreign['turns']['t0'] == {'available': False}
    assert foreign['summary']['requests'] == 0
    assert (tool.calls, len(runtime.calls)) == counts


@pytest.mark.skipif(shutil.which('node') is None, reason='Node is required for actual history merge')
def test_actual_http_envelopes_merge_late_page_without_reverting_new_reply(history_app, tmp_path):
    from test_angelos_maint_e_history import run_node
    client, bench = history_app
    cid = seed(bench, 7)
    first = get(client, cid + '/history', limit=2)
    delayed = get(client, cid + '/history', limit=2, cursor=first['next_cursor'])
    bench.store.change_turn(cid, 't4', lambda t: t.update(reply='延迟页面之后的新回复'))
    delta = get(client, cid + '/history/changes', since=first['sync_cursor'])
    expected = bench.store.turn(cid, 't4')['reply']
    payload = json.dumps(dict(cid=cid, first=first, delayed=delayed, delta=delta, expected=expected), ensure_ascii=False)
    run_node(tmp_path, 'const payload=' + payload + r""";
const cache=H.create({cid:payload.cid}), firstToken=H.request(cache,'page');
assert.equal(H.applyPage(cache,firstToken,payload.first).accepted,true);
const late=H.request(cache,'page'), change=H.request(cache,'changes');
assert.equal(H.applyChanges(cache,change,payload.delta).accepted,true);
assert.equal(H.applyPage(cache,late,payload.delayed).accepted,true);
assert.equal(cache.records.get('t4').turn.reply,payload.expected);
assert.equal(cache.sync.cursor,payload.delta.sync_cursor);
assert.equal(cache.summary.turnCount,7);
assert.equal(cache.summary.activeTurn.turnId,'t0');
""")


@pytest.mark.parametrize('status', ['blocked', 'failed'])
def test_live_watch_gets_terminal_report_before_history_sync(tmp_path, capsys, status):
    """冻结工作台归档，真实宿主与正常 CLI 轮询仍能在第一次终态读到对应正文。"""
    from threading import Event
    import time

    from shinku.angelos_cli.display import emit
    from shinku.angelos_cli.session import Session
    from shinku.angelos_cli.state import State
    from test_angelos import post
    from test_angelos_workspace_tools import conversation, workbench

    entered, release = Event(), Event()
    report = '已停止登记后的操作，请查看宿主原因。'

    def respond(_kw, _count, _service):
        entered.set()
        assert release.wait(5)
        return {'kind': 'final', 'text': report, 'task_outcome': status}

    with workbench(tmp_path, respond) as (client, _, host, calls):
        bench = client.app.state.angelos
        # 直接观察精确轮次，避免先 GET 会话详情而提前触发历史同步。
        bench._monitor_stopping.set()
        cid = conversation(client, tmp_path)
        base = '/angelos/api'
        post(client, f'/conversations/{cid}/messages', {'request_key': 'race', 'text': '处理一个合成任务'})
        try:
            assert entered.wait(4)
            until = time.monotonic() + 4
            while bench.store.turn(cid, 'race')['stage'] != 'executing':
                assert time.monotonic() < until
                time.sleep(.01)
            # 留一份旧尝试正文，确保新结果投影不会被原来的 reply 遮住。
            stored = bench.store.change_turn(cid, 'race', lambda row: row.update(reply='旧尝试正文'))
            task_id = stored['task_id']
            route = f'/conversations/{cid}/turns/race'
            replies = []

            def get_http(path, **params):
                response = client.get(base + path, params=params)
                assert response.status_code == 200, response.text
                body = response.json()
                if path == route:
                    replies.append((params, body))
                    if len(replies) == 1:
                        assert body['turn']['presentation']['status'] in {'queued', 'running'}
                        release.set()
                        until = time.monotonic() + 4
                        view = host.port(cid).status(task_id)
                        while view['status'] in {'queued', 'running'} or view['worker_active']:
                            assert time.monotonic() < until
                            time.sleep(.01)
                            view = host.port(cid).status(task_id)
                return body

            connection = SimpleNamespace(endpoint='http://127.0.0.1:8770', get=get_http,
                                         bootstrap=lambda: get_http('/bootstrap'))
            session = Session(connection, State(tmp_path / 'cli-state'))
            returned = session.watch(cid, 'race', timeout=2, interval=.01)
            assert returned['status'] == status and returned['reply'] == report and not returned['active']
            emit(returned)
            output = capsys.readouterr().out
            assert output.count(report) == 1 and '旧尝试正文' not in output
            assert len(replies) == 2
            cached = replies[0][1]
            params, terminal = replies[1]
            assert params == {'if_epoch': cached['epoch'], 'if_revision': cached['revision']}
            assert terminal['epoch'] == cached['epoch'] and terminal['revision'] == cached['revision']
            assert 'unchanged' not in terminal
            assert terminal['turn']['result'] == host.port(cid).result(task_id)
            assert bench.store.turn(cid, 'race') == stored and len(calls) == 1
        finally:
            release.set()
