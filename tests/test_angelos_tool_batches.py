"""用真实工作台、文件适配器和离线 SDK 核对工具并行及其边界。"""
import hashlib
import json
from threading import Event, Lock, current_thread

import pytest

from shinku.tools.workspace import WorkspaceAccess
from test_agent_reply_delivery import native_sdk
from test_angelos import post, wait
from test_angelos_workspace_tools import call, conversation, final, send, workbench


def native_batch(*calls):
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': ident, 'type': 'function', 'function': {'name': 'workspace_' + name,
         'arguments': json.dumps(args)}} for ident, name, args in calls]}, 'tool_calls'


def native_read(path):
    return path, 'read_lines', {'path': path}


def native_final():
    return {'role': 'assistant', 'content': json.dumps(final())}, 'stop'


def test_four_native_reads_run_three_then_one_and_record_in_call_order(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    paths = ('a.md', 'b.md', 'c.md', 'd.md')
    for path in paths:
        (root / path).write_text(f'content of {path}\n')
    entered = {path: Event() for path in paths}
    release_first = Event()
    release_later = Event()
    second_finished = Event()
    third_finished = Event()
    original = WorkspaceAccess.read

    def gated_read(access, path):
        if access.root != root or not current_thread().name.startswith('angelos-read'):
            return original(access, path)
        entered[path].set()
        if path == 'a.md':
            assert release_first.wait(5)
        elif path in {'b.md', 'c.md'}:
            assert release_later.wait(5)
        value = original(access, path)
        if path == 'b.md':
            second_finished.set()
        if path == 'c.md':
            third_finished.set()
        return value

    monkeypatch.setattr(WorkspaceAccess, 'read', gated_read)

    def respond(payload, count):
        if count == 1:
            return native_batch(*(native_read(path) for path in paths))
        assert count == 2
        receipts = [row for row in payload['messages'] if row['role'] == 'tool']
        assert [row['tool_call_id'] for row in receipts] == list(paths)
        assert all(f'content of {path}' in row['content'] for path, row in zip(paths, receipts, strict=True))
        return native_final()

    with native_sdk(respond) as (runtime, requests), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        cid = conversation(client, root)
        send(client, cid)
        try:
            assert all(entered[path].wait(3) for path in paths[:3])
            assert not entered['d.md'].is_set()
            turn = client.get(f'/angelos/api/conversations/{cid}/turns/turn').json()['turn']
            task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
            assert [row['id'] for row in task['inflight']] == list(paths[:3])
            release_later.set()
            assert second_finished.wait(3) and third_finished.wait(3)
            # 第一个读取继续等待，第四个可使用任意已释放的槽位。
            assert entered['d.md'].wait(3)
        finally:
            release_later.set()
            release_first.set()
        result = wait(client, cid)['turns'][0]['result']
        assert entered['d.md'].is_set()
        assert result['execution']['status'] == 'completed' and len(requests) == 2
        assert result['budget']['tools'] == 4


def test_oversized_native_batch_rejects_every_id_and_model_can_reorganize(tmp_path):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'target.md').write_text('target\n')
    oversized = tuple(f'call{i}.md' for i in range(5))

    def respond(payload, count):
        if count == 1:
            return native_batch(*(native_read(path) for path in oversized))
        receipts = [row for row in payload['messages'] if row['role'] == 'tool']
        if count == 2:
            assert [row['tool_call_id'] for row in receipts] == list(oversized)
            assert all('tool_batch_limit_exceeded' in row['content'] and '每批最多 4 项' in row['content'] for row in receipts)
            return native_batch(native_read('target.md'))
        return native_final()

    with native_sdk(respond) as (runtime, requests), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        cid = conversation(client, root)
        send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        task = service.task_store.read_current(result['task_id'], requester=host.requester, session='angelos:'+cid)
        assert len(requests) == 3 and result['execution']['status'] == 'completed'
        assert [row['executed'] for row in task['tool_calls']] == [False] * 5 + [True]
        assert task['budget']['tools'] == 1


@pytest.mark.parametrize('mixed', ['preview', 'same_file'])
def test_mixed_or_same_target_batch_stays_serial(tmp_path, monkeypatch, mixed):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'a.md').write_text('first\nsecond\n')
    (root / 'b.md').write_text('old\n')
    original = WorkspaceAccess.read
    threads = []

    def record_thread(access, path):
        if access.root == root:
            threads.append(current_thread().name)
        return original(access, path)

    monkeypatch.setattr(WorkspaceAccess, 'read', record_thread)
    reads = [native_read('a.md')]
    if mixed == 'preview':
        reads.extend([native_read('b.md'), ('preview', 'preview_patch', {'path': 'b.md',
            'expected_sha256': hashlib.sha256(b'old\n').hexdigest(), 'edits': [{'old': 'old', 'new': 'updated'}]})])
    else:
        reads.append(('same', 'read_lines', {'path': str(root / 'a.md'), 'start_line': 2, 'line_count': 1}))

    def respond(payload, count):
        if count == 1:
            return native_batch(*reads)
        receipts = [row for row in payload['messages'] if row['role'] == 'tool']
        if mixed == 'preview' and count == 2:
            data = json.loads(receipts[-1]['content'].rsplit('[host receipt]\n', 1)[1])['data']['state_updates']
            return native_batch(('apply', 'apply_patch', {'path': 'b.md', 'preview_id': data['preview_id'],
                'expected_sha256': hashlib.sha256(b'old\n').hexdigest()}))
        return native_final()

    with native_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (client, *_):
        cid = conversation(client, root)
        send(client, cid)
        result = wait(client, cid)['turns'][0]['result']
        assert result['execution']['status'] == 'completed'
        assert (root / 'b.md').read_text() == ('updated\n' if mixed == 'preview' else 'old\n')
        assert threads and not any(name.startswith('angelos-read') for name in threads)


def test_host_read_slots_bound_two_simultaneous_tasks(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    paths = tuple(f'{i}.md' for i in range(6))
    for path in paths:
        (root / path).write_text(path + '\n')
    four_entered, release = Event(), Event()
    lock = Lock()
    active = peak = starts = 0
    original = WorkspaceAccess.read

    def gated_read(access, path):
        nonlocal active, peak, starts
        if access.root != root or not current_thread().name.startswith('angelos-read'):
            return original(access, path)
        with lock:
            active += 1
            starts += 1
            peak = max(peak, active)
            if active == 4:
                four_entered.set()
        try:
            assert release.wait(5)
            return original(access, path)
        finally:
            with lock:
                active -= 1

    def responder_for(batch_paths):
        def respond(kw, count, service):
            if count != 1:
                return final()
            return {'tool_calls': [call('read_lines', path=path)['tool_call'] for path in batch_paths]}
        return respond

    monkeypatch.setattr(WorkspaceAccess, 'read', gated_read)
    # 测试工作台的单个协调器只有一个任务槽，用两个实际工作台共享同一宿主读取池。
    one, two = tmp_path / 'one', tmp_path / 'two'
    one.mkdir()
    two.mkdir()
    with (workbench(one, responder_for(paths[:3])) as (client1, *_),
          workbench(two, responder_for(paths[3:])) as (client2, *_)):
        sessions = [(client, conversation(client, root)) for client in (client1, client2)]
        for client, cid in sessions:
            send(client, cid)
        try:
            assert four_entered.wait(4)
            assert starts == 4
        finally:
            release.set()
        assert all(wait(client, cid)['turns'][0]['result']['execution']['status'] == 'completed'
                   for client, cid in sessions)
        assert starts == 6 and peak == 4


@pytest.mark.parametrize('investigation', [False, True])
def test_document_threshold_blocks_expansion_but_allows_target_write(tmp_path, investigation):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'target.md').write_text('draft\n')
    digest = hashlib.sha256(b'draft\n').hexdigest()

    def respond(kw, count, service):
        if count <= 4:
            items = [call('info', path=f'file{(count-1)*4+i}.md')['tool_call'] for i in range(4)]
            if count == 3:
                items[0]['investigation_reason'] = {'gap': '文档位置待核对', 'impact': '决定按哪份文档核实'}
            return {'tool_calls': items}
        if count == 5:
            assert ('文档任务已达到 16 次' in kw['user_prompt']) is not investigation
            return call('search', path='.', mode='path', query='target',
                        investigation_reason={'gap': '目标文件还未定位', 'impact': '决定补丁位置'})
        if count == 6:
            return call('read_lines', path='target.md')
        if count == 7:
            return call('preview_patch', path='target.md', expected_sha256=digest,
                        edits=[{'old': 'draft', 'new': 'finished'}])
        if count == 8:
            task = next(iter(service._sessions.values())).context['agent_task_state']
            preview_id = task['tool_calls'][-1]['data']['state_updates']['preview_id']
            return call('apply_patch', path='target.md', expected_sha256=digest, preview_id=preview_id)
        return final()

    with workbench(tmp_path, respond, level='aleph') as (client, service, host, _):
        cid = conversation(client, root)
        text = '调查原先失败的原因，然后更新 target.md' if investigation else '把刚才的结论写进 target.md'
        post(client, f'/conversations/{cid}/messages', {'request_key': 'docs', 'text': text})
        result = wait(client, cid)['turns'][0]['result']
        task = service.task_store.read_current(result['task_id'], requester=host.requester, session='angelos:'+cid)
        assert result['execution']['status'] == 'completed' and (root / 'target.md').read_text() == 'finished\n'
        assert task['tool_calls'][16]['name'] == 'workspace_search'
        assert task['tool_calls'][16]['executed'] is investigation
        if not investigation:
            assert task['tool_calls'][16]['data']['code'] == 'document_discovery_soft_limit'
        assert task['budget']['tools'] == (20 if investigation else 19)


@pytest.mark.parametrize('stop', ['cancel', 'revoke'])
def test_read_wave_does_not_publish_late_output_or_start_next_wave(tmp_path, monkeypatch, stop):
    root = tmp_path / 'project'
    root.mkdir()
    paths = ('a.md', 'b.md', 'c.md', 'd.md')
    for path in paths:
        (root / path).write_text(f'fixture {path}\n')
    entered = {path: Event() for path in paths}
    released, finished = Event(), Event()
    lock = Lock()
    pending = 3
    original = WorkspaceAccess.read

    def gated_read(access, path):
        nonlocal pending
        if access.root != root or not current_thread().name.startswith('angelos-read'):
            return original(access, path)
        entered[path].set()
        try:
            assert released.wait(6)
            return original(access, path)
        finally:
            with lock:
                pending -= 1
                if pending == 0:
                    finished.set()

    monkeypatch.setattr(WorkspaceAccess, 'read', gated_read)

    def respond(payload, count):
        assert count == 1
        return native_batch(*(native_read(path) for path in paths))

    with native_sdk(respond) as (runtime, requests), workbench(tmp_path, None, runtime=runtime) as (client, service, host, _):
        cid = conversation(client, root)
        send(client, cid)
        try:
            assert all(entered[path].wait(3) for path in paths[:3])
            if stop == 'cancel':
                task_id = next(iter(service._sessions))
                assert service.coordinator.cancel(task_id, profile_user_id=host.requester,
                                                  session_id='angelos:' + cid)['ok']
            else:
                host.permissions.select('zayin', host.permissions.revision)
            turn = wait(client, cid)['turns'][0]
            assert turn['view']['status'] == ('canceled' if stop == 'cancel' else 'blocked')
            assert not turn['result']['evidence']
            lifetime = client.app.state.angelos_lifetime
            from shinku.angelos.host_lifecycle import HostShutdownError
            with pytest.raises(HostShutdownError, match='host_shutdown_tasks'):
                lifetime.shutdown(timeout=.3, close_resources=False)
            assert not host.resources.closed and len(host.activity.read_jobs) == 3
        finally:
            released.set()
        assert finished.wait(3)
        lifetime.shutdown(timeout=3, close_resources=False)
        assert lifetime.phase == 'drained' and not host.activity.read_jobs
        assert not entered['d.md'].is_set() and len(requests) == 1


def test_aleph_external_read_records_intent_before_io_and_receipt_after(tmp_path, monkeypatch):
    root = tmp_path / 'project'
    root.mkdir()
    target = tmp_path / 'release.txt'
    target.write_text('synthetic release')
    entered, release = Event(), Event()
    original = WorkspaceAccess.read_external
    reason = '核对本轮指定的发布清单'

    def pause_read(access, path):
        if str(path) == str(target) and not entered.is_set():
            entered.set()
            assert release.wait(5)
        return original(access, path)
    monkeypatch.setattr(WorkspaceAccess, 'read_external', pause_read)

    def respond(payload, count):
        if count == 1:
            return native_batch(('scoped_read', 'read_lines', {'path': str(target), 'scope_reason': reason}))
        return native_final()

    with native_sdk(respond) as (runtime, _), workbench(tmp_path, None, runtime=runtime, level='aleph') as (client, service, host, _):
        cid = conversation(client, root)
        send(client, cid)
        try:
            assert entered.wait(5)
            turn = client.get(f'/angelos/api/conversations/{cid}/turns/turn').json()['turn']
            task = service.task_store.read_current(turn['task_id'], requester=host.requester, session='angelos:'+cid)
            assert task['inflight'][0]['arguments']['scope_reason'] == reason
            assert reason in host.read_progress(cid, turn)['text']
        finally:
            release.set()
        turn = wait(client, cid)['turns'][0]
        assert any(e.get('kind') == 'scope_access' and reason in e['text']
                   for e in host.read_progress(cid, turn)['events'])
