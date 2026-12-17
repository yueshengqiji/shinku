"""输入箱回执恢复。使用隔离宿主、真实 CLI 进程及丢回包时机，统计实际写入。"""
import hashlib
import threading

import pytest

from shinku.angelos_cli.client import CLIError
from shinku.angelos_cli.inbox_receipts import requests, send_input
from shinku.angelos_cli.state import State
from test_angelos_cli import FINAL, invoke, server_at, session_for
from test_angelos_cli_terminal import terminal
from test_angelos_input_inbox import eventually


@pytest.mark.parametrize('mode', ['queue', 'steer'])
def test_killed_cli_recovers_original_after_display_window(tmp_path, monkeypatch, mode):
    committed, release_reply, finish_model = threading.Event(), threading.Event(), threading.Event()
    target_text = 'only in host not in local receipt'
    writes = []

    def responder(**_):
        finish_model.wait(20)
        return FINAL

    with server_at(tmp_path, responder=responder) as (url, bench, *_):
        s = session_for(url, tmp_path)
        cid = s.new_conversation()
        task = s.submit(cid, '原任务')
        api = f'/conversations/{cid}/inbox'
        original = bench.inbox.change
        state = State(tmp_path/'client-state')

        def change(workbench, target_cid, data):
            if data.get('text') != target_text:
                return original(workbench, target_cid, data)
            [intent] = state.rows(url, inbox_cid=cid)
            assert intent['state'] == 'pending' and intent['key'] == data['key']
            writes.append(data['key'])
            result = original(workbench, target_cid, data)
            committed.set()
            assert release_reply.wait(10)
            return result

        monkeypatch.setattr(bench.inbox, 'change', change)
        try:
            with terminal(url, tmp_path, 'attach', cid, plain_input=False) as (proc, send, until):
                until('你>')
                send(f'/{mode} {target_text}\r')
                assert committed.wait(5)
                proc.kill()
                proc.wait(4)
            release_reply.set()
            [key] = writes
            other = s.new_conversation()
            assert s.client.get(f'/conversations/{other}/inbox/{key}')['receipt'] is None
            first = s.client.get(api+'/'+key)['receipt']
            assert first['state'] == ('queued' if mode == 'queue' else 'received')
            assert 'text' not in first and first['text_sha256'] == hashlib.sha256(target_text.encode()).hexdigest()
            # 填满近期窗口时，原任务仍在运行，所有填充输入均显式撤回。
            if mode == 'queue':
                s.client.post(api, {'mode':'withdraw', 'key':key})
            for i in range(20):
                item = dict(mode='queue', key=f'other-{i}', target=task['turn_id'], attempt=1, text='fill')
                s.client.post(api, item)
                s.client.post(api, {'mode':'withdraw', 'key':item['key']})
            finish_model.set()
            if mode == 'steer':
                eventually(lambda: s.client.get(api+'/'+key)['receipt']['state'] == 'provided')
            assert key not in {r['key'] for r in s.client.get(api)['rows']}
            with terminal(url, tmp_path, 'attach', cid, plain_input=False) as (proc, send, until):
                until('输入核对')
                until('模型已收到该指令' if mode == 'steer' else '已撤回')
                send('/quit\r')
                assert proc.wait(4) == 0
            _, listing = invoke(url, tmp_path, 'requests')
            [row] = [r for r in listing['requests'] if r.get('kind') == 'inbox']
            assert (row['key'], row['mode'], row['target'], row['attempt'], row['state'], row['host_state']) == (
                key, mode, task['turn_id'], 1, 'confirmed', 'provided' if mode == 'steer' else 'withdrawn')
            assert writes == [key]
            assert target_text not in state.path(url, row['reference']).read_text()
        finally:
            release_reply.set()
            finish_model.set()


def test_missing_then_late_receipt_recovery_is_read_only(tmp_path, monkeypatch):
    from types import SimpleNamespace
    state = State(tmp_path/'records')
    intent = dict(mode='steer', key='one', target='turn', attempt=2, text='private body')
    events = []
    answer = {'receipt': None}

    class Client:
        endpoint = 'http://127.0.0.1:8770'

        def post(self, path, data):
            events.append('POST')
            raise CLIError('submission_unknown')

        def get(self, path):
            events.append('GET')
            assert path.endswith('/inbox/one')
            return answer

    client = Client()
    with pytest.raises(CLIError, match='submission_unknown'):
        send_input(SimpleNamespace(client=client, state=state), 'c', intent)
    [missing] = requests(client, state)
    assert missing['lookup'] == 'not_found' and missing['state'] == 'pending'
    answer['receipt'] = dict(key='one', target='turn', mode='steer', attempt=2, state='received', text_sha256='wrong')
    assert requests(client, state)[0]['lookup_error'] == 'receipt_mismatch'
    answer['receipt']['text_sha256'] = hashlib.sha256(b'private body').hexdigest()
    assert requests(client, state)[0]['host_state'] == 'received'
    answer['receipt']['state'] = 'provided'
    assert requests(client, state)[0]['host_state'] == 'provided'
    assert requests(client, state)[0]['state'] == 'confirmed'
    assert events == ['POST', 'GET', 'GET', 'GET', 'GET']

    def unavailable(*args):
        raise OSError('disk full')

    monkeypatch.setattr(state, 'write', unavailable)
    with pytest.raises(CLIError, match='输入定位未能落盘'):
        send_input(SimpleNamespace(client=client, state=state), 'c', {**intent,'key':'another'})
    assert events.count('POST') == 1
