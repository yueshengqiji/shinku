"""终端会话树的离线联测，使用真实工作台 HTTP、任务账本和独立的真红聊天入口。"""
import asyncio
import time
from types import SimpleNamespace
import uuid

import httpx
import pytest

from shinku.angelos_cli.client import Client, CLIError
from shinku.api import create_app
from shinku.config import load_settings
from shinku.terminal_branches import Branches
from shinku.terminal_chat import PetChatClient
from shinku.terminal_branch_protocol import NAME, checked_action
from test_angelos_cli import server_at
from test_agent_questions import WAIT, FINAL
from test_agent_delegation import remote
from test_qq_remote_delegation import bridge_for, close


def selected(arguments):
    return {'kind': 'tool', 'tool_call': {'name': NAME, 'arguments': arguments}}


def wait_until(read, expected):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        last = read()
        if expected(last):
            return last
        time.sleep(.04)
    pytest.fail(str(last))


def test_two_branches_one_model_turn_local_http_restart_and_targeted_input(tmp_path, monkeypatch, remote, request):
    create = {'operation': 'create', 'shared':'都先等我补充', 'branches': [
        {'title': '图像', 'text': '复核图像'}, {'title': '索引', 'text': '复核索引'}]}
    source = '分别开两个会话复核图像、复核索引，都先等我补充。'
    replies = [selected(create), selected({'operation': 'supplement', 'target': '1', 'text': '补充甲'}),
                 {'kind': 'final', 'text': '晚上好。'}]
    bridge, chat, sent, store, coordinator = bridge_for(tmp_path, remote, replies)
    request.addfinalizer(lambda: close(store, coordinator))
    app = create_app(load_settings({'SHINKU_DATA_ROOT': str(tmp_path/'pet')}), qq_agent_assembly=SimpleNamespace(bridge=bridge))
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path/'local'))
    with server_at(tmp_path/'work', decisions=[WAIT, WAIT, FINAL], max_workers=2) as (url, bench, *rest):
        monkeypatch.setenv('ANGELOS_URL', url)
        async def exchange():
            async with httpx.AsyncClient(base_url='http://127.0.0.1', transport=httpx.ASGITransport(app=app)) as http:
                client = PetChatClient(http, 'parent')
                await client.ready()
                assert client.branches
                key = uuid.uuid4().hex
                first = await client.send(source, request_id=key)
                assert first.terminal_action == create, (first.text, first.reason)
                assert not bench.store.list('conversation')
                tree = client.branches
                assert all('已接收' in s for s in tree.execute(first.terminal_action, source, key))
                tree.execute(create, source, key)
                a, b = tree.rows()
                assert a['cid'] != b['cid'] and a['tid'] != b['tid']
                wait_until(tree.report, lambda lines: all('等你回答' in s for s in lines))
                reopened = PetChatClient(http, 'parent')
                await reopened.ready()
                assert reopened.branches.catalogue() == tree.catalogue()
                other = PetChatClient(http, 'another')
                await other.ready()
                assert other.branches.rows() == []
                second = await reopened.send('给图像那个补充甲', request_id=uuid.uuid4().hex)
                assert second.terminal_action, second.text
                tree.execute(second.terminal_action, '给图像那个补充甲', uuid.uuid4().hex)
                assert bench.store.turn(a['cid'], a['tid'])['supplements'][-1]['text'] == '补充甲'
                assert not bench.store.turn(b['cid'], b['tid']).get('supplements')
                assert '复核索引' not in bench.store.turn(a['cid'], a['tid'])['text']
                assert '都先等我补充' in bench.store.turn(a['cid'], a['tid'])['text']
                tree.report('1')
                tree.execute({'operation':'answer','target':'1','text':'用中文'}, '用中文', uuid.uuid4().hex)
                lines = wait_until(tree.report, lambda lines: FINAL['text'] in lines[0])
                assert '等你回答' in lines[1] and len(bench.store.list('conversation')) == 2
                count = len(chat.calls)
                greeting = await reopened.send('晚上好', request_id=uuid.uuid4().hex)
                assert greeting.terminal_action is None and len(chat.calls) == count + 1
                forbidden = await http.get('/api/pet/workbench-scope', params={'session':'parent'},
                                           headers={'Origin':'http://127.0.0.1'})
                assert forbidden.status_code == 403
        asyncio.run(exchange())


def test_empty_session_creation_binding_replay_and_explicit_workspace(tmp_path):
    with server_at(tmp_path/'work') as (url, bench, *rest):
        tree = Branches('owner', endpoint=url, state_root=tmp_path)
        client = Client(url)
        workspace = client.post('/workspaces', {'name':'样例项目','path':str(tmp_path),'description':''})['workspace']
        args = {'operation':'create','branches':[{'title':'闲置','workspace':'样例项目'}]}
        assert '已建空会话' in tree.execute(args, '在样例项目开空会话', 'stable')[0]
        row, = tree.rows()
        assert row['workspace'] == workspace['id'] and not row['tid']
        retry = client.post('/conversations', {'workspaceId':workspace['id'],'creationKey':row['creation']})
        assert retry['conversation']['id'] == row['cid']
        with pytest.raises(CLIError, match='idempotency_key_conflict'):
            client.post('/conversations', {'workspaceId':'default','creationKey':row['creation']})
        assert '已接收' in tree.execute({'operation':'start','target':str(row['id']),'text':'合成任务'}, '合成任务', 'start')[0]
        with pytest.raises(CLIError, match='branch_already_started'):
            tree.execute({'operation':'start','target':str(row['id']),'text':'又一项'}, '又一项', 'next')
        assert len(bench.store.read('conversation',row['cid'])['turns']) == 1


@pytest.mark.parametrize('args', [
    {'operation':'supplement','target':'2','text':'原话'}, {'operation':'status','workspace':'x'},
    {'operation':'create','branches':[{'title':'A','text':'代写'}]},
    {'operation':'approve','target':'1'}])
def test_model_cannot_supply_authority_unlisted_target_or_invent_request(args):
    with pytest.raises(ValueError):
        checked_action(args, [{'id':'1','title':'已知'}], '原话')


def test_workbench_exact_turn_return_keeps_later_turn_and_host_running(tmp_path):
    from test_angelos_cli import invoke
    from test_angelos_cli_terminal import terminal
    with server_at(tmp_path/'work', decisions=[FINAL, FINAL]) as (url, bench, *rest):
        _, first = invoke(url, tmp_path, 'run', '第一轮')
        _, second = invoke(url, tmp_path, 'run', '--session', first['conversation_id'], '第二轮')
        assert first['turn_id'] != second['turn_id']
        with terminal(url, tmp_path, 'chat', '--session', first['conversation_id'], '--turn', first['turn_id'],
                      extra_env={'SHINKU_PARENT_TERMINAL':'1'}) as (proc, send, until):
            until('/shinku 返回真红')
            until(first['turn_id'])
            send('回真红\n')
            assert proc.wait(timeout=5) == 0
        assert len(bench.store.read('conversation', first['conversation_id'])['turns']) == 2


def test_parent_terminal_opens_branch_and_returns_to_same_chat(tmp_path, remote, request):
    """真实嵌套 TTY：从普通入口开空分支，切到工作台，回原对话再说话。"""
    import socket
    import sys
    import threading
    import uvicorn
    from test_angelos_cli_terminal import terminal
    args = {'operation':'create', 'branches':[{'title':'测试分支'}]}
    bridge, chat, sent, store, coordinator = bridge_for(tmp_path, remote, [
        selected(args), {'kind':'final', 'text':'回到了原对话。'}])
    request.addfinalizer(lambda: close(store, coordinator))
    settings = load_settings({'SHINKU_DATA_ROOT':str(tmp_path/'pet')})
    app = create_app(settings, qq_agent_assembly=SimpleNamespace(bridge=bridge))
    with socket.socket() as sock, server_at(tmp_path/'work') as (url, bench, *rest):
        sock.bind(('127.0.0.1', 0))
        endpoint = f'http://127.0.0.1:{sock.getsockname()[1]}'
        server = uvicorn.Server(uvicorn.Config(app, log_level='error', access_log=False))
        thread = threading.Thread(target=server.run, kwargs={'sockets':[sock]}, daemon=True)
        thread.start()
        try:
            wait_until(lambda: server.started, bool)
            launcher = tmp_path/'parent'
            launcher.write_text(f'#!{sys.executable}\nimport os,sys\nos.execv(sys.executable, '
                                f'[sys.executable,"-m","shinku","chat","--endpoint",{endpoint!r}])\n')
            launcher.chmod(0o700)
            with terminal(url, tmp_path, launcher=str(launcher), plain_input=False,
                          extra_env={'ANGELOS_URL':url, 'XDG_STATE_HOME':str(tmp_path/'state'),
                                     'ANGELOS_CLI_PLAIN_INPUT':'1'}) as (proc, send, until):
                until('等你说话')
                send('开个空会话\r')
                until('已建空会话')
                send('/angelos 1\r')
                until('/shinku 返回真红')
                cid = bench.store.list('conversation')[0]['id']
                until(cid)
                send('/shinku\n')
                until('真红')
                send('晚上好\r')
                until('回到了原对话')
                send('\x11')
                assert proc.wait(timeout=6) == 0
            assert not sent and len(bench.store.list('conversation')) == 1
        finally:
            server.should_exit = True
            thread.join(8)


def test_uncertain_write_reopens_by_original_reference_without_resubmit(tmp_path):
    class DropReceipt(Client):
        def post(self, path, payload):
            value = super().post(path, payload)
            if path.endswith('/messages'):
                raise CLIError('submission_unknown')
            return value

    with server_at(tmp_path/'work', decisions=[FINAL]) as (url, bench, *rest):
        tree = Branches('parent', endpoint=url, state_root=tmp_path, client_factory=DropReceipt)
        args = {'operation':'create', 'branches':[{'title':'甲','text':'核对'}]}
        assert '未确认' in tree.execute(args, '核对', 'same')[0]
        reopened = Branches('parent', endpoint=url, state_root=tmp_path)
        assert '已有登记' in reopened.execute(args, '核对', 'same')[0]
        wait_until(reopened.report, lambda rows: FINAL['text'] in rows[0])
        row, = reopened.rows()
        assert len(bench.store.read('conversation', row['cid'])['turns']) == 1


def test_empty_branch_adopts_first_direct_turn_and_ignores_other_sessions(tmp_path):
    from test_angelos_cli import invoke
    with server_at(tmp_path/'work', decisions=[FINAL, FINAL]) as (url, bench, *rest):
        tree = Branches('parent', endpoint=url, state_root=tmp_path)
        tree.execute({'operation':'create','branches':[{'title':'空'}]}, '建空会话', 'new')
        row, = tree.rows()
        _, first = invoke(url, tmp_path, 'run', '--session', row['cid'], '直接下达')
        invoke(url, tmp_path, 'run', '--session', row['cid'], '单独的后续轮')
        assert FINAL['text'] in tree.report()[0]
        assert tree.rows()[0]['tid'] == first['turn_id']


def test_qq_and_regular_desktop_cannot_offer_client_actions(tmp_path, remote, request):
    from test_desktop_qq_continuity import qq_turn
    from fastapi.testclient import TestClient
    bridge, chat, _, store, coordinator = bridge_for(tmp_path, remote, [
        {'kind':'final','text':'你好。'}, {'kind':'final','text':'你好。'}])
    request.addfinalizer(lambda: close(store, coordinator))
    app = create_app(load_settings({'SHINKU_DATA_ROOT':str(tmp_path/'pet')}), qq_agent_assembly=SimpleNamespace(bridge=bridge))
    # 合成发送器只记录本机内存，用主人身份也不能取得本机终端能力。
    bridge(qq_turn('你好', sender='fixture'))
    with TestClient(app, base_url='http://127.0.0.1') as http:
        value = http.post('/api/pet/chat', json={'text':'你好','workbench':[]}).json()
        assert 'terminal_action' not in value
    assert all(NAME not in [s['function']['name'] for s in call.get('native_tools') or []] for call in chat.calls)


def test_connection_loss_does_not_reuse_other_branch_receipts(tmp_path):
    with server_at(tmp_path/'work') as (url, bench, *rest):
        tree = Branches('parent', endpoint=url, state_root=tmp_path)
        tree.execute({'operation':'create','branches':[{'title':'甲'}, {'title':'乙'}]}, '开两个空会话', 'create')
    lines = tree.report()
    assert len(lines) == 2 and all('暂未确认' in line and 'connection_failed' in line for line in lines)


def test_direct_first_turn_wins_over_stale_empty_branch(tmp_path):
    from test_angelos_cli import invoke
    with server_at(tmp_path/'work', decisions=[FINAL]) as (url, bench, *rest):
        tree = Branches('parent', endpoint=url, state_root=tmp_path)
        tree.execute({'operation':'create','branches':[{'title':'空'}]}, '开空会话', 'one')
        row, = tree.rows()
        _, first = invoke(url, tmp_path, 'run', '--session', row['cid'], '工作台直接发的第一轮')
        with pytest.raises(CLIError, match='first_turn_exists'):
            tree.execute({'operation':'start','target':str(row['id']),'text':'另一条'}, '另一条', 'two')
        assert FINAL['text'] in tree.report()[0]
        assert tree.rows()[0]['tid'] == first['turn_id']
        assert len(bench.store.read('conversation', row['cid'])['turns']) == 1


def test_approval_notification_requires_human_workbench_decision(tmp_path):
    from test_agent_recovery import write
    with server_at(tmp_path/'work', level='waw', decisions=lambda tool: [write(tool), FINAL]) as (url, bench, host, tool, _):
        tree = Branches('parent', endpoint=url, state_root=tmp_path)
        tree.execute({'operation':'create','branches':[{'title':'写入','text':'写入样例'}]}, '写入样例', 'new')
        wait_until(lambda: tree.report(changes=True), lambda lines: any('待批准' in s for s in lines))
        assert tool.calls == 0 and not tool.path.exists()
        approval, = Client(url).get('/permissions')['permissions']['pending']
        Client(url).post('/approvals/' + approval['id'], {'revision':approval['revision'], 'decision':'deny'})
        wait_until(tree.report, lambda lines: '待批准' not in lines[0])
        assert tool.calls == 0
