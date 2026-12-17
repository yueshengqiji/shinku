"""CLI 真 HTTP/子进程验收；真实AgentService、SQLite和临时文件，模型固定离线。

本模块拥有测试服务/进程生命周期；客户端不直接读数据库，测试仅用账本独立核对
重复执行和权限效果。所有网络限于随机本机端口，不读取生产配置或私用实现。
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest
import uvicorn

from shinku.angelos.app import create_angelos_app
from shinku.angelos.host import ServiceHost
from shinku.angelos.permissions import PermissionControls
from shinku.angelos_cli.client import CLIError, Client
from shinku.angelos_cli.session import Session
from shinku.angelos_cli.state import State
from test_agent_questions import WAIT, FINAL
from test_agent_recovery import Runtime, service_at, write


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def server_at(root, *, decisions=None, level='aleph', responder=None, max_workers=1, models=None):
    root.mkdir(parents=True, exist_ok=True)
    runtime = Runtime()
    service, _, tool, _ = service_at(root, runtime, materials=True, max_workers=max_workers)
    runtime.decisions = list(decisions(tool) if callable(decisions) else decisions or [FINAL])
    if responder:
        runtime.call_chat_json = responder
    host = ServiceHost(service, models=models, permissions=PermissionControls(root/'permissions.json', default=level))
    app = create_angelos_app(root/'ui', host=host)
    sock = socket.socket(); sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level='error', access_log=False))
    thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not server.started and time.monotonic() < deadline:
            time.sleep(.01)
        assert server.started
        yield f'http://127.0.0.1:{port}', app.state.angelos, host, tool, runtime
    finally:
        server.should_exit = True
        thread.join(8)
        service.coordinator.shutdown(wait=True)
        service.task_store.close()
        sock.close()
        assert not thread.is_alive()


def command(endpoint, directory, *args):
    return [sys.executable, '-m', 'shinku.angelos_cli', '--endpoint', endpoint,
            '-C', str(directory), '--state-dir', str(directory/'client-state'), *map(str, args)]


def environment():
    return {**os.environ, 'PYTHONPATH': str(ROOT/'src') + os.pathsep + str(ROOT/'tests'),
            'PYTHONIOENCODING': 'utf-8'}


def invoke(endpoint, directory, *args, input=None):
    result = subprocess.run(command(endpoint, directory, *args, '--json'), input=input,
                            text=True, capture_output=True, env=environment(), timeout=15)
    assert 'Traceback' not in result.stderr, result.stderr
    return result, json.loads(result.stdout)


def session_for(endpoint, root):
    return Session(Client(endpoint), State(root/'state'), directory=root)


def test_real_http_run_sessions_history_and_json(tmp_path):
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        out, value = invoke(url, tmp_path, 'run', '--stdin', input='只给合成回复。')
        assert out.returncode == 0, value
        cid, tid = value['reference'].split('/')
        assert value['reply'] == FINAL['text'] and value['status'] == 'completed'
        assert len(runtime.calls) == 1 and tool.calls == 0
        assert '任务定位' in out.stderr
        assert bench.store.turn(cid, tid)['text'] == '只给合成回复。'
        _, listing = invoke(url, tmp_path, 'sessions')
        assert [r['id'] for r in listing['sessions']] == [cid]
        other = tmp_path/'another'; other.mkdir()
        assert invoke(url, other, 'sessions')[1]['sessions'] == []
        assert len(invoke(url, other, 'sessions', '--all')[1]['sessions']) == 1
        assert invoke(url, tmp_path, 'history', cid)[1]['items'][0]['turn']['id'] == tid
        assert invoke(url, tmp_path, 'status', value['task_id'])[1]['reference'] == value['reference']
        assert len(invoke(url, tmp_path, 'requests')[1]['requests']) == 1
        token = Client(url).get('/bootstrap')['token']
        files = list((tmp_path/'client-state').glob('*.json'))
        assert all(f.stat().st_mode & 0o777 == 0o600 for f in files)
        assert '只给合成回复' not in files[0].read_text() and token not in out.stdout + out.stderr + files[0].read_text()


def test_lost_submit_response_reconciles_original_and_duplicate_never_executes_twice(tmp_path):
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        session = session_for(url, tmp_path); cid = session.new_conversation()
        original = session.client.post
        sent = []
        def lost(path, payload):
            result = original(path, payload)
            if path.endswith('/messages'):
                sent.append(payload)
                raise CLIError('submission_unknown', exit_code=4)
            return result
        session.client.post = lost
        value = session.submit(cid, '合成请求', request_key='stable')
        assert value['submission_reconciled'] and len(sent) == 1
        session.watch(cid, 'stable', timeout=5, interval=.01)
        session.client.post = original
        session.submit(cid, '合成请求', request_key='stable')
        assert len(runtime.calls) == 1 and len(bench.store.read('conversation', cid)['turns']) == 1
        with pytest.raises(CLIError, match='idempotency_key_conflict'):
            session.submit(cid, '不同请求', request_key='stable')
        assert len(runtime.calls) == 1


def test_unaccepted_unknown_submit_only_records_reference_and_does_not_retry(tmp_path):
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        session = session_for(url, tmp_path); cid = session.new_conversation(); calls = []
        def fail(path, payload):
            calls.append(path)
            raise CLIError('submission_unknown', exit_code=4)
        session.client.post = fail
        with pytest.raises(CLIError) as caught:
            session.submit(cid, '合成请求', request_key='unknown')
        assert caught.value.details['reference'] == cid+'/unknown'
        assert len(calls) == 1 and not runtime.calls
        assert session.state.rows(url)[0]['reference'] == cid+'/unknown'


def test_question_answer_via_real_cli_preserves_attempt_and_no_read_reexecution(tmp_path):
    with server_at(tmp_path, decisions=[WAIT, FINAL]) as (url, bench, host, tool, runtime):
        result, value = invoke(url, tmp_path, 'run', '整理合成资料，语言由我决定。')
        assert result.returncode == 3 and value['question']['text'] == WAIT['text']
        for _ in range(2):
            assert invoke(url, tmp_path, 'status', value['reference'])[1]['status'] == 'waiting_user'
        assert len(runtime.calls) == 1
        result, answered = invoke(url, tmp_path, 'answer', value['reference'], '中文')
        assert result.returncode == 0 and answered['attempt'] == 2, answered
        assert len(runtime.calls) == 2


def test_real_writer_approval_and_download_history(tmp_path):
    with server_at(tmp_path, decisions=lambda tool: [write(tool), FINAL], level='waw') as (url, bench, host, tool, runtime):
        result, value = invoke(url, tmp_path, 'run', '生成并交付指定合成文件。')
        assert result.returncode == 3 and value.get('pending_approvals'), value
        assert tool.calls == 0 and not tool.path.exists()
        row, = value['pending_approvals']
        result, error = invoke(url, tmp_path, 'approve', value['reference'], row['id'], '--revision', 'stale')
        assert result.returncode == 1 and error['error'] == 'approval_expired'
        invoke(url, tmp_path, 'approve', value['reference'], row['id'], '--revision', row['revision'])
        result, ended = invoke(url, tmp_path, 'attach', value['conversation_id'])
        assert result.returncode == 0 and tool.calls == 1, ended
        assert ended['artifacts']
        dest = tmp_path/'download.txt'
        result, saved = invoke(url, tmp_path, 'download', value['reference'], 0, '--output', dest)
        assert result.returncode == 0 and dest.read_bytes() == tool.path.read_bytes(), saved
        assert invoke(url, tmp_path, 'download', value['reference'], 0, '--output', dest)[1]['error'] == 'destination_exists'
        deadline = time.monotonic() + 3
        while True:
            artifacts = invoke(url, tmp_path, 'artifacts', value['reference'])[1]
            history = artifacts['history']['items']
            if history and history[0].get('observation') or time.monotonic() > deadline:
                break
            time.sleep(.02)
        item = history[0]
        tool.path.write_text('changed after delivery')
        assert invoke(url, tmp_path, 'download', value['reference'], 0, '--output', tmp_path/'stale.txt')[0].returncode == 1
        result, saved = invoke(url, tmp_path, 'download', value['reference'], item['index'], '--output', tmp_path/'history.txt',
                              '--attempt', item['attempt'], '--result-hash', item['result_hash'])
        assert result.returncode == 0 and (tmp_path/'history.txt').read_bytes() == dest.read_bytes(), saved


def test_detach_wait_timeout_ctrl_c_and_attach_do_not_cancel_or_repeat(tmp_path):
    started, release = threading.Event(), threading.Event(); calls = []
    def respond(**kw):
        calls.append(kw); started.set(); release.wait(10); return FINAL
    with server_at(tmp_path, responder=respond) as (url, bench, host, tool, runtime):
        try:
            result, value = invoke(url, tmp_path, 'run', '合成慢任务', '--detach')
            assert result.returncode == 7 and started.wait(3), value
            result, observed = invoke(url, tmp_path, 'attach', value['conversation_id'], '--wait-timeout', '.02')
            assert result.returncode == 7 and observed['observation_timed_out']
            process = subprocess.Popen(command(url, tmp_path, 'attach', value['conversation_id'], '--json'),
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment())
            time.sleep(.35); process.send_signal(signal.SIGINT)
            stdout, stderr = process.communicate(timeout=4)
            assert process.returncode == 130 and json.loads(stdout)['error'] == 'detached', stderr
            current = session_for(url, tmp_path).observe(*value['reference'].split('/'))
            assert current['active'] and len(calls) == 1
            release.set()
            result, ended = invoke(url, tmp_path, 'attach', value['conversation_id'])
            assert result.returncode == 0 and len(calls) == 1, ended
        finally:
            release.set()


@pytest.mark.parametrize('endpoint', ['https://127.0.0.1:8770', 'http://remote.example:8770',
    'http://name:password@127.0.0.1:8770', 'http://127.0.0.1:8770/path', 'http://127.0.0.1:8770?x=y'])
def test_nonlocal_or_credential_urls_rejected_before_network(endpoint):
    with pytest.raises(CLIError):
        Client(endpoint)


def test_terminal_escape_and_partial_or_stale_report_do_not_claim_success():
    from shinku.angelos_cli.display import safe_text, snapshot, exit_status
    assert '\x1b' not in safe_text('\x1b]52;c;clipboard\x07\u202eabc')
    assert '\u202e' not in safe_text('\u202eabc')
    stale = snapshot('c', {'id':'t', 'task_id':'task', 'read_error':'lost', 'reply':'old success', 'stage':'completed'})
    assert stale['status']=='unknown' and not stale['reply'] and exit_status(stale)==4
    assert exit_status({'status':'partial'})==5


def test_cancel_and_resume_follow_current_host_eligibility(tmp_path):
    with server_at(tmp_path, decisions=[WAIT, FINAL]) as (url, bench, host, tool, runtime):
        _, value = invoke(url, tmp_path, 'run', '合成等待用户的任务')
        result, refused = invoke(url, tmp_path, 'resume', value['reference'])
        assert result.returncode == 1 and len(runtime.calls) == 1, refused
        result, stopped = invoke(url, tmp_path, 'cancel', value['reference'])
        assert result.returncode == 6 and stopped['status'] == 'canceled', stopped
        assert len(runtime.calls) == 1
        # 取消清除原待答状态；宿主允许显式继续时，CLI不另造禁止恢复规则。
        result, resumed = invoke(url, tmp_path, 'resume', value['reference'])
        assert result.returncode == 0 and len(runtime.calls) == 2 and resumed['attempt'] == 2, resumed


def test_duplicate_directory_requires_explicit_workspace_and_doctor_still_works(tmp_path):
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        client = Client(url)
        one = client.post('/workspaces', {'name':'one','path':str(tmp_path)})['workspace']
        two = client.post('/workspaces', {'name':'two','path':str(tmp_path)})['workspace']
        result, doctor = invoke(url, tmp_path, 'doctor')
        assert result.returncode == 0 and doctor['workspace_selection_required']
        result, refused = invoke(url, tmp_path, 'run', '合成请求')
        assert result.returncode == 1 and refused['error'] == 'workspace_ambiguous' and not runtime.calls
        result, value = invoke(url, tmp_path, 'run', '合成请求', '--workspace', two['id'])
        assert result.returncode == 0, value
        assert bench.store.conversation_meta(value['conversation_id'])['workspaceId'] == two['id']


def test_workspace_read_only_cli_round_trip(tmp_path):
    with server_at(tmp_path) as (url, bench, _, _, _):
        result, created = invoke(url, tmp_path, 'workspaces', '--create', '--name', '分析', '--read-only')
        assert result.returncode == 0
        workspace = created['workspace']
        assert workspace['access'] == 'read_only'
        assert bench.store.read('workspace', workspace['id'])['access'] == 'read_only'
        _, listing = invoke(url, tmp_path, 'workspaces')
        assert workspace in listing['workspaces']


def test_failed_task_can_be_explicitly_resumed_once(tmp_path):
    with server_at(tmp_path, decisions=[RuntimeError('isolated provider failure'), FINAL]) as (url, bench, host, tool, runtime):
        result, value = invoke(url, tmp_path, 'run', '合成恢复任务')
        assert result.returncode == 1 and value['status'] == 'failed', value
        assert len(runtime.calls) == 1
        result, resumed = invoke(url, tmp_path, 'resume', value['reference'])
        assert result.returncode == 0 and resumed['attempt'] == 2, resumed
        assert len(runtime.calls) == 2


def test_submit_keyboard_interrupt_keeps_query_handle(tmp_path):
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        session = session_for(url, tmp_path); cid = session.new_conversation()
        original = session.client.post
        def interrupted(path, payload):
            original(path, payload)
            raise KeyboardInterrupt
        session.client.post = interrupted
        with pytest.raises(CLIError) as caught:
            session.submit(cid, '合成请求', request_key='interrupt')
        assert caught.value.exit_code == 130 and caught.value.details['reference'] == cid+'/interrupt'
        session.watch(cid, 'interrupt', timeout=5, interval=.01)
        assert len(runtime.calls) == 1


def test_local_state_corruption_stops_before_a_new_submission(tmp_path):
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        session = session_for(url, tmp_path); cid = session.new_conversation()
        session.state.root.mkdir()
        path = session.state.path(url, cid+'/corrupt'); path.write_text('not-json')
        with pytest.raises(CLIError, match='state_record_invalid'):
            session.submit(cid, '合成请求', request_key='corrupt')
        assert not runtime.calls and path.read_text() == 'not-json'


def test_no_redirect_or_proxy_leaks_local_token(tmp_path, monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    hits = []
    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(302); self.send_header('Location', 'http://example.invalid/collect'); self.end_headers()
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(('127.0.0.1', 0), Redirect)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')
    monkeypatch.setenv('NO_PROXY', '')
    try:
        with pytest.raises(CLIError, match='本机接口发生重定向'):
            Client(f'http://127.0.0.1:{server.server_port}').bootstrap()
        assert hits == ['/angelos/api/bootstrap?compact=true']
    finally:
        server.shutdown(); server.server_close(); thread.join(2)


@pytest.mark.parametrize('oversized', [False, True])
def test_socket_closes_after_server_acceptance_queries_without_resubmission(tmp_path, oversized):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.request import Request, ProxyHandler, build_opener
    with server_at(tmp_path) as (url, bench, host, tool, runtime):
        sends = []
        class DropReply(BaseHTTPRequestHandler):
            def forward(self):
                body = self.rfile.read(int(self.headers.get('Content-Length', 0))) if self.command == 'POST' else None
                headers = {'Content-Type':'application/json', 'X-Angelos-Token':self.headers.get('X-Angelos-Token','')}
                request = Request(url+self.path, data=body, headers=headers)
                with build_opener(ProxyHandler({})).open(request, timeout=4) as response:
                    raw = response.read()
                if self.command == 'POST' and self.path.endswith('/messages'):
                    sends.append(body)
                    if oversized:
                        data = b' ' * (16 * 1024 * 1024 + 1)
                        self.send_response(200); self.send_header('Content-Length', str(len(data))); self.end_headers()
                        self.wfile.write(data)
                        return
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.connection.close()
                    return
                self.send_response(200); self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)
            do_GET = forward
            do_POST = forward
            def log_message(self, *args):
                pass
        proxy = ThreadingHTTPServer(('127.0.0.1',0), DropReply)
        thread = threading.Thread(target=proxy.serve_forever, daemon=True); thread.start()
        try:
            endpoint=f'http://127.0.0.1:{proxy.server_port}'
            result,value=invoke(endpoint,tmp_path,'run','合成网络断开任务')
            assert result.returncode==0 and len(sends)==1 and len(runtime.calls)==1,value
            assert value['reply']==FINAL['text']
        finally:
            proxy.shutdown();proxy.server_close();thread.join(2)


def test_cli_watch_omits_step_counts_and_shows_compact_readonly_receipts(tmp_path):
    import re
    from shinku.angelos_cli.display import progress_line
    # 1. 验证 progress_line 不包含“工具 X 次”
    val = {'status': 'running', 'tools_used': 99, 'progress': {'text': '正在执行命令。'}}
    line = progress_line(val)
    assert '99' not in line
    assert '工具' not in line
    assert '次' not in line
    assert '[running] 正在执行命令。' == line

    # 2. 读取、搜索保留短回执，主要操作与报错仍分别显示。
    from types import SimpleNamespace
    mock_client = SimpleNamespace(bootstrap=lambda: {'workspaces': []})
    notifications = []
    messages = []
    session = Session(mock_client, None, directory=tmp_path,
                      notify=lambda msg, **kw: notifications.append((msg, kw)),
                      say=lambda text: messages.append(text))
    # mock observe 返回包含只读、主要动作和报错的快照
    call_count = 0
    def mock_observe(cid, tid, cached=None):
        nonlocal call_count
        call_count += 1
        active = (call_count == 1)
        return {
            'conversation_id': cid, 'turn_id': tid, 'active': active,
            'status': 'running' if active else 'completed',
            'allowed_actions': [],
            'progress': {
                'text': '任务执行中。',
                'events': [
                    {'id': 'e1', 'source': 'executor', 'state': 'ok', 'text': '读取代码 · a.py：已取得回执'},
                    {'id': 'e2', 'source': 'executor', 'state': 'ok', 'text': '搜索项目文件：已取得回执'},
                    {'id': 'e3', 'source': 'executor', 'state': 'ok', 'text': '应用文件修改 · b.py：已取得回执'},
                    {'id': 'e4', 'source': 'executor', 'state': 'ok', 'text': '执行命令：pytest tests/：已取得回执'},
                    {'id': 's1', 'source': 'executor', 'state': 'ok', 'kind': 'scope_access',
                     'text': '读取维护清单 · 为核实入口 · 已取得回执'},
                    {'id': 'e5', 'source': 'executor', 'state': 'error', 'text': '执行命令：命令已退出，退出码 1'},
                ],
                'updates': {
                    'rows': [
                        {'id': 'u1', 'text': '[patch] 应用文件修改补丁', 'is_error': False},
                        {'id': 'u2', 'text': '[error] 测试未通过', 'is_error': True},
                    ]
                }
            }
        }
    session.observe = mock_observe
    session.approvals = lambda val: []
    session.watch('c1', 't1', timeout=2)

    notified_texts = [n[0] for n in notifications]
    # 重复轮询不刷屏，但不能把正在进行的读取和搜索静默丢掉。
    assert sum(t.startswith('[scope]') and '为核实入口' in t for t in notified_texts) == 1
    assert sum('[tool] 读取代码' in t for t in notified_texts) == 1
    assert sum('[tool] 搜索项目' in t for t in notified_texts) == 1

    # 验证主要实质动作成功提炼通知（纯文本极客标签，无 emoji）
    assert any('[patch] 应用文件修改' in t for t in notified_texts)
    assert any('[exec] 执行命令' in t for t in notified_texts)

    # 验证报错提示提炼并使用了 kind='error' 标红
    errors = [n for n in notifications if '[error]' in n[0]]
    assert len(errors) >= 1
    assert any(err[1].get('kind') == 'error' for err in errors)

    # 验证过程历史提示不包含条数计数
    assert any('以下是本轮在此次连接之前已产生的过程记录' in m for m in messages)
    assert not any(re.search(r'以下\s*\d+\s*条', m) for m in messages)


def test_cli_execution_trace_and_tools_rendering(capsys):
    from shinku.angelos_cli.display import emit

    # 1. 验证轮次快照输出结构化执行记录
    snapshot_val = {
        'reference': 'conv_123/turn_456',
        'status': 'partial',
        'progress': {
            'events': [
                {'id': 'e1', 'state': 'ok', 'text': '调用工具 link_prior_request：已取得回执'},
                {'id': 'e2', 'state': 'error', 'text': '搜索项目文件 · test.py：执行报错'},
                {'id': 'e3', 'state': 'ok', 'text': '运行命令：pytest tests/'},
            ]
        },
        'reply': '部分处理完毕。'
    }
    emit(snapshot_val)
    out = capsys.readouterr().out
    assert '[trace] 执行记录 (共 3 项，含 1 处报错):' in out
    assert '[call]  调用工具 link_prior_request' in out
    assert '[error] 搜索项目文件 · test.py：执行报错' in out
    assert '[exec]  运行命令：pytest tests/' in out
    assert '部分处理完毕。' in out

    # 2. 验证 /tools 字典输出格式化工具清单而非原始大 JSON
    tools_val = {
        'ok': True,
        'activity': {
            'tools': {
                'total': 2,
                'rows': [
                    {'name': 'link_prior_request', 'status': 'ok', 'arguments': {'target': '消除弃用警告'}},
                    {'name': 'private_shell', 'status': 'error', 'arguments': {'command': 'pytest'}, 'error': 'process failed'}
                ]
            }
        }
    }
    emit(tools_val)
    tools_out = capsys.readouterr().out
    assert '[tools] 工具调用记录 (共 2 项):' in tools_out
    assert '[ok]    link_prior_request · target: 消除弃用警告' in tools_out
    assert '[error] private_shell · cmd: pytest' in tools_out
    assert '[error_detail] process failed' in tools_out
    assert '{' not in tools_out  # 杜绝原始 json dump


def test_cli_terminal_status_not_stuck_in_result_pending():
    from shinku.angelos_cli.display import snapshot, progress_line

    turn = {
        'id': 't_canceled',
        'task_id': 'agent:synthetic-canceled-task',
        'stage': 'executing',
        'presentation': {
            'available': True,
            'status': 'canceled',
            'reason': 'task_canceled',
            'execution': {'worker_active': False}
        },
        'live_progress': {'text': '本轮已停止，已发生的改动保留。'}
    }
    val = snapshot('conv1', turn)
    assert val['status'] == 'canceled'
    assert val['active'] is False
    assert val['result_pending'] is False
    line = progress_line(val)
    assert '等待当前轮次结果归档' not in line
    assert line == '[canceled] 本轮已停止，已发生的改动保留。'


def test_cli_say_uses_imported_agent_block(capsys):
    from shinku.angelos_cli import cli
    assert hasattr(cli, 'agent_block')
    rendered = cli.agent_block('[exec] 执行命令：pytest', color=False)
    assert '[exec] 执行命令：pytest' in rendered


def test_json_progress_goes_to_stderr(monkeypatch, tmp_path, capsys):
    from shinku.angelos_cli import cli

    class FixtureSession:
        def __init__(self, *args, say, **kwargs):
            say('合成过程记录')
            self.boot = {'workspaces': []}

    monkeypatch.setattr(cli, 'Session', FixtureSession)
    assert cli.main(['workspaces', '--json', '--state-dir', str(tmp_path)]) == 0
    streams = capsys.readouterr()
    assert json.loads(streams.out) == {'workspaces': []}
    assert '合成过程记录' in streams.err


def test_watch_cursor_survives_slice_timeout_and_transient_read_failure():
    from types import SimpleNamespace
    from shinku.angelos_cli.session import WatchCursor

    notifications, messages = [], []
    facts = {'progress_ledger': {}, 'ledger_status': 'running',
             'last_receipt': {'id': 'shell-1', 'name': 'private_shell'}}
    event = {'id': '1:shell-1', 'source': 'executor', 'state': 'ok', 'text': '运行命令：命令仍在运行'}
    first = {'status': 'running', 'active': True, 'progress': {
        'text': '等待模型', 'snapshot': facts, 'events': [event],
        'updates': {'rows': [{'id': 'u1', 'text': '先核对状态'}]}}}
    later = {'status': 'completed', 'active': False, 'progress': {**first['progress'],
        'text': '完成', 'events': [{**event, 'text': '运行命令：命令已退出，退出码 0'}],
        'updates': {'rows': [*first['progress']['updates']['rows'], {'id': 'u2', 'text': '核对结束'}]}}}
    cursor = WatchCursor()
    cached_reads = []
    replies = iter([first, CLIError('connection_failed'), first, later])

    def observe(cid, tid, cached):
        cached_reads.append(cached)
        reply = next(replies)
        if isinstance(reply, CLIError):
            raise reply
        return dict(reply)

    session = SimpleNamespace(notify=notifications.append, say=messages.append,
                              observe=observe, approvals=lambda _: [])
    def observe_slice():
        return Session.watch(session, 'c', 't', cursor=cursor, interval=0, timeout=1e-12)

    assert observe_slice()['observation_timed_out']
    with pytest.raises(CLIError, match='connection_failed'):
        observe_slice()
    assert observe_slice()['observation_timed_out']
    assert observe_slice()['status'] == 'completed'
    assert all(cache is cursor.cached for cache in cached_reads)
    assert messages == ['（以下是本轮在此次连接之前已产生的过程记录。）', '先核对状态', '核对结束']
    assert sum('工具回执' in line for line in notifications) == 1
    assert notifications.count('[running] 等待模型') == 1
    assert notifications.count('[exec] 运行命令：命令仍在运行') == 1
    assert notifications.count('[exec] 运行命令：命令已退出，退出码 0') == 1


def test_workspace_extra_roots_cli_replace_and_clear(tmp_path):
    root, extra = tmp_path / 'project', tmp_path / 'extra'
    root.mkdir()
    extra.mkdir()
    with server_at(tmp_path) as (url, bench, _, _, _):
        _, created = invoke(url, root, 'workspaces', '--create', '--name', '发布')
        wid = created['workspace']['id']
        code, result = invoke(url, root, 'workspaces', '--set-write-dir', str(extra))
        assert code.returncode == 0 and result['workspace']['extra_write_roots'] == [str(extra)]
        code, _ = invoke(url, root, 'workspaces', '--clear-write-dirs')
        assert code.returncode == 0
        workspace = bench.store.read('workspace', wid)
        assert workspace['name'] == '发布' and not workspace.get('extra_write_roots')
