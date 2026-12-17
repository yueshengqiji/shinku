"""angelos 命令入口；参数解析和退出码，不承载 Agent 决策或执行循环。

读路径只访问现有宿主；新任务/控制/下载由明确命令触发。JSON 模式 stdout 恰好一个
结果对象，stderr 为进度。超时/中断返回原定位，不自动重试任务或提升宿主权限。
"""
import argparse
import math
import os
import sys

from .chat_output import write_line
from .client import Client, CLIError, component
from .display import agent_block, emit, emit_history, exit_status, notice
from .session import Session, workspace_brief
from .state import State


def _options(parser, *, child=False):
    def default(value):
        return argparse.SUPPRESS if child else value
    parser.add_argument('--endpoint', default=default(os.environ.get('ANGELOS_URL', 'http://127.0.0.1:8770')),
                        help='本机 Angelos 地址（默认8770）')
    parser.add_argument('-C', '--directory', default=default(None), help='工作目录，默认当前目录')
    parser.add_argument('--workspace', default=default(None), help='明确选择已有工作区ID')
    parser.add_argument('--state-dir', default=default(None), help='CLI 请求定位记录目录')
    parser.add_argument('--timeout', type=float, default=default(15), help='单次HTTP超时秒数')
    parser.add_argument('--json', action='store_true', default=default(False), help='stdout 输出一个JSON对象')


def parser():
    root = argparse.ArgumentParser(prog='angelos', description='Angelos 终端客户端；不带子命令进入交互会话。')
    _options(root)
    root.add_argument('--version', action='version', version='Angelos CLI 0.1.0')
    sub = root.add_subparsers(dest='command')
    commands = {}
    for name, help_text in [('chat', '交互会话'), ('run', '提交一次任务'), ('sessions', '列出会话'),
            ('attach', '接回已有会话'), ('status', '只读查看任务'), ('cancel', '明确取消任务'),
            ('resume', '明确继续任务'), ('answer', '回答宿主问题'), ('supplement', '补充任务要求'),
            ('approvals', '查看本任务待批准调用'), ('approve', '按所见修订批准一次调用'),
            ('deny', '按所见修订拒绝一次调用'), ('artifacts', '列出当前和历史产物'),
            ('download', '下载指定产物到新文件'), ('tools', '查看真实工具回执'), ('thinking', '打开指定轮次的模型思考窗口'),
            ('history', '查看会话历史页'), ('usage', '查看会话用量'),
            ('requests', '列出本机提交定位记录'), ('workspaces', '列出工作区ID与目录'),
            ('doctor', '只读检查连接与宿主权限'), ('permissions', '查看或切换共享宿主权限')]:
        p = commands[name] = sub.add_parser(name, help=help_text, description=help_text)
        _options(p, child=True)
    for name in ['chat', 'run']:
        commands[name].add_argument('--session', help='使用已有会话ID')
    commands['chat'].add_argument('--turn', help='配合 --session 直接观察该会话内的指定轮次')
    p = commands['run']
    p.add_argument('text', nargs='?', help='任务正文')
    p.add_argument('--stdin', action='store_true', help='明确读取UTF-8标准输入（最多12000字）')
    p.add_argument('--request-key', help='显式稳定轮次键；相同键不同正文由宿主拒绝')
    p.add_argument('--detach', action='store_true', help='提交后返回，不等待结束')
    p.add_argument('--agents', action='store_true', help='本任务允许单层只读子代理，最多两个')
    p = commands['sessions']
    p.add_argument('--all', action='store_true', help='全部工作区')
    p.add_argument('--cursor', default='')
    p.add_argument('--query', default='')
    commands['workspaces'].add_argument('--create', action='store_true', help='为当前目录新建独立工作区')
    commands['workspaces'].add_argument('--name', help='新工作区名称，需配合 --create')
    commands['workspaces'].add_argument('--read-only', action='store_true', help='新工作区只读，需配合 --create')
    for name in ['attach', 'history', 'usage']:
        commands[name].add_argument('session', help='会话ID')
    commands['history'].add_argument('--cursor', default='')
    commands['workspaces'].add_argument('--set-write-dir', action='append', default=[], metavar='PATH',
        help='设置工作区完整的额外可写目录列表，可重复指定')
    commands['workspaces'].add_argument('--clear-write-dirs', action='store_true', help='清除当前工作区额外可写目录')
    commands['permissions'].add_argument('level', nargs='?', help='zayin / he / waw / aleph；省略时只查询')
    for name in ['status', 'cancel', 'resume', 'answer', 'supplement', 'approvals', 'approve', 'deny', 'artifacts', 'download', 'tools', 'thinking']:
        commands[name].add_argument('reference', help='会话ID/轮次ID，或本机已记录的宿主任务ID')
    for name in ['answer', 'supplement']:
        commands[name].add_argument('text')
    for name in ['approve', 'deny']:
        commands[name].add_argument('approval_id')
        commands[name].add_argument('--revision', required=True, help='approvals显示的权限修订号')
    p = commands['download']
    p.add_argument('index', type=int, help='产物下标，从0起')
    p.add_argument('--output', required=True, help='明确的新文件路径；已有文件拒绝覆盖')
    p.add_argument('--attempt', type=int, help='下载历史副本的尝试号')
    p.add_argument('--result-hash', help='与历史尝试配套的结果摘要')
    for name in ['chat', 'run', 'attach', 'resume', 'answer']:
        commands[name].add_argument('--wait-timeout', type=float, default=300,
                                    help='观察上限秒数，0为持续观察；超时不取消任务')
    return root


def run(args):
    command = args.command or 'chat'
    timeout = getattr(args, 'wait_timeout', 300)
    if not math.isfinite(timeout) or timeout < 0:
        raise CLIError('invalid_wait_timeout', exit_code=2)
    client = Client(args.endpoint, timeout=args.timeout)
    state = State(args.state_dir)
    if command == 'requests':
        from .inbox_receipts import requests
        return {'requests': requests(client, state)}, 0
    if command == 'run':
        if args.stdin and args.text is not None:
            raise CLIError('choose_text_or_stdin', exit_code=2)
        text = sys.stdin.read(12001) if args.stdin else args.text
        if text is None or not text.strip() or len(text) > 12000:
            raise CLIError('invalid_message', '请提供1–12000字的任务，或使用 --stdin。', exit_code=2)
    # 过程正文用与最终答复相同的身份色块呈现，让它在终端里一眼可辨不是我隐藏也不是工具回执。
    def say(text):
        if str(text or '').strip():
            # 机器输出只有最终 JSON；过程正文仍可在 stderr 查看。
            stream = sys.stderr if args.json else sys.stdout
            write_line(agent_block(str(text), color=not args.json), file=stream, flush=True)
    session = Session(client, state, directory=args.directory, workspace_id=args.workspace,
                      notify=notice, say=say)
    if command == 'workspaces':
        if args.clear_write_dirs and (args.set_write_dir or args.create):
            raise CLIError('invalid_workspace_write_roots', exit_code=2)
        if (args.name or args.read_only) and not args.create:
            raise CLIError('workspace_create_required', exit_code=2)
        if args.create:
            created = session.create_workspace(args.name, read_only=args.read_only, extra_write_roots=args.set_write_dir)
            return {'workspace': workspace_brief(created)}, 0
        if args.set_write_dir or args.clear_write_dirs:
            selected = session.workspace()
            if selected is None:
                raise CLIError('workspace_unavailable')
            updated = client.post('/workspaces/' + component(selected['id']), {'extra_write_roots': args.set_write_dir})
            return {'workspace': workspace_brief(updated['workspace'])}, 0
        return {'workspaces': [workspace_brief(w) for w in session.boot['workspaces']]}, 0
    if command == 'permissions':
        return {'permissions': session.permissions(args.level)}, 0
    if command == 'doctor':
        controls = client.get('/permissions')['permissions']
        matches = session.workspace_matches()
        chosen = session.workspace() if args.workspace or len(matches) <= 1 else None
        return {'endpoint': client.endpoint, 'agent': session.boot['agent'],
                'permission_level': controls.get('level'), 'permissions_shared_with_web': True,
                'workspace': workspace_brief(chosen) if chosen else None,
                'workspace_candidates': [workspace_brief(w) for w in matches],
                'workspace_selection_required': not args.workspace and len(matches) > 1}, 0 if session.boot['agent'].get('ready') else 1
    if command == 'chat':
        if args.json:
            raise CLIError('json_requires_command', 'JSON模式请使用run/status等子命令。', exit_code=2)
        from .interactive import chat
        turn_id = getattr(args, 'turn', None)
        if turn_id and not getattr(args, 'session', None):
            raise CLIError('session_required', exit_code=2)
        return None, chat(session, cid=getattr(args, 'session', None), timeout=timeout,
                          **({'turn_id': turn_id} if turn_id else {}))
    if command == 'sessions':
        return session.sessions(all_workspaces=args.all, cursor=args.cursor, query=args.query), 0
    if command == 'history':
        emit_history(session.history(args.session, cursor=args.cursor), as_json=args.json, observe=session.observe)
        return None, 0
    if command == 'usage':
        return client.get('/conversations/' + component(args.session) + '/usage'), 0
    if command == 'run':
        cid = args.session or session.new_conversation()
        if args.session:
            _, workspace = session.check_session(cid)
            notice('目标会话工作区 ' + (workspace.get('path') or workspace['name']))
        session.next_subagents = getattr(args, 'agents', False)
        value = session.submit(cid, text, request_key=args.request_key)
        if not args.detach:
            value = session.watch(cid, value['turn_id'], timeout=timeout)
        return value, exit_status(value)
    if command == 'attach':
        if sys.stdin.isatty() and not args.json:
            from .interactive import chat
            return None, chat(session, cid=args.session, timeout=timeout)
        data, _ = session.check_session(args.session)
        if not data['items']:
            return {'conversation_id': args.session, 'status': 'empty'}, 0
        value = session.watch(args.session, data['items'][0]['turn']['id'], timeout=timeout)
        return value, exit_status(value)
    cid, tid = session.resolve(args.reference)
    if command == 'artifacts':
        return session.artifacts(cid, tid), 0
    if command == 'download':
        if args.index < 0 or bool(args.attempt is not None) != bool(args.result_hash):
            raise CLIError('invalid_artifact_reference', exit_code=2)
        return session.download(cid, tid, args.index, args.output, attempt=args.attempt, result_hash=args.result_hash), 0
    if command == 'thinking':
        from .thinking import read_thinking, show_thinking
        if args.json:
            return read_thinking(client, cid, tid), 0
        show_thinking(client, cid, tid)
        return None, 0
    if command == 'tools':
        return client.get(f'/conversations/{component(cid)}/tools/{component(tid)}'), 0
    value = session.observe(cid, tid)
    if command in {'approvals', 'approve', 'deny'}:
        rows = session.approvals(value)
        if command == 'approvals':
            return {'reference': value['reference'], 'pending': rows}, 0
        row = next((r for r in rows if r['id'] == args.approval_id and r['revision'] == args.revision), None)
        if row is None:
            raise CLIError('approval_expired', '批准记录或修订已变化，请重新查看。')
        session.approve(value, row, command)
        return {'reference': value['reference'], 'approval_id': row['id'], 'decision': command}, 0
    if command in {'cancel', 'resume', 'answer', 'supplement'}:
        value = session.control(value, command, getattr(args, 'text', ''))
        if command in {'resume', 'answer'}:
            value = session.watch(cid, tid, timeout=timeout)
    return value, exit_status(value)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        value, code = run(args)
        if value is not None:
            emit(value, as_json=args.json, show_checkpoint=args.command == 'status')
        return code
    except CLIError as exc:
        value = {'ok': False, 'error': exc.code, 'message': str(exc), **exc.details}
        emit(value, as_json=args.json)
        return exc.exit_code
    except KeyboardInterrupt:
        emit({'ok': False, 'error': 'detached', 'message': '已断开终端观察；任务未取消，使用requests查看定位。'}, as_json=args.json)
        return 130
    except (OSError, UnicodeError):
        emit({'ok': False, 'error': 'local_io_error', 'message': '本机输入、状态记录或目标文件读写失败。'}, as_json=args.json)
        return 1
