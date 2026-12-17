"""Angelos 聊天入口。持有选中的会话和轮次，协调输入、观察及交互命令。"""
from contextlib import nullcontext
from copy import copy
from functools import partial
import os
import sys

from .blocking_watch import watch_turn
from .chat_output import write_line
from .client import CLIError, component
from .display import emit, notice, user_block, material_problem
# 旧宿主已登记的纯标准库检查仍从此入口导入该函数。
from .line_editor import _read_byte as _read_byte
from .prompt_input import BOTTOM_TOOLBAR_TEXT, paste_lines, read_message, use_prompt_toolkit
from .session import WatchCursor


HELP = '''Enter 发送；Alt+Enter 或 Ctrl+J 换行，粘贴内容自动按正文提交；首行输入 / 触发命令补全。
兼容降级或显式多行：/paste 开始多行，单独一行 /send 发送，/abort 放弃。
/status [--json] 当前轮次快照  /watch 接回观察  /history 最近20轮
/answer 文本 回答宿主问题  /supplement 文本 补充要求
/resume [轮次ID] 继续原任务  /cancel 取消任务  /compact 手动压缩历史
/code [步骤] 查看完整文件并定位步骤  /edit [步骤] 编辑当前文件
/agents [on|off|子任务ID|cancel 子任务ID] 子代理模式与详情
/thinking 模型思考窗口  /tools [调用ID] 工具回执  /artifacts 文件产物  /usage 用量
/back 返回会话选择  /sessions 当前目录会话  /attach 会话ID 切换会话  /new 新会话
/queue [正文] 排队或查看输入箱  /steer 正文 插入当前任务
/withdraw 消息ID 撤回排队  /release 消息ID 放行暂停队首
/approve ID 批准  /deny ID 拒绝  /requests 本机提交定位记录
/permissions [档位] 查看或切换共享宿主权限  /help 帮助  /quit 退出（后台任务继续）
交互终端运行中：Enter 排队，Ctrl+S 插入，Ctrl+O 保留草稿并切会话。逐行模式 Ctrl-C 暂离观察。'''


def input_toolbar(value):
    """待答状态优先于普通输入提示；只描述服务器状态，不赋予提交权限。"""
    question = (value or {}).get('question')
    if question:
        text = ('恢复受阻：资料需重新核验 · /status 查看详情' if material_problem(value) else
                '回答已保存，尚未恢复 · /answer 相同答案重试' if question.get('answer_received')
                else '任务已暂停 · /answer 回答内容 · /cancel 取消')
    elif value and value.get('active'):
        text = 'Enter 排队 · Ctrl+S 插入 · /cancel 停止'
    else:
        text = BOTTOM_TOOLBAR_TEXT
    return text + ' · Ctrl+O 切会话'


def chat(session, *, cid=None, timeout=300, turn_id=None):
    if not sys.stdin.isatty():
        raise CLIError('tty_required', '交互模式需要终端；管道请使用 angelos run --stdin。', exit_code=2)
    screen = None
    if use_prompt_toolkit():
        from .chat_screen import ChatScreen
        screen = ChatScreen()
    page = screen.page if screen else None
    conversation = _conversation(session, cid, timeout, turn_id, page)
    try:
        next(conversation)  # 先完成启动选择；关闭选择页也可以直接退出。
        if screen:
            return screen.run(conversation, timeout)
        while True:
            try:
                message = read_message(None)
            except (EOFError, KeyboardInterrupt, CLIError) as exc:
                conversation.throw(exc)
            else:
                conversation.send(message)
    except StopIteration as done:
        return done.value
    finally:
        conversation.close()


def _conversation(session, cid, timeout, turn_id, prompt_box, *, origin=None):
    """唯一的命令分派循环；两个前端都交付同一种 (正文, 粘贴标记) 输入。"""
    live = prompt_box.live if prompt_box else None
    embedded = os.environ.get('SHINKU_PARENT_TERMINAL') == '1'
    from .startup_picker import pick_startup_session
    if origin is None:
        controls = session.client.get('/permissions')['permissions']
        from .banner import show_banner
        show_banner()
        notice(f"Angelos · {session.client.endpoint} · 宿主默认模型 {session.boot['agent'].get('model', '未知')}")
        notice(f"当前目录 {session.directory} · 宿主权限 {controls.get('level', '未提供')}（与网页共享）")
        notice('Ctrl+O 切换会话 · /cancel 停止当前任务 · /help 查看命令' if live else
               '/back 返回会话选择；/help 查看命令；Ctrl-C 断开观察，/cancel 才取消任务。')
        if embedded:
            notice('/shinku 返回真红，后台任务继续。')
    value = None
    # 仅由当前交互循环持有的恢复标志：Ctrl-C 断开活动任务观察时置 True，
    # 用于支持空回车立即恢复观察；重新观察、切换会话、取消或提交新消息后清零。
    watch_paused = False

    # 显式工作区限制选择页；为发送消息自动创建的工作区仅属于当前聊天。
    picker_workspace_id = session.workspace_id

    def terminal_action(function, *args, own_loop=False, **kwargs):
        """选择器、Vim 和逐行输入独占终端，返回后继续原命令并在聊天区显示结果。"""
        if prompt_box:
            return (yield partial(function, *args, **kwargs), own_loop)
        return function(*args, **kwargs)

    def execution_view(observed, observer):
        # 宿主状态答复仍进入历史，但控制命令继续指向它所查询的执行轮次。
        if observed and observed.get('progress_target'):
            return observer.observe(observed['conversation_id'], observed['progress_target'])
        return observed

    def emit_current(*, show_checkpoint=False):
        if show_checkpoint:
            emit(value, show_checkpoint=True)
        else:
            emit(value)
        if live:
            from .live_input import needs_observation, turn_key
            if not needs_observation(value):
                live.finished.add(turn_key(value))

    def attach(identifier, target, initial_turn=None):
        nonlocal session, cid, value, watch_paused
        data, workspace = target.check_session(identifier)
        selected = data['conversation']['id']
        recent = data['items']
        active = (data.get('summary') or {}).get('activeTurn') if live else None
        tid = initial_turn or (active or {}).get('turnId') or (recent[0]['turn']['id'] if recent else None)
        observed = target.observe(selected, tid) if tid else None
        # 完整读到目标后才切换，避免查询失败时会话 ID 和任务句柄指向不同会话。
        selected_value = execution_view(observed, target)
        session.next_subagents = False
        session, cid, value, watch_paused = target, selected, selected_value, False
        session.next_subagents = False
        if prompt_box:
            if data.get('sync_cursor'):
                live.sync_cursors.setdefault(selected, data['sync_cursor'])
            prompt_box.selected = True
        else:
            from .live_input import recover_inputs
            recover_inputs(session, cid)
        notice(f"会话 {cid} · 工作区 {workspace.get('path') or workspace['name']}")
        if workspace.get('description'):
            notice('工作区说明：' + workspace['description'])
        if value:
            emit_current()

    if origin is not None:
        value, picker_workspace_id = origin
    else:
        if cid is None:
            try:
                cid = pick_startup_session(session, pending=controls.get('pending') or ())
            except EOFError:
                # 选择期间 Ctrl+D 直接退出；空回车才继续新建会话。
                notice('已退出终端，后台任务保持原状态。')
                return 0
        if cid:
            if prompt_box:
                prompt_box.cid = cid
            with prompt_box.capture() if prompt_box else nullcontext():
                attach(cid, session, turn_id)

    cursor_key, cursor = None, None

    def pause_watch():
        nonlocal watch_paused
        watch_paused = True

    def watch():
        nonlocal watch_paused, cursor_key, cursor
        watch_paused = False
        # 暂离观察去看代码时保留显示位置；新轮次或重试另开游标。
        key = (value['conversation_id'], value['turn_id'], value.get('attempt'))
        if (cursor_key is None or cursor_key[:2] != key[:2]
                or (key[2] is not None and cursor_key[2] not in (None, key[2]))):
            cursor = WatchCursor()
        cursor_key = key

        return watch_turn(session, value, timeout=timeout, cursor=cursor, on_pause=pause_watch)

    if not embedded and not live and value and value['active']:
        value = watch()
        emit(value)

    while True:
        try:
            if live:
                def update(current):
                    nonlocal value
                    value = current
                    prompt_box.value = current
                prompt_box.session, prompt_box.cid, prompt_box.value = session, cid, value
                prompt_box.picker_workspace_id = picker_workspace_id
                prompt_box.toolbar = lambda: input_toolbar(value) + (' · 下一任务：子代理已开启' if getattr(session, 'next_subagents', False) else '')
                prompt_box.observer = lambda: live.observe(session, cid, lambda: value, update, prompt_box.render)
            line, literal = yield
            if prompt_box:
                if not literal and not prompt_box.steer and line.strip() == '/paste':
                    line, literal = yield from terminal_action(paste_lines)
            if not line.strip():
                if watch_paused and value and value.get('active'):
                    value = watch()
                    emit(value)
                continue
            # 多行粘贴内容始终是任务正文，即使第一行恰好是 /cancel 等命令。
            command, _, argument = ('', '', '') if literal else line.partition(' ')
            if embedded and not literal and line.strip() in {'/shinku', '回真红'}:
                return 0
            forced_steer = bool(live and prompt_box.steer)
            if forced_steer:
                command, argument = '/steer', line
            busy = bool(value and (value.get('active') or value.get('question')))
            if command == '/queue' and argument.strip() and not value:
                line, command = argument, ''
            elif command in {'/queue','/steer','/withdraw','/release'} or (not command.startswith('/') and busy and live):
                from .live_input import inbox_command
                inbox_command(session, cid, value, command, argument, line, prompt_box, live)
                continue
            if command in {'/new', '/back', '/attach', '/workspace', '/workspaces'}:
                session.next_subagents = False
            if command == '/agents':
                from .subagents import agents_command
                agents_command(session, cid, value, argument)
                continue
            if getattr(session, 'next_subagents', False) and busy and (not command.startswith('/') or command in {'/queue', '/steer'}):
                raise CLIError('subagent_mode_requires_idle', '子代理模式只用于下一项直接提交的任务；请等待当前任务结束。')
            if command == '/cancel' and live and value:
                live.cancel(session, value)
                continue
            if command in {'/approve','/deny'} and live and value:
                row = live.approvals.get((cid, argument.strip()))
                if not row:
                    raise CLIError('approval_unavailable', '请使用当前会话已展示的批准 ID。')
                session.approve(value,row,'approve' if command=='/approve' else 'deny')
                continue
            if command in {'/quit', '/exit'}:
                return 0
            if command == '/help':
                write_line(HELP)
                notice('/models [关键词] 列模型；/models --refresh providerID 刷新；/model [序号或 provider/model] 查看或选择。')
                notice('/workspace [ID] 或 /workspaces：选择工作区，下一条消息新建会话。')
                continue
            if command in {'/models', '/model'}:
                from .model_catalog import model_command
                model_command(session, cid, command, argument)
                continue
            if command in {'/compact', '/compress'}:
                if not cid:
                    raise CLIError('session_required', '请先进入或新建会话。')
                notice('正在提炼历史摘要并压缩会话上下文...')
                try:
                    outcome = session.compact(cid, argument.strip())
                    turns_cnt = outcome.get('compacted_turns', 0)
                    chars_cnt = outcome.get('summary_chars', 0)
                    if outcome.get('status') == 'no_history_to_compact':
                        notice('当前会话历史较短或无新完成轮次，暂无需压缩。')
                    else:
                        notice(f"[ok] 上下文已手动压缩完成（已归档 {turns_cnt} 轮历史，提炼为 {chars_cnt} 字背景摘要）。后续交互将轻装上阵。")
                except Exception as exc:
                    notice(f"压缩失败：{exc}", 'warn')
                continue
            if command == '/new':
                cid, value, watch_paused = None, None, False
                if prompt_box:
                    prompt_box.selected = True
                notice('下一条消息将在当前目录新建会话。')
                continue
            if command == '/back':
                target = copy(session)
                target.workspace_id = picker_workspace_id
                target.boot = target.client.bootstrap()
                pending = target.client.get('/permissions')['permissions'].get('pending') or ()
                from .landing import latest_title
                title = latest_title(target)
                notice('Ctrl-C 或 Ctrl-D 返回当前聊天。')
                try:
                    selected = yield from terminal_action(pick_startup_session, target, pending=pending, title=title)
                except (EOFError, KeyboardInterrupt):
                    notice('已返回当前聊天。')
                    continue
                if selected:
                    attach(selected, target)
                else:
                    session, cid, value, watch_paused = target, None, None, False
                    if prompt_box:
                        prompt_box.selected = True
                    notice('下一条消息将新建会话。')
                continue
            if command == '/attach':
                attach(argument.strip(), session)
                continue
            if command == '/sessions':
                emit(session.sessions())
                continue
            if command in {'/workspace', '/workspaces'}:
                from .workspace_picker import choose_workspace
                changed = (choose_workspace(session, argument.strip()) if argument.strip() else
                           (yield from terminal_action(choose_workspace, session, boot=session.client.bootstrap())))
                if changed:
                    if prompt_box:
                        prompt_box.selected = True
                    picker_workspace_id = session.workspace_id
                    cid, value, watch_paused = None, None, False
                continue
            if command == '/requests':
                from .inbox_receipts import requests
                emit({'requests': requests(session.client, session.state)})
                continue
            if command == '/permissions':
                level = argument.strip()
                permissions = session.permissions(level or None)
                if level:
                    notice(f"宿主权限为 {permissions['level'].upper()}（与网页及其他会话共享）。")
                emit({'permissions': permissions})
                continue
            if command in {'/history', '/usage'}:
                if not cid:
                    raise CLIError('session_required')
                if command == '/history':
                    for row in reversed(session.history(cid)['items']):
                        turn = row['turn']
                        write_line(user_block(turn.get('text', ''), color=True))
                        emit({**session.observe(cid, turn['id']), 'historical_steps': True})
                else:
                    emit(session.client.get('/conversations/' + component(cid) + '/usage'))
                continue
            if command in {'/code', '/edit'} and value:
                from .code_view import show_code
                yield from terminal_action(show_code, session.client, value, argument, edit=command == '/edit')
                if watch_paused and value.get('active'):
                    value = watch()
                    emit(value)
                continue
            if command == '/thinking' and value:
                from .thinking import show_thinking
                yield from terminal_action(show_thinking, session.client, value['conversation_id'], value['turn_id'], own_loop=True)
                continue
            if command.startswith('/'):
                if not value:
                    raise CLIError('task_required', '当前会话没有可操作的轮次。')
                # 显式选定旧轮再取其最新 attempt/version；失败不能回退到最近一轮。
                target_id = value['turn_id']
                if command == '/resume' and argument.strip():
                    target_id = argument.strip()
                    if '/' in target_id or target_id.startswith('agent:'):
                        target_cid, target_id = session.resolve(target_id)
                        if target_cid != cid:
                            raise CLIError('task_reference_required', '请先切换到目标任务所在会话。')
                try:
                    observed = session.observe(value['conversation_id'], target_id)
                except CLIError as exc:
                    last = getattr(session, 'last_confirmation', None)
                    if (command != '/status' or exc.code != 'connection_failed' or not last
                            or last[:2] != (value['conversation_id'], value['turn_id'])):
                        raise
                    emit({'available': False, 'observation_error': exc.code, 'last_confirmed_at': last[2],
                          'last_snapshot': last[3]}, as_json=True)
                    continue
                if command in {'/resume', '/cancel', '/answer', '/supplement'}:
                    value = session.control(observed, command[1:], argument)
                    watch_paused = False
                    if command == '/answer':
                        notice('回答已收到，正在读取恢复后的过程与结果。', 'attention')
                    if not live and command != '/cancel':
                        value = watch()
                    if live and command != '/cancel':
                        # 恢复可能在首个 GET 前结束；先消费过程再登记终态，避免观察器
                        # 因 finished 去重跳过尚未输出的记录。游标仍按实际 attempt 归属。
                        output = []
                        live.record(session, value, output)
                        live.show(output)
                    else:
                        emit_current()
                    continue
                value = observed
                if command == '/watch':
                    if live:
                        notice('正在观察当前会话。')
                        continue
                    value = watch()
                elif command == '/artifacts':
                    emit(session.artifacts(cid, value['turn_id']))
                    continue
                elif command == '/tools':
                    response = session.client.get(f'/conversations/{component(cid)}/tools/{component(value["turn_id"])}')
                    call_id = argument.strip()
                    if call_id:
                        tools = response['activity']['tools']
                        row = next((r for r in tools.get('rows', []) if r['id'] == call_id), None)
                        if row is None:
                            raise CLIError('tool_receipt_unavailable', '当前可见回执中没有这个调用 ID。')
                        emit(row, as_json=True)
                    else:
                        emit(response)
                    continue
                elif command == '/status' and argument.strip() == '--json':
                    emit((value.get('progress') or {}).get('snapshot') or
                         {'available': False, 'turn_id': value['turn_id'], 'reason': value.get('reason') or 'snapshot_unavailable'},
                         as_json=True)
                    continue
                elif command != '/status':
                    raise CLIError('unknown_command', '未知命令；/help 查看帮助。')
                emit_current(show_checkpoint=command == '/status')
                continue
            if cid is None:
                cid = session.new_conversation()
                notice('会话 ' + cid)
            # 待答场景显式提示，普通输入不会被偷偷改成恢复操作。
            if value and value.get('question'):
                raise CLIError('question_answer_required', '当前任务等待回答，请使用 /answer 答案。')
            try:
                submitted = session.submit(cid, line)
            except CLIError as exc:
                # 宿主可能刚拉起下一项，比前台快一个轮询周期；保留用户的排队意图。
                if not live or not value or exc.code not in {'conversation_busy', 'conversation_queue_pending'}:
                    raise
                from .live_input import inbox_command
                inbox_command(session, cid, value, '/queue', line, line, prompt_box, live)
                continue
            if submitted.get('progress_query'):
                emit(submitted)
                value = execution_view(submitted, session) if submitted.get('progress_target') else value
                continue
            watch_paused = False
            value = submitted
            if live:
                # 统一由提示框的观察游标发布结果；立即完成的轮次也只显示一次。
                continue
            value = watch()
            emit(value)
        except EOFError:
            notice('已退出终端，后台任务保持原状态。')
            return 0
        except KeyboardInterrupt:
            notice('已清空输入；/quit 退出，/watch 重新观察。')
        except CLIError as exc:
            notice(f'{exc.code}: {exc}', 'error')
            if prompt_box and exc.code in {'submission_unknown', 'submission_interrupted', 'submission_observation_failed'}:
                prompt_box.unconfirmed = exc.details.get('reference') or True
            if exc.details.get('reference'):
                notice('保留任务定位 ' + exc.details['reference'])
                notice('可用 /attach ' + exc.details['reference'].split('/')[0] + ' 查询原会话。')
