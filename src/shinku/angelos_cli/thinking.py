"""CLI 只读思考窗口，消费与网页一致的单轮展示副本。"""
import asyncio
import os
import sys

from .client import CLIError, component
from .display import safe_text


def read_thinking(client, cid, tid):
    activity = client.get(f'/conversations/{component(cid)}/tools/{component(tid)}')['activity']
    if activity.get('conversationId') != cid or activity.get('turnId') != tid:
        raise CLIError('turn_mismatch', '收到的快照与当前轮次不一致。')
    if not activity.get('tools', {}).get('available'):
        raise CLIError('activity_unavailable', '宿主当前无法读取这轮的执行记录。')
    return {'active': activity['active'], 'reasoning': [
        row for row in activity.get('reasoning', []) if row.get('source') == 'provider_reasoning_content'
    ]}


def _body(snapshot):
    blocks = []
    for row in snapshot['reasoning']:
        text = row.get('text')
        omitted = row.get('omitted_chars', 0)
        if text or omitted:
            body = safe_text(text or '')
            if omitted:
                body += f'\n〔宿主展示限额已截去 {omitted} 字符〕'
            blocks.append(f"{safe_text(row.get('model') or '模型')}\n{body}")
    return '\n\n'.join(blocks) or ('等待供应商返回可展示的思考内容……' if snapshot['active']
                                    else '本轮没有收到可展示的思考内容。')


def show_thinking(client, cid, tid):
    snapshot = read_thinking(client, cid, tid)
    body = _body(snapshot)
    if not (sys.stdin.isatty() and sys.stdout.isatty()) or os.environ.get('TERM') == 'dumb':
        print(body)
        return
    try:
        from prompt_toolkit.application import Application
        from prompt_toolkit.document import Document
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import HSplit, Layout
        from prompt_toolkit.widgets import Label, TextArea
    except ImportError:
        print(body)
        print('当前终端缺少 prompt_toolkit，以上为单次快照。', file=sys.stderr)
        return

    # 只在用户打开窗口时观察；离开时由 Application 取消刷新协程。
    area = TextArea(text=body, read_only=True, scrollbar=True, wrap_lines=True)
    area.buffer.cursor_position = len(body)

    def caption(active):
        return ('任务进行中' if active else '本轮已停止') + '  ·  ↑↓ 翻阅  ·  End 跟随  ·  q 返回'

    footer = Label(caption(snapshot['active']))
    keys = KeyBindings()

    @keys.add('q')
    @keys.add('escape')
    @keys.add('c-c')
    def close(event):
        event.app.exit()

    @keys.add('end')
    def follow(event):
        area.buffer.cursor_position = len(area.text)

    app = Application(layout=Layout(HSplit([Label('模型思考'), area, footer]), focused_element=area),
                      key_bindings=keys, full_screen=True)

    async def refresh():
        while True:
            await asyncio.sleep(2)
            try:
                update = await asyncio.to_thread(read_thinking, client, cid, tid)
            except CLIError as exc:
                footer.text = f'读取中断 · {safe_text(exc.code)}  ·  q 返回'
                app.invalidate()
                return
            new_body = _body(update)
            if area.text != new_body:
                # 流式片段在原位更新；用户上翻时保留阅读位置。
                pos = area.buffer.cursor_position
                cursor = len(new_body) if pos == len(area.text) else min(pos, len(new_body))
                area.buffer.set_document(Document(new_body, cursor), bypass_readonly=True)
            footer.text = caption(update['active'])
            app.invalidate()
            if not update['active']:
                return

    app.run(pre_run=lambda: app.create_background_task(refresh()) if snapshot['active'] else None)
