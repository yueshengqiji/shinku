"""验证观察者只靠读回执接回同一会话；宿主与客户端均使用临时数据。"""
import asyncio
from types import SimpleNamespace
import threading

import pytest

from shinku.angelos_cli import blocking_watch, live_input
from shinku.angelos_cli.client import CLIError
from shinku.angelos_cli.session import WatchCursor
from test_angelos_cli import FINAL, server_at, session_for


def test_line_watch_recovers_after_six_failures(monkeypatch):
    value = dict(conversation_id='c', turn_id='t', status='running', active=True)
    cursor = WatchCursor()
    calls, notices = [], []

    def watch(cid, tid, **kw):
        calls.append((cid, tid, kw['cursor']))
        if len(calls) <= 6:
            raise CLIError('connection_failed')
        return {**value, 'status': 'completed', 'active': False}

    monkeypatch.setattr(blocking_watch, 'WATCH_RETRY_DELAY', 0)
    monkeypatch.setattr(blocking_watch, 'notice', lambda text, *a: notices.append(text))
    result = blocking_watch.watch_turn(SimpleNamespace(watch=watch), value, timeout=None, cursor=cursor,
                                       on_pause=lambda: pytest.fail('意外暂停'))
    assert result['status'] == 'completed' and calls == [('c', 't', cursor)] * 7
    assert len(notices) == 2 and '自动重连' in notices[0] and '已恢复' in notices[1]


def test_live_reconnect_delivers_offline_turns_and_follows_idle_session(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    calls = []

    def respond(**_):
        calls.append(1)
        if len(calls) == 1:
            started.set()
            assert release.wait(10)
        return FINAL

    with server_at(tmp_path, responder=respond) as (url, _, _, _, _):
        observer, writer = session_for(url, tmp_path), session_for(url, tmp_path)
        cid = writer.new_conversation()
        live = live_input.LiveInput()
        live.sync_cursors[cid] = observer.history(cid)['sync_cursor']
        initial = writer.submit(cid, '第一个合成任务')
        try:
            assert started.wait(5)
            offline = threading.Event()
            offline.set()
            original = observer.client.get
            def read(path, **fields):
                if offline.is_set():
                    raise CLIError('connection_failed')
                return original(path, **fields)
            monkeypatch.setattr(observer.client, 'get', read)
            monkeypatch.setattr(observer.client, 'post', lambda *_: pytest.fail('观察者尝试提交写请求'))
            monkeypatch.setattr(live_input, 'HISTORY_INTERVAL', 0)
            replies, notices = [], []
            monkeypatch.setattr(live_input, 'emit', lambda v: replies.append((v['turn_id'], v['reply'])))
            monkeypatch.setattr(live_input, 'notice', lambda text, *args: notices.append(text))

            async def wait_for(check):
                async with asyncio.timeout(10):
                    while not check():
                        await asyncio.sleep(.02)

            async def scenario():
                values = [initial]
                observer_task = asyncio.create_task(live.observe(
                    observer, cid, lambda: values[-1], values.append, lambda draw: draw()))
                try:
                    await wait_for(lambda: any('自动重连' in n for n in notices))
                    release.set()
                    await asyncio.to_thread(writer.watch, cid, initial['turn_id'], interval=.01)
                    second = await asyncio.to_thread(writer.submit, cid, '第二个合成任务')
                    await asyncio.to_thread(writer.watch, cid, second['turn_id'], interval=.01)
                    offline.clear()
                    await wait_for(lambda: len(replies) >= 2)
                    third = await asyncio.to_thread(writer.submit, cid, '第三个合成任务')
                    await wait_for(lambda: len(replies) >= 3)
                    await wait_for(lambda: values[-1]['turn_id'] == third['turn_id'] and not values[-1]['active'])
                    assert replies == [(v['turn_id'], FINAL['text']) for v in [initial, second, third]]
                    assert notices.count('观察已恢复。') == 1
                finally:
                    observer_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await observer_task

            asyncio.run(scenario())
            assert len(calls) == 3
        finally:
            release.set()


def test_history_reconnect_keeps_base_across_pages_and_rebases_expired_cursor():
    from shinku.angelos_cli.live_input import history_updates

    calls = []
    def get(path, *, since, cursor):
        calls.append((since, cursor))
        if since == 'expired':
            raise CLIError('turn_cursor_expired')
        return {'items': [cursor or 'first'], 'next_cursor': None if cursor else 'next', 'sync_cursor': 'end'}

    baseline = {'items': [], 'sync_cursor': 'base'}
    session = SimpleNamespace(client=SimpleNamespace(get=get), history=lambda *a, **kw: baseline)
    rows, page, reset = history_updates(session, 'c', 'start')
    assert rows == ['first', 'next'] and calls == [('start', ''), ('start', 'next')]
    assert page['sync_cursor'] == 'end' and not reset
    assert history_updates(session, 'c', 'expired') == ([], baseline, True)


def test_external_resume_gets_new_display_cursor_even_if_already_finished(tmp_path, monkeypatch):
    with server_at(tmp_path, decisions=[RuntimeError('synthetic failure'), FINAL]) as (url, _, _, _, runtime):
        observer, writer = session_for(url, tmp_path), session_for(url, tmp_path)
        cid = writer.new_conversation()
        tid = writer.submit(cid, '合成恢复任务')['turn_id']
        first = writer.watch(cid, tid, interval=.01)
        live = live_input.LiveInput()
        live.finished.add(live_input.turn_key(first))
        since = observer.history(cid, limit=1)['sync_cursor']
        writer.control(first, 'resume')
        writer.watch(cid, tid, interval=.01)
        changed, current, _, _, _ = live.snapshot(observer, cid, first, since, True, {})
        assert not changed and (current['attempt'], current['reply']) == (2, FINAL['text'])
        output = []
        live.record(observer, current, output)
        live.record(observer, current, output)
        assert [args[0]['attempt'] for fn, args in output if fn is live_input.emit] == [2]
        assert len(live.finished) == 2 and len(runtime.calls) == 2


@pytest.mark.parametrize('code,status', [('permission_denied', 403), ('submission_unknown', 503)])
def test_line_watch_surfaces_non_observation_failures(code, status):
    def watch(*args, **kwargs):
        raise CLIError(code, details={'http_status': status})

    with pytest.raises(CLIError, match=code):
        blocking_watch.watch_turn(SimpleNamespace(watch=watch), dict(conversation_id='c', turn_id='t'),
                                 timeout=None, cursor=WatchCursor(), on_pause=lambda: pytest.fail('意外暂停'))


def test_fullscreen_pty_recovers_and_displays_reply_without_input(tmp_path, monkeypatch):
    from test_angelos_cli_terminal import terminal

    pytest.importorskip('prompt_toolkit')
    release, offline = threading.Event(), threading.Event()
    calls = []
    def respond(**_):
        calls.append(1)
        assert release.wait(15)
        return {**FINAL, 'text': '自动接回合成正文'}

    with server_at(tmp_path, responder=respond) as (url, bench, _, _, _):
        writer = session_for(url, tmp_path)
        cid = writer.new_conversation()
        turn = writer.submit(cid, '观察通道验收')
        original = bench.store.turn_changes
        def changes(*args, **kw):
            if offline.is_set():
                raise OSError('synthetic read interruption')
            return original(*args, **kw)
        monkeypatch.setattr(bench.store, 'turn_changes', changes)
        offline.set()
        try:
            with terminal(url, tmp_path, 'attach', cid, plain_input=False) as (proc, send, until):
                until('正在自动重连')
                release.set()
                writer.watch(cid, turn['turn_id'], interval=.01)
                offline.clear()
                until('观察已恢复')
                until('自动接回合成正文')
                send('/quit\r')
                assert proc.wait(5) == 0
            assert len(calls) == 1
        finally:
            release.set()
