"""C4与A2共有入口的协作关闭边界：通知后退出，正在读取的快照仍由原观察者完成。"""
import asyncio
from threading import Event
from types import SimpleNamespace

import pytest

from shinku.angelos import live_activity


def test_set_shutdown_exits_before_request_receive():
    async def scenario():
        stopped = Event(); stopped.set()
        async def unexpected():
            raise AssertionError('关闭后不应再等待ASGI receive')
        request = SimpleNamespace(scope={'angelos_shutdown': stopped}, is_disconnected=unexpected)
        stream = live_activity.events(None, 'synthetic', request, {'active': True})
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
    asyncio.run(scenario())


def test_shutdown_does_not_cancel_inflight_snapshot(monkeypatch):
    stopped, entered, release, finished = (Event() for _ in range(4))
    receives = []
    def snapshot(*args):
        entered.set()
        try:
            assert release.wait(2), '测试必须释放在途读取'
            return {'active': True, 'value': 'fresh'}
        finally:
            finished.set()
    monkeypatch.setattr(live_activity, 'turn_snapshot', snapshot)
    async def scenario():
        async def connected():
            receives.append(True)
            return False
        request = SimpleNamespace(scope={'angelos_shutdown': stopped}, is_disconnected=connected)
        stream = live_activity.events(None, 'synthetic', request, {'active': True}, interval=0)
        assert (await anext(stream)).startswith('data: ')
        pending = asyncio.create_task(anext(stream))
        try:
            assert await asyncio.to_thread(entered.wait, 1)
            stopped.set()
            await asyncio.sleep(.01)
            assert not pending.done() and not finished.is_set()
            release.set()
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(pending, 1)
            assert finished.is_set() and receives == [True]
        finally:
            release.set()
            await stream.aclose()
    asyncio.run(scenario())


def test_old_request_without_shutdown_signal_still_emits_terminal_snapshot():
    async def scenario():
        async def connected():
            return False
        request = SimpleNamespace(is_disconnected=connected)
        rows = [row async for row in live_activity.events(None, 'synthetic', request, {'active': False})]
        assert rows == ['data: {"active":false}\n\n']
    asyncio.run(scenario())
