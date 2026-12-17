"""依赖等待释放原线程池；覆盖一个槽、完成竞态、取消、跨作用域和重启。"""
import threading
import time

import pytest

from shinku.tasks.coordinator import AgentTaskCoordinator, AgentTaskContinuation, AgentTaskOutcome


def wait(c, ident, status):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        row = c.get(ident)
        if row and row['status'] == status and not row['worker_active']:
            return row
        time.sleep(.005)
    raise AssertionError(c.get(ident))


@pytest.mark.parametrize('workers', [1, 2])
def test_dependency_completion_requeues_same_parent_once(tmp_path, workers):
    c = AgentTaskCoordinator(max_workers=workers, state_path=tmp_path/'workers.sqlite')
    calls = []
    def parent(_):
        calls.append('first')
        for ident in ('a', 'b'):
            c.submit(lambda _: AgentTaskOutcome('completed'), task_id=ident, profile_user_id='u', session_id='s')
        def resume(_):
            calls.append('resumed')
            return AgentTaskOutcome('completed')
        return AgentTaskContinuation(resume, wait_for=('a', 'b'))
    try:
        c.submit(parent, task_id='p', profile_user_id='u', session_id='s')
        row = wait(c, 'p', 'completed')
        assert calls == ['first', 'resumed'] and row['attempt'] == 1
    finally:
        c.shutdown(wait=True)


def test_cancel_last_queued_dependency_wakes_parent(tmp_path):
    c = AgentTaskCoordinator(max_workers=1)
    def parent(_):
        c.submit(lambda _: None, task_id='a', profile_user_id='u', session_id='s', defer_start=True)
        return AgentTaskContinuation(lambda _: AgentTaskOutcome('completed'), wait_for=('a',))
    try:
        c.submit(parent, task_id='p', profile_user_id='u', session_id='s')
        wait(c, 'p', 'blocked')
        assert c.cancel('a')['ok']
        wait(c, 'p', 'completed')
    finally:
        c.shutdown(wait=True)


def test_cross_scope_dependency_rejected_without_running_continuation(tmp_path):
    c = AgentTaskCoordinator(max_workers=1)
    ran = []
    c.submit(lambda _: None, task_id='foreign', profile_user_id='other', defer_start=True)
    try:
        c.submit(lambda _: AgentTaskContinuation(lambda _: ran.append(True), wait_for=('foreign',)), task_id='p', profile_user_id='u')
        row = wait(c, 'p', 'failed')
        assert row['error'] == 'task_handler_error:ValueError' and not ran
    finally:
        c.shutdown(wait=False)


def test_restart_preserves_failed_wait_without_replaying_code(tmp_path):
    path = tmp_path/'workers.sqlite'
    c = AgentTaskCoordinator(max_workers=1, state_path=path)
    def parent(_):
        c.submit(lambda _: None, task_id='a', profile_user_id='u', session_id='s', defer_start=True)
        return AgentTaskContinuation(lambda _: pytest.fail('must not replay'), wait_for=('a',))
    c.submit(parent, task_id='p', profile_user_id='u', session_id='s')
    wait(c, 'p', 'blocked')
    c.shutdown(wait=True)
    c = AgentTaskCoordinator(max_workers=1, state_path=path)
    try:
        assert c.get('p')['status'] == 'failed'
        assert c.get('a')['status'] == 'failed'
    finally:
        c.shutdown(wait=True)
