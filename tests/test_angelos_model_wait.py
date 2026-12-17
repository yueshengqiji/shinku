"""真实服务、离线 SDK 和临时本机端口验证释放 worker、请求预算、恢复和取消。"""
import json
import socket
import time
from dataclasses import replace

import pytest

from shinku.angelos.model_wait import ModelWaitMonitor
from shinku.angelos.runtime_view import AngelosRuntime, ReasoningView
from shinku.agent_runtime import AgentTurnRequest
from test_agent_conversation_loop import turn_env, native_sdk
from test_agent_runtime_boundary import handle_from
from test_model_call_recovery import status_error


def until(check):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(.01)
    pytest.fail('等待状态未出现')


def finished(service, handle):
    def done():
        row = service.coordinator.get(handle.task_id)
        return not row['worker_active'] and row['status'] in {'completed', 'canceled', 'failed', 'blocked'} and not row['metadata'].get('model_wait')
    until(done)


def setup_runtime(service, base):
    runtime = AngelosRuntime(base, ReasoningView(), context_awareness=True)
    base.chat.client._shinku_model_limits = {'model':base.chat.model, 'maxOutputTokens':1024}
    service.executor.profile = replace(service.executor.profile, runtime=runtime, runtime_meters_budget=True,
                                       native_tool_history=True)
    service.model_wait_enabled = True
    return runtime


@pytest.mark.parametrize('cancel', [False, True])
def test_confirmed_offline_parks_without_sending(tmp_path, cancel):
    with socket.socket() as listener, turn_env(tmp_path, None, recovery=True, reply_delivery=True) as (service, tool, _, port, _):
        listener.bind(('127.0.0.1', 0))
        with native_sdk(lambda *a: ({'role':'assistant','content':'已恢复。'}, 'stop')) as (base, calls):
            base.chat.client.base_url = f'http://127.0.0.1:{listener.getsockname()[1]}/v1'
            runtime = setup_runtime(service, base)
            handle = port.submit(AgentTurnRequest('offline','解释问题'))
            parked = until(service.coordinator.parked_model_tasks)[0][-1]
            assert parked['kind'] == 'network' and parked['used'] == 0 and not calls
            view = port.status(handle.task_id)
            assert view['status'] == 'waiting_background' and not view['worker_active']
            from shinku.angelos.progress_view import project
            from shinku.angelos_cli.display import progress_line
            store = service.task_store
            future = store.clock() + store.ttl_seconds + 300
            assert store.get(handle.task_id, requester='owner', session='angelos:one', now=future)
            task = store.read_current(handle.task_id, requester='owner', session='angelos:one', now=future)
            progress = project(task, view, now=future)
            assert progress['active'] and progress['phase'] == 'model_recovery'
            assert '等待网络恢复' in progress_line({'progress': progress, 'status': view['status']})
            assert '0/5' in progress['text']
            monitor = ModelWaitMonitor(service, clock=lambda: parked['due'] + 1)
            if cancel:
                port.cancel(handle_from(view))
            listener.listen()
            monitor.tick()
            if not cancel:
                finished(service, handle)
            assert len(calls) == (0 if cancel else 1), (port.status(handle.task_id)['reason'],runtime.view.outputs(handle.task_id))
            if cancel:
                assert port.status(handle.task_id)['status'] == 'canceled'
            else:
                assert port.result(handle.task_id)['execution']['reason'] == 'reply_delivered'
            runtime.compactor.db.close()


def test_retry_after_preserves_decision_count_and_prior_write(tmp_path):
    with turn_env(tmp_path, None, recovery=True, reply_delivery=True) as (service, tool, _, port, _):
        def respond(payload, i):
            if i == 1:
                return {'role':'assistant','content':'','tool_calls':[{'id':'one','type':'function',
                        'function':{'name':'demo_file','arguments':json.dumps({'path':str(tool.path)})}}]}, 'tool_calls'
            if i == 2:
                raise status_error(429, headers={'Retry-After':'90'})
            return {'role':'assistant','content':'写入已完成。'}, 'stop'
        with native_sdk(respond) as (base, calls):
            runtime = setup_runtime(service, base)
            handle = port.submit(AgentTurnRequest('once','创建文件 '+str(tool.path)))
            wait = until(service.coordinator.parked_model_tasks)[0][-1]
            assert wait['used'] == 1 and wait['due']-wait['since'] >= 90 and wait['model'] == base.chat.model
            monitor = ModelWaitMonitor(service)
            monitor.tick()
            assert len(calls) == 2 and tool.calls == 1
            ModelWaitMonitor(service, clock=lambda: wait['due']+1).tick()
            finished(service, handle)
            assert port.result(handle.task_id)['execution']['reason'] == 'reply_delivered'
            assert len(calls) == 3 and tool.calls == 1
            outputs = runtime.view.outputs(handle.task_id)
            assert any(r.get('recovery', {}).get('attempt') == 2 and r['recovery']['model'] == base.chat.model for r in outputs)
            runtime.compactor.db.close()


def test_restart_restores_budget_and_revalidates_write(tmp_path):
    from shinku.angelos.host import ServiceHost
    from test_agent_recovery import service_at, close

    service, _, tool, _ = service_at(tmp_path)
    port = ServiceHost(service, requester='owner').port('one')
    def before(payload, i):
        if i == 1:
            return {'role':'assistant','content':'','tool_calls':[{'id':'write','type':'function',
                    'function':{'name':'demo_file','arguments':json.dumps({'path':str(tool.path)})}}]}, 'tool_calls'
        return {'role':'assistant','content':''}, 'stop'
    with native_sdk(before) as (base, calls):
        runtime = setup_runtime(service, base)
        handle = port.submit(AgentTurnRequest('restart','创建文件 '+str(tool.path)))
        record = until(service.coordinator.parked_model_tasks)[0][-1]
        assert record['reason'] == 'output_empty' and record['used'] == 1 and tool.calls == 1
        close(service)
        runtime.compactor.db.close()
    service, _, tool, _ = service_at(tmp_path)
    port = ServiceHost(service, requester='owner').port('one')
    with native_sdk(lambda *a: ({'role':'assistant','content':''}, 'stop')) as (base, calls):
        runtime = setup_runtime(service, base)
        runtime.model_call_recovery_policy = replace(runtime.model_call_recovery_policy, empty_delays=(0,))
        try:
            ModelWaitMonitor(service, clock=lambda: record['due']+1).tick()
            finished(service, handle)
            task = service.task_store.get(handle.task_id, requester='owner', session='angelos:one')
            assert task['execution_attempt'] == 2, task.get('stop_reason')
            assert len(calls) == 4 and tool.calls == 0, task.get('stop_reason')
            assert task['budget']['requests'] == 6 and task['stop_reason'] == 'conversation_output_empty'
            assert [row['attempt'] for row in task['progress']['model_failures']] == [1,2,3,4,5]
        finally:
            close(service)
            runtime.compactor.db.close()


def test_running_workbench_wakes_request_after_client_leaves(tmp_path):
    from shinku.angelos.store import WorkbenchStore
    from shinku.angelos.workbench import Workbench

    with socket.socket() as listener, turn_env(tmp_path, None, recovery=True, reply_delivery=True) as (service, _, host, port, _):
        listener.bind(('127.0.0.1', 0))
        with native_sdk(lambda *_: ({'role': 'assistant', 'content': '已恢复。'}, 'stop')) as (base, calls):
            base.chat.client.base_url = f'http://127.0.0.1:{listener.getsockname()[1]}/v1'
            runtime = setup_runtime(service, base)
            service.model_wait_enabled = False
            bench = Workbench(WorkbenchStore(tmp_path / 'workbench.sqlite3'), host)
            try:
                bench.start()
                handle = port.submit(AgentTurnRequest('monitor', '解释问题'))
                until(service.coordinator.parked_model_tasks)
                assert not calls
                other = service.coordinator.submit(lambda _: 'ok')
                until(lambda: service.coordinator.get(other['task_id'])['status'] == 'completed')
                listener.listen()
                finished(service, handle)
                assert port.result(handle.task_id)['execution']['reason'] == 'reply_delivered'
                assert len(calls) == 1
            finally:
                bench.close()
                bench.monitor.join(5)
                runtime.compactor.db.close()


def test_shutdown_during_park_commit_preserves_wait(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from shinku.tasks.coordinator import AgentTaskContinuation, AgentTaskCoordinator

    entered, release = Event(), Event()
    path = tmp_path / 'workers.sqlite3'
    wait = {'kind': 'network', 'used': 0, 'maximum': 5}

    def run(_):
        entered.set()
        assert release.wait(5)
        return AgentTaskContinuation(lambda _: 'resumed', metadata={'model_wait': wait})

    with ThreadPoolExecutor(max_workers=1) as pool:
        coordinator = AgentTaskCoordinator(state_path=path, executor=pool)
        task = coordinator.submit(run)
        assert entered.wait(5)
        coordinator.shutdown(wait=True)
        release.set()
    restored = AgentTaskCoordinator(state_path=path)
    try:
        parked = restored.parked_model_tasks()
        assert len(parked) == 1 and parked[0][0] == task['task_id'] and parked[0][-1] == wait
    finally:
        restored.shutdown(wait=True)
