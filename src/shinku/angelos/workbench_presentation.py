"""工作台详情、索引及活动快照共用 B 协议；不另行解释完成或恢复资格。

read_task_snapshot 只读宿主当前事实，project_turn/present_conversation 为纯投影。
新字段只加在 HTTP 返回或派生索引，不写入原 result/hash；准备阶段仍用原 stage。
按钮只是观察快照，真实控制入口继续检查最新句柄、授权及恢复条件。
"""
import copy
from contextlib import nullcontext

from shinku.agent_runtime.questions import question_for
from shinku.agent_runtime.result_events import TERMINAL
from .task_presentation import project_task_presentation


PRESENTATION_VERSION = 1
_SETTLED = TERMINAL | {"waiting_user"}


def project_turn(turn):
    if not turn.get('task_id'):
        return None
    view = turn.get('view') or {}
    if turn.get('read_error'):
        view = {'available': False, 'reason': turn['read_error']}
    expected = dict(turn.get('task_binding') or {})
    expected['task_id'] = turn['task_id']
    options = {'question': turn['question']} if 'question' in turn else {}
    return project_task_presentation(view, expected=expected,
        deferred_question=bool(turn.get('deferred_question') and
                               (turn.get('question') or {}).get('id') == turn['deferred_question']), **options)


def present_conversation(conversation):
    """API 边界使用副本，避免调用者随后保存时把展示协议混入原会话输入。"""
    result = copy.deepcopy(conversation)
    for turn in result['turns']:
        turn['presentation'] = project_turn(turn)
    return result


def _current_result(result, view):
    return (result and (result.get('execution') or {}).get('result_available') is True
            and all(result.get(key) == view.get(key) for key in ('task_id', 'scope', 'attempt', 'version')))


def read_task_snapshot(workbench, cid, turn, *, terminal_only=False):
    """同一服务锁内读取 view/result/question；活动接口仅在终态原件滞后时取宿主结果。"""
    port = workbench.port(cid)
    service = getattr(port, '_service', None)
    with service._lock if service is not None else nullcontext():
        view = port.status(turn['task_id'])
        expected = {'task_id': turn['task_id'],
                    'scope': {'requester': workbench.host.requester, 'session': 'angelos:' + cid}}
        presentation = project_task_presentation(view, expected=expected)
        if not presentation['available']:
            raise ValueError(presentation['reason'])
        binding = {**expected, 'attempt': presentation['attempt'], 'revision': presentation['revision']}
        # 工作台监视器还未归档时，宿主的终态和结果可能已同时落盘。
        terminal = view['status'] in _SETTLED
        needs_result = not terminal_only or (terminal and not _current_result(turn.get('result'), view))
        result = port.result(turn['task_id']) if needs_result else None
        question = None
        if view['status'] == 'waiting_user' and view.get('worker_active') is False:
            question = port.question(turn['task_id']) if hasattr(port, 'question') else question_for(result or {})
        return view, result, question, binding


def current_turn(workbench, cid, turn):
    """活动接口只读当前投影，既不保存索引也不触发历史归档。"""
    current = copy.deepcopy(turn)
    if current.get('task_id'):
        try:
            view, result, question, binding = read_task_snapshot(workbench, cid, current, terminal_only=True)
            current.update(view=view, question=question, task_binding=binding)
            if _current_result(result, view):
                # 旧轮次正文可能属于上次尝试。临时投影使用当前结果，历史原件仍由监视器同步。
                current.update(result=result, reply='')
            if (current.get('stage') in {'submitting', 'executing'} and view['status'] in _SETTLED
                    and view.get('worker_active') is False and _current_result(current.get('result'), view)):
                current['stage'] = 'finished'  # 仅更新本次观察，历史归档仍走原路径。
            current.pop('read_error', None)
        except Exception as exc:
            current['read_error'] = getattr(exc, 'code', str(exc) if isinstance(exc, ValueError) else 'task_read_failed')
    return current
