"""任务模式的版本化值；Service 选择，原任务 CAS 保存，ConversationTurn 核对。

只描述既有严格契约/直接交付语义，不承载授权、预算或新的执行策略。旧记录
缺字段表示历史选择未知；只有首次显式接续可按可信宿主当时规则选择并固定。
"""
from collections.abc import Mapping
from dataclasses import asdict, dataclass


class ExecutionModeError(ValueError):
    """可由服务边界或任务存储转换为各自既有错误类型的稳定机器码。"""


@dataclass(frozen=True)
class ExecutionMode:
    mode: str
    selection: str
    schema_version: int = 1
    policy_version: int = 1

    def __post_init__(self):
        if type(self.schema_version) is not int or type(self.policy_version) is not int:
            raise ExecutionModeError('execution_mode_record_invalid')
        if self.schema_version != 1 or self.policy_version != 1:
            raise ExecutionModeError('execution_mode_version_unsupported')
        if (self.mode not in ('direct_reply', 'strict_contract') or self.selection not in (
                'host_default_v1', 'host_selector_v1', 'legacy_first_continuation_v1')):
            raise ExecutionModeError('execution_mode_record_invalid')

    @property
    def reply_delivery(self):
        return self.mode == 'direct_reply'

    def record(self):
        return asdict(self)


def saved_execution_mode(task, *, required=False):
    """严格区分缺字段和畸形/未知字段；不根据契约、正文或历史结果推断模式。"""
    if 'execution_mode' not in task:
        if required:
            raise ExecutionModeError('execution_mode_missing')
        return None
    raw = task['execution_mode']
    if not isinstance(raw, Mapping) or set(raw) != {'schema_version', 'policy_version', 'mode', 'selection'}:
        raise ExecutionModeError('execution_mode_record_invalid')
    mode = ExecutionMode(**raw)
    if mode.reply_delivery and task.get('input_mode') != 'conversation':
        raise ExecutionModeError('execution_mode_input_conflict')
    return mode


def validate_mode_transition(previous, task):
    """由 AgentTaskStore 原事务调用；模式与 attempt/revision 共享同一 CAS。

    普通旧快照可以继续不带字段，不能在读取或普通保存中静默迁移。首次补写
    必须属于显式接续，已有模式则跨所有尝试不可修改或删除。
    """
    current = saved_execution_mode(task)
    old = saved_execution_mode(previous) if previous is not None else None
    if old is not None:
        if current != old:
            raise ExecutionModeError('execution_mode_changed')
        return
    if current is None:
        return
    if previous is None:
        if current.selection == 'legacy_first_continuation_v1':
            raise ExecutionModeError('execution_mode_selection_invalid')
        return
    resume = task.get('resume_request')
    attempt = previous.get('execution_attempt')
    if (current.selection != 'legacy_first_continuation_v1'
            or type(attempt) is not int or attempt < 1
            or type(task.get('execution_attempt')) is not int or task['execution_attempt'] != attempt + 1
            or task.get('status') != 'queued' or not isinstance(resume, Mapping)
            or set(resume) != {'key', 'attempt', 'version'}
            or type(resume.get('attempt')) is not int or resume['attempt'] != attempt
            or type(resume.get('version')) is not int or resume['version'] != previous.get('revision')
            or not isinstance(resume.get('key'), str) or not resume['key'].strip() or len(resume['key']) > 256):
        raise ExecutionModeError('execution_mode_legacy_transition_required')
