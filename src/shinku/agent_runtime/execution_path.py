"""执行器选定路径的只读视图；不按源码、模型文字或全局默认反推当前任务。

AgentExecutor 在选定运行时和系统提示后创建快照。context 的装配限制与
此处共用计算；会话自查读取详细视图，模型输入只带稳定的小型导航。
该对象只存在于本次执行上下文，不改任务模式、授权、预算或历史原件。
"""
from dataclasses import dataclass
import hashlib
import json
import marshal
import os
import sys


EXECUTION_CONTEXT_MAX_BYTES = 98304


def assembly_policy(context, *, native_rules):
    """返回实际装配上限；字节资源保护与供应商/工作 token 额度分别命名。"""
    window = context.get('agent_context_window_tokens', 0)
    if type(window) is int and 0 < window <= 2_000_000:
        return {'max_bytes': min(16 * 1024 * 1024, window * 4), 'reason': 'configured_model_window'}
    if native_rules and context.get('agent_context_compaction_supported') is True and not window:
        return {'max_bytes': 16 * 1024 * 1024, 'reason': 'native_sdk_resource_guard'}
    import shinku.agent_runtime.context as _ctx
    limit = getattr(_ctx, 'EXECUTION_CONTEXT_MAX_BYTES', EXECUTION_CONTEXT_MAX_BYTES)
    return {'max_bytes': limit, 'reason': 'compatibility_assembly_limit'}


@dataclass(frozen=True)
class ExecutionPath:
    """只接收执行器生成的序列化值，读取方取得副本，不能改写所选路径。"""
    detail: str
    navigation: str


def path_snapshot(context, *, compact=False):
    selected = context.get('_agent_execution_path')
    if not isinstance(selected, ExecutionPath):
        return {'status': 'not_selected'}
    return json.loads(selected.navigation if compact else selected.detail)


def select_execution_path(profile, context, *, prompt_profile, prompt_blocks):
    """冻结当前 executor 的模型/策略及已加载函数位置，不读取另一会话默认。"""
    from .context import build_execution_prompt
    from .execution import AgentExecutor
    from .execution_prompts import execution_system_prompt
    from shinku.agent.tool_context import model_tool_content
    runtime = profile.runtime
    reader = getattr(runtime, 'execution_context_policy', None)
    policy = reader() if callable(reader) else {'automatic_compaction': False, 'configured_working_budget': None}
    window = context.get('agent_context_window_tokens')
    assembly = assembly_policy(context, native_rules=profile.native_tool_history)
    functions = {'executor': AgentExecutor.run, 'system_prompt': execution_system_prompt,
                 'assembly_policy': assembly_policy,
                 'context_builder': build_execution_prompt, 'tool_projection': model_tool_content}
    # 路径取已加载模块，指纹取内存code对象；磁盘HEAD和文件后来变化不能冒充加载版本。
    files = {name: str(sys.modules[fn.__module__].__file__) for name, fn in functions.items()}
    fingerprints = {name: hashlib.sha256(marshal.dumps(fn.__code__)).hexdigest() for name, fn in functions.items()}
    detail = {'status': 'selected', 'process_id': os.getpid(), 'profile_id': profile.profile_id,
              'python_executable': sys.executable,
              'model': str(getattr(getattr(runtime, 'chat', None), 'model', '')),
              'prompt_profile': prompt_profile,
              'history_protocol': 'native_messages' if profile.native_tool_history else 'rendered_feedback',
              'assembly': assembly, 'provider_window': window, 'capacity_unit': 'tokens',
              'context_policy': policy, 'system_blocks_bytes': prompt_blocks,
              'source_files': files, 'loaded_code_fingerprints': fingerprints}
    working = policy.get('configured_working_budget') or {}
    navigation = {key: detail[key] for key in ('status', 'prompt_profile', 'history_protocol', 'model', 'provider_window', 'python_executable')}
    # 模型拿到当前执行器的真实解释器和入口；工作区路径仍由独立绑定提供。
    navigation['executor_source'] = files['executor']
    navigation.update(assembly_max_bytes=assembly['max_bytes'], working_unit='tokens',
                      working_configured_maximum=working.get('maximum'),
                      working_budget_applied=policy.get('working_budget_applied', False))
    context['_agent_execution_path'] = ExecutionPath(json.dumps(detail, ensure_ascii=False),
                                                    json.dumps(navigation, ensure_ascii=False))
