"""执行器的提示组装；只消费原 ConversationTurn 和宿主注册表视图。

AgentExecutor 仍拥有授权、材料包装、阶段选择和 loop。direct 是它从 D1 凭据
读取的既有局部值，不是请求参数；这里不选择模式、不创建新的完成门。
"""
from dataclasses import replace

from .context import DIRECT_EXECUTION_SYSTEM_PROMPT, EXECUTION_SYSTEM_PROMPT, build_execution_prompt
from .conversation import CONVERSATION_GUIDANCE
from shinku.phase_timing import timed


@timed('prompt_build')
def execution_prompt(state, *, turn, handlers, allowed, native_rules, direct):
    """handlers 为原 registry.view；保持 attach 与目录读取的调用次序。"""
    if turn is not None:
        turn.attach(state, handlers(), allowed)
    parts = build_execution_prompt(state, native_rules=native_rules)
    if turn is not None:
        from shinku.agent_runtime.task_contracts import task_effect_catalog
        from types import SimpleNamespace
        import json
        if not direct:
            catalog = task_effect_catalog(deps=SimpleNamespace(registry_handlers=handlers))
            parts = replace(parts, user_prompt=parts.user_prompt + '\n[Registered effect catalog]\n' + json.dumps(catalog))
    return parts


def execution_system_prompt(turn, *, direct, selected=None):
    """直接交付使用精简工作准则；保留兼容模式原有计划与验收指令。"""
    if turn is not None and direct:
        from shinku.angelos.input_routing import DIRECT_TASK_GUIDANCE
        from .reply_delivery import GUIDANCE
        profile = 'direct_reply'
        blocks = {'execution_core': DIRECT_EXECUTION_SYSTEM_PROMPT,
                  'direct_task': DIRECT_TASK_GUIDANCE, 'reply_delivery': GUIDANCE,
                  'work_plan': turn.work_plan.build_prompt_instruction()}
    elif turn is not None:
        from shinku.agent_runtime.task_contracts import task_guidance
        from shinku.angelos.input_routing import INITIATIVE_GUIDANCE
        from .work_planning import PLAN_GUIDANCE
        profile = 'conversation_contract'
        blocks = {'execution_core': EXECUTION_SYSTEM_PROMPT, 'conversation': CONVERSATION_GUIDANCE,
                  'initiative': INITIATIVE_GUIDANCE, 'task_contract': task_guidance(), 'plan': PLAN_GUIDANCE}
    else:
        profile, blocks = 'legacy_task', {'execution_core': EXECUTION_SYSTEM_PROMPT}
    # 记录此次真正拼接的块及UTF-8大小；不泄露原文，不另写一套猜测分支的诊断。
    if selected is not None:
        selected.update(prompt_profile=profile, prompt_blocks={name: len(text.encode('utf-8')) for name, text in blocks.items()})
    return '\n'.join(blocks.values())
