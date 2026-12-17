"""Offer optional terminal attachment reads inside the ordinary chat decision."""
import json
import sqlite3
from dataclasses import replace

from shinku.agent.loop import AgentDecision
from shinku.agent.planner import LLMPlanner
from shinku.tools.invocation import NATIVE_TOOL_CALL_FIELD
from .turn_context import images

NAME = 'read_terminal_images'
MAX_MODEL_IMAGES = 5  # runtime_capabilities._coerce_image_items 的单次载荷容量
SPEC = {'type': 'function', 'function': {
    'name': NAME,
    'description': '当本轮问题需要核对先前上传的原图时，按目录编号补读。新话题按本条消息回答。',
    'parameters': {'type': 'object', 'properties': {'source_ids': {'type': 'array',
        'items': {'type': 'string'}, 'minItems': 1, 'maxItems': MAX_MODEL_IMAGES}},
        'required': ['source_ids'], 'additionalProperties': False}}}


def permitted(context, deps):
    turn = context['qq_turn']
    state = deps.command_state
    audience = context.get('audience_context') or {}
    return (turn.local_terminal_request and turn.conversation_type == 'desktop'
            and turn.terminal_image_history.owner_valid() and audience.get('is_master') is True
            and state.is_agent_enabled()
            and not state.is_stopped() and deps.tool_names(context) != {deps.no_tools_for_non_master}
            and state.authority_revision() == context.get('agent_authority_revision'))


def offer(options, context, deps):
    turn = context['qq_turn']
    history = getattr(turn, 'terminal_image_history', None)
    if not history or not history.offered or history.selected or not permitted(context, deps):
        return options
    probe = getattr(deps.model.runtime, 'chat_supports_native_tools', None)
    if callable(probe):
        try:
            if not probe():
                return options
        except Exception:
            return options
    remaining = MAX_MODEL_IMAGES - len(options.get('user_images') or ())
    if remaining < 1:
        return options
    guide = ('旧图片目录按上传顺序排列，文件名和随图原话仅供定位。当前图片随本条消息提供。'
             '只在需要查看先前画面时调用 read_terminal_images，可一次选择相关的多张。'
             '本条信息足够时直接回答；指代有歧义且影响答案时再询问。')
    return {**options, 'native_tools': [*(options.get('native_tools') or []), SPEC],
            'native_tool_choice': 'auto', 'system_extra_blocks': [*(options.get('system_extra_blocks') or []), guide],
            'user_prompt': f'【本会话可补读的旧图片，本轮最多 {remaining} 张】\n'
                           + json.dumps(history.catalogue(), ensure_ascii=False, separators=(',', ':'))
                           + '\n\n' + options['user_prompt']}


def consume(response, observation, context, deps, trace_id):
    """Return None for an ordinary decision, True for a completed read, or a failed decision."""
    if observation is None or observation.response_shape.get('native_call') != 'present':
        return None
    if not isinstance(response, dict) or not isinstance(response.get(NATIVE_TOOL_CALL_FIELD), dict):
        return None
    decision = LLMPlanner._parse(response)
    if decision is None:
        return None
    calls = decision.invocations or ((decision.invocation,) if decision.invocation else ())
    if not any(call.name == NAME for call in calls):
        return None
    turn = context['qq_turn']
    history = turn.terminal_image_history
    call = calls[0]
    selected = call.arguments.get('source_ids') if isinstance(call.arguments, dict) else None
    reason = 'terminal_image_selection_invalid'
    valid_keys = (set(response) <= {NATIVE_TOOL_CALL_FIELD, "tool_call"} and response.get("tool_call") is None
                  and len(calls) == 1 and not call.protocol_error and isinstance(selected, list)
                  and set(call.arguments) == {'source_ids'} and 0 < len(selected) <= MAX_MODEL_IMAGES
                  and all(isinstance(key, str) and key in history.offered for key in selected)
                  and len(set(selected)) == len(selected))
    if valid_keys and len(selected) + len(images(turn)) > MAX_MODEL_IMAGES:
        reason = 'terminal_image_batch_too_large'
    elif valid_keys:
        if permitted(context, deps):
            ordered = tuple(key for key in reversed(history.offered) if key in selected)
            try:
                loaded = history.available(ordered, load=True)
            except (sqlite3.Error, OSError):
                loaded = None
            if loaded:
                state = deps.command_state
                revision = context['agent_authority_revision']
                history.authority_valid = lambda: state.authority_revision() == revision
                history.selected = ordered
                updated = replace(turn, visual_inputs=(*loaded, *turn.visual_inputs),
                    visual_context_inherited=not bool(turn.visual_inputs),
                    visual_context_source_message_id=loaded[0][0] if not turn.visual_inputs else '')
                context['qq_turn'] = updated
                context['user_images'] = images(updated)
                deps.model.effects.trace(trace_id, 'terminal_image_read', status='read',
                    retrieved_count=len(ordered), model_image_count=len(context['user_images']))
                return True
            reason = 'terminal_image_source_unavailable'
        else:
            reason = 'terminal_image_permission_changed'
    deps.model.effects.trace(trace_id, 'terminal_image_read', status='rejected', reason=reason)
    explanation = {
        'terminal_image_batch_too_large': '这次要对照的图超过了单次能看的五张。先看哪几张？',
        'terminal_image_permission_changed': '本轮读取旧图的权限已变化，未能继续查看旧图。',
        'terminal_image_source_unavailable': '需要的旧图已不可用。可以把要对照的那张再发一次。',
        'terminal_image_selection_invalid': '没能定位到要对照的旧图。你指的是哪一张？',
    }
    return replace(AgentDecision.final(explanation[reason], outcome='blocked'), reason=reason)
