"""公开宿主只验证协议与权限；不依赖私用存储或本机桌面。"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from shinku.agent_runtime.contracts import AgentBoundaryError
from shinku.qq.chat_reminders import SPECS, scope_for
from shinku.qq.interaction_tools import validate_interaction_response, InteractionRuntime
from test_qq_independent_agent import turn


@pytest.mark.parametrize('forged', ['conversation_id','conversation_type','owner','channel','command','request_key'])
def test_model_cannot_pick_destination_or_command(forged):
    with pytest.raises(AgentBoundaryError):
        validate_interaction_response({'kind':'tool','tool_call':{'name':'chat_reminder_set',
            'arguments':{'message':'test','delay_seconds':60, forged:'forged'}}}, {}, {})


def test_only_a_bound_local_terminal_can_claim_desktop():
    t = turn('测试')
    msg = replace(t.messages[0], conversation_type='desktop')
    t = replace(t, conversation_type='desktop', messages=(msg,), local_delivery=lambda: None)
    assert scope_for(t) is None
    assert scope_for(replace(t, local_terminal_request=True)).kind == 'desktop'
    assert scope_for(replace(t, local_terminal_request=True, attention_mode='autonomous')) is None
    assert scope_for(replace(t, local_terminal_request=True, messages=(msg, replace(msg,sender_id='guest')))) is None


def test_reminder_specs_cannot_be_extended_by_model_adapter():
    from shinku.tools.registry import ToolRegistry
    registry = ToolRegistry()
    guard = InteractionRuntime(None, registry, {})
    spec = SPECS['chat_reminder_list']
    with pytest.raises(AgentBoundaryError):
        guard._guard({'native_tools':[spec]})
    registry.register(SimpleNamespace(tool_type='chat_reminder_list', chat_reminder=True,
        normalize_call=lambda c:c, execute=lambda **kw:None))
    guard._guard({'native_tools':[spec]})
    with pytest.raises(AgentBoundaryError):
        guard._guard({'native_tools':[{'type':'function','function':{**spec['function'],'parameters':{}}}]})
