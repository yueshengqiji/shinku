"""两聊天入口只在已授权读取时交付引导，不强制工具或增加模型轮次。"""
import pytest

from test_memory_read_acceptance import ANSWER, SOURCE, bridge_factory
from test_private_dialogue_continuity import turn


@pytest.mark.parametrize("entry", ["legacy", "task"])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("message", ["晚安。", "今天想听热闹的音乐。"])
def test_read_guidance_follows_actual_offer_without_forcing_plain_chat(bridge_factory, entry, enabled, message):
    bridge, chat, _, coordinator = bridge_factory(entry, "accepted", read=False, answer="想聊什么都可以。")
    bridge.command_state.set_agent_enabled(enabled)
    reply = bridge(turn(message, mid="guidance"))
    assert reply.agent_status == "completed"
    assert not reply.sent
    assert len(chat.calls) == 1
    call = chat.calls[0]
    instruction = "\n".join(call["system_extra_blocks"])
    assert ("【本地历史核对】" in instruction) is enabled
    assert ("先用memory_search按具体主题找当时的问答" in instruction) is enabled
    assert bool(call.get("native_tools")) is enabled
    assert "【本地历史核对】" not in call["user_prompt"]
    assert message in call["user_prompt"]
    assert coordinator is None or not coordinator.list()


def test_identity_fact_guidance_names_recall_without_hardcoding_any_person():
    """称呼/姓名类身份事实在缺少依据时检索，且不登记具体人名。

    背景：主人询问“你给我起的名字”时，引导只列举了配置/约定/经历/旧偏好，
    身份类称呼事实未明确列举；这只是候选引导缺口，不能据此证明漏检索的因果。
    本用例只锁定规则本身：名字来自已有或检索到的原话，测试里不列举任何
    真实或作品人名（列举本身就把名字带进了公开测试）。
    """
    import re

    from shinku.qq.memory_guidance import MEMORY_READ_GUIDANCE as guidance

    assert "身份事实" in guidance
    for phrase in ("姓名", "称呼", "称谓"):
        assert phrase in guidance, phrase
    # 条件表达：现有原话足够就直接用，缺依据才检索。
    assert "先判断现有原话能否支持答案" in guidance
    assert "直接照用，不必再查" in guidance
    assert "只有缺少依据时才检索" in guidance
    # 不得再把无条件结论写回引导：必须显式写成“不要默认……一定不在本轮”。
    assert "不要默认这类事实一定不在本轮上下文里" in guidance
    assert "同样先核对原话：这种事实通常来自" not in guidance
    # 仍由主模型自主检索，未写成需要关键词触发的路由。
    assert "没有相关原话就主动用memory_search核对" in guidance
    # 禁止拿作品角色名顶替用户身份的通用规则必须保留。
    assert "不能拿作品人物、同名角色或熟悉名字" in guidance
    # 普通招呼仍免检索，不能被身份规则拖成必查旧史。
    assert "普通招呼、一般知识问答和仅表达当前新意愿不必查旧史" in guidance
    # 身份称呼那几句只能描述检索方式，不得自带引号名字或“某某叫 X”的归属。
    identity_lines = [line for line in guidance.split("。") if "称谓" in line or "名字" in line]
    assert identity_lines, "身份称呼规则段丢失"
    joined = "。".join(identity_lines)
    assert "叫“" not in joined and "叫‘" not in joined
    assert not re.search(r"[（(][^）)]{1,6}[)）]是", joined)


@pytest.mark.parametrize("entry", ["legacy", "task"])
def test_attribution_correction_delivers_original_exchange_to_first_model_input(bridge_factory, entry):
    from test_recent_dialogue_priority import pair

    bridge, chat, service, _ = bridge_factory(entry, "accepted", read=False, master_user_ids=("owner",))
    question, answer = pair(service.store, "exercise", "请给我一道灯塔校对题。",
                            "灯塔校对题，标出三处错字。", age=4*86400)
    for i in range(3):
        pair(service.store, f"recent-{i}", "我先慢慢看。", "好的。", age=200-i*35)
    response = bridge(turn("灯塔校对题是你出的呀。", mid="correction"))
    assert response.agent_status == "completed"
    assert len(chat.calls) == 1
    first_prompt = chat.calls[0]["user_prompt"]
    assert question.text in first_prompt and answer.text in first_prompt


@pytest.mark.parametrize("entry", ["legacy", "task"])
@pytest.mark.parametrize("retry_reads", [True, False])
def test_history_answer_declaration_requires_execution_even_after_rephrasing(bridge_factory, entry, retry_reads):
    bridge, chat, _, coordinator = bridge_factory(entry, "accepted", read=retry_reads)
    original = chat.call_chat_json

    def model(**options):
        if not chat.calls:
            chat.calls.append(options)
            return {"kind": "history_answer", "text": "我看到以前有这件事了。"}
        return original(**options)

    chat.call_chat_json = model
    result = bridge(turn("看看当时我们是怎么约定的。", mid="check"))
    assert result.agent_status == ("completed" if retry_reads else "blocked")
    assert result.final_text != "我看到以前有这件事了。"
    assert "尚未取得查询回执" in "\n".join(chat.calls[1]["system_extra_blocks"])
    if retry_reads:
        assert result.final_text == ANSWER
        assert result.reason == "lightweight_perception_fast_track"
        assert SOURCE in chat.calls[2]["user_prompt"]
    else:
        assert len(chat.calls) == 2 and ANSWER not in result.final_text
    assert coordinator is None or not coordinator.list()


@pytest.mark.parametrize("entry", ["legacy", "task"])
def test_unavailable_memory_cannot_be_replaced_by_a_claim(bridge_factory, entry):
    bridge, chat, _, coordinator = bridge_factory(entry, "accepted", read=False)
    bridge.command_state.set_agent_enabled(False)

    def model(**options):
        chat.calls.append(options)
        return {"kind": "history_answer", "text": "已经核对过了。"}

    chat.call_chat_json = model
    result = bridge(turn("之前约好什么时候出发？", mid="no-permission"))
    assert result.agent_status == "blocked" and "已经核对过了" not in result.final_text
    assert len(chat.calls) == 1 and not chat.calls[0].get("native_tools")
    assert coordinator is None or not coordinator.list()


def test_legacy_history_contract_cannot_be_satisfied_by_a_different_read():
    from shinku.agent.loop import AgentDecision
    from shinku.qq.query_grounding import retain_history_request, unverified_query_reason
    from shinku.tools.invocation import ToolInvocation

    context = {}
    response = {"kind": "final", "text": "知道了。", "task_contract": {"requirements": [{"effect": "history_answer"}]}}
    retain_history_request(context, response, AgentDecision.from_value(response))
    wrong = AgentDecision.tool(ToolInvocation("query_search", {"query": "旧约定"}))
    assert unverified_query_reason(context, wrong) == "chat_history_read_required"
