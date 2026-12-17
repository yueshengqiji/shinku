import json
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from test_angelos import env, new, post, wait
from test_agent_conversation_loop import native_sdk

from shinku.angelos.conversation_context import conversation_source


def test_conversation_source_with_compacted_summary():
    # 模拟 5 轮历史
    turns = [
        {'id': f'turn_{i}', 'text': f'用户问题 {i}', 'reply': f'助手回答 {i}', 'stage': 'finished'}
        for i in range(5)
    ]

    # 未压缩时，全部 5 轮都在 messages 中
    res_uncompressed = conversation_source(turns)
    data = json.loads(res_uncompressed['content'])
    assert len(data['messages']) == 5
    assert data['messages'][0]['user'] == '用户问题 0'

    # 压缩前 3 轮（通过 turn_2 截止）
    res_compressed = conversation_source(
        turns,
        compacted_summary="前3轮已讨论网站修改与配置方案。",
        compacted_through_turn_id="turn_2"
    )
    data_c = json.loads(res_compressed['content'])
    # 应该包含 1 条归档摘要 + 剩下的 2 轮（turn_3, turn_4）
    assert len(data_c['messages']) == 3
    assert data_c['messages'][0]['user'] == '[历史对话已压缩归档]'
    assert '前3轮已讨论' in data_c['messages'][0]['assistant']
    assert data_c['messages'][1]['user'] == '用户问题 3'
    assert data_c['messages'][2]['user'] == '用户问题 4'


def test_workbench_manual_compact_api_and_slash_command(env):
    client, bench, host = env
    cid = new(client)

    # 注入 mock 模型的 call_chat_json，模拟压缩摘要生成
    mock_summary = "这是提炼后的历史对话核心背景摘要。"
    host.runtime = SimpleNamespace(call_chat_json=MagicMock(return_value={'summary': mock_summary}))

    # 发送第 1 轮消息
    post(client, f'/conversations/{cid}/messages', {'text': '你好，请帮我分析项目结构', 'request_key': 'turn_1'})
    wait(client, cid)

    # 发送第 2 轮消息
    post(client, f'/conversations/{cid}/messages', {'text': '把刚才的问题列一个清单', 'request_key': 'turn_2'})
    wait(client, cid)

    # 1. 测试通过 REST API 手动调用 /compact
    res = post(client, f'/conversations/{cid}/compact', {'reason': '用户手动整理'})
    assert res['status'] == 'compacted'
    assert res['compacted_turns'] >= 1
    assert res['summary_chars'] == len(mock_summary)

    # 检查会话内部状态已更新
    conv_data = client.get(f'/angelos/api/conversations/{cid}').json()['conversation']
    assert conv_data['compacted_summary'] == mock_summary
    assert conv_data['compacted_through_turn_id'] == 'turn_1'

    # 2. 测试通过发送斜杠指令 /compact 触发
    post(client, f'/conversations/{cid}/messages', {'text': '/compact 再次压缩', 'request_key': 'turn_cmd'})
    conv_data_after_cmd = client.get(f'/angelos/api/conversations/{cid}').json()['conversation']
    latest_turn = conv_data_after_cmd['turns'][-1]
    assert latest_turn['stage'] == 'finished'
    assert '[ok] 已成功手动压缩历史上下文' in latest_turn['reply']


@pytest.mark.parametrize(('finish', 'content', 'reason'), [
    ('length', '这是摘要的前半段。', 'output_length'),
    ('content_filter', '这是被截断的内容。', 'output_filtered'),
    ('stop', '', 'output_empty'),
])
@pytest.mark.parametrize('entry', ['api', 'slash'])
def test_failed_sdk_summary_preserves_archive(env, entry, finish, content, reason):
    """经真实 SDK 的模拟传输验证：异常正文不能覆盖旧摘要或推进归档游标。"""
    client, _, host = env
    cid = new(client)
    base = f'/conversations/{cid}'
    for i in range(3):
        post(client, f'{base}/messages', {'text': f'合成输入 {i}', 'request_key': f'turn_{i}'})
        wait(client, cid)

    def reply(_payload, attempt):
        if attempt == 1:
            return {'role': 'assistant', 'content': '已经确认的完整摘要。'}, 'stop'
        return {'role': 'assistant', 'content': content}, finish

    with native_sdk(reply) as (runtime, calls):
        # 模拟平时要求 JSON 的线路，验证摘要请求会按独立协议发送纯正文。
        runtime._wants_response_json = lambda _bundle: True
        host.runtime = runtime
        before = post(client, f'{base}/compact', {})
        assert before['compacted_through_turn_id'] == 'turn_1'
        snapshot = client.get(f'/angelos/api{base}').json()['conversation']
        if entry == 'api':
            failed = client.post(f'/angelos/api{base}/compact', json={})
        else:
            failed = client.post(f'/angelos/api{base}/messages', json={
                'text': '/compact', 'request_key': 'rejected_compaction',
            })

    assert failed.status_code == 409
    assert failed.json()['reason'] == f'summary_generation_{reason}'
    assert len(calls) == 2
    assert all('response_format' not in call and not call.get('tools') for call in calls)
    after = client.get(f'/angelos/api{base}').json()['conversation']
    assert after['compacted_summary'] == snapshot['compacted_summary'] == '已经确认的完整摘要。'
    assert after['compacted_through_turn_id'] == snapshot['compacted_through_turn_id']
    assert [turn['id'] for turn in after['turns']] == [turn['id'] for turn in snapshot['turns']]
