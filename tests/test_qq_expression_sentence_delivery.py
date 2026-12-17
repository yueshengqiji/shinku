"""检索结果的事实保真与断句共存；真实发送适配器使用合成回执。"""
import pytest

from shinku.qq.agent_bridge import QQAgentBridge
from shinku.qq.delivery import deliver
from shinku.qq.napcat import NapCatActionTransport
from shinku.qq.reply_host import ReplyHost
from test_qq_segmented_delivery import _Runtime, _turn


def test_verified_memory_paragraph_splits_without_rewriting_facts_or_atomic_spans():
    text = ('记录写着——响应时间为12.5 ms。'
            '来源是https://example.invalid/search?q=a;b=2。'
            '原命令为`echo one; echo two`。你说呢？')
    host = ReplyHost(strip_final_periods=True)
    shape = host.shape(text, preserve_facts=True)
    assert shape.messages == ('记录写着——响应时间为12.5 ms。',
        '来源是https://example.invalid/search?q=a;b=2。',
        '原命令为`echo one; echo two`。', '你说呢？')
    assert ''.join(shape.messages) == text
    assert host.shape('第一句。第二句。').messages == ('第一句', '第二句')


@pytest.mark.parametrize('failure',[False,True])
def test_expression_delivery_uses_sentence_bubbles_and_real_partial_receipts(failure):
    sent = []
    def caller(*,action,params):
        sent.append(params)
        if failure and len(sent)==2:
            return {'status':'failed','retcode':1,'data':None}
        return {'status':'ok','retcode':0,'data':{'message_id':'out-'+str(len(sent))}}
    transport = NapCatActionTransport(caller)
    bridge = QQAgentBridge(runtime=_Runtime(),system_prompt='合成角色',
        reply_host=ReplyHost(strip_final_periods=True),sender=lambda m:deliver(transport,m))
    receipts=[]
    bridge._accept_delivery_receipt=lambda publication,receipt:receipts.append(receipt)
    reply = bridge._deliver_text(_turn(),'检索记录显示数值为12.5 ms。来源日期为周一。\n\n这只代表当时记录。',
        expression_id='fixture-memory-result',result_hash='fixture-hash',record_memory=False,track_chat_flow=False)
    texts=[''.join(p['data']['text'] for p in msg['message'] if p['type']=='text') for msg in sent]
    assert texts==['检索记录显示数值为12.5 ms。','来源日期为周一。','这只代表当时记录。']
    assert reply.delivery_status==('partial' if failure else 'sent')
    assert receipts[0].content_complete is (not failure)
    assert receipts[0].delivered_segments==(2 if failure else 3)
    assert ('来源日期为周一。' in receipts[0].delivered_text) is (not failure)


def test_fact_preserving_split_respects_disabled_host_and_code_blocks():
    text='第一句。第二句。'
    assert ReplyHost(enabled=False).shape(text,preserve_facts=True).messages==(text,)
    code='```python\nprint("a;b")\n```'
    shape=ReplyHost(strip_final_periods=True).shape('找到原命令。\n'+code+'\n还有说明。',preserve_facts=True)
    assert shape.messages==('找到原命令。',code,'还有说明。')


def test_memory_query_expression_splits_once_and_archives_complete_receipt(tmp_path):
    from dataclasses import replace
    from shinku.conversation import AnswerEvidence
    from shinku.tools.invocation import ToolResultEnvelope
    from test_qq_result_expression import make_host
    from test_qq_independent_agent import turn
    from test_result_expression_selective import Writer
    service,tool,executor,request,bridge,chat,sent=make_host(tmp_path)
    writer=Writer('记录中的曲名是《合成曲目》。当时说喜欢钢琴编曲。这里只能确认这条旧记录。')
    bridge.result_expression.profile=replace(bridge.result_expression.profile,runtime=writer,content_policy='selective')
    envelope=ToolResultEnvelope('memory_search','ok','合成记忆来源',{'tool_type':'memory_search',
        'state_updates':{'result_facts':[{'label':'旧记忆','value':'喜欢《合成曲目》的钢琴编曲'}]}})
    context={}
    kwargs=dict(context=context,status='completed',reason='memory_query',route='history',
        envelopes=[envelope],answer_evidence=AnswerEvidence('history','unverified',False,1,1))
    try:
        reply=bridge._express_query_result(turn('以前提过什么音乐偏好？'),'fallback',**kwargs)
        assert reply.sent and len(sent)==3 and len(writer.calls)==1
        assert ''.join(p.text for m in sent for p in m.segments if p.kind=='text')==writer.text
        assert context['agent_result_expression']['delivered_content']['content_complete']
        again=bridge._express_query_result(turn('以前提过什么音乐偏好？'),'fallback',**kwargs)
        assert again.delivery_status=='suppressed' and len(sent)==3 and len(writer.calls)==1
        assert not executor.calls and tool.calls==0 and not chat.calls
    finally:
        service.coordinator.shutdown(wait=True)
        service.task_store.close()
