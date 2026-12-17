"""真实 Chromium + 隔离 A2 HTTP：部分历史、滚动、输入保护与页外目标。"""
import json
import re

from test_angelos_coding_view import coding
from test_angelos_maint_e_browser import wait_pending


def seed(c, count=125, waiting=False):
    turns = [{'id': f't{i}', 'text': f'提问 {i:03d} 合成记录', 'stage': 'replied',
              'reply': f'回答 {i:03d}\n' + '用于真实浏览器阅读锚点验证。\n'*4,
              'attachments': [], 'created': i+1} for i in range(count)]
    if waiting:
        turns[0].update(stage='preparing', question={'id': 'question-offpage', 'text': '页外待答问题'})
    c.bench.store.change('conversation', c.conversation['id'], lambda row: row.update(turns=turns))
    c.page.reload()
    c.page.locator('#view-chat').click()
    c.page.locator('[data-message="user-t124"]' if count == 125 else f'[data-message="user-t{count-1}"]').wait_for()
    return turns


def test_partial_history_anchor_selection_query_and_complete_busy(coding, request):
    c, page = coding, coding.page
    reads = []
    page.on('request', lambda r: reads.append(r.url) if r.method == 'GET' else None)
    seed(c, waiting=True)
    # 合成准备任务没有执行 worker；测试退出前终结夹具，避免关闭阶段把它当真实任务核对。
    request.addfinalizer(lambda: c.bench.store.change_turn(c.conversation['id'], 't0', lambda t: t.update(stage='replied', question=None)))
    assert page.locator('#messages .message.user').count() == 50
    assert '125 轮对话' in page.locator('#conversation-caption').inner_text()
    assert page.locator('#stop-response').is_visible()
    assert page.locator('#model-select').is_disabled()
    page.locator('#message-input').fill('分页期间保留的草稿')
    page.locator('[data-history-target="t0"]').click()
    question = page.locator('[data-question-answer="question-offpage"]')
    question.fill('未提交的回答')
    question.evaluate('(node)=>{node.setSelectionRange(1,4);window.e2Question=node}')
    c.bench.store.change_turn(c.conversation['id'], 't124', lambda t: t.update(reply='增量新正文'))
    page.evaluate('refresh()')
    assert question.input_value() == '未提交的回答'
    assert question.evaluate('(node)=>node===window.e2Question&&node.selectionStart===1&&node.selectionEnd===4')
    page.locator('#message-input').focus()
    page.locator('[data-message="agent-t124"]').filter(has_text='增量新正文').wait_for()
    # 在已加载记录中滚动并选择文字；迟到旧页插入前面后，保留原节点与屏幕位置。
    # turn id 无前导零，文本有；DOM 目标始终使用原 ID。
    text = page.locator('[data-message="user-t90"] .message-text')
    text.scroll_into_view_if_needed()
    text.click(click_count=3)
    assert '提问 090' in page.evaluate('getSelection().toString()')
    anchor = text.evaluate('(node)=>{window.e2Anchor=node;return node.getBoundingClientRect().top}')
    # 直接触发已存在按钮的 click，避免浏览器为点击顶部按钮先滚离当前阅读位置。
    page.locator('#history-more').dispatch_event('click')
    page.wait_for_function('()=>document.querySelectorAll("#messages .message.user").length===101')
    assert abs(text.evaluate('(node)=>node.getBoundingClientRect().top')-anchor) < 3
    assert text.evaluate('(node)=>node===window.e2Anchor')
    assert '提问 090' in page.evaluate('getSelection().toString()')
    page.evaluate('getSelection().removeAllRanges()')
    page.locator('#history-query').fill('没有匹配项')
    page.locator('#history-search button').filter(has_text='搜索').click()
    page.locator('#history-status').filter(has_text='已加载 0 轮 / 会话共 125 轮').wait_for()
    assert page.locator('#chat-document').is_visible()
    assert page.locator('#stop-response').is_visible()
    assert page.locator('#message-input').input_value() == '分页期间保留的草稿'
    assert question.input_value() == '未提交的回答'  # 手选页外目标与搜索集合分离。
    assert not [url for url in reads if re.search('/conversations/'+c.conversation['id']+'$', url)]
    assert any('/history/changes?' in url for url in reads)
    assert not c.calls and c.tool.calls == 0


def test_late_page_switch_delta_search_delete_and_log_target(coding):
    c, page = coding, coding.page
    seed(c)
    # 通过真实工具面板手选一轮；查询移出该轮不得换回最新或关闭已有日志目标。
    page.locator('#tools-button').click()
    page.locator('#tools-turn').select_option('t90')
    page.locator('#history-query').fill('124')
    page.locator('#history-search button').filter(has_text='搜索').click()
    page.locator('#history-status').filter(has_text='已加载 1 轮').wait_for()
    assert page.locator('#tools-turn').input_value() == 't90'
    c.bench.store.change_turn(c.conversation['id'], 't124', lambda t: t.update(text='移出查询的提问'))
    page.evaluate('refresh()')
    page.locator('#history-status').filter(has_text='已加载 0 轮').wait_for()
    assert '125 轮对话' in page.locator('#conversation-caption').inner_text()
    assert c.bench.store.turn(c.conversation['id'], 't124')['text'] == '移出查询的提问'
    assert page.locator('#tools-turn').input_value() == 't90'
    page.locator('#history-clear').click()
    page.locator('#history-status').filter(has_text='已加载 50 轮').wait_for()
    pending = []
    page.route('**/history?**', lambda route: pending.append(route) if 'cursor=' in route.request.url else route.continue_())
    page.locator('#history-more').click()
    wait_pending(page, pending)
    page.locator('#new-conversation').click()
    page.wait_for_function('(old)=>document.querySelector("button.conversation-item[aria-current=true]").dataset.conversation!==old', arg=c.conversation['id'])
    page.locator('#message-input').fill('另一会话保留')
    pending[0].continue_()
    page.wait_for_timeout(120)
    assert page.locator('#message-input').input_value() == '另一会话保留'
    assert not page.locator('[data-message="user-t90"]').count()
    assert not c.calls and c.tool.calls == 0


def test_expired_history_preserves_local_pending_and_never_falls_back(coding):
    c, page = coding, coding.page
    seed(c)
    page.locator('#message-input').fill('失效后保留')
    with page.expect_file_chooser() as chooser:
        page.locator('#attach-file').click()
    chooser.value.set_files({'name':'owned.txt','mimeType':'text/plain','buffer':b'owned synthetic text'})
    page.locator('#pending-files').filter(has_text='owned.txt').wait_for()
    reads=[]
    page.on('request', lambda r: reads.append(r.url) if r.method=='GET' else None)
    page.route('**/history?**', lambda route: route.fulfill(status=409,json={'ok':False,'reason':'turn_cursor_expired'}) if 'cursor=' in route.request.url else route.continue_())
    page.locator('#history-more').click()
    page.locator('#history-status').filter(has_text='历史游标已失效').wait_for()
    assert page.locator('#history-reload').is_visible()
    page.evaluate('refresh()')
    assert page.locator('#message-input').input_value()=='失效后保留'
    assert 'owned.txt' in page.locator('#pending-files').inner_text()
    assert not [url for url in reads if re.search('/conversations/'+c.conversation['id']+'$',url)]
    page.locator('#history-reload').click()
    page.locator('#history-status').filter(has_text='已加载 50 轮').wait_for()
    assert 'owned.txt' in page.locator('#pending-files').inner_text()
    assert not c.calls and c.tool.calls==0


def test_recreated_epoch_replaces_focused_old_target_without_losing_local_draft(coding):
    c, page = coding, coding.page
    seed(c, count=65, waiting=True)
    page.locator('#message-input').fill('同 ID 本地草稿')
    page.locator('[data-history-target="t0"]').click()
    old=page.locator('[data-question-answer="question-offpage"]')
    old.fill('旧实例未提交问题')
    cid=c.conversation['id']
    with c.bench.store.transaction() as db:
        metadata=c.bench.store.conversation_meta(cid,db=db)
        c.bench.store.delete_conversation(db,cid)
        c.bench.store.put(db,'conversation',{**metadata,'turns':[{'id':'replacement','text':'新实例原文',
            'reply':'只有新实例','stage':'replied','attachments':[],'created':1}]})
    page.evaluate('refresh()')
    page.locator('#history-status').filter(has_text='历史游标已失效').wait_for()
    # 不移动旧问题输入的焦点；新 epoch 必须强制清旧原文，阅读保护不能跨实例。
    assert old.evaluate('(node)=>document.activeElement===node')
    page.locator('#history-reload').dispatch_event('click')
    page.locator('[data-message="user-replacement"]').wait_for()
    assert old.count()==0
    assert '旧实例未提交问题' not in page.locator('#messages').inner_text()
    assert page.locator('#message-input').input_value()=='同 ID 本地草稿'
    assert not c.calls and c.tool.calls==0
