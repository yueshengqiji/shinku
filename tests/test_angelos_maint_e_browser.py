"""E1 页面回归：真实 DOM/HTTP/编辑器，确定性延迟网络；不使用真实模型。"""
import time
import json
import os
from pathlib import Path

import pytest

from test_angelos_coding_view import coding


def wait_pending(page, rows):
    deadline = time.monotonic()+5
    while not rows and time.monotonic() < deadline:
        page.wait_for_timeout(20)
    assert rows


def choose(page, cid):
    page.locator(f'button.conversation-item[data-conversation="{cid}"]').click()
    page.locator(f'button.conversation-item[data-conversation="{cid}"][aria-current="true"]').wait_for()


def test_retry_key_and_late_submit_preserve_selected_session_draft(coding):
    c, page = coding, coding.page
    page.locator('#view-chat').click()
    second = c.bench.store.conversation(c.workspace['id'])
    c.bench.store.change('conversation', second['id'], lambda row: row.update(draft='第二会话草稿', title='另一会话'))
    page.evaluate('refresh(true)')
    captured, pending = [], []

    def submit(route):
        captured.append(route.request.post_data_json)
        if len(captured) == 1:
            route.abort('failed')
        else:
            pending.append(route)

    page.route('**/conversations/*/messages', submit)
    page.locator('#message-input').fill('相同提交只执行一次')
    page.locator('#send-message').click()
    page.locator('#connection-error').filter(has_text='草稿').wait_for()
    assert page.locator('#message-input').input_value() == '相同提交只执行一次'
    assert not c.calls
    page.locator('#send-message:enabled').click()
    wait_pending(page, pending)
    assert captured[0]['request_key'] == captured[1]['request_key']
    assert captured[0]['text'] == captured[1]['text']
    choose(page, second['id'])
    assert page.locator('#message-input').input_value() == '第二会话草稿'
    pending[0].continue_()
    page.wait_for_function('()=>!document.querySelector("#message-input").readOnly')
    assert page.locator('#header-title').inner_text() == '另一会话'
    assert page.locator('#message-input').input_value() == '第二会话草稿'
    choose(page, c.conversation['id'])
    page.locator('#messages').filter(has_text='离线合成回答').wait_for()
    assert '答复已接受，整项未核验' in page.locator('.task-facts').inner_text()
    assert '无外部送达记录' in page.locator('.task-facts').inner_text()
    assert len(c.calls) == 1 and c.tool.calls == 0
    assert len(c.bench.store.read('conversation', c.conversation['id'])['turns']) == 1
    assert page.locator('#message-input').input_value() == ''


def test_file_picker_late_upload_stays_with_origin_and_retains_draft(coding):
    c, page = coding, coding.page
    page.locator('#view-chat').click()
    page.locator('#message-input').fill('原会话附件说明')
    pending = []
    page.route('**/attachments', lambda route: pending.append(route) if route.request.method == 'POST' else route.continue_())
    with page.expect_file_chooser() as choice:
        page.locator('#attach-file').click()
    choice.value.set_files({'name': 'synthetic.txt', 'mimeType': 'text/plain', 'buffer': b'synthetic offline text'})
    wait_pending(page, pending)
    page.locator('#new-conversation').click()
    page.wait_for_function('(old)=>document.querySelector("button.conversation-item[aria-current=true]").dataset.conversation!==old', arg=c.conversation['id'])
    pending[0].continue_()
    page.locator('#toast').filter(has_text='文本资料已保存').wait_for()
    assert page.locator('#pending-files .pending-file').count() == 0
    choose(page, c.conversation['id'])
    page.locator('#pending-files').filter(has_text='synthetic.txt').wait_for()
    assert page.locator('#message-input').input_value() == '原会话附件说明'
    attachment = c.bench.store.list('attachment')[0]
    assert attachment['conversationId'] == c.conversation['id']
    assert not c.calls and c.tool.calls == 0


def test_focused_model_and_context_draft_survive_refresh(coding):
    c, page = coding, coding.page
    selected = {'providerId': 'synthetic', 'modelId': 'alpha', 'effort': 'auto'}
    saved = []

    def models(route):
        payload = route.request.post_data_json if route.request.method == 'POST' else None
        if '/context-window' in route.request.url:
            saved.append(payload)
        catalog = {'available': True, 'selected': selected, 'conversationId': c.conversation['id'],
                   'providers': [{'id': 'synthetic', 'label': '合成供应商', 'configured': True,
                                  'models': [{'id': 'alpha', 'contextWindow': 8192}, {'id': 'beta', 'contextWindow': 16384}]}]}
        route.fulfill(json={'ok': True, 'models': catalog})

    page.route('**/angelos/api/models**', models)
    page.reload()
    page.locator('#model-select option[value="beta"]').wait_for(state='attached')
    page.locator(f'button[data-conversation="{c.conversation["id"]}"][aria-current=true]').wait_for()
    page.locator('#model-select:enabled').wait_for()
    page.locator('#model-select').focus()
    page.locator('#model-select').evaluate('(node)=>{node.value="beta";window.e1Option=node.options[1]}')
    page.evaluate('refresh()')
    assert page.locator('#model-select').input_value() == 'beta'
    assert page.locator('#model-select').evaluate('(node)=>document.activeElement===node&&node.options[1]===window.e1Option')
    page.locator('#settings-button').click()
    page.locator('#model-context-window').fill('65536')
    page.locator('#reading-size').focus()
    page.evaluate('refresh()')
    # 原容量模块为5秒低频重绘；跨过一拍仍须保留dirty输入，不能隐式保存。
    page.wait_for_timeout(5100)
    assert page.locator('#model-context-window').input_value() == '65536'
    assert saved == []
    page.locator('#save-context-window').click()
    page.locator('#model-context-status').filter(has_text='容量已保存').wait_for()
    assert saved == [{'providerId': 'synthetic', 'modelId': 'alpha', 'contextWindow': 65536}]
    assert not c.calls and c.tool.calls == 0


def test_background_notice_and_conversation_delete_preserve_other_draft(coding):
    c, page = coding, coding.page
    page.locator('#view-chat').click()
    page.locator('#message-input').fill('HOLD_TASK')
    page.locator('#send-message').click()
    assert c.entered.wait(5)
    page.locator('#stop-response').wait_for()
    # 增量先显示运行状态，提交仍可能在等精确 GET；新建守卫以提交收尾为准。
    page.wait_for_function('()=>!document.querySelector("#message-input").readOnly')
    page.locator('#new-conversation').click()
    page.wait_for_function('(old)=>document.querySelector("button.conversation-item[aria-current=true]").dataset.conversation!==old', arg=c.conversation['id'])
    second = page.locator('button.conversation-item[aria-current=true]').get_attribute('data-conversation')
    page.locator('#message-input').fill('保留后台会话草稿')
    c.release.set()
    page.locator('#task-notices-button.has-unread').wait_for()
    assert page.locator('#message-input').input_value() == '保留后台会话草稿'
    page.locator('#task-notices-button').click()
    page.locator(f'#task-notices-list [data-conversation="{c.conversation["id"]}"]').click()
    page.locator('#messages').filter(has_text='离线合成回答').wait_for()
    page.locator('#task-notices-count').filter(has_text='0').wait_for()
    assert page.locator('#task-notices-count').inner_text() == '0'
    delete = page.locator(f'[data-delete-conversation="{c.conversation["id"]}"]')
    delete.click()
    page.locator('#cancel-conversation-delete').click()
    assert c.bench.store.read('conversation', c.conversation['id'])
    delete.click()
    page.locator('#confirm-conversation-delete').click()
    delete.wait_for(state='detached')
    page.locator(f'button[data-conversation="{second}"][aria-current=true]').wait_for()
    assert page.locator('#message-input').input_value() == '保留后台会话草稿'
    with pytest.raises(ValueError, match='^record_not_found$'):
        c.bench.store.read('conversation', c.conversation['id'])
    assert (c.project/'sample.py').read_text() == c.code
    assert len(c.calls) == 1 and c.tool.calls == 0


@pytest.mark.parametrize('reading', ['selection', 'tools', 'code', 'scroll'])
def test_late_submit_refresh_does_not_steal_text_selection(coding, reading):
    """精确目标请求迟到时，正文已可阅读；提交收尾不能再强制输入框焦点。"""
    c, page = coding, coding.page
    page.locator('#view-chat').click()
    # 足够长的既有记录可验证用户上翻；模型仍为 fixture 的确定性合成响应。
    c.bench.store.change('conversation', c.conversation['id'], lambda row: row.update(turns=[{
        'id':f'past-{i}','text':f'此前提问 {i}','reply':'此前合成记录\n'*10,
        'stage':'replied','attachments':[],'created':i+1} for i in range(12)]))
    page.evaluate('refresh()')
    page.locator('[data-message="user-past-11"]').wait_for()
    # 导入历史产生的完成提示是夹具准备副作用；用真实关闭按钮收起，之后才验证发送。
    if page.locator('#dismiss-task-live').is_visible():
        page.locator('#dismiss-task-live').click()
    pending=[]
    page.route('**/turns/*',lambda route:pending.append(route) if route.request.method=='GET' else route.continue_())
    page.locator('#message-input').fill('HOLD_TASK')
    page.locator('#send-message').click()
    assert c.entered.wait(5)
    wait_pending(page,pending)
    text=page.locator('.message.user .message-text').filter(has_text='HOLD_TASK')
    text.wait_for()
    if reading=='selection':
        text.evaluate('''node=>{const range=document.createRange();range.selectNodeContents(node);
            getSelection().removeAllRanges();getSelection().addRange(range);window.e2SelectedNode=node}''')
        selected=page.evaluate('getSelection().toString()')
        assert selected=='HOLD_TASK'
        # 诊断保留实际 DOM 写入前后状态；包装仅转交原生 setter，不改变行为。
        page.evaluate('''()=>{window.e2ReadTrace=[];const input=document.querySelector('#message-input');
          const value=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value');
          const record=kind=>e2ReadTrace.push({kind,text:getSelection().toString(),focus:document.activeElement.id,
            connected:window.e2SelectedNode.isConnected,epoch:document.querySelector('#messages').dataset.epoch});
          Object.defineProperty(input,'value',{get(){return value.get.call(this)},set(v){record('before value');value.set.call(this,v);record('after value')}});
          document.addEventListener('selectionchange',()=>record('selectionchange'));}''')
    elif reading=='tools':
        page.locator('#tools-button').click()
        page.locator('#tools-turn').focus()
        page.locator('#tools-turn').evaluate('node=>window.e2Focus=node')
    elif reading=='code':
        page.locator('#view-code').click()
        editor=page.locator('#code-editor .cm-content').last
        editor.click();page.keyboard.press('Control+Home');page.keyboard.press('Shift+End')
        editor.evaluate('node=>window.e2Focus=node')
    else:
        page.locator('#conversation-scroll').evaluate('node=>node.scrollTop=0')
    pending[0].continue_()
    page.wait_for_function('()=>!document.querySelector("#message-input").readOnly')
    if reading=='selection':
        trace=page.evaluate('window.e2ReadTrace')
        if os.environ.get('ANGELOS_UI_EVIDENCE_DIR'):
            dest=Path(os.environ['ANGELOS_UI_EVIDENCE_DIR']);dest.mkdir(parents=True,exist_ok=True)
            (dest/'late-submit-selection-trace.json').write_text(json.dumps(trace,ensure_ascii=False,indent=2))
        assert page.evaluate('getSelection().toString()')==selected, trace
        assert text.evaluate('node=>node===window.e2SelectedNode')
    elif reading in {'tools','code'}:
        assert page.evaluate('document.activeElement===window.e2Focus')
    else:
        assert page.locator('#conversation-scroll').evaluate('node=>node.scrollTop')<3
    page.unroute('**/turns/*')
    c.release.set()
    assert len(c.calls)==1 and c.tool.calls==0


def test_late_post_acceptance_preserves_already_visible_selection(coding):
    """实际 POST 已被宿主接纳，但浏览器回执迟到；后台增量先展示了同一消息。"""
    c,page=coding,coding.page
    page.locator('#view-chat').click()
    pending=[]
    def hold_acceptance(route):
        response=route.fetch()
        pending.append((route,response))
    page.route('**/messages',hold_acceptance)
    page.locator('#message-input').fill('HOLD_TASK')
    page.locator('#send-message').click()
    wait_pending(page,pending)
    assert c.entered.wait(5)
    page.evaluate('refresh()')
    text=page.locator('.message.user .message-text').filter(has_text='HOLD_TASK')
    text.wait_for()
    text.evaluate('''node=>{const range=document.createRange();range.selectNodeContents(node);
        getSelection().removeAllRanges();getSelection().addRange(range);window.e2PostNode=node}''')
    assert page.evaluate('getSelection().toString()')=='HOLD_TASK'
    pending[0][0].fulfill(response=pending[0][1])
    page.wait_for_function('()=>!document.querySelector("#message-input").readOnly')
    assert page.locator('#message-input').input_value()==''
    assert page.evaluate('getSelection().toString()')=='HOLD_TASK'
    assert text.evaluate('node=>node===window.e2PostNode')
    assert len(c.calls)==1 and c.tool.calls==0
    c.release.set()
