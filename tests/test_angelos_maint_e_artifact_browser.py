"""F 的实际隔离 HTTP 到 Chromium：原交付字节、当前文件与撤权分入口。"""
import os
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace

import pytest
import uvicorn

from test_angelos_maint_i1_http import integration, finish, task_record


@pytest.fixture
def delivered(integration, request):
    playwright=pytest.importorskip('playwright.sync_api')
    client,bench,host,tool,runtime=integration
    cid,turn=finish(integration)
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    # TestClient 拥有一次生命周期；临时浏览器服务器复用同一隔离 app，不重复关闭宿主。
    server=uvicorn.Server(uvicorn.Config(client.app,log_level='error',lifespan='off'))
    thread=threading.Thread(target=server.run,kwargs={'sockets':[sock]},daemon=True);thread.start()
    deadline=time.monotonic()+8
    while not server.started and time.monotonic()<deadline:time.sleep(.01)
    assert server.started
    errors=[]
    try:
        with playwright.sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True)
            page=browser.new_page(viewport={'width':1440,'height':1000});page.set_default_timeout(8000)
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto(f'http://127.0.0.1:{port}/angelos')
            page.locator(f'button.conversation-item[data-conversation="{cid}"]').click()
            page.locator('[data-message="agent-write"]').wait_for()
            yield SimpleNamespace(page=page,client=client,bench=bench,host=host,tool=tool,runtime=runtime,cid=cid,turn=turn)
            folder=os.environ.get('ANGELOS_UI_EVIDENCE_DIR')
            if folder:
                dest=Path(folder);dest.mkdir(parents=True,exist_ok=True)
                page.screenshot(path=str(dest/(request.node.name+'.png')),full_page=True)
            assert not errors,errors
            browser.close()
    finally:
        server.should_exit=True;thread.join(8);sock.close()


@pytest.mark.parametrize('change',['edit','delete'])
def test_original_copy_survives_current_change_and_revocation_removes_access(delivered,change):
    c,page=delivered,delivered.page
    calls=(c.tool.calls,len(c.runtime.calls),task_record(c.bench,c.host,c.cid,c.turn))
    posts=[]
    page.on('request',lambda r:posts.append(r.url) if r.method=='POST' and '/archive' in r.url else None)
    if change=='edit':c.tool.path.write_text('different current bytes')
    else:c.tool.path.unlink()
    assert '当前文件' in page.locator('.artifact-row').inner_text()
    page.locator('[data-preview="write"]').click()
    page.locator('#connection-error').filter(has_text='文件已发生变化' if change=='edit' else '原产物已不存在').wait_for()
    assert not page.locator('#preview-dialog').is_visible()
    page.locator('[data-artifact-history="write"]').click()
    page.locator('[data-archive-action="preview"]').click()
    page.locator('#artifact-preview').filter(has_text='standalone agent verified').wait_for()
    assert posts==[]
    with page.expect_download() as result:
        page.locator('[data-archive-action="download"]').click()
    assert Path(result.value.path()).read_bytes()==b'standalone agent verified'
    authorize=c.host.service.authorize
    try:
        c.host.service.authorize=lambda *_:None
        page.locator('[data-archive-action="describe"]').click()
        page.locator('[data-artifact-status]').filter(has_text='当前无读取资格').wait_for()
        assert page.locator('#artifact-preview').is_hidden()
        assert page.locator('[data-archive-action="download"]').is_disabled()
        assert page.locator('[data-archive-action="preview"]').is_disabled()
        assert posts==[]
    finally:c.host.service.authorize=authorize
    assert (c.tool.calls,len(c.runtime.calls),task_record(c.bench,c.host,c.cid,c.turn))==calls


def test_archive_unknown_retry_old_attempt_name_and_no_automatic_post(delivered):
    c,page=delivered,delivered.page
    actual=c.client.get(f'/angelos/api/conversations/{c.cid}/artifact-history/write').json()['history']['items'][0]
    old={**actual,'attempt':99,'result_hash':'f'*64,'artifact_id':'old-synthetic',
         'observation':{'status':'unavailable','downloadable':False,'reason':'artifact_archive_incomplete'}}
    current={**actual,'observation':{'status':'unavailable','downloadable':False,'reason':'artifact_archive_queue_full','retryable':True}}
    page.route('**/artifact-history/write',lambda route:route.fulfill(json={'ok':True,'history':{'schema_version':1,'items':[old,current]}}))
    posts=[]
    def archive(route):
        posts.append(route.request.post_data_json)
        route.fulfill(json={'ok':True,'artifact':{**actual['observation'],'artifact_id':actual['artifact_id'],
            'task_id':actual['task_id'],'attempt':actual['attempt'],'downloadable':False,'status':'unavailable','reason':'artifact_archive_incomplete'}})
    page.route('**/artifact-history/write/**/archive',archive)
    page.locator('[data-artifact-history="write"]').click()
    rows=page.locator('.archive-row')
    rows.nth(0).filter(has_text='第 99 次尝试 · 产物 1').wait_for()
    assert c.tool.path.name not in rows.nth(0).inner_text()
    assert '副本保存尚未确认' in rows.nth(0).inner_text()
    assert '上次保存被队列拒绝，可再次尝试' in rows.nth(1).inner_text()
    assert posts==[]
    rows.nth(1).locator('[data-archive-action="archive"]').click()
    rows.nth(1).locator('[data-artifact-status]').filter(has_text='副本保存尚未确认').wait_for()
    assert posts==[{}]
    assert '上次保存被队列拒绝' in rows.nth(1).inner_text()
    assert c.tool.calls==1


def test_late_current_file_preview_cannot_cross_recreated_epoch(delivered):
    c,page=delivered,delivered.page
    pending=[]
    def hold_file(route):
        pending.append((route,route.fetch()))
    page.route('**/artifacts/write/0',hold_file)
    page.locator('[data-preview="write"]').click()
    deadline=time.monotonic()+5
    while not pending and time.monotonic()<deadline:page.wait_for_timeout(20)
    assert pending
    with c.bench.store.transaction() as db:
        meta=c.bench.store.conversation_meta(c.cid,db=db)
        c.bench.store.delete_conversation(db,c.cid)
        c.bench.store.put(db,'conversation',{**meta,'turns':[{'id':'new-epoch',
            'text':'新实例无旧产物','reply':'新实例','stage':'replied','attachments':[],'created':1}]})
    page.evaluate('refresh()')
    page.locator('#history-status').filter(has_text='历史游标已失效').wait_for()
    page.locator('#history-reload').click()
    page.locator('[data-message="user-new-epoch"]').wait_for()
    pending[0][0].fulfill(response=pending[0][1])
    page.wait_for_timeout(100)
    assert page.locator('#preview-dialog').is_hidden()
    assert 'standalone agent verified' not in page.locator('#preview-content').inner_text()
    assert c.tool.calls==1
