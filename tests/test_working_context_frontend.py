"""真实浏览器校验工作预算与模型容量分开展示；合成快照，不连接运行服务。"""
from pathlib import Path
import os
import re

import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_unknown_provider_window_displays_working_budget_without_saving_or_network(tmp_path):
    pw=pytest.importorskip('playwright.sync_api')
    errors=[]
    with pw.sync_playwright() as p:
        browser=p.chromium.launch(headless=True);page=browser.new_page(viewport={'width':1200,'height':900})
        page.on('pageerror',lambda e:errors.append(str(e)))
        html=(ROOT/'frontend/angelos/index.html').read_text()
        page.set_content(re.sub(r'<script\b[^>]*>.*?</script>|<link\b[^>]*>', '', html, flags=re.S))
        page.add_style_tag(content=(ROOT/'frontend/angelos/app.css').read_text())
        page.add_script_tag(content=(ROOT/'frontend/angelos/context.js').read_text())
        page.evaluate('''() => {
            window.apiCalls=[];
            window.fixtureState={model:{catalog:{selected:{providerId:'fixture',modelId:'synthetic'},
                contextLimits:{window_tokens:0,source:'unknown'}},saving:false}};
            window.fixtureTurn={context_usage:{window_tokens:0,capacity_source:'unknown',
                estimated_tokens:24000,working_input_limit:96000,automatic_compaction:true}};
            for(const [id,value] of [['settings-provider','fixture'],['settings-model','synthetic']])
                document.getElementById(id).innerHTML=`<option value="${value}">${value}</option>`;
            window.AngelosContext.create({state:fixtureState,$:id=>document.getElementById(id),errors:{},
                lastTurn:()=>fixtureTurn,modelProvider:()=>({models:[{id:'synthetic'}]}),
                api:async(...a)=>{apiCalls.push(a);throw Error('unexpected_network')}});
            document.getElementById('settings-dialog').showModal();
            document.getElementById('settings-provider').dispatchEvent(new Event('change'));
        }''')
        assert '96,000' in page.locator('#context-capacity-status').inner_text()
        assert '模型窗口未知' in page.locator('#context-capacity-status').inner_text()
        assert '自动整理已启用' in page.locator('#context-capacity-status').inner_text()
        assert page.locator('#model-context-window').input_value()==''
        assert '按工作预算整理' in page.locator('#model-context-source').inner_text()
        assert page.evaluate('apiCalls.length')==0
        page.evaluate("""() => {
            Object.assign(fixtureTurn.context_usage, {window_tokens:500000, capacity_source:'angelos_override',
                working_input_limit:485000, working_trigger_tokens:436500, decision_predicted_tokens:440000,
                compaction_trigger:'automatic', compaction_decision:'new_summary', summary_retry_count:1});
            document.getElementById('settings-provider').dispatchEvent(new Event('change'));
        }""")
        text = page.locator('#context-capacity-status').inner_text()
        assert all(part in text for part in ('手动确认', '440,000', '436,500', '自动触线', '已生成新摘要', '重试 1 次'))
        page.evaluate("""() => {
            Object.assign(fixtureTurn.context_usage, {compaction_decision:'reuse',
                request_status:'growth_forecast_deferred', summary_retry_count:0});
            document.getElementById('settings-provider').dispatchEvent(new Event('change'));
        }""")
        assert '仅增长预测触线，本轮延后整理' in page.locator('#context-capacity-status').inner_text()
        page.evaluate("""() => {
            fixtureTurn.context_usage.request_status = 'summary_transport_deferred';
            document.getElementById('settings-provider').dispatchEvent(new Event('change'));
        }""")
        assert '沿用上一份摘要继续' in page.locator('#context-capacity-status').inner_text()
        # 新版前端兼容旧后端快照，不凭默认96k伪造已有运行预算。
        page.evaluate('''() => {
            fixtureTurn.context_usage={window_tokens:0,automatic_compaction:false};
            document.getElementById('settings-provider').dispatchEvent(new Event('change'));
        }''')
        assert '96,000' not in page.locator('#context-capacity-status').inner_text()
        assert '尚无本轮工作预算记录' in page.locator('#model-context-source').inner_text()
        folder=Path(os.environ.get('CONTEXT_SCREENSHOT_DIR',str(tmp_path)));folder.mkdir(parents=True,exist_ok=True)
        page.screenshot(path=str(folder/'context-wide.png'));page.set_viewport_size({'width':390,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth<=window.innerWidth')
        page.screenshot(path=str(folder/'context-narrow.png'))
        assert not errors and page.evaluate('apiCalls.length')==0
        browser.close()
