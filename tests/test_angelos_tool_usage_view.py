"""实际JS渲染函数：宿主累计数量不能被裁剪回执数或模型文案替代。"""
from pathlib import Path
import subprocess


def test_host_counter_in_rendered_turn(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script = tmp_path/'usage.cjs'
    script.write_text(r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const ctx={window:{}};vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2]+'/frontend/angelos/turn-view.js','utf8'),ctx);
let current;
const state={online:true,current:{id:'synthetic',attachments:[]},preferences:{},workspaces:[]};
const view=ctx.window.AngelosTurnView.create({state,esc:s=>String(s??''),states:{completed:'完成'},time:()=>'',
 active:t=>t.stage==='running',usageDisplay:{turnHTML:()=>''},messageError:s=>s,questionDraft:()=>'',turns:()=>[current]});
function render(budget,events=2){current={id:'t',stage:'finished',text:'synthetic',
 result:{execution_report:{text:'模型称只有8次'},budget,evidence:Array.from({length:events},()=>({})),artifacts:[]}};return view.html()}
assert(render({tools:9,request_max_tools:8}).includes('宿主累计 9 次调用 · 查看 2 条回执 · 本任务上限 8 次（历史记录已超限）'));
assert(render({tools:2050}).includes('宿主累计 2050 次调用 · 查看 2 条回执'));
assert(!render({}).includes('宿主累计'));
assert(render({tools:0,request_max_tools:0},0).includes('宿主累计 0 次调用'));
render({tools:2});current.stage='running';current.view={budget:{tools:7}};
assert(view.html().includes('宿主累计 7 次调用'));
console.log('host total, historical overrun, truncated receipts, unknown count, zero and live budget passed');
''')
    result = subprocess.run(['node', str(script), str(root)], text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
