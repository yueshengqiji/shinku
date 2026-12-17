"""实际前端函数的离线执行：SSE优先、乱序保护、无进度时也显示等待状态。"""
from pathlib import Path
import subprocess


def test_live_progress_selection_and_rendering():
    root = Path(__file__).resolve().parents[1]
    script = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const scope=vm.createContext({window:{}});
vm.runInContext(fs.readFileSync('frontend/angelos/activity.js','utf8'),scope);
const select=scope.window.AngelosActivity.progressFor;
const turn={id:'turn',task_id:'task',stage:'executing',live_progress:{
  taskId:'task',attempt:1,version:2,waitSeconds:0,phase:'model',available:true}};
const live={taskId:'task',attempt:1,version:3,phase:'tool',available:true,
  updates:{rows:[{id:1,text:'发现旧版本未加载，正在检查回滚记录。'}]},text:'正在搜索项目文件。',events:[{state:'ok',text:'读取代码：已取得回执'}],totalEvents:1};
assert.strictEqual(select(turn,{progress:live}),live);
assert.strictEqual(select(turn,{progress:{...live,taskId:'foreign'}}),turn.live_progress);
assert.strictEqual(select(turn,{progress:{...live,attempt:0}}),turn.live_progress);
assert.strictEqual(select(turn,{progress:{...live,version:1}}),turn.live_progress);
assert.strictEqual(select(turn,{progress:{available:false}}),turn.live_progress);
assert.strictEqual(select(turn,{progress:{available:true,phase:'preparing'}}),turn.live_progress);
turn.live_progress.waitSeconds=40;
assert.strictEqual(select(turn,{progress:{...turn.live_progress,waitSeconds:20}}),turn.live_progress);
const app=fs.readFileSync('frontend/angelos/turn-view.js','utf8');
scope.activityDisplay={progress:t=>select(t,{progress:live})};scope.online=true;
scope.active=t=>t.stage==='executing'||t.stage==='preparing';scope.esc=s=>String(s??'');
vm.runInContext(app,scope);
scope.progressHTML=scope.window.AngelosTurnView.create({state:scope,esc:scope.esc,active:scope.active,activityDisplay:{progress:t=>scope.activityDisplay?.progress(t)}}).progressHTML;
assert(scope.progressHTML(turn).includes('正在搜索项目文件'));
assert(scope.progressHTML(turn).includes('读取代码'));
assert(scope.progressHTML(turn).includes('发现旧版本未加载'));
assert(scope.progressHTML({...turn,stage:'finished'}).includes('发现旧版本未加载'));
assert(!scope.progressHTML({...turn,stage:'finished'}).includes('role="status"'));
scope.activityDisplay=undefined;
assert(scope.progressHTML({stage:'preparing'}).includes('正在接收要求'));
assert(scope.progressHTML({stage:'executing'}).includes('正在连接进度记录'));
assert.strictEqual(scope.progressHTML({stage:'finished'}),'');
console.log('SSE progress rendering and stale response checks passed');
'''
    result = subprocess.run(['node', '-e', script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_progress_rendering_omits_step_counts_and_highlights_errors():
    root = Path(__file__).resolve().parents[1]
    script = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const scope=vm.createContext({window:{},document:{hidden:false},state:{preferences:{details:false}}});
const app=fs.readFileSync('frontend/angelos/turn-view.js','utf8');
scope.esc=s=>String(s??'');
scope.active=t=>t.stage==='executing';
scope.states={finished:'已结束',executing:'执行中'};
vm.runInContext(app,scope);
const turnView=scope.window.AngelosTurnView.create({state:scope.state,esc:scope.esc,active:scope.active,states:scope.states});

// 1. 验证 toolHTML 中移除了步数/调用次数（不再显示 宿主累计 X 次调用 或 查看 X 条回执）
const turnWithBudget={
  id:'t1',stage:'finished',result:{budget:{tools:42,request_max_tools:100}},view:{done:[{id:'e1'},{id:'e2'}]}
};
const toolHtml=turnView.toolHTML(turnWithBudget);
assert(toolHtml.includes('查看执行回执 ↗'));
assert(!toolHtml.includes('宿主累计'));
assert(!toolHtml.includes('42 次调用'));
assert(!toolHtml.includes('2 条回执'));

// 2. 验证 progressHTML 中移除了“X 条进展”、“工具执行记录 · X”等步数计数
const turnRunning={
  id:'t2',stage:'executing',
  live_progress:{
    phase:'working',available:true,text:'任务正在运行。',
    updates:{rows:[
      {id:'u1',text:'[patch] 应用文件修改补丁',is_error:false},
      {id:'u2',text:'[error] 报错提示：命令未通过（退出码 1）：pytest',is_error:true},
    ]},
    events:[{state:'ok',text:'应用文件修改：已取得回执'},{state:'error',text:'执行命令：命令已退出，退出码 1'}],
    totalEvents:2
  }
};
const progHtml=turnView.progressHTML(turnRunning);
assert(!progHtml.includes('条进展'));
assert(!progHtml.includes('工具执行记录 · 2'));
assert(progHtml.includes('<summary>工具执行记录</summary>'));
// 报错条目必须高亮包含 task-update-error 类
assert(progHtml.includes('task-update-error'));
assert(progHtml.includes('[error] 报错提示'));

// 3. 验证客户端降噪兜底提取：当 updates 为空时，仅保留主要操作与报错，过滤只读
const turnSilentGemini={
  id:'t3',stage:'executing',
  live_progress:{
    phase:'working',available:true,text:'任务正在运行。',
    updates:{rows:[]},
    events:[
      {state:'ok',text:'读取代码 · a.py：已取得回执'},
      {state:'ok',text:'搜索项目文件：已取得回执'},
      {state:'ok',text:'应用文件修改 · test.py：已取得回执'},
      {state:'error',text:'执行命令：执行报错'}
    ],
    totalEvents:4
  }
};
const silentProgHtml=turnView.progressHTML(turnSilentGemini);
// 验证只读探索不会作为 task-update 过程条目直接输出刷屏
const updateListMatch=silentProgHtml.match(/<ol class="task-update-list">([\s\S]*?)<\/ol>/);
assert(updateListMatch);
const updateListHtml=updateListMatch[1];
assert(!updateListHtml.includes('读取代码 · a.py'));
assert(!updateListHtml.includes('搜索项目文件'));
// 主要操作和报错提示成功提取到过程列表中（纯文本极客标签，无 emoji）
assert(updateListHtml.includes('[patch] 应用文件修改'));
assert(updateListHtml.includes('[error] 报错提示：执行命令'));
assert(updateListHtml.includes('task-update-error'));

console.log('Step counts removed and milestone/error highlighting verified');
'''
    result = subprocess.run(['node', '-e', script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
