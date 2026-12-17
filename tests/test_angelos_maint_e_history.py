"""独立 history.js 原语的真实 Node 行为；不依赖尚未接线的页面或 A2 实现。"""
from pathlib import Path
import shutil
import subprocess

import pytest


NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(NODE is None, reason='Node is required for frontend behavior tests')
SOURCE = Path(__file__).resolve().parents[1] / 'frontend' / 'angelos' / 'history.js'

HELPERS = r"""
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const scope = {};
vm.runInNewContext(fs.readFileSync(process.argv[2], 'utf8'), scope, {timeout: 2000});
const H = scope.AngelosHistory;
const plain = value => JSON.parse(JSON.stringify(value));
const eq = (actual, expected) => assert.deepEqual(plain(actual), expected);
const row = (id, position, revision, text=id, taskRevision=revision) => ({turn_id:id, position, revision,
  turn:{id,text,task_id:'task:'+id,presentation:{task_id:'task:'+id,attempt:1,revision:taskRevision}}});
const page = (overrides={}) => ({schema_version:1,conversation_id:'c',epoch:'e1',revision:10,
  observed_revision:10,upper_position:5,conversation:{id:'c',title:'title 10',draft:'server draft'},
  summary:{id:'c',turnCount:100,activity:{stage:'executing'},waiting:[{id:'q',turnId:'off-page'}],
    latestTurn:{turnId:'off-page'},activeTurn:{turnId:'off-page'},unknown:{preserved:true}},
  items:[row('a',5,10)],next_cursor:'p2',sync_cursor:'s10',...overrides});
const delta = (overrides={}) => ({schema_version:1,conversation_id:'c',epoch:'e1',revision:20,
  observed_revision:20,conversation:{id:'c',title:'title 20',draft:'old server draft'},
  summary:{id:'c',turnCount:100,activity:null,waiting:[]},items:[],next_cursor:null,sync_cursor:'s20',...overrides});
const upsert = (id, position, revision, changed=revision, text=id) =>
  ({...row(id,position,revision,text),operation:'upsert',changed_revision:changed});
const gone = (id, revision, changed=revision) =>
  ({turn_id:id,position:null,revision,turn:null,operation:'delete',changed_revision:changed});
function start(cache=H.create({cid:'c'}), value=page()) {
  assert.equal(H.applyPage(cache,H.request(cache,'page'),value).accepted,true); return cache;
}
const data = cache => plain({epoch:cache.epoch,rows:[...cache.records],conversation:cache.conversation,
  summary:cache.summary,metadataRevision:cache.metadataRevision,page:cache.page,sync:cache.sync,changes:cache.changes});
function freeze(value) { if(value&&typeof value==='object'){Object.values(value).forEach(freeze);Object.freeze(value);}return value; }
"""


def run_node(tmp_path, body):
    script = tmp_path / 'history-behavior.cjs'
    script.write_text(HELPERS + '\n' + body)
    result = subprocess.run([NODE, '--unhandled-rejections=strict', str(script), str(SOURCE)],
                            text=True, capture_output=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_external_cache_ownership_and_opaque_complete_summary(tmp_path):
    run_node(tmp_path, r"""
eq(Object.keys(scope),['AngelosHistory']); // 空 vm 没有 DOM/fetch/storage，也能加载。
const outside={draft:'local draft',pending:[{id:'attachment'}],request:{key:'retry'},model:{revision:8}};
const saved=JSON.stringify(outside), pending=outside.pending;
outside.history=H.create({cid:'c',query:'ß %_',order:'desc'});
const cache=outside.history, original=freeze(page({items:[row('z',5,10),row('a',1,2)]}));
const token=H.request(cache,'page');
assert.equal(Object.isFrozen(token),true);assert.equal(token.query,'ß %_');
assert.equal(H.applyPage(cache,token,original).accepted,true);
eq(H.items(cache).map(r=>r.turn_id),['a','z']);
assert.equal(cache.summary,original.summary);assert.equal(cache.summary.turnCount,100);
assert.equal(cache.summary.activeTurn.turnId,'off-page');assert.equal(cache.summary.unknown.preserved,true);
assert.equal(cache.conversation.draft,'server draft');assert.equal(outside.draft,'local draft');
const generation=cache.generation;H.reset(cache,{query:'different'});
assert.equal(cache.generation,generation+1);assert.equal(cache.cid,'c');assert.equal(cache.query,'different');
assert.equal(H.items(cache).length,0);assert.equal(cache.summary,null);assert.equal(outside.pending,pending);
delete outside.history;assert.equal(JSON.stringify(outside),saved);
""")


def test_pages_keep_original_window_and_sync_while_changes_advance(tmp_path):
    run_node(tmp_path, r"""
const cache=start(), oldPage=H.request(cache,'page'), change=H.request(cache,'changes');
assert.equal(change.since,'s10');assert.equal(change.cursor,'');
H.applyChanges(cache,change,delta({revision:11,observed_revision:11,sync_cursor:'s11',items:[upsert('new',6,11)]}));
H.applyPage(cache,oldPage,page({items:[row('older',4,9)],next_cursor:'p3'}));
assert.equal(cache.sync.cursor,'s11');assert.equal(cache.page.initialSync,'s10');
const finalPage=H.request(cache,'page');assert.equal(finalPage.cursor,'p3');
H.applyPage(cache,finalPage,page({observed_revision:13,items:[row('oldest',1,12)],next_cursor:null}));
eq(H.items(cache).map(r=>r.turn_id),['oldest','older','a','new']);
eq(cache.sync,{revision:11,cursor:'s11'});
eq(cache.page,{revision:10,upperPosition:5,initialSync:'s10',nextCursor:null});
assert.equal(H.request(cache,'page'),null);assert.equal(H.request(cache,'changes').since,'s11');
""")


def test_late_page_cannot_replace_newer_body_or_metadata(tmp_path):
    run_node(tmp_path, r"""
const cache=start(), oldPage=H.request(cache,'page');
H.applyChanges(cache,H.request(cache,'changes'),delta({observed_revision:30,
  conversation:{id:'c',title:'new title',modelSettings:{modelId:'new-model'}},
  summary:{id:'c',turnCount:200,activity:{stage:'executing'},waiting:[]},
  items:[upsert('a',5,30,20,'newest body')]}));
const saved=cache.records.get('a'), metadata=cache.conversation, summary=cache.summary;
const result=H.applyPage(cache,oldPage,page({observed_revision:12,items:[row('a',5,12,'late old body')],next_cursor:null}));
assert.equal(result.accepted,true);eq(result.changed,[]);assert.equal(result.metadataChanged,false);
assert.equal(cache.records.get('a'),saved);assert.equal(cache.conversation,metadata);assert.equal(cache.summary,summary);
assert.equal(saved.turn.text,'newest body');assert.equal(cache.summary.turnCount,200);
assert.equal(cache.metadataRevision,30);assert.equal(cache.sync.revision,20);
""")


def test_equal_row_revision_keeps_existing_task_projection_and_object(tmp_path):
    run_node(tmp_path, r"""
const cache=start(undefined,page({items:[row('a',5,10,'body',100)]}));
const saved=cache.records.get('a'), summary=cache.summary;
const result=H.applyPage(cache,H.request(cache,'page'),page({items:[row('a',5,10,'body',3)],next_cursor:null}));
eq(result.changed,[]);assert.equal(cache.records.get('a'),saved);assert.equal(cache.summary,summary);
assert.equal(saved.turn.presentation.revision,100);assert.equal(saved.revision,10);
// 只存原文版本；更高 row 内的 task revision 不被本模块伪造或抬高。
const liveTask={task_id:'task:a',attempt:2,revision:200};
H.applyChanges(cache,H.request(cache,'changes'),delta({items:[upsert('a',5,20)]}));
assert.equal(cache.records.get('a').turn.presentation.revision,20);
assert.equal(liveTask.revision,200);assert.equal(liveTask.attempt,2);
""")


def test_query_tombstone_blocks_old_and_equal_pages_and_allows_new_match(tmp_path):
    run_node(tmp_path, r"""
const cache=start(H.create({cid:'c',query:'match'}));
const outside={notices:['notice'],attachments:['file'],currentConversation:'c'};
const before=JSON.stringify(outside), oldPage=H.request(cache,'page');
const removed=H.applyChanges(cache,H.request(cache,'changes'),delta({items:[gone('a',20)]}));
eq(removed.removedFromQuery,['a']);assert.equal(H.items(cache).length,0);
H.applyPage(cache,oldPage,page({observed_revision:20,items:[row('a',5,19)],next_cursor:'p3'}));
H.applyPage(cache,H.request(cache,'page'),page({observed_revision:21,items:[row('a',5,20)],next_cursor:null}));
assert.equal(H.items(cache).length,0);assert.equal(cache.records.get('a').deleted,true);
H.applyChanges(cache,H.request(cache,'changes'),delta({revision:22,observed_revision:22,sync_cursor:'s22',items:[upsert('a',5,22)]}));
assert.equal(H.items(cache)[0].turn_id,'a');assert.equal(JSON.stringify(outside),before);
""")


def test_equal_revision_delete_wins_without_changing_other_query(tmp_path):
    run_node(tmp_path, r"""
const filtered=start(H.create({cid:'c',query:'match'}),page({observed_revision:20,items:[row('a',5,20)]}));
const all=start(H.create({cid:'c'}),page({observed_revision:20,items:[row('a',5,20)]}));
H.applyChanges(filtered,H.request(filtered,'changes'),delta({items:[gone('a',20)]}));
assert.equal(H.items(filtered).length,0);assert.equal(H.items(all).length,1);
assert.equal(filtered.records.get('a').revision,20);
""")


def test_fixed_incremental_upper_bound_commits_only_after_all_batches(tmp_path):
    run_node(tmp_path, r"""
const cache=start();
const first=H.applyChanges(cache,H.request(cache,'changes'),delta({observed_revision:25,next_cursor:'d2',
  items:[upsert('a',5,25,18,'current after U')]}));
assert.equal(first.complete,false);eq(cache.sync,{revision:10,cursor:'s10'});
assert.equal(cache.records.get('a').revision,25);
const second=H.request(cache,'changes');assert.equal(second.cursor,'d2');assert.equal(second.since,'s10');
H.applyChanges(cache,second,delta({observed_revision:27,items:[upsert('b',6,27,19)]}));
eq(cache.sync,{revision:20,cursor:'s20'});assert.equal(cache.changes,null);
const previous=cache.records.get('a'), third=H.request(cache,'changes');assert.equal(third.since,'s20');
const repeat=H.applyChanges(cache,third,delta({revision:30,observed_revision:30,sync_cursor:'s30',items:[upsert('a',5,25,22)]}));
eq(repeat.changed,[]);assert.equal(cache.records.get('a'),previous);assert.equal(cache.sync.revision,30);
eq(H.items(cache).map(r=>r.turn_id),['a','b']);
""")


@pytest.mark.parametrize('change', ["{revision:21}", "{sync_cursor:'different-sync'}"])
def test_incremental_batch_cannot_move_its_terminal_bound(tmp_path, change):
    run_node(tmp_path, r"""
const cache=start();
H.applyChanges(cache,H.request(cache,'changes'),delta({next_cursor:'d2',items:[upsert('b',6,18)]}));
const before=data(cache), token=H.request(cache,'changes');
const result=H.applyChanges(cache,token,delta({observed_revision:30,items:[upsert('c',7,19)],...CHANGE}));
assert.equal(result.accepted,false);assert.equal(cache.status,'reload_required');eq(data(cache),before);
assert.equal(H.request(cache,'changes'),null);assert.equal(cache.sync.cursor,'s10');
""".replace('CHANGE', change))


def test_partial_batch_retry_keeps_cursor_and_rejects_replaced_request(tmp_path):
    run_node(tmp_path, r"""
const cache=start();
H.applyChanges(cache,H.request(cache,'changes'),delta({next_cursor:'d2',items:[upsert('b',6,18)]}));
const failed=H.request(cache,'changes'), before=data(cache);
H.reject(cache,failed,'network_error');eq(data(cache),before);assert.equal(cache.status,'ready');
const retry=H.request(cache,'changes'), replacement=H.request(cache,'changes');
assert.equal(retry.since,'s10');assert.equal(replacement.cursor,'d2');
const stale=H.applyChanges(cache,retry,delta({items:[upsert('wrong',9,20)]}));
assert.equal(stale.reason,'stale_history_request');eq(data(cache),before);
H.applyChanges(cache,replacement,delta({items:[upsert('b',6,18),upsert('c',7,19)]}));
eq(H.items(cache).map(r=>r.turn_id),['a','b','c']);assert.equal(cache.sync.cursor,'s20');
assert.equal(cache.error,null);assert.equal(H.reject(cache,failed,'turn_cursor_expired').reason,'stale_history_request');
assert.equal(cache.status,'ready');
""")


@pytest.mark.parametrize('binding', [
    "{cid:'other'}", "{query:'other'}", "{order:'asc'}", "{}",
])
def test_generation_binding_discards_late_data_and_late_errors(tmp_path, binding):
    run_node(tmp_path, r"""
const cache=start(), oldPage=H.request(cache,'page'), oldChanges=H.request(cache,'changes');
const generation=cache.generation;H.reset(cache,BINDING);
assert.equal(cache.generation,generation+1);const before=data(cache);
assert.equal(H.applyPage(cache,oldPage,page()).accepted,false);
assert.equal(H.applyChanges(cache,oldChanges,delta()).accepted,false);
assert.equal(H.reject(cache,oldPage,'turn_cursor_expired').reason,'stale_history_request');
eq(data(cache),before);assert.equal(cache.status,'initial');assert.equal(cache.error,null);
const first=H.request(cache,'page');assert.equal(first.cid,cache.cid);assert.equal(first.query,cache.query);
assert.equal(first.order,cache.order);assert.equal(first.cursor,'');assert.equal(first.epoch,null);
const next=page({conversation_id:cache.cid,epoch:'new-epoch',conversation:{id:cache.cid},
  summary:{id:cache.cid,turnCount:0},upper_position:-1,items:[],next_cursor:null});
assert.equal(H.applyPage(cache,first,next).accepted,true);assert.equal(cache.epoch,'new-epoch');
""".replace('BINDING', binding))


@pytest.mark.parametrize('reason,status', [('turn_cursor_expired', 'reload_required'),
                                         ('invalid_turn_cursor', 'reload_required'),
                                         ('record_not_found', 'missing')])
def test_server_cursor_errors_require_explicit_reload_without_erasing_data(tmp_path, reason, status):
    run_node(tmp_path, r"""
const cache=start(), token=H.request(cache,'changes'), before=data(cache);
H.reject(cache,token,'REASON');assert.equal(cache.status,'STATUS');eq(data(cache),before);
assert.equal(cache.error.reason,'REASON');assert.equal(H.request(cache,'page'),null);assert.equal(H.request(cache,'changes'),null);
H.reset(cache);assert.equal(cache.status,'initial');assert.equal(H.items(cache).length,0);
assert.ok(H.request(cache,'page'));assert.equal(H.request(cache,'changes'),null);
""".replace('REASON', reason).replace('STATUS', status))


@pytest.mark.parametrize('mutation', [
    "{schema_version:2}", "{conversation_id:'other'}", "{epoch:'other-epoch'}",
    "{upper_position:6}", "{sync_cursor:'s11'}", "{revision:11,observed_revision:11}",
    "{next_cursor:'p2'}", "{summary:{id:'c',turnCount:-1}}",
    "{observed_revision:9}", "{items:[row('valid',1,9),row('invalid',6,10)]}",
    "{items:[row('valid',1,9),{...row('bad',2,10),turn:{id:'wrong'}}]}",
])
def test_bad_page_is_atomic_and_requires_reload(tmp_path, mutation):
    run_node(tmp_path, r"""
const cache=start(), before=data(cache), token=H.request(cache,'page');
const result=H.applyPage(cache,token,page({items:[row('valid',1,9)],next_cursor:null,...MUTATION}));
assert.equal(result.accepted,false);eq(data(cache),before);assert.equal(cache.status,'reload_required');
assert.equal(cache.records.has('valid'),false);
""".replace('MUTATION', mutation))


@pytest.mark.parametrize('bad_item', [
    "upsert('bad',7,21,21)", "upsert('bad',7,21,10)",
    "upsert('bad',7,18,19)", "{...gone('bad',19),turn:{id:'bad'}}",
    "{...upsert('bad',7,19),revision:'19'}", "{...upsert('bad',7,19),operation:'remove'}",
])
def test_bad_incremental_item_cannot_partially_apply_or_commit_sync(tmp_path, bad_item):
    run_node(tmp_path, r"""
const cache=start(), before=data(cache), token=H.request(cache,'changes');
const result=H.applyChanges(cache,token,delta({observed_revision:25,items:[upsert('valid',6,18),BAD]}));
assert.equal(result.accepted,false);eq(data(cache),before);assert.equal(cache.status,'reload_required');
assert.equal(cache.records.has('valid'),false);assert.equal(cache.sync.cursor,'s10');
""".replace('BAD', bad_item))


def test_empty_window_and_metadata_only_changes_are_not_missing_history(tmp_path):
    run_node(tmp_path, r"""
const cache=H.create({cid:'c'});
assert.equal(H.request(cache,'changes'),null);
start(cache,page({upper_position:-1,items:[],next_cursor:null,summary:{id:'c',turnCount:0}}));
assert.equal(H.items(cache).length,0);assert.equal(H.request(cache,'page'),null);
const result=H.applyChanges(cache,H.request(cache,'changes'),delta({summary:{id:'c',turnCount:0},items:[]}));
assert.equal(result.accepted,true);assert.equal(result.metadataChanged,true);assert.equal(result.complete,true);
assert.equal(cache.conversation.title,'title 20');assert.equal(cache.sync.cursor,'s20');
const same=cache.conversation;
H.applyChanges(cache,H.request(cache,'changes'),delta());assert.equal(cache.conversation,same);
assert.equal(cache.status,'ready');
""")


def test_initial_network_retry_and_malformed_initial_payload(tmp_path):
    run_node(tmp_path, r"""
const cache=H.create({cid:'c'}), first=H.request(cache,'page');
H.reject(cache,first,'request_failed');assert.equal(cache.status,'initial');assert.equal(cache.epoch,null);
const retry=H.request(cache,'page');assert.equal(retry.cursor,'');
assert.equal(H.applyPage(cache,first,page()).accepted,false);
const bad=H.applyPage(cache,retry,page({items:[row('valid',1,1),row('future',2,11)]}));
assert.equal(bad.accepted,false);assert.equal(cache.epoch,null);assert.equal(cache.page,null);
assert.equal(cache.sync,null);assert.equal(cache.records.size,0);assert.equal(cache.status,'reload_required');
H.reset(cache);assert.equal(H.applyPage(cache,H.request(cache,'page'),page()).accepted,true);
const before=data(cache);assert.equal(H.applyChanges(cache,H.request(cache,'page'),delta()).accepted,false);
eq(data(cache),before);
""")
