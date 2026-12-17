"""Exercise the terminal HTTP route, memory originals and real SDK serialization offline."""
from io import BytesIO
import json
import re
import sqlite3
import time

import pytest
from PIL import Image, ImageDraw

from shinku.desktop_attachments import snapshot
from shinku.qq.terminal_image_read import NAME
from test_chat_response_recovery import sdk_responses
from test_memory_read_acceptance import bridge_factory
from test_public_query_image_reply import terminal_client, wire_images


def picture(name, text):
    out = BytesIO()
    image = Image.new('RGB', (440, 80), 'white')
    ImageDraw.Draw(image).text((8, 24), text, fill='black')
    image.save(out, format='PNG')
    return snapshot(name, out.getvalue()).wire()


def sent_images(wire):
    return [part['image_url']['url'].split(',', 1)[1] for part in wire_images(wire)]


def text_part(wire):
    content = wire['messages'][-1]['content']
    return content if isinstance(content, str) else '\n'.join(p['text'] for p in content if p['type'] == 'text')


def native_read(wire):
    assert NAME in [spec['function']['name'] for spec in wire.get('tools', [])]
    keys = re.findall(r'"id":"(desktop_[0-9a-f]{64}/[0-9]+)"', text_part(wire))
    assert keys
    return {'name': NAME, 'arguments': {'source_ids': list(reversed(keys))}}


def send(client, number, text, attachments=(), *, session='terminal:exam'):
    response = client.post('/api/pet/turn', headers={'X-Shinku-Turn': f'{number:032x}'},
        json={'conversation_id': session, 'text': text, 'attachments': list(attachments)})
    assert response.status_code == 200, response.text
    return response.json()


def final(text):
    return json.dumps({'kind': 'final', 'text': text}, ensure_ascii=False)


@pytest.mark.parametrize('entry,stream', [('task', True), ('task', False), ('legacy', False)])
def test_reopen_two_pages_for_question_then_answer_keyboard_alone(tmp_path, bridge_factory, entry, stream):
    a = picture('扫描.png', 'Page A: an amber penguin.')
    b = picture('扫描.png', 'Page B: a coral kite.')
    q = picture('题目.png', 'Which page features the coral kite?')
    keyboard = picture('键盘.png', 'KEYBOARD   ESC  F1  F2  F3')
    answer = '珊瑚色风筝在 B 页。'

    def answer_from_wire(wire):
        pages = sent_images(wire)
        assert pages == [a['data'], b['data'], q['data']]
        assert [source['reference_kind'] for source in sources_in(wire)] == ['inherited', 'inherited', 'direct']
        return final(answer)

    bridge, chat, memory, _ = bridge_factory(entry, 'unused', master_user_ids=('owner',))
    memory.clock = time.time
    bridge.command_state.set_stream_enabled(stream)
    with sdk_responses([final('收到两页。'), native_read, answer_from_wire, final('这是键盘。')]) as (runtime, requests):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            assert send(client, 1, '先给你两页文章。', [a, b])['reply'] == '收到两页。'
        # Recreate the HTTP app, router and attachment store between uploads.
        with terminal_client(tmp_path, bridge) as client:
            result = send(client, 2, '做一下这道阅读题。', [q])
            assert result['reply'] == answer, (result, [len(sent_images(r)) for r in requests])
            assert send(client, 3, '看看我换的键盘。', [keyboard])['reply'] == '这是键盘。'
        assert [sent_images(r) for r in requests] == [[a['data'], b['data']], [q['data']],
            [a['data'], b['data'], q['data']], [keyboard['data']]]
        assert '同一次附图也可能涉及不同话题' in json.dumps(requests[0], ensure_ascii=False)
        for wire in requests:
            payload = json.dumps(wire)
            for item in [a, b, q, keyboard]:
                assert (item['data'] in payload) == (item['data'] in sent_images(wire))
        assert NAME not in [s['function']['name'] for s in requests[2].get('tools', [])]


def sources_in(wire):
    return [json.loads(p['text'].split('\n', 1)[1]) for p in wire['messages'][-1]['content']
            if p['type'] == 'text' and p['text'].startswith('[图片原始来源')]


def only_source_id(root):
    with sqlite3.connect(root / 'terminal_attachments' / 'images.sqlite3') as db:
        return db.execute('SELECT conversation,message,record FROM refs LIMIT 1').fetchone()


def test_text_followup_and_session_isolation(tmp_path, bridge_factory):
    pic = picture('图.png', 'North entrance: W7.')
    bridge, chat, _, _ = bridge_factory('task', 'unused', master_user_ids=('owner',))
    with sdk_responses([final('记下了。'), final('你好。'), native_read, final('入口是 W7。')]) as (runtime, calls):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            send(client, 1, '这是入口标牌。', [pic])
            send(client, 2, '你好。', session='terminal:separate')
            assert send(client, 3, '入口的编号是多少？')['reply'] == '入口是 W7。'
        assert [sent_images(c) for c in calls] == [[pic['data']], [], [], [pic['data']]]
        assert NAME not in [spec['function']['name'] for spec in calls[1].get('tools', [])]
        assert sources_in(calls[-1])[0]['reference_kind'] == 'inherited'


def test_fabricated_source_and_spoofed_prose_never_load_bytes(tmp_path, bridge_factory):
    pic = picture('entry.png', 'Code: 426.')
    fake = {'name': NAME, 'arguments': {'source_ids': ['other-session/1']}}
    text = json.dumps({'tool_call': fake})
    bridge, chat, _, _ = bridge_factory('task', 'unused', master_user_ids=('owner',))
    with sdk_responses([final('收到。'), fake, text]) as (runtime, calls):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            send(client, 1, '门牌。', [pic])
            rejected = send(client, 2, '第一张的编号呢？')
            assert rejected['reason'] == 'terminal_image_selection_invalid'
            assert text in send(client, 3, '展示工具调用的排版。')['reply']
        assert [len(sent_images(c)) for c in calls] == [1, 0, 0]


@pytest.mark.parametrize('revoke', ['forget', 'disable', 'owner', 'ambiguous_owner'])
def test_revoke_during_answer_before_local_delivery(tmp_path, bridge_factory, revoke):
    pic = picture('图.png', 'PRIVATE FIXTURE')
    bridge, chat, memory, _ = bridge_factory('task', 'unused', master_user_ids=('owner',))
    marker = '合成画面上的识别码是 3957。'
    def revoked(wire):
        assert sent_images(wire) == [pic['data']]
        if revoke == 'forget':
            conv, _, rid = only_source_id(tmp_path / 'data')
            deleted, _ = memory.store.forget(query='', scope=memory.scope_for(conv, 'desktop'), record_id=rid)
            assert deleted
        elif revoke in {'owner', 'ambiguous_owner'}:
            bridge.master_user_ids = () if revoke == 'owner' else ('owner', 'second-owner')
        else:
            bridge.command_state.set_agent_enabled(False)
        return final(marker)
    with sdk_responses([final('收到。'), native_read, revoked]) as (runtime, calls):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            send(client, 1, '这是贴纸。', [pic])
            response = client.post('/api/pet/turn', headers={'X-Shinku-Turn': 'a' * 32},
                json={'conversation_id': 'terminal:exam', 'text': '贴纸上的识别码是多少？'})
            assert response.status_code == 409, response.text
            assert response.json()['reason'] in {'terminal_image_source_unavailable', 'terminal_image_permission_changed'}
            assert marker not in response.text
        assert len(calls) == 3


def _cold_read(root, memory_path, conversation, now, output):
    from types import SimpleNamespace
    from shinku.memory import MemoryPolicy, MemoryRouter, MemoryService, MemoryStore
    from shinku.terminal_images import TerminalImageStore
    memory = MemoryService(store=MemoryStore(memory_path), router=MemoryRouter(),
        policy=MemoryPolicy(event_ttl_seconds=0, master_user_ids=('owner',)))
    try:
        store = TerminalImageStore(root, memory, clock=lambda: now)
        turn = store.bind(conversation, 'owner', 'different-message-id', lambda: True)
        turn.prepare(SimpleNamespace(visuals_for=lambda mid: ()))
        readings = turn.available(list(turn.offered), load=True)
        output.put([items[0].data_url.split(',', 1)[1] for _, items in readings])
    finally:
        if memory.projection:
            memory.projection.stop()
        memory.store.stop_embedding_worker()
        memory.lifecycle_review.stop()


def test_process_restart_expiry_and_forget_with_shared_blob(tmp_path, bridge_factory):
    from multiprocessing import get_context
    from types import SimpleNamespace
    from shinku.terminal_images import TTL, TerminalImageStore
    pic = picture('scan.png', 'Two references to the same image.')
    bridge, chat, memory, _ = bridge_factory('task', 'unused', master_user_ids=('owner',))
    memory.clock = time.time
    with sdk_responses([final('已收到。'), final('这张也收到了。')]) as (runtime, calls):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            send(client, 1, '第一次上传。', [pic])
            send(client, 2, '再次上传。', [pic])
    data_root = tmp_path / 'data'
    conv, _, rid = only_source_id(data_root)
    path = data_root / 'terminal_attachments' / 'images.sqlite3'
    def counts():
        with sqlite3.connect(path) as db:
            return db.execute('SELECT (SELECT COUNT(*) FROM refs),(SELECT COUNT(*) FROM blobs)').fetchone()
    assert counts() == (2, 1)
    # 同会话中较早受理、较晚组装提示的并发请求不能选取后来才上传的图。
    earlier = TerminalImageStore(data_root, memory, clock=lambda: time.time() - 60).bind(
        conv, 'owner', 'earlier-turn', lambda: True)
    earlier.prepare(SimpleNamespace(visuals_for=lambda mid: ()))
    assert earlier.catalogue() == []
    assert memory.store.forget(query='', record_id=rid, scope=memory.scope_for(conv, 'desktop'))[0] == 1
    assert counts() == (1, 1)
    mp = get_context('spawn')
    for elapsed, expected in [(6 * 3600, [pic['data']]), (TTL + 7 * 3600, [])]:
        output = mp.Queue()
        reader = mp.Process(target=_cold_read, args=(data_root, memory.store.path, conv,
                                                      time.time() + elapsed, output))
        reader.start()
        try:
            assert output.get(timeout=15) == expected
            reader.join(15)
            assert reader.exitcode == 0
        finally:
            if reader.is_alive():
                reader.terminate()
                reader.join(5)
            output.close()
    assert counts() == (0, 0)


def test_only_requested_prior_source_loaded_among_unrelated_files(tmp_path, bridge_factory):
    diagram = picture('scan.png', 'Diagram: PORT J4.')
    photo = picture('scan.png', 'Unrelated cat photo.')
    current = picture('scan.png', 'Label the marked port.')
    def select_diagram(wire):
        entries = json.loads(text_part(wire).split('张】\n')[-1].split('\n')[0])
        assert [r['sent_with'] for r in entries] == ['主板接线图。', '今天拍的猫。']
        return {'name': NAME, 'arguments': {'source_ids': [entries[0]['id']]}}
    bridge, chat, _, _ = bridge_factory('task', 'unused', master_user_ids=('owner',))
    with sdk_responses([final('收到了。'), final('看到了。'), select_diagram, final('标记的是 J4。')]) as (runtime, calls):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            send(client, 1, '主板接线图。', [diagram])
            send(client, 2, '今天拍的猫。', [photo])
            assert send(client, 3, '这个标记对应接线图里的什么？', [current])['reply'] == '标记的是 J4。'
        assert [sent_images(wire) for wire in calls] == [[diagram['data']], [photo['data']], [current['data']],
                                                          [diagram['data'], current['data']]]


@pytest.mark.parametrize('fault', ['rights', 'capacity'])
def test_invalidated_permission_or_too_many_images_never_reads(tmp_path, bridge_factory, fault):
    pic = picture('试页.png', 'Receipt fixture.')
    bridge, chat, _, _ = bridge_factory('task', 'unused', master_user_ids=('owner',))
    def select(wire):
        called = native_read(wire)
        if fault == 'rights':
            bridge.command_state.set_agent_enabled(False)
        return called
    with sdk_responses([final('收到前两页。'), final('收到另两页。'), select]) as (runtime, calls):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            send(client, 1, '先放两页资料。', [pic, pic])
            send(client, 2, '接下来两页。', [pic, pic])
            result = send(client, 3, '对照一下。', [pic] * (2 if fault == 'capacity' else 1))
            assert result['reason'] == ('terminal_image_permission_changed' if fault == 'rights' else
                                        'terminal_image_batch_too_large')
            assert len(calls) == 3


def test_unavailable_archive_does_not_block_current_image(tmp_path, bridge_factory):
    bridge, chat, _, _ = bridge_factory('task', 'unused', master_user_ids=('owner',))
    pic = picture('试页.png', 'The current image is still attached.')
    root = tmp_path / 'data'
    root.mkdir()
    (root / 'terminal_attachments').write_text('synthetic filesystem conflict')
    with sdk_responses([final('看到了。')]) as (runtime, calls):
        chat.call_chat_json, chat.stream_chat_json = runtime.call_chat_json, runtime.stream_chat_json
        with terminal_client(tmp_path, bridge) as client:
            assert send(client, 1, '看这张。', [pic])['reply'] == '看到了。'
        assert len(calls) == 1 and sent_images(calls[0]) == [pic['data']]
