"""真实工作台、执行循环和文件工具；用可控模型延迟重现插入与工具派发的竞争。"""

import threading
import time

import pytest

from shinku.angelos_cli.client import CLIError
from test_angelos_cli import server_at, session_for, write, FINAL


def eventually(check):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.05)
    assert check()


def test_steering_discards_stale_write_and_replans(tmp_path):
    ready, release = threading.Event(), threading.Event()
    prompts = []

    def responder(**kw):
        prompts.append(kw["user_prompt"])
        if len(prompts) == 1:
            ready.set()
            assert release.wait(10)
            return write(tool)
        return FINAL

    with server_at(tmp_path, responder=responder) as (url, bench, host, tool, runtime):
        s = session_for(url, tmp_path)
        cid = s.new_conversation()
        try:
            value = s.submit(cid, "执行原操作")
            assert ready.wait(5)
            api = f"/conversations/{cid}/inbox"
            data = {
                "mode": "steer",
                "key": "correction",
                "text": "指令二：停止写入并直接回答",
                "attempt": 1,
                "target": value["turn_id"],
            }
            assert s.client.post(api, data)["receipt"]["state"] == "received"
            assert s.client.post(api, data)["receipt"]["state"] == "received"
            release.set()
            eventually(lambda: len(prompts) >= 2)
            assert data["text"] in prompts[1]
            assert not tool.path.exists() and tool.calls == 0
            eventually(lambda: s.client.get(api)["rows"][0]["state"] == "provided")
        finally:
            release.set()


def test_fifo_survives_closed_client_and_failed_parent_pauses(tmp_path):
    first, release = threading.Event(), threading.Event()
    calls = []

    def respond(**kw):
        calls.append(1)
        if len(calls) == 1:
            first.set()
            assert release.wait(10)
        return FINAL

    with server_at(tmp_path, responder=respond) as (url, bench, *_):
        s = session_for(url, tmp_path)
        cid = s.new_conversation()
        v = s.submit(cid, "原任务")
        assert first.wait(5)
        api = f"/conversations/{cid}/inbox"

        def enqueue(key):
            return s.client.post(
                api,
                {"mode": "queue", "key": key, "text": "后续 " + key, "target": v["turn_id"], "attempt": 1},
            )["receipt"]

        try:
            assert enqueue("first")["position"] == 1
            assert enqueue("second")["position"] == 2
            assert enqueue("first")["state"] == "queued"
            assert enqueue("remove")["position"] == 3
            s.client.post(api, {"mode": "withdraw", "key": "remove"})
            assert calls == [1]
        finally:
            release.set()
        # 无客户端轮询或刷新；由宿主监视器独立处理，轮次 id 复用入箱键。
        eventually(lambda: len(calls) == 3)
        assert [t["id"] for t in bench.store.read("conversation", cid)["turns"]] == [
            v["turn_id"],
            "first",
            "second",
        ]


def test_cancel_pauses_fifo_until_explicit_release(tmp_path):
    started, release = threading.Event(), threading.Event()
    calls = []

    def responder(**kw):
        calls.append(1)
        if len(calls) == 1:
            started.set()
            assert release.wait(10)
        return FINAL

    with server_at(tmp_path, responder=responder) as (url, bench, *_):
        s = session_for(url, tmp_path)
        cid = s.new_conversation()
        value = s.submit(cid, "运行中的任务")
        assert started.wait(5)
        api = f"/conversations/{cid}/inbox"
        s.client.post(
            api,
            {"mode": "queue", "target": value["turn_id"], "attempt": 1, "key": "next", "text": "之后的任务"},
        )
        try:
            s.control(s.observe(cid, value["turn_id"]), "cancel")
        finally:
            release.set()
        eventually(lambda: s.client.get(api)["rows"][0]["state"] == "paused")
        assert len(calls) == 1
        s.client.post(api, {"mode": "release", "key": "next"})
        eventually(lambda: len(calls) == 2)


def test_live_prompt_steers_and_switches_with_draft(tmp_path):
    from test_angelos_cli_terminal import terminal

    started, release = threading.Event(), threading.Event()
    prompts = []

    def responder(**kw):
        prompts.append(kw["user_prompt"])
        if len(prompts) == 1:
            started.set()
            assert release.wait(20)
            return write(tool)
        return FINAL

    with server_at(tmp_path, responder=responder) as (url, bench, host, tool, runtime):
        s = session_for(url, tmp_path)
        other = s.new_conversation()
        cid = s.new_conversation()
        try:
            with terminal(url, tmp_path, "attach", cid, plain_input=False) as (proc, send, until):
                until("你>")
                send("原任务\r")
                assert started.wait(5)
                until("排队")
                send("请直接回答\x13")
                until("宿主已收到")
                send("/attach " + other + "\r")
                until("发送")  # 切到空闲会话后的底栏。
                send("保留光标\x1b[D\x0f")
                until("Enter 新建")
                send("\n")
                until("你>")
                send("/attach " + other + "\r")
                until("保留光标")
                send("中\r")
                eventually(
                    lambda: any(
                        t["text"] == "保留光中标" for t in bench.store.read("conversation", other)["turns"]
                    )
                )
                release.set()
                eventually(lambda: any("请直接回答" in p for p in prompts[1:]))
                assert not tool.path.exists()
                send("/quit\r")
                assert proc.wait(5) == 0
        finally:
            release.set()


def test_native_steer_closes_unexecuted_call_and_updates_requirements(tmp_path):
    import json
    from test_agent_conversation_loop import native_sdk
    from test_angelos_workspace_tools import workbench, conversation, send, wait

    ready, release = threading.Event(), threading.Event()

    def respond(payload, count):
        if count == 1:
            ready.set()
            assert release.wait(12)
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "old_read",
                        "type": "function",
                        "function": {"name": "workspace_read_lines", "arguments": '{"path":"old.py"}'},
                    }
                ],
            }, "tool_calls"
        return {"role": "assistant", "content": "已按最新要求交付。"}, "stop"

    with native_sdk(respond) as (runtime, payloads):
        root = tmp_path / "work"
        root.mkdir()
        with workbench(tmp_path, None, level="aleph", runtime=runtime) as (http, service, *_):
            cid = conversation(http, root)
            send(http, cid)
            assert ready.wait(5)
            api = f"/angelos/api/conversations/{cid}/inbox"
            try:
                result = http.post(
                    api,
                    json={
                        "mode": "steer",
                        "key": "updated",
                        "text": "新要求：只给答复",
                        "target": "turn",
                        "attempt": 1,
                    },
                ).json()
                assert result["ok"], result
            finally:
                release.set()
            wait(http, cid)
            assert len(payloads) >= 2
            messages = payloads[1]["messages"]
            assert any(
                m.get("role") == "tool" and m.get("tool_call_id") == "old_read" and "未派发" in m["content"]
                for m in messages
            )
            assert "新要求：只给答复" in json.dumps(messages, ensure_ascii=False)
            assert http.get(api).json()["rows"][0]["state"] == "provided"


def test_steer_after_planner_and_before_actual_dispatch(tmp_path, monkeypatch):
    from shinku.tools import execution

    before_dispatch, release = threading.Event(), threading.Event()
    original = execution.validate_invocation

    def validate(invocation, *args, **kwargs):
        result = original(invocation, *args, **kwargs)
        if invocation.name == tool.tool_type and result.ok:
            before_dispatch.set()
            assert release.wait(10)
        return result

    with server_at(tmp_path, decisions=lambda file_tool: [write(file_tool), FINAL]) as (
        url,
        bench,
        host,
        tool,
        runtime,
    ):
        monkeypatch.setattr(execution, "validate_invocation", validate)
        s = session_for(url, tmp_path)
        cid = s.new_conversation()
        v = s.submit(cid, "创建文件")
        try:
            assert before_dispatch.wait(5)
            result = s.client.post(
                f"/conversations/{cid}/inbox",
                {
                    "mode": "steer",
                    "key": "stop-write",
                    "text": "现在不要写。",
                    "target": v["turn_id"],
                    "attempt": 1,
                },
            )
            assert result["receipt"]["state"] == "received"
        finally:
            release.set()
        eventually(lambda: len(runtime.calls) >= 2)
        assert not tool.path.exists() and tool.calls == 0


def test_queue_reconcile_after_send_before_receipt_and_duplicate(tmp_path):
    from shinku.angelos.input_inbox import InputInbox

    with server_at(tmp_path, decisions=[FINAL, FINAL]) as (url, bench, host, tool, runtime):
        s = session_for(url, tmp_path)
        cid = s.new_conversation()
        v = s.submit(cid, "父任务")
        eventually(lambda: not s.observe(cid, v["turn_id"])["active"])
        api = f"/conversations/{cid}/inbox"
        msg = {"mode": "queue", "key": "stable", "text": "一次", "target": v["turn_id"], "attempt": 1}
        with bench.lock:
            sdata = bench.inbox.change(bench, cid, msg)
            assert sdata["state"] == "queued"
            bench.send(cid, {"request_key": "stable", "text": "一次"}, from_queue=True)
            # 模拟在轮次提交和队列状态更新之间重启，用新实例从同一数据库接管。
            InputInbox(bench.store).tick(bench)
        eventually(lambda: len(runtime.calls) == 2)
        assert s.client.post(api, msg)["receipt"]["state"] == "sent"
        with pytest.raises(CLIError, match="idempotency_key_conflict"):
            s.client.post(api, {**msg, "text": "不同正文"})
        with pytest.raises(CLIError, match="steer_target_finished"):
            s.client.post(api, {**msg, "mode": "steer", "key": "late"})
        assert [r["id"] for r in bench.store.read("conversation", cid)["turns"]].count("stable") == 1


@pytest.mark.parametrize("approve", [True, False])
def test_steer_while_waiting_for_approval_suppresses_old_write(tmp_path, approve):
    with server_at(tmp_path, decisions=lambda tool: [write(tool), FINAL], level="waw") as (
        url,
        bench,
        host,
        tool,
        runtime,
    ):
        s = session_for(url, tmp_path)
        cid = s.new_conversation()
        value = s.submit(cid, "写一个示例文件")
        tid = value["turn_id"]
        eventually(lambda: s.approvals(s.observe(cid, tid)))
        active = s.observe(cid, tid)
        (old_approval,) = s.approvals(active)
        api = f"/conversations/{cid}/inbox"
        s.client.post(
            api,
            {
                "mode": "steer",
                "key": "stop-write",
                "text": "现在只需回答",
                "attempt": active["attempt"],
                "target": tid,
            },
        )
        if approve:
            try:
                s.approve(active, old_approval, "approve")
            except CLIError as exc:
                # 宿主可能已经撤销被替代的批准。
                assert exc.code == "approval_expired"
        eventually(lambda: not s.observe(cid, tid)["active"])
        assert len(runtime.calls) == 2
        assert not tool.calls and not tool.path.exists()
        assert s.client.get(api)["rows"][0]["state"] == "provided"


def test_receipts_leave_prompt_and_midline_cursor_in_place(tmp_path):
    """真实 PTY 连续输出回执；草稿只绘制一次，插入点不随上方记录移动。"""
    from test_angelos_cli_terminal import terminal

    started, release = threading.Event(), threading.Event()

    def responder(**kw):
        started.set()
        assert release.wait(25)
        return FINAL

    with server_at(tmp_path, responder=responder) as (url, bench, *_):
        s = session_for(url, tmp_path)
        cid = s.new_conversation()
        task = s.submit(cid, "观察中的任务")
        assert started.wait(5)
        api = f"/conversations/{cid}/inbox"
        try:
            with terminal(url, tmp_path, "attach", cid, plain_input=False) as (process, send, until):
                until("你>")
                send("alphaZ\x1b[D")
                until("alphaZ")
                trace = ""
                for index in range(3):
                    marker = f"receipt-end-{index}"
                    s.client.post(api, {"mode": "queue", "key": f"test-{index}", "target": task["turn_id"],
                                        "attempt": 1, "text": marker})
                    trace += until(marker)
                assert all(token not in trace for token in ("你>", "alphaZ", "\x1b[2J", "\x1b[?1049l"))
                send("中\r")
                eventually(lambda: any(r["text"] == "alpha中Z" for r in bench.inbox.rows(cid)))
                send("/quit\r")
                assert process.wait(5) == 0
        finally:
            release.set()


def test_slow_query_allows_cancel_and_switch_before_reply(tmp_path, monkeypatch):
    """扣住 /usage 的 HTTP 回包，直到停止请求已到宿主、前端已进入另一会话。"""
    from test_angelos_cli_terminal import terminal

    release = threading.Event()
    entered = threading.Event()
    canceled = threading.Event()
    model_done = threading.Event()

    def responder(**kw):
        model_done.wait(20)
        return FINAL

    with server_at(tmp_path, responder=responder) as (url, bench, *_):
        session = session_for(url, tmp_path)
        other = session.new_conversation()
        cid = session.new_conversation()
        task = session.submit(cid, "慢查询验收")
        original_control = bench.control

        def control(conversation, turn, action, data):
            if (conversation, turn, action) == (cid, task["turn_id"], "cancel"):
                canceled.set()
            return original_control(conversation, turn, action, data)

        def usage(*args, **kwargs):
            entered.set()
            assert release.wait(12)
            return {"fixture": "ORIGIN_ONLY_RECEIPT"}

        monkeypatch.setattr(bench, "control", control)
        monkeypatch.setattr(bench.host, "read_usage", usage)
        try:
            with terminal(url, tmp_path, "attach", cid, plain_input=False) as (proc, send, until):
                until("你>")
                send("/usage\r")
                assert entered.wait(3)
                send("DRAFTZ\x1b[D\x0f")
                until("Enter 新建")
                send("\x04")  # 取消选择，先回到 A，草稿与插入点仍在。
                until("DRAFTZ")
                send("中")
                until("中Z")
                send("\x03/cancel\r")
                assert canceled.wait(3), "慢查询占住了停止入口"
                send("/attach " + other + "\r")
                until("Alt+Enter")
                release.set()
                send("/help\r")
                assert "ORIGIN_ONLY_RECEIPT" not in until("刷新；/model")
                send("/attach " + cid + "\r")
                back = until("排队")
                if "ORIGIN_ONLY_RECEIPT" not in back:
                    send("\x1b[5~")  # 重新接回的任务快照可能把上一条回执推到前一屏。
                    until("ORIGIN_ONLY_RECEIPT")
                send("/quit\r")
                assert proc.wait(5) == 0
        finally:
            release.set()
            model_done.set()


def test_late_attach_cannot_replace_last_selection(tmp_path, monkeypatch):
    """先选 B 再选 C；B 最后才返回，之后的正文仍交给 C。"""
    from test_angelos_cli_terminal import terminal

    waiting, release = threading.Event(), threading.Event()
    finished = threading.Event()
    with server_at(tmp_path, decisions=[{**FINAL, "text": "DESTINATION_READY"}, FINAL, FINAL]) as (url, bench, *_):
        session = session_for(url, tmp_path)
        first, slow, last = [session.new_conversation() for _ in range(3)]
        seed = session.submit(last, '导航目的地')
        session.watch(last, seed['turn_id'], timeout=4, interval=.02)
        read_page = bench.store.turns_page

        def delayed(cid, **options):
            if cid == slow:
                waiting.set()
                assert release.wait(10)
            result = read_page(cid, **options)
            if cid == slow:
                finished.set()
            return result

        monkeypatch.setattr(bench.store, 'turns_page', delayed)
        try:
            with terminal(url, tmp_path, 'attach', first, plain_input=False) as (process, send, until):
                until('你>')
                send('/attach ' + slow + '\r')
                assert waiting.wait(3)
                send('/attach ' + last + '\r')
                # 用本轮提交的实际归属确认已切到 C，避免以输入回显当导航回执。
                until('DESTINATION_READY')
                send('第一项导航验收\r')
                eventually(lambda: len(bench.store.read('conversation', last)['turns']) >= 2)
                release.set()
                assert finished.wait(3)
                until(FINAL['text'])
                send('第二项导航验收\r')
                eventually(lambda: len(bench.store.read('conversation', last)['turns']) == 3)
                assert not bench.store.read('conversation', slow)['turns']
                send('/quit\r')
                assert process.wait(5) == 0
        finally:
            release.set()


def test_pending_first_submission_preserves_enter_order(tmp_path, monkeypatch):
    from test_angelos_cli_terminal import terminal
    entered, release = threading.Event(), threading.Event()
    model_done = threading.Event()

    def responder(**kwargs):
        model_done.wait(15)
        return FINAL

    with server_at(tmp_path, responder=responder) as (url, bench, *_):
        session = session_for(url, tmp_path)
        cid = session.new_conversation()
        original = bench.send

        def delayed(cid, data, **kwargs):
            if data['text'] == 'FIRST_SUBMIT':
                entered.set()
                assert release.wait(8)
            return original(cid, data, **kwargs)

        monkeypatch.setattr(bench, 'send', delayed)
        try:
            with terminal(url, tmp_path, 'attach', cid, plain_input=False) as (proc, send, until):
                until('你>')
                send('FIRST_SUBMIT\r')
                assert entered.wait(3)
                send('AFTER_FIRST\rTHIRD_INPUT\r')
                # 宿主还没给首条定位，界面已接受后两条输入。
                until('THIRD_INPUT')
                release.set()
                eventually(lambda: len(bench.inbox.rows(cid)) == 2)
                rows = bench.inbox.rows(cid)
                assert [r['text'] for r in rows] == ['AFTER_FIRST', 'THIRD_INPUT']
                assert rows[0]['target'] == rows[1]['target'] == bench.store.read('conversation', cid)['turns'][0]['id']
                send('/quit\r')
                assert proc.wait(5) == 0
        finally:
            release.set()
            model_done.set()


def test_unknown_first_submission_returns_followup_as_draft(tmp_path, monkeypatch):
    """首条提交结果未知时，读状态、继续使用终端都不能隐式发送后续正文。"""
    from test_angelos_cli_terminal import terminal
    started, release = threading.Event(), threading.Event()
    with server_at(tmp_path) as (url, bench, *_):
        cid = session_for(url, tmp_path).new_conversation()
        calls = []
        send_original = bench.send

        def send_or_fail(cid, data, **kwargs):
            calls.append(data['text'])
            if len(calls) == 1:
                started.set()
                assert release.wait(8)
                raise RuntimeError('synthetic unknown submission')
            return send_original(cid, data, **kwargs)

        monkeypatch.setattr(bench, 'send', send_or_fail)
        try:
            with terminal(url, tmp_path, 'attach', cid, plain_input=False) as (proc, send, until):
                until('你>')
                send('INITIAL_WRITE\r')
                assert started.wait(3)
                send('REVIEW_DRAFT\r')
                until('本终端等待')
                release.set()
                until('后续输入已转为草稿')
                until('REVIEW_DRAFT')
                assert calls == ['INITIAL_WRITE']
                send('\r')  # 用户检查草稿后主动发送。
                until(FINAL['text'])
                assert calls == ['INITIAL_WRITE', 'REVIEW_DRAFT']
                send('/quit\r')
                assert proc.wait(5) == 0
        finally:
            release.set()
