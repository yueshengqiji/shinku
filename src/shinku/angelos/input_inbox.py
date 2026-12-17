"""会话输入箱。工作台拥有 FIFO 和提交幂等键；执行循环只消费绑定本次尝试的插入。"""

import hashlib
import sqlite3

BUSY = {"preparing", "submitting", "executing"}


class InputInbox:
    def __init__(self, store):
        self.store = store
        with store.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS angelos_inputs(
                seq INTEGER PRIMARY KEY, cid TEXT NOT NULL, key TEXT NOT NULL, target TEXT NOT NULL,
                attempt INTEGER NOT NULL, mode TEXT NOT NULL, text TEXT NOT NULL, state TEXT NOT NULL,
                after_turn TEXT NOT NULL, workspace TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', UNIQUE(cid,key))""")
            db.execute("CREATE INDEX IF NOT EXISTS angelos_input_state ON angelos_inputs(state,cid,seq)")
            db.execute("""CREATE TABLE IF NOT EXISTS angelos_input_gates(
                cid TEXT, target TEXT, attempt INTEGER, PRIMARY KEY(cid,target,attempt))""")

    def rows(self, cid):
        with self.store.reading() as db:
            self.store.conversation_meta(cid, db=db)
            db.row_factory = sqlite3.Row
            rows = db.execute(
                """SELECT * FROM angelos_inputs WHERE cid=? AND state IN
                ('queued','paused','received') ORDER BY seq""",
                (cid,),
            ).fetchall()
            recent = db.execute(
                """SELECT * FROM angelos_inputs WHERE cid=? AND state NOT IN
                ('queued','paused','received') ORDER BY seq DESC LIMIT 16""",
                (cid,),
            ).fetchall()
            return [dict(r) for r in [*rows, *recent]]

    def receipt(self, cid, key):
        """按会话和原请求键核对单条操作，独立于近期展示窗口。"""
        with self.store.reading() as db:
            self.store.conversation_meta(cid, db=db)
            db.row_factory = sqlite3.Row
            row = db.execute(
                "SELECT key,mode,target,attempt,state,reason,text FROM angelos_inputs WHERE cid=? AND key=?",
                (cid, key),
            ).fetchone()
        if row is None:
            return None
        receipt = dict(row)
        receipt['text_sha256'] = hashlib.sha256(receipt.pop('text').encode()).hexdigest()
        return receipt

    def change(self, bench, cid, data):
        """先按消息键去重，再按绑定轮次查当前状态；丢回包后复投不会创建第二项。"""
        mode, key = data.get("mode"), data.get("key")
        if not isinstance(key, str) or not 1 <= len(key) <= 128 or "/" in key or key in {".", ".."}:
            raise ValueError("invalid_request_key")
        with bench.lock:
            bench._accept_input()
            if mode in ("withdraw", "release"):
                with self.store.transaction() as db:
                    if mode == "withdraw":
                        ok = db.execute(
                            "UPDATE angelos_inputs SET state='withdrawn' WHERE cid=? AND key=? AND state IN ('paused','queued')",
                            (cid, key),
                        )
                    else:
                        ok = db.execute(
                            "UPDATE angelos_inputs SET state='queued', reason='released', workspace=(SELECT workspace_id FROM workbench_conversations WHERE id=angelos_inputs.cid) WHERE cid=? AND key=? AND state='paused'",
                            (cid, key),
                        )
                    if not ok.rowcount:
                        raise ValueError("queue_item_not_pending")
                return {"key": key, "state": "withdrawn" if mode == "withdraw" else "queued"}
            text, target, attempt = data.get("text"), data.get("target"), data.get("attempt")
            if (
                mode not in ("queue", "steer")
                or not isinstance(text, str)
                or not text.strip()
                or len(text) > 12000
                or not isinstance(target, str)
                or type(attempt) is not int
            ):
                raise ValueError("invalid_message")
            with self.store.reading() as db:
                prior = db.execute(
                    "SELECT mode,text,target,attempt,state FROM angelos_inputs WHERE cid=? AND key=?",
                    (cid, key),
                ).fetchone()
            if prior:
                if prior[:4] != (mode, text, target, attempt):
                    raise ValueError("idempotency_key_conflict")
                return {"key": key, "state": prior[4]}
            with self.store.reading() as db:
                workspace = self.store.conversation_meta(cid, db=db)["workspaceId"]
                if db.execute("SELECT 1 FROM workbench_turns WHERE cid=? AND tid=?", (cid, key)).fetchone():
                    raise ValueError("input_target_changed")
                turn = self.store.turn(cid, target, db=db)
                # 多终端可能同时排队，使用最新业务轮为前驱，跳过纯进度查询。
                anchor = target
                if mode == "queue":
                    row = db.execute(
                        """SELECT tid FROM workbench_turns WHERE cid=?
                        AND json_extract(payload,'$.progress_query') IS NOT 1 ORDER BY position DESC LIMIT 1""",
                        (cid,),
                    ).fetchone()
                    anchor = row[0] if row else target
            if mode == "steer":
                from .workbench_presentation import current_turn

                turn = current_turn(bench, cid, turn)
                view = turn.get("view") or {}
                if (
                    turn["stage"] not in BUSY
                    or turn.get("question")
                    or view.get("cancel_requested")
                    or (view.get("attempt") or 1) != attempt
                ):
                    raise ValueError("steer_target_finished")
            state = "received" if mode == "steer" else "queued"
            with self.store.transaction() as db:
                if (
                    mode == "steer"
                    and db.execute(
                        "SELECT 1 FROM angelos_input_gates WHERE cid=? AND target=? AND attempt=?",
                        (cid, target, attempt),
                    ).fetchone()
                ):
                    raise ValueError("steer_target_finished")
                db.execute(
                    """INSERT INTO angelos_inputs(cid,key,target,attempt,mode,text,state,after_turn,workspace)
                           VALUES (?,?,?,?,?,?,?,?,?)""",
                    (cid, key, target, attempt, mode, text, state, anchor, workspace),
                )
                position = db.execute(
                    "SELECT count(*) FROM angelos_inputs WHERE cid=? AND state IN ('queued','paused')", (cid,)
                ).fetchone()[0]
            return {"key": key, "state": state, "position": position}

    def tick(self, bench):
        with self.store.reading() as db:
            cids = list(
                db.execute("SELECT DISTINCT cid FROM angelos_inputs WHERE state IN ('queued','received')")
            )
        for (cid,) in cids:
            with bench.lock:
                if bench._inputs_stopping.is_set():
                    return
                try:
                    self._advance(bench, cid)
                except (ValueError, sqlite3.Error):
                    continue

    def _advance(self, bench, cid):
        # 常规轮询只读会话计数和指定轮次；不能因为用户排了一条消息就每两秒反序列化全会话。
        with self.store.reading() as db:
            meta = self.store.conversation_meta(cid, db=db)
            counts = self.store.conversation_stats(cid, db=db)
            pending = list(
                db.execute(
                    """SELECT seq,target,attempt FROM angelos_inputs
                WHERE cid=? AND state='received'""",
                    (cid,),
                )
            )
            ended = []
            for seq, target, attempt in pending:
                turn = self.store.turn(cid, target, db=db)
                if turn["stage"] not in BUSY or ((turn.get("view") or {}).get("attempt") or 1) != attempt:
                    ended.append((seq,))
            head = db.execute(
                """SELECT seq,key,after_turn,text,state,workspace,reason FROM angelos_inputs WHERE cid=?
                AND state IN ('queued','paused') ORDER BY seq LIMIT 1""",
                (cid,),
            ).fetchone()
            existing = (
                head
                and db.execute(
                    "SELECT 1 FROM workbench_turns WHERE cid=? AND tid=?", (cid, head[1])
                ).fetchone()
            )
            parent = self.store.turn(cid, head[2], db=db) if head and head[2] and not existing else {}
        if ended:
            with self.store.transaction() as db:
                db.executemany(
                    "UPDATE angelos_inputs SET state='undelivered' WHERE seq=? AND state='received'", ended
                )
        if not head or head[4] == "paused":
            return
        seq, key, target, text, _, workspace, previous_reason = head
        if not existing:
            if any(counts[k] for k in ("preparing", "submitting", "executing", "question")):
                return
            reason = ""
            if meta["workspaceId"] != workspace:
                reason = "workspace_changed"
            elif previous_reason != "released" and target and not (
                parent.get("stage") == "replied" or (parent.get("view") or {}).get("status") == "completed"
            ):
                reason = (
                    (parent.get("view") or {}).get("status") or parent.get("stage") or "parent_unavailable"
                )
            if not reason:
                try:
                    bench.send(cid, {"request_key": key, "text": text}, from_queue=True)
                except ValueError as exc:
                    if str(exc) in {
                        "agent_unavailable",
                        "input_queue_full",
                        "conversation_busy",
                        "workbench_inputs_stopped",
                    }:
                        return
                    reason = str(exc)
            if reason:
                with self.store.transaction() as db:
                    db.execute("UPDATE angelos_inputs SET state='paused',reason=? WHERE seq=?", (reason, seq))
                return
        # 若在 send 成功后掉电，轮次 id 即幂等凭据；下一个队首必须等待这一次的结果。
        with self.store.transaction() as db:
            db.execute("UPDATE angelos_inputs SET state='sent',reason='' WHERE seq=?", (seq,))
            db.execute(
                """UPDATE angelos_inputs SET after_turn=? WHERE cid=? AND state='queued'""",
                (key, cid),
            )

    def bind(self, scope, task):
        return TurnInputs(
            self.store, (scope.session[8:], task["requests"][0]["message_id"], task["execution_attempt"])
        )


class TurnInputs:
    """执行尝试持有读游标。决策交接和新消息入箱按同一 SQLite 事务顺序生效。"""

    def __init__(self, store, binding):
        self.store, self.binding = store, binding
        self.generation = 0
        self.provided = 0

    def begin(self):
        with self.store.reading() as db:
            sealed = db.execute(
                "SELECT 1 FROM angelos_input_gates WHERE cid=? AND target=? AND attempt=?", self.binding
            ).fetchone()
            rows = list(
                db.execute(
                    """SELECT seq,key,text FROM angelos_inputs WHERE cid=? AND target=?
                AND (attempt=? OR (attempt<? AND state='provided')) AND mode='steer' ORDER BY seq""",
                    (*self.binding, self.binding[2]),
                )
            )
        if sealed:
            with self.store.transaction() as db:
                db.execute(
                    "DELETE FROM angelos_input_gates WHERE cid=? AND target=? AND attempt=?", self.binding
                )
        self.generation = rows[-1][0] if rows else 0
        return [{"message_id": key, "text": text} for _, key, text in rows]

    def current(self, db):
        return not db.execute(
            """SELECT 1 FROM angelos_inputs WHERE cid=? AND target=? AND attempt=?
            AND mode='steer' AND seq>? LIMIT 1""",
            (*self.binding, self.generation),
        ).fetchone()

    def dispatchable(self):
        with self.store.reading() as db:
            return self.current(db)

    def decision(self, decision):
        terminal = decision is None or decision.kind in {"wait", "final"}
        delivering = decision is not None and self.generation > self.provided
        if not terminal and not delivering:
            return self.dispatchable()
        with self.store.transaction() as db:
            if delivering:
                db.execute(
                    """UPDATE angelos_inputs SET state='provided'  WHERE cid=? AND target=? AND attempt=?
                AND state='received' AND seq<=?""",
                    (*self.binding, self.generation),
                )
                self.provided = self.generation
            if not self.current(db):
                return False
            if terminal:
                db.execute("INSERT OR IGNORE INTO angelos_input_gates VALUES (?,?,?)", self.binding)
            return True
