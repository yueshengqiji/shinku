"""会话输入、幂等提交和结果归档；不实现第二个 Agent 执行器。

先落盘输入，再在有界线程池准备任务，最后交给 AgentPort。刷新观察宿主状态并
登记一次归档意图，独立线程保存字节副本；归档观察不能改写业务结果。
取消准备阶段会丢弃迟到的模型输出，取消执行阶段必须取得宿主停止回执。
重启不自动重放未完成的准备请求，避免重复扣费或外部副作用。
"""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import threading
import time

from shinku.agent_runtime import AgentRequest, AgentTurnRequest, TaskHandle, AgentSupplement
from shinku.agent_runtime.contracts import canonical_hash

ACTIVE = {'queued', 'running', 'planning', 'yielded', 'waiting_background'}


class Workbench:
    def __init__(self, store, host=None, *, artifact_max_total_bytes=None, artifact_pending_limit=16):
        if type(artifact_pending_limit) is not int or not 1 <= artifact_pending_limit <= 1024:
            raise ValueError('invalid_archive_pending_limit')
        self.store, self.host = store, host
        from .files import WorkspaceFiles
        self.files = WorkspaceFiles(store, getattr(host, "permissions", None))
        self.lock = threading.RLock()
        from .input_inbox import InputInbox
        self.inbox = InputInbox(store)
        if getattr(host, 'service', None) is not None:
            host.service.angelos_input_inbox = self.inbox
        from .workbench_artifacts import WorkbenchArtifacts
        self.artifacts = WorkbenchArtifacts(self, max_total_bytes=artifact_max_total_bytes)
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='angelos-input')
        self._inputs_stopping = threading.Event()
        self._input_jobs_lock = threading.Lock()
        self._input_jobs = set()
        # 归档可能读取32MiB副本；独立有界线程不占用全局工作台锁或输入准备线程。
        self.artifact_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='angelos-artifacts')
        self._artifact_stopping = threading.Event()
        self._artifact_jobs_lock = threading.Lock()
        self._artifact_jobs = set()
        self.artifact_pending_limit = artifact_pending_limit
        self.stop = threading.Event()
        # 优雅关闭先停入站/观察；原stop同时撤销准备与归档资格，只在最终close设置。
        self._monitor_stopping = threading.Event()
        self._monitor_lock = threading.Lock()
        self.monitor = None
        self.model_wait = None
        bind = getattr(host, 'bind_workbench', None)
        if callable(bind):
            bind(store)
        # 初始化仅标记未持有执行回执的输入；已提交的任务从 Agent 账本重新观察。
        for cid in store.conversation_ids(interrupted=True):
            after = -1
            while True:
                batch = store.turn_window(cid, selector='preparation', after=after)
                for turn in batch['items']:
                    turn['stage'] = 'executing' if turn.get('task_id') else 'interrupted'
                    turn['error'] = 'preparation_interrupted' if not turn.get('task_id') else ''
                with store.transaction() as db:
                    store.put_turns(db, cid, batch['items'])
                if batch['next_position'] is None:
                    break
                after = batch['next_position']

    def model_options(self, cid=None):
        manager = getattr(self.host, 'session_models', None)
        if cid and manager:
            if manager.store is None:
                self.host.bind_workbench(self.store)
            return manager.snapshot(cid)
        return self.host.model_options() if hasattr(self.host, 'model_options') else {'available': False, 'providers': [], 'selected': {}}

    def _dispatch_model(self, cid):
        """仅在发起或接续任务前核对当前目录；查看旧会话始终保留原选择。"""
        manager = getattr(self.host, 'session_models', None)
        if manager is not None:
            return manager.dispatch_selection(cid)
        return self.model_options(cid).get('selected') or {}

    def select_model(self, cid, data):
        # 同会话的准备、派发与切换互斥；别的会话运行不阻塞这次选择。
        with self.lock:
            self._accept_input()
            manager = getattr(self.host, 'session_models', None)
            if manager is None:
                raise ValueError('conversation_models_unavailable')
            with self.host.service._lock:
                c = self.refresh(cid)
                if any(t['stage'] in {'preparing', 'submitting', 'executing'} for t in c['turns']):
                    raise ValueError('conversation_busy')
                for t in c['turns']:
                    row = self.host.service.coordinator.get(t.get('task_id', '')) or {}
                    if row.get('worker_active'):
                        raise ValueError('conversation_busy')
                return manager.select(cid, data)

    def start(self):
        with self._monitor_lock:
            if self.monitor is None and not self._monitor_stopping.is_set() and not self.stop.is_set():
                from .model_wait import ModelWaitMonitor
                service = getattr(self.host, 'service', None)
                self.model_wait = ModelWaitMonitor(service) if service and hasattr(getattr(service, 'coordinator', None), 'parked_model_tasks') else None
                if self.model_wait:
                    service.model_wait_enabled = True
                self.monitor = threading.Thread(target=self._monitor, name='angelos-results', daemon=True)
                self.monitor.start()

    def _accept_input(self):
        # 调用者持工作台锁；通过此门即算已接收，stop_inputs不撤销在途准备。
        if self._inputs_stopping.is_set() or self.stop.is_set():
            raise ValueError('workbench_inputs_stopped')

    def stop_inputs(self):
        """只关闭业务入站门，保留已入队准备、宿主执行和归档的原授权。"""
        # 不能等全局锁才关门；持锁且已通过准入的调用由drain的注册栅栏覆盖。
        self._inputs_stopping.set()

    def _drain_registered(self, jobs, jobs_lock, deadline):
        """锁等待与Future等待共用期限；取注册栅栏后才允许宣告没有在途工作。"""
        remaining = lambda: max(0.0, deadline - time.monotonic())
        if not self.lock.acquire(timeout=remaining()):
            return False
        try:
            # send/refresh在工作台锁内完成Future登记；停止事件之前已准入但尚未
            # 登记的工作不会被这个快照漏掉。等待完成时已释放两个注册锁。
            if not jobs_lock.acquire(timeout=remaining()):
                return False
            try:
                pending = tuple(jobs)
            finally:
                jobs_lock.release()
        finally:
            self.lock.release()
        return not wait(pending, timeout=remaining()).not_done

    def drain_inputs(self, timeout=5.0):
        """有界等待已接收准备及最终回写；排队输入不取消、不重放。

        True后不会再从准备线程派发任务；已派发Agent任务仍由宿主单独排空。
        等待不持工作台锁，False时调用方须保留宿主/存储，并可用剩余期限重试。
        """
        if not isinstance(timeout, (int, float)) or not 0 <= timeout <= 3600:
            raise ValueError('invalid_input_drain_timeout')
        deadline = time.monotonic() + timeout
        self.stop_inputs()
        return self._drain_registered(self._input_jobs, self._input_jobs_lock, deadline)

    def drain_observers(self, timeout=5.0):
        """独立停止monitor并在锁外等待；不撤销最后观察/归档的资格。"""
        if not isinstance(timeout, (int, float)) or not 0 <= timeout <= 3600:
            raise ValueError('invalid_observer_drain_timeout')
        deadline = time.monotonic() + timeout
        self._monitor_stopping.set()
        # start的线程登记也计入同一期限；不能在join之前无期限等待登记锁。
        if not self._monitor_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return False
        try:
            monitor = self.monitor
        finally:
            self._monitor_lock.release()
        if monitor is not None:
            monitor.join(timeout=max(0.0, deadline - time.monotonic()))
            return not monitor.is_alive()
        return True

    def observe_final(self):
        """准备、执行及monitor排空后逐会话观察终态；读取缺口明确抛给关闭方。

        每个refresh自行持锁/保存，不跨会话持锁，也不等待副本字节I/O。
        归档失败仍是独立观察，不把它改成任务失败；新意图由drain_archives排空。
        """
        for cid in self.store.conversation_ids(monitoring=True):
            self.refresh(cid, strict=True, include_history=False)

    def close(self):
        """保持旧非阻塞关闭；资源所有者须在关闭宿主/数据库前调用 drain_archives。"""
        self.stop_inputs()
        self.stop.set()
        self._monitor_stopping.set()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.stop_archiving()

    def stop_archiving(self):
        """停止接受新归档，队列中的意图由原线程标记取消；不关闭借入的数据库。"""
        self._artifact_stopping.set()
        # 不等工作台锁，也不直接取消Future：已排队任务先保存可重试取消观察；
        # 已准入但尚未submit的意图在_queue_archive处理关闭竞争，drain再等注册栅栏。
        self.artifact_pool.shutdown(wait=False, cancel_futures=False)

    def drain_archives(self, timeout=5.0):
        """先停止接收，再有界等待归档观察落盘；False 时工厂不能关闭宿主/数据库。

        只排空本工作台拥有的归档线程，不替代输入线程、Agent执行和HTTP请求的排空。
        完成回调只移除Future，不接触存储；返回True后归档线程不会再访问借入资源。
        """
        if not isinstance(timeout, (int, float)) or not 0 <= timeout <= 3600:
            raise ValueError('invalid_archive_drain_timeout')
        deadline = time.monotonic() + timeout
        self.stop_archiving()
        return self._drain_registered(self._artifact_jobs, self._artifact_jobs_lock, deadline)

    def _queue_archive(self, cid, turn_id, record_id):
        # 限额包含运行和排队任务；队列满只记录可显式重试的观察，不等待空位。
        if self._artifact_stopping.is_set():
            self.artifacts.reject_registered(record_id, 'artifact_archive_canceled')
            return
        with self._artifact_jobs_lock:
            full = sum(not job.done() for job in self._artifact_jobs) >= self.artifact_pending_limit
        if full:
            self.artifacts.reject_registered(record_id, 'artifact_archive_queue_full')
            return
        try:
            future = self.artifact_pool.submit(self.artifacts.capture_registered, cid, turn_id, record_id)
        except RuntimeError:
            if not self._artifact_stopping.is_set():
                raise
            # stop不等待全局锁；若executor恰在准入后关闭，原引用仍记录明确取消。
            self.artifacts.reject_registered(record_id, 'artifact_archive_canceled')
            return
        with self._artifact_jobs_lock:
            self._artifact_jobs.add(future)
        def finished(done):
            with self._artifact_jobs_lock:
                self._artifact_jobs.discard(done)
        future.add_done_callback(finished)

    def _monitor(self):
        while not self._monitor_stopping.wait(2) and not self.stop.is_set():
            if self.model_wait and not self._inputs_stopping.is_set():
                self.model_wait.tick()
            try:
                self.inbox.tick(self)
                active = self.store.conversation_ids(monitoring=True)
            except Exception:
                # 索引尚未就绪不能当作没有任务；保留原记录和明确的查询错误。
                continue
            for cid in active:
                if self._monitor_stopping.is_set() or self.stop.is_set():
                    return
                try:
                    self.refresh(cid, include_history=False)
                except Exception:
                    # 查询失败不改写执行事实，页面下次读取仍可得到明确错误。
                    continue

    def port(self, key):
        if self.host is None:
            raise ValueError('agent_unavailable')
        return self.host.port(key)

    def _turn(self, conversation, key):
        return next(t for t in conversation['turns'] if t['id'] == key)

    def update_turn(self, conversation_id, key, **fields):
        # 旧公共入口仍返回完整会话；内部只需落字段的调用使用单轮入口，避免重复载入历史。
        with self.lock, self.store.transaction() as db:
            self.store.change_turn(conversation_id, key, lambda turn: turn.update(fields), db=db)
            return self.store.get(db, 'conversation', conversation_id)

    def _update_turn(self, conversation_id, key, **fields):
        return self.store.change_turn(conversation_id, key, lambda turn: turn.update(fields))

    def edit_conversation(self, cid, data):
        """会话迁移只影响未来输入；已执行任务的原约束和回执保持不变。

        与发送共用工作台锁，并在同一事务校验目标工作区，禁止准备/执行中
        偷换约束。旧任务恢复时另核对当前工作区，不能把迁移当成扩大旧授权。
        """
        if set(data) - {'title', 'draft', 'workspaceId'} or any(not isinstance(v, str) for v in data.values()):
            raise ValueError('invalid_conversation')
        if len(data.get('title', '')) > 80 or ('title' in data and not data['title'].strip()) or len(data.get('draft', '')) > 12000:
            raise ValueError('invalid_conversation')
        with self.lock, self.store.transaction() as db:
            c = self.store.conversation_meta(cid, db=db)
            if 'workspaceId' in data and data['workspaceId'] != c['workspaceId']:
                counts = self.store.conversation_stats(cid, db=db)
                if any(counts[k] for k in ('preparing', 'submitting', 'executing')):
                    raise ValueError('conversation_busy')
                self.store.get(db, 'workspace', data['workspaceId'])
            c.update(data)
            c['updated'] = time.time()
            self.store.put_meta(db, c)
            return self.store.get(db, 'conversation', cid)

    @staticmethod
    def workspace_constraints(workspace, *, description_is_background=False):
        return tuple(s for s in ('工作区目录：' + workspace['path'] if workspace['path'] else '',
                                '' if description_is_background else workspace['description']) if s)

    def save_workspace(self, wid, data):
        """权限变更与任务接纳、网页保存串行；已派发的 Shell 不能在执行中改权限。"""
        with self.lock, self.files.lock:
            if wid and {'access', 'extra_write_roots'}.intersection(data):
                with self.store.reading() as db:
                    old = self.store.get(db, 'workspace', wid)
                    if set(data) == {'extra_write_roots'}:
                        data = {**old, **data}
                    if (data.get('access', old.get('access', 'inherit')) != old.get('access', 'inherit')
                            or data.get('extra_write_roots', old.get('extra_write_roots', [])) != old.get('extra_write_roots', [])):
                        for cid in self.store.conversation_ids(workspace=wid, db=db):
                            counts = self.store.conversation_stats(cid, db=db)
                            if any(counts[stage] for stage in ('preparing', 'submitting', 'executing')):
                                raise ValueError('conversation_busy')
            return self.store.workspace(data, wid or None)

    def remove_workspace(self, wid):
        """移除工作区登记，历史会话归入默认区；不访问或删除任何项目文件。

        与发送/迁移共用工作台锁，校验和迁移放在同一事务。只改会话归属，保留
        task绑定、旧目录快照、附件和回执；恢复旧任务仍由原目录约束校验阻止换范围。
        """
        with self.lock, self.store.transaction() as db:
            self.store.get(db, 'workspace', wid)
            if wid == 'default':
                raise ValueError('workspace_default_required')
            self.store.get(db, 'workspace', 'default')
            affected = self.store.conversation_ids(workspace=wid, db=db)
            if any(self.store.conversation_stats(cid, db=db)[stage]
                   for cid in affected for stage in ('preparing', 'submitting', 'executing')):
                raise ValueError('workspace_busy')
            for cid in affected:
                c = self.store.conversation_meta(cid, db=db)
                c['workspaceId'] = 'default'
                c['updated'] = time.time()
                self.store.put_meta(db, c)
            db.execute("DELETE FROM items WHERE kind='workspace' AND id=?", (wid,))
            return {'workspaceId': wid, 'destination': 'default', 'movedConversations': len(affected)}

    def remove_conversation(self, cid):
        """只删工作台会话与附件，保留工作区/文件/任务审计/用量。

        与发送和刷新共锁；准备线程仍存活或宿主状态不明确时拒绝删除。
        先撤回关联记忆，再删来源；跨库失败只允许重试，不静默报告成功。
        """
        with self.lock:
            with self.store.reading() as db:
                c = self.store.conversation_meta(cid, db=db)
                counts = self.store.conversation_stats(cid, db=db)
            if any(counts[k] for k in ('preparing', 'submitting', 'executing')):
                raise ValueError('conversation_busy')
            # 排除executing后，monitoring计数精确对应原question/waiting_user判据。
            if counts['monitoring']:
                raise ValueError('conversation_waiting_answer')
            if self.host is not None:
                after = -1
                while True:
                    batch = self.store.turn_references(cid, after=after)
                    for turn in batch['items']:
                        if turn.get('task_id'):
                            try:
                                view = self.port(cid).status(turn['task_id'])
                            except ValueError as exc:
                                # 已过期任务可以删展示记录；其他授权/读取错误不能当作空闲。
                                if getattr(exc, 'code', str(exc)) != 'task_not_found':
                                    raise
                                continue
                            if view.get('available') and view.get('status') in ACTIVE | {'starting', 'canceling'}:
                                raise ValueError('conversation_busy')
                    if batch['next_position'] is None:
                        break
                    after = batch['next_position']
            memory = getattr(self.host, 'memory', None)
            if memory is not None:
                memory.store.forget_session(memory.requester, 'angelos:' + cid)
            with self.store.transaction() as db:
                db.execute("DELETE FROM items WHERE kind='attachment' AND json_extract(payload,'$.conversationId')=?", (cid,))
                db.execute('DELETE FROM angelos_inputs WHERE cid=?', (cid,))
                db.execute('DELETE FROM angelos_input_gates WHERE cid=?', (cid,))
                self.store.delete_conversation(db, cid)
            manager = getattr(self.host, 'session_models', None)
            if manager:
                manager.forget(cid)
            return {'conversationId': cid, 'workspaceId': c['workspaceId']}

    def _observe_turn(self, key, observed, *, strict):
        """轻量引用只用于明确声明的只读观察者；原件变化后才加载单轮，绝不以投影覆写原文。"""
        from .workbench_turns import digest, encoded
        reference = observed['turn']
        turn = None
        changed, archive, failure = False, False, None

        def original():
            nonlocal turn
            if turn is None:
                turn = self.store.turn(key, reference['id'])
                if turn.epoch != reference.epoch or turn.revision != reference.revision:
                    raise ValueError('turn_version_conflict')
            return turn

        for field, method in (('reasoning', 'read_reasoning'), ('model_outputs', 'read_outputs'),
                              ('context_usage', 'context_status')):
            reader = getattr(self.host, method, None)
            if not callable(reader):
                continue
            # 自定义/覆写方法没有明确标记时保持旧完整turn契约，不能按宿主类名猜测。
            argument = reference if getattr(reader, 'reads_turn_identity_only', False) is True else original()
            measured = reader(key, argument)
            if not measured:
                continue
            if turn is None and digest(encoded(measured)) == observed['observations'].get(field):
                continue
            current = original()
            if measured != current.get(field):
                current[field] = measured
                changed = True
        if (reference['stage'] == 'executing' or reference.get('question')
                or reference.get('view', {}).get('status') == 'waiting_user'):
            current = original()
            try:
                from .workbench_presentation import read_task_snapshot
                view, result, question, binding = read_task_snapshot(self, key, current)
                current.pop('read_error', None)
                current['view'] = view
                current['task_binding'] = binding
                current['result'] = result
                if question:
                    # 原问句按结果身份留档；不因回答/新一轮提问覆盖旧原文。
                    history = current.setdefault('questions', [])
                    if not any(q['id'] == question['id'] for q in history):
                        history.append(question)
                    question = dict(question, deferred=current.get('deferred_question') == question['id'])
                current['question'] = question
                if view['status'] not in ACTIVE and view.get('worker_active') is False:
                    current['stage'] = 'finished'
                    if (not self._artifact_stopping.is_set()
                            and result.get('attempt') == view['attempt'] and result.get('artifacts')
                            and result.get('execution', {}).get('result_available') is True
                            and result.get('result_hash') not in current.get('artifact_observed_results', [])):
                        # 先保存一次性观察意图；权限/磁盘失败或进程中断都不由轮询反复补建。
                        current.setdefault('artifact_observed_results', []).append(result['result_hash'])
                        archive = True
                changed = True
            except Exception as exc:
                failure = exc
                current['read_error'] = getattr(exc, 'code', str(exc) if isinstance(exc, ValueError) else 'task_read_failed')
                if current['read_error'] == 'task_not_found' and not strict:
                    current['stage'] = 'interrupted'
                changed = True
        return turn if changed else None, archive, failure

    def refresh(self, key, *, strict=False, include_history=True):
        """保留逐轮观察与完整兼容返回；后台只跳过最后一次完整历史物化。

        外部观察不进入写事务；工作台锁串行化同宿主写入，单轮版本拒绝其它存储实例的过期覆盖。
        分批扫描全部轻量引用，不把最近页误作全部历史，关闭/归档与记忆判据沿用原流程。
        """
        with self.lock:
            changed, archive_turns, read_failures = [], [], []
            after = -1
            while True:
                batch = self.store.observation_window(key, after=after)
                for observed in batch['items']:
                    turn, archive, failure = self._observe_turn(key, observed, strict=strict)
                    if turn is not None:
                        changed.append(turn)
                    if archive:
                        archive_turns.append(turn['id'])
                    if failure is not None:
                        read_failures.append(failure)
                if batch['next_position'] is None:
                    break
                after = batch['next_position']
            if changed:
                with self.store.transaction() as db:
                    self.store.put_turns(db, key, changed)
            for turn_id in archive_turns:
                try:
                    row, claimed = self.artifacts.register(key, turn_id)
                    if claimed:
                        # 原引用与观察意图已保存；文件I/O在另一线程执行，任务/详情无需等磁盘。
                        self._queue_archive(key, turn_id, row['id'])
                except Exception as exc:
                    # 归档是独立观察，失败不改原任务/result/hash，也不进入执行恢复入口。
                    self._update_turn(key, turn_id, artifact_archive_error=getattr(exc, 'code', 'artifact_archive_unavailable'))
            capture = getattr(self.host, 'capture_memory', None)
            if callable(capture):
                indexed = []
                # 归档register可能新增引用；重新读取原最后8轮，避免旧版本覆盖刚登记的指针。
                recent = self.store.turn_window(key, reverse=True, limit=8)['items']
                for turn in reversed(recent):
                    if turn.get('stage') != 'finished' or not turn.get('result'):
                        continue
                    version = canonical_hash([turn['result'], turn.get('workspace_snapshot')])
                    if turn.get('memory_index_version') == version:
                        continue
                    try:
                        receipt = capture(key, turn)
                        if receipt is not None:
                            turn['memory_index_version'] = version
                            turn.pop('memory_error', None)
                            indexed.append(turn)
                    except Exception as exc:
                        error = getattr(exc, 'code', 'agent_memory_index_unavailable')
                        if turn.get('memory_error') != error:
                            turn['memory_error'] = error
                            indexed.append(turn)
                if indexed:
                    # 副索引失败保留重试入口，不改变任务完成、送达或原始回执。
                    with self.store.transaction() as db:
                        self.store.put_turns(db, key, indexed)
            if strict and read_failures:
                # 普通页面保留原read_error兼容；最后关闭观察不得把读取失败当作已排空。
                raise read_failures[0]
            return self.store.read('conversation', key) if include_history else None

    def send(self, conversation_id, payload, *, from_queue=False):
        text = payload.get('text', '')
        key = payload.get('request_key', '')
        attachment_ids = payload.get('attachments', [])
        if (not isinstance(text, str) or not text.strip() or len(text) > 12000
                or not isinstance(key, str) or not 1 <= len(key) <= 128
                or not isinstance(attachment_ids, list) or len(attachment_ids) > 8
                or any(not isinstance(a, str) for a in attachment_ids)):
            raise ValueError('invalid_message')
        use_subagents = payload.get('subagents', False)
        if type(use_subagents) is not bool:
            raise ValueError('invalid_subagent_mode')
        if use_subagents and getattr(self.host, 'subagents', None) is None:
            raise ValueError('subagents_unavailable')
        # 保持旧请求摘要不变；显式选项参与幂等绑定，不能借重放改变任务模式。
        digest = canonical_hash([text, attachment_ids, True] if use_subagents else [text, attachment_ids])
        from .task_commands import is_progress_query
        status_only = not use_subagents and not attachment_ids and is_progress_query(text)
        with self.lock:
            self._accept_input()
            # 查询可在执行中处理；精确读取状态，不经过刷新归档和任务提交。
            c = self.store.read('conversation', conversation_id) if status_only else self.refresh(conversation_id)
            duplicate = next((t for t in c['turns'] if t['id'] == key), None)
            if duplicate:
                if duplicate['digest'] != digest:
                    raise ValueError('idempotency_key_conflict')
                return c
            # 终端把新分支固定在第一轮。已有工作台直接输入时拒绝把它悄悄接到第二轮。
            if payload.get('first_turn_only') is True and c['turns']:
                raise ValueError('first_turn_exists')
            if not from_queue and not status_only:
                with self.store.reading() as db:
                    if db.execute("SELECT 1 FROM angelos_inputs WHERE cid=? AND state='queued' LIMIT 1",
                                  (conversation_id,)).fetchone():
                        raise ValueError('conversation_queue_pending')
            if status_only:
                from .progress_view import progress_reply
                target, reply = progress_reply(self, conversation_id, c)
                turn = dict(id=key, digest=digest, text=text, attachments=[], stage='replied',
                            reply=reply, created=time.time(), progress_query=True, progress_target=target,
                            result={'verification': {'layers': {'policy': 'conversation_reply'}}})
                with self.store.transaction() as db:
                    self.store.put_turn(db, conversation_id, turn)
                    meta = self.store.conversation_meta(conversation_id, db=db)
                    meta['updated'] = turn['created']
                    self.store.put_meta(db, meta)
                return self.store.read('conversation', conversation_id)
            if any(t['stage'] in {'preparing', 'submitting', 'executing'} for t in c['turns']):
                raise ValueError('conversation_busy')
            if self.host is None or not self.host.ready():
                raise ValueError('agent_unavailable')

            # 手动压缩指令支持：跳过长链路调度，直接执行背景归档
            stripped = text.strip()
            if stripped in {'/compact', '/compress'} or stripped.startswith(('/compact ', '/compress ')):
                arg = stripped.partition(' ')[2].strip()
                outcome = self.compact(conversation_id, reason=arg)
                turns_cnt = outcome.get('compacted_turns', 0)
                chars_cnt = outcome.get('summary_chars', 0)
                if outcome.get('status') == 'no_history_to_compact':
                    reply = "当前会话历史较短或无新完成轮次，暂无需压缩。"
                else:
                    reply = f"[ok] 已成功手动压缩历史上下文（共归档 {turns_cnt} 轮历史对话，提炼为 {chars_cnt} 字背景摘要）。后续交互将轻装上阵。"
                turn = dict(id=key, digest=digest, text=text, attachments=[], stage='finished',
                            reply=reply, created=time.time(), result={'verification': {'layers': {'policy': 'conversation_reply'}}})
                with self.store.transaction() as db:
                    self.store.put_turn(db, conversation_id, turn)
                    meta = self.store.conversation_meta(conversation_id, db=db)
                    meta['updated'] = time.time()
                    self.store.put_meta(db, meta)
                return self.refresh(conversation_id)

            if self.store.conversation_counts()['preparing'] >= 4:
                raise ValueError('input_queue_full')
            sources = []
            for aid in attachment_ids:
                a = self.store.read('attachment', aid)
                if a['conversationId'] != conversation_id:
                    raise ValueError('attachment_scope_mismatch')
                sources.append({'id': a['id'], 'content': a['content'], 'reference': a['name']})
            # 原对话仍在工作台；背景单独交接，模型窗口由最终SDK输入的摘要管理器核对。
            if c['turns']:
                from .conversation_context import conversation_source
                sources.append(conversation_source(
                    c['turns'],
                    include_ids=(getattr(self.host, 'single_loop', False) or getattr(self.host, 'memory', None) is not None),
                    compacted_summary=c.get('compacted_summary', ''),
                    compacted_through_turn_id=c.get('compacted_through_turn_id', '')
                ))
            if any(len(s['content']) > 12000 for s in sources if s['id'] != 'conversation-history'):
                raise ValueError('conversation_context_full')
            if any(len(s['content'].encode('utf-8')) > 16 * 1024 * 1024 for s in sources):
                raise ValueError('conversation_history_resource_limit')
            workspace = self.store.read('workspace', c['workspaceId'])
            from .workspace_instructions import read_instructions
            instructions = read_instructions(workspace)
            if len(json.dumps([text, [s for s in sources if s['id'] != 'conversation-history'], workspace], ensure_ascii=False).encode('utf-8')) > 48000:
                raise ValueError('execution_input_oversized')
            selected = self._dispatch_model(conversation_id)
            turn = dict(id=key, digest=digest, text=text, attachments=attachment_ids,
                        stage='preparing', created=time.time(), model=selected.get('modelId', self.host.model),
                        workspace_snapshot=dict(workspace))
            # 仅新 ALEPH 任务把工作区简介作为背景；旧轮次继续按提交时的约束恢复。
            if (getattr(getattr(self.host, 'permissions', None), 'level', None) == 'aleph'
                    and getattr(self.host, 'single_loop', False)):
                turn['workspace_description_role'] = 'background'
            if use_subagents:
                turn['subagents_enabled'] = True
            turn['workspace_instructions'] = instructions
            if hasattr(self.host, 'model_options'):
                turn['model_settings'] = selected
            if getattr(self.host, 'session_models', None):
                c['modelSettings'] = selected
            c['turns'].append(turn)
            if len(c['turns']) == 1 and c['title'] == '新会话':
                c['title'] = ' '.join(text.split())[:36]
            c['draft'] = ''
            c['updated'] = time.time()
            with self.store.transaction() as db:
                self.store.put(db, 'conversation', c)
            future = self.pool.submit(self._prepare, conversation_id, key, text, sources, workspace)
            with self._input_jobs_lock:
                self._input_jobs.add(future)
            def finished(done):
                # Future完成意味着_prepare最终回写已离开；回调本身不使用存储。
                with self._input_jobs_lock:
                    self._input_jobs.discard(done)
            future.add_done_callback(finished)
            return c

    def _prepare(self, cid, key, text, sources, workspace):
        try:
            bind = getattr(self.host, 'bind_workbench', None)
            if callable(bind):
                bind(self.store)
            scope = getattr(self.host, 'observation_scope', None)
            from shinku.llm.context_compaction import continuation_guard
            def may_continue():
                current = self.store.turn(cid, key)
                return not self.stop.is_set() and current['stage'] == 'preparing' and self.host.ready()
            with (scope(cid, key) if callable(scope) else nullcontext()), continuation_guard(may_continue):
                # 正式独立宿主只做本机输入校验，首个模型请求属于原执行循环，
                # 普通回答、取证、契约声明及行动共用同一预算/任务/原生历史。
                prepared = ({'single_loop': True, 'preparation_usage': {'requests': 0, 'tools': 0,
                    'profile': 'local_input_only'}} if getattr(self.host, 'single_loop', False)
                    else self.host.prepare(text, sources, workspace))
            with self.lock:
                turn = self.store.turn(cid, key)
                if self.stop.is_set() or turn['stage'] != 'preparing':
                    return
                # 工作台拥有留存；取消/停机后的迟到结果不可写入，后续提交失败仍保留原文。
                if prepared.get('preparation_output'):
                    self._update_turn(cid, key, preparation_output=prepared['preparation_output'])
                if prepared.get('preparation_review'):
                    self._update_turn(cid, key, preparation_review=prepared['preparation_review'])
                if prepared.get('reply'):
                    self._update_turn(cid, key, stage='replied', reply=prepared['reply'],
                                     preparation_usage=prepared.get('preparation_usage', {}))
                    return
                constraints = self.workspace_constraints(workspace,
                    description_is_background=turn.get('workspace_description_role') == 'background')
                history = next((s['content'] for s in sources if s['id'] == 'conversation-history'), '')
                arguments = dict(constraints=constraints,
                    sources=tuple(s for s in sources if s['id'] != 'conversation-history'), history_context=history)
                request = (AgentTurnRequest(key, text, **arguments) if prepared.get('single_loop')
                    else AgentRequest(key, text, prepared['contract'], **arguments))
                request.payload()  # 在任何执行提交前核对完整输入大小。
                port = self.port(cid)
                self._update_turn(cid, key, stage='submitting', task_id=self.host.task_id(cid, key),
                                 preparation_usage=prepared.get('preparation_usage', {}))
                # 提交和记录回执处于工作台锁内；AgentService 自身按 key 幂等，不在 SQLite 事务里调用。
                if turn.get('subagents_enabled'):
                    from shinku.agent_runtime.contracts import AgentScope
                    self.host.subagents.enable(AgentScope(self.host.requester, 'angelos:' + cid),
                        self.host.task_id(cid, key), text)
                handle = port.submit(request)
                self._update_turn(cid, key, task_id=handle.task_id, stage='executing')
        except Exception as exc:
            with self.lock:
                current = self.store.turn(cid, key)
                if current['stage'] not in {'canceled', 'replied'}:
                    from .host import PreparationFailure
                    retained = ({'preparation_usage': exc.usage, 'preparation_failure': exc.failure}
                                if isinstance(exc, PreparationFailure) else {})
                    # 提交结果不明确时保留确定的任务编号，查询原任务而不是自动再次执行。
                    self._update_turn(cid, key, stage='executing' if current.get('task_id') else 'failed',
                                     error=getattr(exc, 'code', 'input_preparation_failed'), **retained)

    def control(self, cid, key, action, payload):
        with self.lock:
            self._accept_input()
            c = self.refresh(cid)
            turn = self._turn(c, key)
            if action == 'cancel' and turn['stage'] == 'preparing':
                return self.update_turn(cid, key, stage='canceled', error='preparation_canceled')
            if not turn.get('task_id'):
                raise ValueError('task_not_submitted')
            port = self.port(cid)
            view = port.status(turn['task_id'])
            if not view.get('available'):
                raise ValueError('task_unavailable')
            if action in {'resume', 'supplement', 'answer'}:
                # 回答与补充仍可先保存；真正恢复派发时执行器会再次核验目录。
                selection = (self._dispatch_model(cid) if action == 'resume'
                             else self.model_options(cid).get('selected'))
                selected_model = (selection or {}).get('modelId', self.host.model)
                model_changed = bool(turn.get('model') and turn['model'] != selected_model or
                    turn.get('model_settings') and turn['model_settings'] != selection)
                # 只有宿主明确启用持久化恢复/新循环时可以换模型接续；旧检查点
                # 不能跨供应商使用。真实副作用、预算与目录仍由原恢复门核对。
                can_replan = (action in {'resume', 'answer'} and getattr(self.host, 'single_loop', False) is True
                    and getattr(getattr(self.host, 'service', None), 'recovery_enabled', False) is True)
                if model_changed and not can_replan:
                    raise ValueError('task_model_changed')
                workspace = self.store.read('workspace', c['workspaceId'])
                current_constraints = self.workspace_constraints(workspace,
                    description_is_background=turn.get('workspace_description_role') == 'background')
                # 对旧记录也用宿主结果中的原约束核对，不从模型正文猜测权限。
                original = port.result(turn['task_id']).get('constraints')
                snapshot = turn.get('workspace_snapshot') or {}
                if (original is None or tuple(original) != current_constraints
                        or snapshot.get('description', '') != workspace.get('description', '')
                        or snapshot.get('extra_write_roots', []) != workspace.get('extra_write_roots', [])
                        or snapshot.get('access', 'inherit') != workspace.get('access', 'inherit')):
                    raise ValueError('task_workspace_changed')
            if action in {'answer', 'resume'} and any(t['id'] != key and t['stage'] in {'preparing', 'submitting', 'executing'} for t in c['turns']):
                raise ValueError('conversation_busy')
            # 取消允许取最新版本；恢复/补充必须校对用户看到的版本，不能续接另一轮执行。
            if action == 'cancel' and payload.get('attempt') not in (None, view['attempt']):
                raise ValueError('task_version_conflict')
            handle = TaskHandle(turn['task_id'], view['attempt'], view['version'])
            if action not in {'cancel', 'answer'} and (payload.get('attempt'), payload.get('version')) != (handle.attempt, handle.version):
                raise ValueError('task_version_conflict')
            if action == 'cancel':
                port.cancel(handle)
            elif action == 'resume':
                if turn.get('question'):
                    raise ValueError('question_answer_required')
                resumed = port.resume(handle, request_key=payload.get('request_key', ''))
            elif action == 'answer':
                # 原UI句柄交给服务端核对；同答案重试可恢复已保存补充，不能在此
                # 用最新句柄代替用户看到的版本。服务端与取消共锁并保留恢复验收。
                submitted = TaskHandle(turn['task_id'], payload.get('attempt'), payload.get('version'))
                try:
                    resumed = port.answer_question(submitted, question_id=payload.get('question_id'), text=payload.get('text'))
                except Exception as exc:
                    # 恢复拒绝不能吞掉原错误；只记展示诊断，不改宿主执行状态。
                    self._update_turn(cid, key, question_error=getattr(exc, 'code', 'question_resume_failed'),
                                     question_error_id=payload.get('question_id'),
                                     question_material_issues=getattr(exc, 'material_issues', [])[:16])
                    raise
                self._update_turn(cid, key, question_error='', question_error_id='', question_material_issues=[])
                supplements = list(turn.get('supplements', []))
                if not any(s['id'] == payload['question_id'] for s in supplements):
                    supplements.append({'id': payload['question_id'], 'text': payload['text'], 'created': time.time()})
                self._update_turn(cid, key, supplements=supplements)
            elif action in {'defer', 'undefer'}:
                question = turn.get('question')
                if not question or question['id'] != payload.get('question_id') or view['status'] != 'waiting_user':
                    raise ValueError('question_not_current')
                self._update_turn(cid, key, deferred_question=question['id'] if action == 'defer' else '')
                return self.refresh(cid)
            elif action == 'supplement':
                port.supplement(handle, AgentSupplement(payload.get('request_key', ''), payload.get('text', '')))
                supplements = list(turn.get('supplements', []))
                if not any(s['id'] == payload.get('request_key') for s in supplements):
                    supplements.append({'id': payload['request_key'], 'text': payload['text'], 'created': time.time()})
                self._update_turn(cid, key, supplements=supplements)
            else:
                raise ValueError('unknown_action')
            if action in {'resume', 'answer'} and model_changed:
                # 执行器接受新尝试后才更新展示；保存原提交身份与历次切换，
                # 接口拒绝或撤权不能把旧任务伪装成已由新模型运行。
                history = [*turn.get('model_transitions', []), {
                    'from': {'model': turn.get('model'), 'settings': turn.get('model_settings'), 'attempt': handle.attempt},
                    'to': {'model': selected_model, 'settings': selection, 'attempt': resumed.attempt}}]
                self._update_turn(cid, key, submitted_model=turn.get('submitted_model', turn.get('model')),
                    submitted_model_settings=turn.get('submitted_model_settings', turn.get('model_settings')),
                    model=selected_model, model_settings=selection, model_transitions=history)
            self._update_turn(cid, key, stage='executing')
            return self.refresh(cid)

    def artifact(self, cid, turn_id, index):
        c = self.refresh(cid)
        turn = self._turn(c, turn_id)
        artifacts = turn.get('result', {}).get('artifacts', [])
        if type(index) is not int or index < 0 or index >= len(artifacts):
            raise ValueError('artifact_unavailable')
        from .artifact_file import read_artifact
        return read_artifact(artifacts[index], turn.get('workspace_snapshot') or {})

    def compact(self, cid, reason=""):
        """手动提炼会话历史，摘要验收后才更新会话摘要与归档游标。"""
        from shinku.llm.context_compaction import summary_call_scope
        from shinku.llm.response_protocol import observe_response, response_failure_kind

        with self.lock:
            self._accept_input()
            c = self.refresh(cid)
            if any(t['stage'] in {'preparing', 'submitting', 'executing'} for t in c['turns']):
                raise ValueError('conversation_busy')
            through_id = c.get('compacted_through_turn_id')
            start_idx = 0
            if through_id:
                for idx, t in enumerate(c['turns']):
                    if t['id'] == through_id:
                        start_idx = idx + 1
                        break
            candidates = [t for t in c['turns'][start_idx:] if t.get('stage') in {'finished', 'completed', 'partial', 'replied'} or t.get('result')]
            if len(candidates) < (1 if through_id else 2):
                return {'status': 'no_history_to_compact', 'compacted_turns': 0, 'summary_chars': len(c.get('compacted_summary', ''))}
            # 保留最后一个 candidate 作为最新上下文，把之前的全部压缩归档
            to_compress = candidates[:-1] if len(candidates) > 1 else candidates
            if not to_compress:
                return {'status': 'no_history_to_compact', 'compacted_turns': 0, 'summary_chars': len(c.get('compacted_summary', ''))}

            history_lines = []
            if c.get('compacted_summary'):
                history_lines.append(f"【此前已归档摘要】\n{c['compacted_summary']}\n")
            for t in to_compress:
                res = t.get('result') or {}
                rep = t.get('reply') or res.get('execution_report', {}).get('text', '')
                history_lines.append(f"用户：{t.get('text', '')}")
                if rep:
                    history_lines.append(f"助手：{rep}")
            source_text = "\n\n".join(history_lines)

            summary_system = (
                "你只负责提炼和压缩历史对话，不执行任何任务。直接输出中文摘要正文，禁止JSON包装，目标1500字以内。\n"
                "重点保留：\n"
                "1. 用户的核心目标与需求；\n"
                "2. 已经达成的共识、决策与方案选择；\n"
                "3. 项目/代码修改的关键路径与已知事实；\n"
                "4. 遗留问题与未完成项。\n"
                "去除工具调试细节、冗余解释和重复问答。"
            )
            runtime = None
            if hasattr(self.host, 'session_models') and self.host.session_models:
                entry = self.host.session_models.entries.get(cid)
                runtime = (entry[1] if entry else self.host.session_models.base).profile.runtime
            elif hasattr(self.host, 'profile') and hasattr(self.host.profile, 'runtime'):
                runtime = self.host.profile.runtime
            elif hasattr(self.host, 'runtime'):
                runtime = self.host.runtime

            if runtime is None:
                raise ValueError('model_runtime_unavailable')

            # 与自动压缩共用纯文本摘要协议和结束状态检查。SDK 原文可能在
            # 截断检查之前就已收到，因此只能用协议验收后返回的摘要归档。
            with summary_call_scope(), observe_response(summary_text=True, classify_invalid_output=True) as observation:
                response = runtime.call_chat_json(
                    system_prompt=summary_system,
                    user_prompt=source_text,
                    fallback={},
                    temperature=0,
                    prompt_cache_key='angelos-manual-compaction',
                )
            failure = response_failure_kind(observation)
            if failure:
                raise ValueError(f'summary_generation_{failure}')
            if not isinstance(response, dict) or response.keys() != {'summary'}:
                raise ValueError('summary_generation_invalid')
            summary = response['summary']
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError('summary_generation_empty')
            summary_text = summary.strip()

            with self.store.transaction() as db:
                meta = self.store.conversation_meta(cid, db=db)
                meta['compacted_summary'] = summary_text
                meta['compacted_through_turn_id'] = to_compress[-1]['id']
                meta['updated'] = time.time()
                self.store.put_meta(db, meta)
            return {
                'status': 'compacted',
                'compacted_turns': len(to_compress),
                'summary_chars': len(summary_text),
                'compacted_through_turn_id': to_compress[-1]['id']
            }
