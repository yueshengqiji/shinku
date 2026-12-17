"""可信 Workbench 结果到 F 归档库的显式接线，不改变任务完成或交付事实。

WorkbenchStore 的独立 artifact_result 记录留存原规范结果/工作区快照及归档观察；
turn 仅保留引用索引，原 result/hash 不加字段。自动观察先持久化一次性意图，
失败或中断不由轮询重试。旧结果补建/再次归档必须走显式 POST。
F 拥有不可变字节，当前会话存在、任务归属和宿主授权始终由这里重查。
"""
import copy
import threading
import time

from shinku.agent_runtime import AgentScope
from shinku.agent_runtime.contracts import canonical_hash
from .artifact_store import ArtifactAccess, ArtifactArchiveError, ArtifactReference, ArtifactStore


def _result_valid(result, scope, task_id):
    try:
        return (isinstance(result, dict) and result.get('schema_version') == 1
            and result.get('task_id') == task_id and result.get('scope') == {
                'requester': scope.requester, 'session': scope.session}
            and type(result.get('attempt')) is int and result['attempt'] >= 1
            and type(result.get('version')) is int and result['version'] >= 1
            and result.get('execution', {}).get('result_available') is True
            and canonical_hash({k: v for k, v in result.items() if k != 'result_hash'}) == result.get('result_hash'))
    except (TypeError, ValueError):
        return False


def _selected(result):
    """仅取规范结果明确关联的实际产物，不从正文/工具参数/普通读文件推测。"""
    return [i for i, row in enumerate(result.get('artifacts') or [])
            if isinstance(row, dict) and row.get('source') == 'executor_receipt'
            and isinstance(row.get('path'), str) and row['path']
            and isinstance(row.get('sha256'), str)]


class WorkbenchArtifacts:
    def __init__(self, workbench, *, max_total_bytes=None):
        self.workbench = workbench
        self.store = workbench.store
        # 数据根由当前宿主构造的 WorkbenchStore 决定，HTTP 不接受路径或配额。
        self.root = self.store.path.absolute().parent / 'artifact-archive-v1'
        self.max_total_bytes = max_total_bytes
        self._archive = None
        self._archive_lock = threading.Lock()

    def archive_store(self):
        # 此锁仅保护F构造，绝不拿工作台全局锁等目录/数据库初始化。
        with self._archive_lock:
            if self._archive is None:
                self._archive = ArtifactStore(self.root, resolve=self.resolve, max_total_bytes=self.max_total_bytes)
            return self._archive

    def _turn(self, cid, turn_id):
        with self.workbench.lock, self.store.reading() as db:
            conversation = self.store.conversation_meta(cid, db=db)
            try:
                turn = self.store.turn(cid, turn_id, db=db)
            except ValueError as exc:
                if str(exc) != 'record_not_found':
                    raise
                raise ArtifactArchiveError('artifact_reference_unavailable') from exc
        return conversation, turn

    def _scope(self, cid):
        return AgentScope(self.workbench.host.requester, 'angelos:' + cid)

    @staticmethod
    def _record_id(cid, turn_id, task_id, attempt, result_hash):
        return 'artifact-result:' + canonical_hash([cid, turn_id, task_id, attempt, result_hash])

    def _reference(self, cid, turn, result, index):
        return ArtifactReference(self._scope(cid), turn['task_id'], result['attempt'], result['result_hash'], index)

    def _current(self, cid, turn_id, result, workspace, *, original=False):
        """当前下载资格不是工具执行权限；HE 不收回用户自己的历史文件读取权。

        先核对会话/原轮次/原回执，再用当前 scope 取任务及 inspect grant。inspect
        不能授权任意文件，路径仍必须来自此处验证的原结果。迁移后保持原目录快照，
        不把新工作区路径套在旧回执上；已登记旧引用可在新尝试后显式回看。
        """
        conversation, turn = self._turn(cid, turn_id)
        scope = self._scope(cid)
        if (not turn.get('task_id') or not _result_valid(result, scope, turn['task_id'])
                or (turn.get('workspace_snapshot') or {}) != workspace):
            raise ArtifactArchiveError('artifact_access_denied')
        self.store.read('workspace', conversation['workspaceId'])
        port = self.workbench.port(cid)
        service = getattr(port, '_service', None)
        if service is None:
            raise ArtifactArchiveError('artifact_authorization_unavailable')
        with service._lock:
            task = service._get(scope, turn['task_id'])
            requests = task.get('requests') or []
            if (not requests or requests[0].get('message_id') != turn_id
                    or task.get('execution_attempt', 0) < result['attempt']
                    or task.get('revision', 0) < result['version']):
                raise ArtifactArchiveError('artifact_access_denied')
            grant = service._grant(scope, task, 'inspect')
            if original and (turn.get('result') != result or port.result(turn['task_id']) != result):
                raise ArtifactArchiveError('artifact_reference_conflict')
            if not grant.still_authorized():
                raise ArtifactArchiveError('artifact_access_denied')
        # 授权读取结束后再核对会话仍存在、原绑定未被改写；不在服务锁内反拿工作台锁。
        _, current = self._turn(cid, turn_id)
        if current.get('task_id') != turn['task_id'] or (current.get('workspace_snapshot') or {}) != workspace:
            raise ArtifactArchiveError('artifact_access_denied')
        return current

    def _record(self, cid, turn_id, attempt, result_hash):
        _, turn = self._turn(cid, turn_id)
        key = self._record_id(cid, turn_id, turn.get('task_id'), attempt, result_hash)
        if not any(row.get('record_id') == key and row.get('attempt') == attempt
                   and row.get('result_hash') == result_hash for row in turn.get('artifact_history', [])):
            raise ArtifactArchiveError('artifact_reference_unavailable')
        row = self.store.read('artifact_result', key)
        result = row.get('result') or {}
        if (row.get('schema_version') != 1 or row.get('conversationId') != cid or row.get('turnId') != turn_id
                or result.get('attempt') != attempt or result.get('result_hash') != result_hash):
            raise ArtifactArchiveError('artifact_reference_conflict')
        self._current(cid, turn_id, result, row.get('workspace_snapshot') or {})
        return turn, row

    def resolve(self, reference, operation):
        """F 每次调用都重查当前来源；不缓存 grant，不使用固定 True 回调。"""
        try:
            if self.workbench.stop.is_set():
                return None
            cid = reference.scope.session.removeprefix('angelos:')
            with self.workbench.lock:
                if reference.scope != self._scope(cid):
                    return None
                # 索引定位仍要求唯一原轮次；查询失败/多匹配由外层按原拒绝规则处理。
                turn_id = self.store.turn_for_task(cid, reference.task_id)['id']
                turn, row = self._record(cid, turn_id, reference.attempt, reference.result_hash)
                if reference.artifact_index not in _selected(row['result']):
                    return None
                if self._reference(cid, turn, row['result'], reference.artifact_index) != reference:
                    return None
                artifact = copy.deepcopy(row['result']['artifacts'][reference.artifact_index])
                workspace = copy.deepcopy(row['workspace_snapshot'])
            def still_authorized():
                # 回调再次经过完整 resolver 的当前身份/来源检查，但不递归调用回调。
                return self.resolve(reference, operation) is not None
            return ArtifactAccess(artifact, workspace, still_authorized)
        except Exception:
            return None

    def register(self, cid, turn_id):
        """先核对真实当前结果，再原子保存原引用及一次自动观察意图；事务内不调用宿主。"""
        _, turn = self._turn(cid, turn_id)
        result = copy.deepcopy(turn.get('result') or {})
        workspace = copy.deepcopy(turn.get('workspace_snapshot') or {})
        self._current(cid, turn_id, result, workspace, original=True)
        indexes = _selected(result)
        if not indexes:
            return None, False
        key = self._record_id(cid, turn_id, turn['task_id'], result['attempt'], result['result_hash'])
        with self.workbench.lock, self.store.transaction() as db:
            saved_turn = self.store.turn(cid, turn_id, db=db)
            if saved_turn.get('result') != result or (saved_turn.get('workspace_snapshot') or {}) != workspace:
                raise ArtifactArchiveError('artifact_reference_conflict')
            existing = db.execute("SELECT 1 FROM items WHERE kind='artifact_result' AND id=?", (key,)).fetchone()
            if existing:
                row = self.store.get(db, 'artifact_result', key)
                if row.get('result') != result or row.get('workspace_snapshot') != workspace:
                    raise ArtifactArchiveError('artifact_reference_conflict')
                # 另一工作台观察者可能先保存原结果、后覆盖了指针；只恢复已核实的
                # 同一引用，绝不重跑已领取的自动归档，也不覆盖原历史内容。
                if not any(saved.get('record_id') == key for saved in saved_turn.get('artifact_history', [])):
                    saved_turn.setdefault('artifact_history', []).append({
                        'record_id': key, 'task_id': turn['task_id'], 'attempt': result['attempt'],
                        'result_hash': result['result_hash']})
                    self.store.put_turn(db, cid, saved_turn)
                return row, False
            row = {'schema_version': 1, 'id': key, 'conversationId': cid, 'turnId': turn_id,
                   'result': result, 'workspace_snapshot': workspace, 'observed_at': time.time(),
                   'observations': {str(i): {'status': 'unavailable', 'downloadable': False,
                       'reason': 'artifact_archive_incomplete'} for i in indexes}}
            self.store.put(db, 'artifact_result', row)
            saved_turn.setdefault('artifact_history', []).append({
                'record_id': key, 'task_id': turn['task_id'], 'attempt': result['attempt'],
                'result_hash': result['result_hash']})
            self.store.put_turn(db, cid, saved_turn)
        return row, True

    def _save_observation(self, row, index, observation):
        def update(value):
            value['observations'][str(index)] = copy.deepcopy(observation)
        self.store.change('artifact_result', row['id'], update)

    def _capture(self, cid, turn, row, index):
        reference = self._reference(cid, turn, row['result'], index)
        try:
            observation = self.archive_store().archive(reference)
        except Exception as exc:
            # F构造本身也可能失败；HTTP仍返回完整描述形状，不泄露未重新校验的摘要/大小。
            observation = {'schema_version': 1, 'artifact_id': reference.artifact_id,
                'task_id': reference.task_id, 'attempt': reference.attempt,
                'scope': {'requester': reference.scope.requester, 'session': reference.scope.session},
                'sha256': None, 'size': None, 'status': 'unavailable', 'downloadable': False,
                'reason': getattr(exc, 'code', 'artifact_archive_unavailable')}
        self._save_observation(row, index, observation)
        return observation

    def reject_registered(self, record_id, reason):
        """队列容量/关闭只写独立观察；保留原引用供用户显式重试，不触碰会话和业务结果。"""
        row = self.store.read('artifact_result', record_id)
        for index in _selected(row['result']):
            self._save_observation(row, index, {'status': 'unavailable', 'downloadable': False,
                'reason': reason, 'retryable': True})

    def capture_registered(self, cid, turn_id, record_id):
        """后台处理已保存的原引用；只在取身份/写观察时持锁，文件读写不持工作台锁。"""
        try:
            # 队列只持有ID；最多两个归档线程加载原结果，避免积压整个结果正文。
            row = self.store.read('artifact_result', record_id)
            if row.get('conversationId') != cid or row.get('turnId') != turn_id:
                return
            if self.workbench._artifact_stopping.is_set():
                self.reject_registered(record_id, 'artifact_archive_canceled')
                return
            _, turn = self._turn(cid, turn_id)
            for index in _selected(row['result']):
                self._capture(cid, turn, row, index)
        except Exception:
            # 原引用留有 incomplete 观察；删除/关闭/存储故障不能导致自动循环重试。
            return

    def manifest(self, cid, turn_id):
        """仅返回原引用与上次观察；不调用 F.describe 校验文件，不伪称实时下载资格。"""
        _, turn = self._turn(cid, turn_id)
        records = []
        for saved in turn.get('artifact_history', []):
            _, row = self._record(cid, turn_id, saved['attempt'], saved['result_hash'])
            records.append(row)
        result = turn.get('result') or {}
        if result and not any(row['result']['result_hash'] == result.get('result_hash') for row in records):
            self._current(cid, turn_id, result, turn.get('workspace_snapshot') or {}, original=True)
            records.append({'result': result, 'observations': {}, 'observed_at': None})
        items = []
        for row in records:
            for index in _selected(row['result']):
                reference = self._reference(cid, turn, row['result'], index)
                items.append({'artifact_id': reference.artifact_id, 'task_id': reference.task_id,
                    'attempt': reference.attempt, 'result_hash': reference.result_hash, 'index': index,
                    'observed_at': row['observed_at'],
                    'observation': row['observations'].get(str(index)), 'requires_revalidation': True})
        return {'schema_version': 1, 'items': items}

    def operate(self, cid, turn_id, attempt, result_hash, index, *, operation):
        """历史 API 只接收原身份定位；旧结果只在显式 archive 时登记并补建。"""
        if operation not in {'archive', 'read', 'describe'}:
            raise ArtifactArchiveError('artifact_operation_invalid')
        if operation == 'archive' and self.workbench._artifact_stopping.is_set():
            raise ArtifactArchiveError('artifact_archive_stopped')
        if operation == 'archive':
            try:
                turn, row = self._record(cid, turn_id, attempt, result_hash)
            except ArtifactArchiveError as exc:
                if exc.code != 'artifact_reference_unavailable':
                    raise
                _, current = self._turn(cid, turn_id)
                result = current.get('result') or {}
                if (result.get('attempt'), result.get('result_hash')) != (attempt, result_hash):
                    raise ArtifactArchiveError('artifact_reference_unavailable')
                if index not in _selected(result):
                    raise ArtifactArchiveError('artifact_reference_unavailable')
                row, _ = self.register(cid, turn_id)
                if row is None:
                    raise ArtifactArchiveError('artifact_reference_unavailable')
                turn, row = self._record(cid, turn_id, attempt, result_hash)
        else:
            turn, row = self._record(cid, turn_id, attempt, result_hash)
        if index not in _selected(row['result']):
            raise ArtifactArchiveError('artifact_reference_unavailable')
        reference = self._reference(cid, turn, row['result'], index)
        if operation == 'archive':
            return self._capture(cid, turn, row, index)
        archives = self.archive_store()
        return archives.read(reference) if operation == 'read' else archives.describe(reference)
