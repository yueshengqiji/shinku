"""宿主显式交付的历史字节副本；不拥有任务状态、执行权或新的文件授权。

阅读顺序：ArtifactReference / ArtifactAccess → archive / describe / read。
宿主从可信原结果构造引用，并在每次 resolve 时核对当前会话、任务、尝试、原结果
和文件资格；这里不扫描工具读文件或模型正文。SQLite 只持有引用和去重目录，
不是权限账本。原文件下载仍由 artifact_file.read_artifact 按当前磁盘内容处理。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import stat
import uuid

from shinku.agent_runtime.contracts import AgentScope, canonical_hash
from .artifact_file import MAX_ARTIFACT_BYTES, read_artifact


_DIGEST = re.compile(r'[0-9a-f]{64}\Z')
_DB = 'catalog.sqlite3'
_SCHEMA = 1


class ArtifactArchiveError(ValueError):
    """只暴露稳定原因码；不把本地存储路径或底层异常送给浏览器。"""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class ArtifactReference:
    """可信宿主绑定的原结果/产物身份；artifact_id 仅是索引，不是下载凭证。"""

    scope: AgentScope
    task_id: str
    attempt: int
    result_hash: str
    artifact_index: int

    def __post_init__(self):
        if (not isinstance(self.scope, AgentScope)
                or not isinstance(self.task_id, str) or not self.task_id.strip() or len(self.task_id) > 256
                or type(self.attempt) is not int or not 1 <= self.attempt <= 2**63 - 1
                or not isinstance(self.result_hash, str) or not _DIGEST.fullmatch(self.result_hash)
                or type(self.artifact_index) is not int or not 0 <= self.artifact_index <= 2**63 - 1):
            raise ArtifactArchiveError('artifact_reference_invalid')

    @property
    def artifact_id(self) -> str:
        return 'artifact:' + canonical_hash(self.identity())

    def identity(self) -> dict:
        return {'requester': self.scope.requester, 'session': self.scope.session,
                'task_id': self.task_id, 'attempt': self.attempt,
                'result_hash': self.result_hash, 'artifact_index': self.artifact_index}


@dataclass(frozen=True)
class ArtifactAccess:
    """resolve 返回的可信原回执及工作区；still_authorized 必须检查当前资格。

    原路径可以已删除，但该回执仍须来自宿主保存的原结果；撤销资格后必须拒绝。
    回调不能只核对这里保存的摘要，必须沿用宿主当前的任务与文件访问边界。
    """

    artifact: Mapping
    workspace: Mapping
    still_authorized: Callable[[], bool]


@dataclass(frozen=True)
class _Source:
    artifact: dict
    workspace: dict
    sha256: str
    declared_size: int | None
    name: str
    fingerprint: str
    check: Callable[[], bool]


def _check_access(check):
    try:
        allowed = check()
    except Exception as exc:
        raise ArtifactArchiveError('artifact_authorization_unavailable') from exc
    if allowed is not True:
        raise ArtifactArchiveError('artifact_access_denied')


def _storage_error(exc):
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
        return ArtifactArchiveError('artifact_store_capacity')
    code = getattr(exc, 'sqlite_errorcode', 0) & 255
    if code == sqlite3.SQLITE_FULL:
        return ArtifactArchiveError('artifact_store_capacity')
    if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return ArtifactArchiveError('artifact_store_busy')
    if code in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
        return ArtifactArchiveError('artifact_store_corrupt')
    return ArtifactArchiveError('artifact_store_unavailable')


class ArtifactStore:
    """私有归档目录由宿主传入；仅 archive 写入，不修改原文件、原结果或任务。

    max_total_bytes 限制已提交的去重字节总量；临时文件/崩溃孤件仍占磁盘，实际
    ENOSPC/EDQUOT 也明确失败。初版不自动删除历史或孤件。目录不可交给工具写入。
    使用 POSIX no-follow 和 Linux /proc/self/fd 锚定 SQLite 路径，与本宿主平台一致。
    """

    def __init__(self, root: Path | str, *,
                 resolve: Callable[[ArtifactReference, str], ArtifactAccess | None],
                 max_total_bytes: int | None = None):
        self.root = Path(root)
        if (not self.root.is_absolute() or '..' in self.root.parts or self.root == Path('/')
                or not callable(resolve)
                or (max_total_bytes is not None
                    and (type(max_total_bytes) is not int or max_total_bytes < 0))):
            raise ArtifactArchiveError('artifact_store_configuration_invalid')
        self.resolve = resolve
        self.max_total_bytes = max_total_bytes
        try:
            with self._tree(create=True) as (root_fd, _):
                with self._connection(root_fd, initialize=True):
                    pass
        except (OSError, sqlite3.Error) as exc:
            raise _storage_error(exc) from exc

    def archive(self, reference: ArtifactReference) -> dict:
        """显式保存已核实回执的字节；旧引用幂等，失败仅返回观察结果，不重跑业务。"""
        return self._observe(reference, archive=True)

    def describe(self, reference: ArtifactReference) -> dict:
        """每次重核权限和实际副本；元数据存在不等于可下载，不触发补建。"""
        return self._observe(reference, archive=False)

    def read(self, reference: ArtifactReference) -> tuple[str, bytes]:
        """读取历史副本；失败抛 ArtifactArchiveError，永不回退到可变原文件。"""
        source = self._source(reference, 'read')
        try:
            with self._tree() as (root_fd, objects_fd), self._connection(root_fd) as db:
                row = self._reference(db, reference, source)
                if row is None:
                    raise ArtifactArchiveError('artifact_not_archived')
                data = self._read_blob(objects_fd, source.sha256, row['size'])
            _check_access(source.check)
            return source.name, data
        except (OSError, sqlite3.Error) as exc:
            raise _storage_error(exc) from exc

    def _observe(self, reference, *, archive):
        if not isinstance(reference, ArtifactReference):
            raise ArtifactArchiveError('artifact_reference_invalid')
        source = None
        try:
            source = self._source(reference, 'archive' if archive else 'describe')
            with self._tree() as (root_fd, objects_fd), self._connection(root_fd) as db:
                row = self._reference(db, reference, source)
                if row is None and archive:
                    row = self._archive(db, objects_fd, reference, source)
                if row is None:
                    raise ArtifactArchiveError('artifact_not_archived')
                self._read_blob(objects_fd, source.sha256, row['size'])
            _check_access(source.check)
            return self._description(reference, source, size=row['size'])
        except (ArtifactArchiveError, OSError, sqlite3.Error) as exc:
            error = exc if isinstance(exc, ArtifactArchiveError) else _storage_error(exc)
            # 出错路径也重核撤销，避免在权限丢失后暴露已保存的摘要或大小。
            if source is not None:
                try:
                    _check_access(source.check)
                except ArtifactArchiveError as denied:
                    error = denied
            if error.code in ('artifact_access_denied', 'artifact_authorization_unavailable'):
                source = None
            return self._description(reference, source, reason=error.code)

    @staticmethod
    def _description(reference, source, *, size=None, reason=None):
        return {'schema_version': 1, 'artifact_id': reference.artifact_id,
                'sha256': source.sha256 if source else None,
                'size': size if size is not None else (source.declared_size if source else None),
                'task_id': reference.task_id, 'attempt': reference.attempt,
                'scope': {'requester': reference.scope.requester, 'session': reference.scope.session},
                'status': 'archived' if reason is None else (
                    'not_archived' if reason == 'artifact_not_archived' else 'unavailable'),
                'downloadable': reason is None, 'reason': reason}

    def _source(self, reference, operation):
        if not isinstance(reference, ArtifactReference):
            raise ArtifactArchiveError('artifact_reference_invalid')
        try:
            access = self.resolve(reference, operation)
        except Exception as exc:
            raise ArtifactArchiveError('artifact_authorization_unavailable') from exc
        if access is None:
            raise ArtifactArchiveError('artifact_access_denied')
        if (not isinstance(access, ArtifactAccess) or not callable(access.still_authorized)
                or not isinstance(access.artifact, Mapping) or not isinstance(access.workspace, Mapping)):
            raise ArtifactArchiveError('artifact_authorization_unavailable')
        _check_access(access.still_authorized)
        raw = access.artifact.get('path')
        sha = access.artifact.get('sha256')
        size = access.artifact.get('bytes')
        if (not isinstance(raw, str) or not raw or '\0' in raw
                or not isinstance(sha, str) or not _DIGEST.fullmatch(sha)
                or (size is not None and (type(size) is not int or not 0 <= size <= MAX_ARTIFACT_BYTES))):
            raise ArtifactArchiveError('artifact_receipt_invalid')
        workspace = '' if Path(raw).is_absolute() else access.workspace.get('path')
        if not isinstance(workspace, str) or (not Path(raw).is_absolute() and not Path(workspace).is_absolute()):
            raise ArtifactArchiveError('artifact_receipt_invalid')
        try:
            raw.encode('utf-8')
            workspace.encode('utf-8')
        except UnicodeError as exc:
            raise ArtifactArchiveError('artifact_receipt_invalid') from exc
        # 只保留原回执定位所需字段，防止宿主可变字典在授权之后改变读取对象。
        artifact = {'path': raw, 'sha256': sha, 'bytes': size}
        return _Source(artifact, {'path': workspace}, sha, size, Path(raw).name,
                       canonical_hash({'artifact': artifact, 'workspace': workspace}), access.still_authorized)

    @contextmanager
    def _tree(self, *, create=False):
        root_fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
        objects_fd = None
        try:
            for part in self.root.parts[1:]:
                if create:
                    try:
                        os.mkdir(part, 0o700, dir_fd=root_fd)
                    except FileExistsError:
                        pass
                child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
                os.close(root_fd)
                root_fd = child
            info = os.fstat(root_fd)
            if info.st_uid != os.getuid() or info.st_mode & 0o022:
                raise ArtifactArchiveError('artifact_store_unavailable')
            if create:
                try:
                    os.mkdir('objects', 0o700, dir_fd=root_fd)
                except FileExistsError:
                    pass
            objects_fd = os.open('objects', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
            yield root_fd, objects_fd
        finally:
            if objects_fd is not None:
                os.close(objects_fd)
            os.close(root_fd)

    @contextmanager
    def _connection(self, root_fd, *, initialize=False):
        # SQLite 没有 Python no-follow 参数；先拒绝链接，再用目录 fd 锚定私有目录。
        # 该目录只能由可信宿主持有，不能当作业务工作区开放给工具或其他写入者。
        for name in (_DB, _DB + '-journal', _DB + '-wal', _DB + '-shm'):
            try:
                info = os.stat(name, dir_fd=root_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ArtifactArchiveError('artifact_store_unavailable')
        flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_CREAT if initialize else 0)
        fd = os.open(_DB, flags, 0o600, dir_fd=root_fd)
        db = None
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise ArtifactArchiveError('artifact_store_unavailable')
            db = sqlite3.connect(f'file:/proc/self/fd/{root_fd}/{_DB}?mode=rw',
                                 uri=True, isolation_level=None, timeout=5)
            after = os.stat(_DB, dir_fd=root_fd, follow_symlinks=False)
            if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                raise ArtifactArchiveError('artifact_store_unavailable')
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA synchronous=FULL')
            if initialize:
                db.execute('BEGIN IMMEDIATE')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version == 0 and initialize:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchone():
                    raise ArtifactArchiveError('artifact_store_schema_unsupported')
                db.execute('CREATE TABLE blobs (sha256 TEXT PRIMARY KEY, size INTEGER NOT NULL CHECK(size>=0))')
                db.execute('''CREATE TABLE refs (
                    artifact_id TEXT PRIMARY KEY, requester TEXT NOT NULL, session TEXT NOT NULL,
                    task_id TEXT NOT NULL, attempt INTEGER NOT NULL, result_hash TEXT NOT NULL,
                    artifact_index INTEGER NOT NULL, fingerprint TEXT NOT NULL, name TEXT NOT NULL,
                    sha256 TEXT NOT NULL REFERENCES blobs(sha256), size INTEGER NOT NULL CHECK(size>=0))''')
                db.execute(f'PRAGMA user_version={_SCHEMA}')
            elif version != _SCHEMA:
                raise ArtifactArchiveError('artifact_store_schema_unsupported')
            if initialize:
                db.commit()
                os.fsync(root_fd)
            yield db
        finally:
            if db is not None:
                db.close()  # 未提交的失败/中断事务回滚；不撤销已提交的历史版本。
            os.close(fd)

    @staticmethod
    def _reference(db, reference, source):
        row = db.execute('SELECT * FROM refs WHERE artifact_id=?', (reference.artifact_id,)).fetchone()
        if row is None:
            return None
        if (any(row[key] != value for key, value in reference.identity().items())
                or row['sha256'] != source.sha256 or row['fingerprint'] != source.fingerprint
                or row['name'] != source.name):
            raise ArtifactArchiveError('artifact_reference_conflict')
        size = row['size']
        blob = db.execute('SELECT size FROM blobs WHERE sha256=?', (source.sha256,)).fetchone()
        if (type(size) is not int or not 0 <= size <= MAX_ARTIFACT_BYTES
                or blob is None or blob['size'] != size
                or (source.declared_size is not None and size != source.declared_size)):
            raise ArtifactArchiveError('artifact_store_corrupt')
        return row

    @staticmethod
    def _read_blob(objects_fd, sha, size):
        try:
            fd = os.open(sha, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=objects_fd)
            with os.fdopen(fd, 'rb') as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ArtifactArchiveError('artifact_blob_unavailable')
                data = stream.read(MAX_ARTIFACT_BYTES + 1)
        except OSError as exc:
            raise ArtifactArchiveError('artifact_blob_unavailable') from exc
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise ArtifactArchiveError('artifact_blob_corrupt')
        return data

    @staticmethod
    def _write_pending(objects_fd, data):
        name = '.pending-' + uuid.uuid4().hex
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=objects_fd)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fchmod(stream.fileno(), 0o400)
                os.fsync(stream.fileno())
        except BaseException:
            os.unlink(name, dir_fd=objects_fd)
            raise
        return name

    def _publish_blob(self, objects_fd, pending, sha, size):
        try:
            # 硬链接创建不覆盖已有摘要对象；已存在时必须核对，不能以新数据修补损坏。
            os.link(pending, sha, src_dir_fd=objects_fd, dst_dir_fd=objects_fd, follow_symlinks=False)
        except FileExistsError:
            self._read_blob(objects_fd, sha, size)
        os.fsync(objects_fd)

    @staticmethod
    def _insert_reference(db, reference, source, size):
        db.execute('INSERT INTO refs VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                   (reference.artifact_id, *reference.identity().values(), source.fingerprint,
                    source.name, source.sha256, size))

    def _archive(self, db, objects_fd, reference, source):
        try:
            _, data = read_artifact(source.artifact, source.workspace)
        except ValueError as exc:
            reason = str(exc)
            if reason not in ('artifact_unavailable', 'artifact_changed_or_oversized'):
                reason = 'artifact_unavailable'
            raise ArtifactArchiveError(reason) from exc
        size = len(data)
        if source.declared_size is not None and size != source.declared_size:
            raise ArtifactArchiveError('artifact_size_mismatch')
        _check_access(source.check)
        pending = self._write_pending(objects_fd, data)
        try:
            # 宿主回调和原文件读取都在 SQLite 写锁外，避免宿主锁/数据库锁互相等待。
            _check_access(source.check)
            db.execute('BEGIN IMMEDIATE')
            try:
                existing = self._reference(db, reference, source)
                if existing is None:
                    blob = db.execute('SELECT size FROM blobs WHERE sha256=?', (source.sha256,)).fetchone()
                    if blob is None:
                        used = db.execute('SELECT COALESCE(SUM(size),0) FROM blobs').fetchone()[0]
                        if self.max_total_bytes is not None and used + size > self.max_total_bytes:
                            raise ArtifactArchiveError('artifact_store_capacity')
                        self._publish_blob(objects_fd, pending, source.sha256, size)
                        db.execute('INSERT INTO blobs VALUES (?,?)', (source.sha256, size))
                    else:
                        if blob['size'] != size:
                            raise ArtifactArchiveError('artifact_store_corrupt')
                        self._read_blob(objects_fd, source.sha256, size)
                    self._insert_reference(db, reference, source, size)
                # 先持久化字节，再原子提交引用；崩溃最多留下不可下载的临时文件/孤件。
                db.commit()
            except BaseException:
                db.rollback()
                raise
        finally:
            os.unlink(pending, dir_fd=objects_fd)
        # 提交期间撤销时可保留私有副本，但此调用与今后的读取必须拒绝交付。
        _check_access(source.check)
        return self._reference(db, reference, source)
