"""CLI 提交定位记录；每个请求一个原子文件，多个终端不共享可覆盖的总索引。

只存端点、会话/轮次、请求摘要与状态，不保存正文、令牌或模型凭据。记录必须在
发送前落盘；连接中断后仅供查询，绝不作为自动重放队列。目录/文件为用户私有。
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from .client import CLIError


class State:
    def __init__(self, directory=None):
        root = Path(directory) if directory else Path(os.environ.get('XDG_STATE_HOME') or Path.home()/'.local/state')/'angelos-cli'
        self.root = root.expanduser()

    def path(self, endpoint, reference):
        digest = hashlib.sha256((endpoint + '\n' + reference).encode()).hexdigest()
        if reference.startswith('inbox/'):
            cid = reference.split('/', 2)[1]
            return self.root/(self.inbox_prefix(endpoint, cid) + digest + '.json')
        return self.root/(digest + '.json')

    @staticmethod
    def inbox_prefix(endpoint, cid):
        # 接回单个会话时只打开该会话的输入定位文件。
        return 'inbox-' + hashlib.sha256((endpoint + '\n' + cid).encode()).hexdigest() + '-'

    def remember(self, endpoint, cid, tid, *, text='', task_id='', state='pending'):
        ref = cid + '/' + tid
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if self.root.is_symlink():
            raise CLIError('state_directory_symlink')
        # 不覆盖指向其他位置的既有记录；原子替换也不会跟随文件符号链接。
        row = {'endpoint': endpoint, 'reference': ref, 'conversation_id': cid, 'turn_id': tid,
               'task_id': task_id, 'state': state, 'updated': time.time()}
        old = self.read(endpoint, ref)
        if old:
            row['text_sha256'] = old.get('text_sha256', '')
            if text and row['text_sha256'] and hashlib.sha256(text.encode()).hexdigest() != row['text_sha256']:
                raise CLIError('idempotency_key_conflict')
            row['task_id'] = task_id or old.get('task_id', '')
        elif text:
            row['text_sha256'] = hashlib.sha256(text.encode()).hexdigest()
        self.write(row)

    def write(self, row):
        """在同目录原子替换单份记录；临时文件由 mkstemp 设为用户私有。"""
        path = self.path(row['endpoint'], row['reference'])
        fd, temporary = tempfile.mkstemp(prefix='.request-', dir=self.root)
        try:
            with os.fdopen(fd, 'w') as stream:
                json.dump(row, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def read(self, endpoint, reference):
        path = self.path(endpoint, reference)
        if path.is_symlink():
            raise CLIError('state_record_symlink')
        if not path.exists():
            return {}
        if path.stat().st_size > 8192:
            raise CLIError('state_record_invalid')
        try:
            row = json.loads(path.read_text())
        except ValueError:
            raise CLIError('state_record_invalid') from None
        if not isinstance(row, dict) or row.get('endpoint') != endpoint or row.get('reference') != reference:
            raise CLIError('state_record_invalid')
        return row

    def rows(self, endpoint, *, inbox_cid=None):
        if not self.root.exists():
            return []
        result = []
        prefix = self.inbox_prefix(endpoint, inbox_cid) if inbox_cid is not None else ''
        for path in self.root.glob(prefix + '*.json'):
            if path.is_symlink() or path.stat().st_size > 8192:
                continue
            try:
                row = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(row, dict) and row.get('endpoint') == endpoint:
                result.append(row)
        return sorted(result, key=lambda row: row.get('updated', 0), reverse=True)
