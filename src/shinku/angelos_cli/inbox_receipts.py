"""排队与插入共用本机定位记录。只有发送入口发 POST，恢复与列举只按原键 GET。"""
from contextlib import contextmanager
import hashlib
import os
import time

from .client import CLIError, component

FINAL = {'sent', 'provided', 'withdrawn', 'undelivered'}


@contextmanager
def _locked(state):
    # 锁目录 inode，使多终端同时核对时迟到的首次确认不能覆盖已经确认的终态。
    import fcntl
    state.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(state.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def _record(state, intent, status, host='', reason=''):
    with _locked(state) as directory:
        previous = state.read(intent['endpoint'], intent['reference'])
        if previous:
            if status == 'pending':
                raise CLIError('idempotency_key_conflict', '本机已经登记过该输入定位。')
            if previous['state'] == 'rejected' or previous.get('host_state') in FINAL:
                return previous
            if previous['state'] == 'confirmed' and host not in FINAL:
                # 非终态可能在 paused/queued 间往返。展示本次查询值，磁盘保留首次确认。
                return previous
        row = {**intent, 'state': status, 'host_state': host, 'reason': reason, 'updated': time.time()}
        state.write(row)
        os.fsync(directory)
        return row


def send_input(session, cid, payload):
    client, state = session.client, session.state
    key = payload['key']
    intent = dict(endpoint=client.endpoint, reference=f'inbox/{cid}/{key}', conversation_id=cid,
                  kind='inbox', key=key, mode=payload['mode'], target=payload['target'],
                  attempt=payload['attempt'], text_sha256=hashlib.sha256(payload['text'].encode()).hexdigest())
    api = f'/conversations/{component(cid)}/inbox'
    try:
        _record(state, intent, 'pending')
    except OSError as exc:
        raise CLIError('input_record_unavailable', '输入定位未能落盘，请检查本机状态目录。') from exc
    try:
        receipt = client.post(api, payload).get('receipt')
        if not isinstance(receipt, dict) or receipt.get('key') != key or not isinstance(receipt.get('state'), str) or not receipt['state']:
            raise CLIError('submission_unknown', '宿主回执无法核对。')
        _record(state, intent, 'confirmed', receipt['state'])
        return receipt
    except CLIError as exc:
        if exc.code != 'submission_unknown' and exc.details.get('http_status') in (400, 403, 404, 409, 422):
            try:
                _record(state, intent, 'rejected', reason=exc.code)
            except OSError:
                # 已有发送前定位；向用户保留宿主的确切拒绝原因。
                pass
        raise
    except OSError as exc:
        raise CLIError('submission_unknown', '回执落盘失败，原定位已保留。') from exc


def requests(client, state, *, cid=None, inputs_only=False):
    """查原记录并返回本次核对结果。查无记录及暂时离线都保留原定位。"""
    result = []
    unavailable = None
    for row in state.rows(client.endpoint, inbox_cid=cid if inputs_only else None):
        if cid is not None and row['conversation_id'] != cid:
            continue
        if row.get('kind') != 'inbox':
            if not inputs_only:
                result.append(row)
            continue
        if row['state'] == 'rejected' or row.get('host_state') in FINAL:
            if not inputs_only:
                result.append(row)
            continue
        try:
            if unavailable:
                raise unavailable
            path = f"/conversations/{component(row['conversation_id'])}/inbox/{component(row['key'])}"
            data = client.get(path)
            if 'receipt' not in data:
                raise CLIError('invalid_response')
            receipt = data['receipt']
            if receipt is None:
                result.append({**row, 'lookup': 'not_found'})
                continue
            if (not isinstance(receipt, dict) or not isinstance(receipt.get('state'), str)
                    or any(receipt.get(k) != row[k] for k in ('key', 'mode', 'target', 'attempt', 'text_sha256'))):
                raise CLIError('receipt_mismatch')
            host = receipt['state']
            saved = _record(state, row, 'confirmed', host, receipt.get('reason', ''))
            if saved.get('host_state') not in FINAL:
                saved = {**saved, 'host_state': host, 'reason': receipt.get('reason', '')}
            result.append({**saved, 'lookup': 'found'})
        except (CLIError, OSError) as exc:
            code = exc.code if isinstance(exc, CLIError) else 'input_record_unavailable'
            if code == 'connection_failed':
                unavailable = exc
            result.append({**row, 'lookup': 'unavailable', 'lookup_error': code})
    return result
