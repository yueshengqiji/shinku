"""回忆追问可以沿上一轮定位同一材料的历史发言；不打开附件或执行其中的指令。"""
import re

from .sources import connection


# 识别没有新对象的核对请求。这个线索只启用补查，不决定历史说法是否属实。
_RECHECK = re.compile(r"(?:再|重新|仔细|好好|认真)(?:给我|帮我|仔细|好好|认真|再)*"
                      r"(?:想想|想一想|回想|回忆|查查|查一查|找找|核对|想)(?:一下|一遍|看|呢|嘛|呀|啊|吧|啦|哦)*[\s。？！!?～~]*$")
_FILE = re.compile(r"([\w-]+\.(?:jpe?g|png|webp|gif|bmp))(?![\w.])", re.I | re.ASCII)
# 引号或代码标记给出了文件名边界，中文和空格也可完整保留。
_QUOTED_FILE = re.compile(r"""[`"'“‘]([^`"'“”‘’/\\\r\n]{1,180}\.(?:jpe?g|png|webp|gif|bmp))[`"'”’]""", re.I)
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,63}")


def asks_to_recheck(query):
    if len(query) > 60:
        return False
    match = _RECHECK.search(query)
    if not match:
        return False
    prefix = query[:match.start()].strip()
    return bool(re.fullmatch(r"(?:[^，,。？！!?]{1,8}[，,、]\s*)?(?:(?:[^，,。？！!?]{1,5})?你|请|帮我|给我)?", prefix)
                and not re.search(r"不|别|换|无需", prefix))


def locator_words(text):
    return tuple(dict.fromkeys(_TOKEN.findall(text[:320])))[:6]


def named_images(text):
    text = text[:1000]
    quoted = {m[1].lower() for m in _QUOTED_FILE.finditer(text)}
    return quoted | {m[1].lower() for m in _FILE.finditer(_QUOTED_FILE.sub(" ", text))}


def image_links(record):
    """仅取有宿主来源和就绪信息的引用；文件名相同本身不能证明同次上传。"""
    refs = record.metadata.get('attachment_refs')
    if not isinstance(refs, (list, tuple)):
        return {}
    return {(ref['reference'].lower(), ref['source_message_id']): ref['reference_kind']
            for ref in refs if isinstance(ref, dict)
            and ref.get('kind') == 'image' and str(ref.get('ready')).lower() == 'true'
            and isinstance(ref.get('source_message_id'), str) and ref['source_message_id']
            and isinstance(ref.get('reference'), str) and ref['reference']
            and ref.get('reference_kind') in ('direct', 'inherited')}


def attachment_exchange(projector, request, deadline, names, cutoff, pairs_for, read):
    """定位确实随这些图片作答的原件。同名多次上传、来源撤回或送达不完整时不自动选择。"""
    if not names or len(names) > 8:
        return (), ()
    marks = ','.join('?' for _ in names)
    with connection(projector.store, deadline) as conn:
        rows = conn.execute(f"""WITH refs AS (
                SELECT e.source_id, CASE WHEN a.type='object' THEN a.value ELSE '{{}}' END AS ref
                FROM memory_events e, json_each(e.metadata_json,'$.attachment_refs') a
            WHERE e.scope=? AND e.status='active' AND e.created_at<? AND e.source_id LIKE 'turn:%:assistant'
            AND json_extract(e.metadata_json,'$.requester_id')=?
                AND json_type(e.metadata_json,'$.attachment_refs')='array'
            ) SELECT source_id FROM refs WHERE json_extract(ref,'$.kind')='image'
            AND lower(json_extract(ref,'$.reference')) IN ({marks})
            GROUP BY source_id HAVING count(DISTINCT lower(json_extract(ref,'$.reference')))=?
            AND max(json_extract(ref,'$.reference_kind')='direct')=1 LIMIT 2""",
            (request.scope, cutoff, request.requester, *sorted(names), len(names))).fetchall()
    if len(rows) != 1:
        return (), ()
    pairs = pairs_for([rows[0][0].removesuffix(':assistant')])
    if not pairs:
        return (), ()
    user, reply = pairs[0]
    links = {key: kind for key, kind in image_links(reply).items() if key[0] in names}
    if {key[0] for key in links} != names or not any(
            kind == 'direct' and mid == user.metadata.get('message_id') for (_, mid), kind in links.items()):
        return (), ()
    # 每个引用都要回到同会话原始入站消息，并将其版本交给回复发布检查。
    mids = sorted({mid for _, mid in links})
    if len(mids) > 8:
        return (), ()
    keys = [f"turn:{request.scope.split(':', 1)[1]}:{mid}" for mid in mids]
    with connection(projector.store, deadline) as conn:
        marks = ','.join('?' for _ in keys)
        handles = ['event:' + row[0] for row in conn.execute(
            f"SELECT event_id FROM memory_events WHERE scope=? AND source_id IN ({marks})", (request.scope, *keys))]
    origins = read(handles)
    direct = {key for row in origins if row.metadata.get('sender_id') == request.requester
              and row.metadata.get('role') in ('user', '', None) and row.metadata.get('reading_representation') == 'source'
              and row.created_at <= reply.created_at for key, kind in image_links(row).items()
              if kind == 'direct' and key[1] == row.metadata.get('message_id')}
    return ((user, reply), tuple(origins)) if set(links) <= direct else ((), ())
