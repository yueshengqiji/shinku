"""给私聊投影补一组有来有回的原话。检索只定位，作者、送达与版本仍由来源读取器核验。"""
from dataclasses import replace

from ..store_relevance import query_relevance
from .archive import query_parts
from .recall_followup import attachment_exchange, locator_words, named_images
from .sources import connection
from .view import admissible


def local_families(rows, request):
    """同一发言的共享副本可以定位本会话原件，其他会话的相似发言不能。"""
    roots = []
    for row in rows:
        if row.metadata.get("owner_source_scope", row.scope) == request.scope:
            source = row.source_id.removeprefix("owner:")
            if source.startswith("turn:"):
                roots.append(source.removesuffix(":assistant"))
    return tuple(dict.fromkeys(roots))


def exchange_handles(projector, request, families, deadline):
    """按真实问答来源键配对，不能以时间接近或正文相似配对。"""
    sources = [source for family in families for source in (family, family + ":assistant")]
    if not sources:
        return []
    with connection(projector.store, deadline) as conn:
        placeholders = ",".join("?" for _ in sources)
        rows = conn.execute(f"""SELECT source_id,event_id FROM memory_events
            WHERE scope=? AND status='active' AND source_id IN ({placeholders})""", (request.scope, *sources))
        ids = {source: "event:" + rid for source, rid in rows}
    return [(ids[root], ids[root + ":assistant"]) for root in families
            if root in ids and root + ":assistant" in ids]


def matching_pair(query, pairs):
    # 两侧都应有主题线索。不能因为一条很长的助手回复碰巧覆盖很多词就挤掉原始提问。
    relevance = query_relevance(query, query_parts(query))
    best_score, best = None, ()
    for user, reply in pairs:
        support = min(relevance.scores(user.text)[0], relevance.scores(reply.text)[0])
        if not support:
            continue
        question, answer = user.text.lower(), reply.text.lower()
        shared = sum(term in question and term in answer for term in relevance.terms)
        if not shared:
            continue
        coverage, exact = relevance.scores(question + "\n" + answer)
        score = (exact, shared, support, coverage)
        if best_score is None or score > best_score:
            best_score, best = score, (user, reply)
        elif score == best_score:
            best = ()  # 同分的不同问答留给显式补查，不靠顺序猜是哪一次。
    return best


def reconsider_previous(projector, request, deadline, adjacent, limit, read, pairs_for):
    """沿就近问答补查一次本会话早期原件；所有重新读取均由调用方计入同一预算。"""
    question, reply = adjacent
    cutoff = question.created_at
    # 回复中的标识仅用作查找线索。被质疑的断言不能作为过去活动的证据。
    tokens = locator_words(question.text) or locator_words(reply.text)
    query = " ".join(tokens) or question.text[:160]
    earlier = replace(request, allowed_scopes=(request.scope,), retrieval_query=query, end_at=cutoff)
    hits, _ = projector.archive.search(earlier, deadline, limit=limit)
    rows = read(h[0] for h in hits)
    old = [(u, r) for u, r in pairs_for(local_families(rows, request)) if max(u.created_at, r.created_at) < cutoff]
    names = named_images(question.text + " " + reply.text)
    anchors = (question, reply)
    listing = ()
    if tokens and not names:
        # 上一轮只有文件简称时，先找到旧请求中真正列出的文件。不同列表不合并。
        token_set = {word.lower() for word in tokens}
        groups = [(named_images(u.text + " " + r.text), (u, r)) for u, r in old]
        groups = [(ns, pair) for ns, pair in groups if any(n.rsplit(".", 1)[0] in token_set for n in ns)]
        if groups and any(ns != groups[0][0] for ns, _ in groups):
            return (), ()
        if groups:
            names, named_by = groups[0]
            # 回答中要能看见当时列文件的原话及日期；不能把今天转述旧事的时间当作新上传。
            listing = tuple(r for r in reversed(named_by) if named_images(r.text) == names)
            anchors += named_by
    if names:
        pair, origins = attachment_exchange(projector, request, deadline, names, cutoff, pairs_for, read)
        if pair:
            return (*pair, *listing), (*anchors, *origins)
        return (), ()  # 找到文件名不能证明讨论过内容。
    match = matching_pair(question.text, old)
    return match, anchors if match else ()


def historical_exchange(projector, request, deadline, families, dialogue, records, budget, read_sources, *, recheck=False):
    """共用投影的读取和时间预算，返回一组原件及用作检索线索的问答。"""
    candidates = dict(records)
    examined = set(candidates)
    available = budget

    def read(ids):
        nonlocal available
        ids = tuple(dict.fromkeys(ids))
        fresh = [rid for rid in ids if rid not in examined][:available]
        examined.update(fresh)
        available -= len(fresh)
        if fresh:
            rows = read_sources(tuple((rid, request.scope, "") for rid in fresh), deadline)
            candidates.update((r.record_id, r) for r in rows if r is not None and admissible(r, request))
        return [candidates[rid] for rid in ids if rid in candidates]

    def pairs_for(roots):
        handles = exchange_handles(projector, request, roots, deadline)
        read(rid for pair in handles for rid in pair)
        pairs = []
        for user_id, reply_id in handles:
            user, reply = candidates.get(user_id), candidates.get(reply_id)
            if (user and reply and user.metadata.get("role") in (None, "", "user")
                    and reply.metadata.get("role") == "assistant" and reply.metadata.get("delivery_status") == "sent"
                    and reply.metadata.get("delivery_content_complete") is not False
                    and all(r.metadata.get("reading_representation") == "source" for r in (user, reply))):
                pairs.append((user, reply))
        return pairs

    cutoff = request.now - min(1800, projector.policy.recent_seconds)
    if (recheck and available >= 2 and dialogue and not request.retrieval_query
            and request.start_at is None and request.end_at is None
            and request.flow_reason not in {"topic_changed", "different_speaker", "different_visual_source"}):
        latest = candidates.get(dialogue[0][0])
        adjacent = pairs_for(local_families([latest], request)) if latest else []
        if adjacent and available >= 2:
            return reconsider_previous(projector, request, deadline, adjacent[0], min(4, available // 2), read, pairs_for)

    pairs = pairs_for(families)
    recent_ids = {h[0] for h in dialogue}
    match = matching_pair(request.search_query, ((u, r) for u, r in pairs
                          if u.record_id not in recent_ids and r.record_id not in recent_ids))
    if (match or available < 2 or not request.query.strip().startswith(("这", "那"))
            or len(request.query) > 80 or request.start_at is not None or request.end_at is not None
            or request.flow_reason in {"topic_changed", "different_speaker", "different_visual_source"}):
        return match, ()

    # 短指代缺少主题时，仅用近期用户自己的原话扩展一次本会话词法搜索。
    # 助手的措辞可帮助找到这条线索，但不能拿其推测或否认当作检索主题。
    relevance = query_relevance(request.query, query_parts(request.query))
    bridge = next(((u, r) for u, r in pairs if u.created_at >= cutoff
                   and relevance.scores(r.text)[0] and not relevance.scores(u.text)[0]), None)
    if not bridge:
        return (), ()
    topic = bridge[0].text[:160]
    earlier = replace(request, allowed_scopes=(request.scope,), retrieval_query=request.query + " " + topic,
                      end_at=cutoff)
    hits, _ = projector.archive.search(earlier, deadline, limit=min(4, available // 2))
    ids = [rid for rid, _, _ in hits]
    read(ids)
    roots = local_families((candidates[rid] for rid in ids if rid in candidates), request)
    match = matching_pair(topic, ((u, r) for u, r in pairs_for(roots) if max(u.created_at, r.created_at) < cutoff))
    return match, bridge if match else ()
