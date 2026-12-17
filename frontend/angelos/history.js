'use strict';
/* 轮次分页/增量的展示缓存操作器；阅读顺序：reset → request → applyPage/applyChanges。
   缓存由外层唯一 session-state 持有，每次显式传入；这里没有当前会话、持久化、
   网络或 DOM。items 只是当前查询已加载原文，不能用于模型历史或推断整个会话忙碌。
   row revision 只比较存储原文，task/SSE、文件和日志版本仍归各自消费者所有。 */
globalThis.AngelosHistory = (() => {
  const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  const integer = (value, minimum = 0) => Number.isSafeInteger(value) && value >= minimum;
  const text = value => typeof value === 'string' && value.length > 0;
  const check = (condition, reason = 'invalid_history_response') => {
    if (!condition) throw new Error(reason);
  };

  function reset(cache, binding = {}) {
    const {cid = cache.cid, query = cache.query ?? '', order = cache.order ?? 'desc'} = binding;
    check(text(cid) && typeof query === 'string' && ['asc', 'desc'].includes(order), 'invalid_history_query');
    // 同 cid 重取也换代际，旧页/旧错误不能写回新窗口。其它 UI 状态不在此对象内。
    Object.assign(cache, {cid, query, order, generation: (cache.generation || 0) + 1,
      epoch: null, records: new Map(), conversation: null, summary: null, metadataRevision: -1,
      page: null, sync: null, changes: null, sequence: 0,
      pending: {page: null, changes: null}, status: 'initial', error: null});
    return cache;
  }

  function request(cache, kind) {
    check(kind === 'page' || kind === 'changes', 'invalid_history_request');
    if (['reload_required', 'missing'].includes(cache.status)) return null;
    if (kind === 'page' && cache.page?.nextCursor === null || kind === 'changes' && !cache.sync) return null;
    const token = Object.freeze({kind, cid: cache.cid, query: cache.query, order: cache.order,
      generation: cache.generation, epoch: cache.epoch, sequence: ++cache.sequence,
      cursor: kind === 'page' ? cache.page?.nextCursor || '' : cache.changes?.nextCursor || '',
      since: kind === 'changes' ? cache.sync.cursor : null});
    // 同通道重试取代旧请求；页与增量独立在途，响应仍可按版本交错合并。
    cache.pending[kind] = token;
    return token;
  }

  function current(cache, token, kind = token?.kind) {
    return token && token.kind === kind && cache.pending[kind] === token
      && ['cid', 'query', 'order', 'generation', 'epoch'].every(key => token[key] === cache[key]);
  }

  function reject(cache, token, reason) {
    if (!current(cache, token)) return {accepted: false, reason: 'stale_history_request'};
    reason = typeof reason === 'string' && /^[a-z][a-z0-9_]{0,95}$/.test(reason) ? reason : 'history_request_failed';
    cache.pending[token.kind] = null;
    cache.error = {kind: token.kind, reason};
    if (['turn_cursor_expired', 'invalid_turn_cursor', 'invalid_history_response',
      'history_schema_unsupported'].includes(reason)) cache.status = 'reload_required';
    if (reason === 'record_not_found') cache.status = 'missing';
    // 保留已读材料供上层标记不可用；只有显式 reset 才重建查询，不碰草稿/附件。
    if (['reload_required', 'missing'].includes(cache.status)) cache.pending = {page: null, changes: null};
    return {accepted: false, reason};
  }

  function envelope(cache, token, value) {
    check(object(value));
    check(value.schema_version === 1, 'history_schema_unsupported');
    check(value.conversation_id === cache.cid && text(value.epoch));
    check(cache.epoch === null || cache.epoch === value.epoch, 'turn_cursor_expired');
    check(integer(value.revision) && integer(value.observed_revision) && value.observed_revision >= value.revision);
    check(object(value.conversation) && value.conversation.id === cache.cid);
    check(object(value.summary) && value.summary.id === cache.cid && integer(value.summary.turnCount));
    check(Array.isArray(value.items) && value.items.length <= 100 && text(value.sync_cursor));
    check(value.next_cursor === null || text(value.next_cursor));
    check(!token.cursor || value.next_cursor !== token.cursor);
  }

  function row(value, observed, deletion = false) {
    check(object(value) && text(value.turn_id) && integer(value.revision) && value.revision <= observed);
    check(deletion ? value.turn === null && (value.position === null || integer(value.position))
      : integer(value.position) && object(value.turn) && value.turn.id === value.turn_id);
    return {turn_id: value.turn_id, revision: value.revision,
      position: value.position, turn: value.turn, deleted: deletion};
  }

  function merge(cache, rows, value) {
    const changed = new Set(), removedFromQuery = new Set();
    for (const incoming of rows) {
      const saved = cache.records.get(incoming.turn_id);
      if (saved && (incoming.revision < saved.revision
        || incoming.revision === saved.revision && (!incoming.deleted || saved.deleted))) continue;
      // 相等版本 upsert 保留原对象，迟到页不能覆盖其中已有的较新 task 投影。
      // delete 只移除本查询成员；同版本墓碑优先，较旧/相等页不能把它复活。
      cache.records.set(incoming.turn_id, Object.freeze(incoming));
      (incoming.deleted ? removedFromQuery : changed).add(incoming.turn_id);
    }
    const metadataChanged = value.observed_revision > cache.metadataRevision;
    if (metadataChanged) {
      cache.conversation = value.conversation;
      cache.summary = value.summary;
      cache.metadataRevision = value.observed_revision;
    }
    // 原文和完整摘要分开；不从已加载 items 重新推导 count/activity/waiting。
    return {changed: [...changed], removedFromQuery: [...removedFromQuery], metadataChanged};
  }

  function accepted(cache, token, changes, complete) {
    cache.pending[token.kind] = null;
    cache.status = 'ready';
    if (cache.error?.kind === token.kind) cache.error = null;
    return {accepted: true, ...changes, complete};
  }

  function applyPage(cache, token, value) {
    if (!current(cache, token, 'page')) return {accepted: false, reason: 'stale_history_request'};
    let rows;
    try {
      envelope(cache, token, value);
      check(integer(value.upper_position, -1));
      if (cache.page) {
        check(value.revision === cache.page.revision && value.upper_position === cache.page.upperPosition
          && value.sync_cursor === cache.page.initialSync);
      }
      rows = value.items.map(item => row(item, value.observed_revision));
      check(rows.every(item => item.position <= value.upper_position));
    } catch (error) { return reject(cache, token, error.message); }
    // 全页验证结束才提交。畸形后项不能留下已合并前项或提前推进游标。
    if (!cache.page) {
      cache.epoch = value.epoch;
      cache.page = {revision: value.revision, upperPosition: value.upper_position,
        initialSync: value.sync_cursor, nextCursor: value.next_cursor};
      cache.sync = {revision: value.revision, cursor: value.sync_cursor};
    } else cache.page.nextCursor = value.next_cursor;
    const changes = merge(cache, rows, value);
    // 后页只能推进 page cursor；已由增量推进的 committed sync 不能倒退到首屏。
    return accepted(cache, token, changes, value.next_cursor === null);
  }

  function applyChanges(cache, token, value) {
    if (!current(cache, token, 'changes')) return {accepted: false, reason: 'stale_history_request'};
    let rows;
    try {
      envelope(cache, token, value);
      check(value.revision >= cache.sync.revision);
      if (cache.changes) check(value.revision === cache.changes.upperRevision && value.sync_cursor === cache.changes.targetSync);
      rows = value.items.map(item => {
        check(object(item) && ['upsert', 'delete'].includes(item.operation));
        check(integer(item.changed_revision) && item.changed_revision > cache.sync.revision
          && item.changed_revision <= value.revision && item.revision >= item.changed_revision);
        return row(item, value.observed_revision, item.operation === 'delete');
      });
    } catch (error) { return reject(cache, token, error.message); }
    const changes = merge(cache, rows, value);
    if (value.next_cursor === null) {
      // 只有固定 U 的所有批次都消费完才提交基准；真实 row revision 可以大于 U。
      cache.sync = {revision: value.revision, cursor: value.sync_cursor};
      cache.changes = null;
    } else {
      cache.changes = {upperRevision: value.revision, targetSync: value.sync_cursor,
        nextCursor: value.next_cursor};
    }
    return accepted(cache, token, changes, value.next_cursor === null);
  }

  function items(cache) {
    // 返回展示顺序的新数组；原 turn/summary 对象只读。动态 B/SSE 不写入原文缓存。
    return [...cache.records.values()].filter(item => !item.deleted)
      .sort((a, b) => a.position - b.position || a.turn_id.localeCompare(b.turn_id));
  }

  return Object.freeze({create: binding => reset({}, binding), reset, request,
    applyPage, applyChanges, reject, items});
})();
