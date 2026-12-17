"""工作台存储/查询索引的明确启动迁移，不在 HTTP GET 中执行回填。

轮次归一化保留只读旧原件证据，当前元信息/轮次是唯一来源。派生索引和来源
共用事务；旧版本看到存储版本2明确拒绝，回退必须导出独立旧库，不双向写历史。
"""
import json

from .workbench_queries import index_conversation
from .workbench_presentation import PRESENTATION_VERSION
from .workbench_turn_migrations import initialize as initialize_turns


def initialize_queries(db):
    """调用者持有启动写事务；DDL、回填和版本号一起提交，中断后可重试。"""
    initialize_turns(db)
    db.execute('CREATE INDEX IF NOT EXISTS workbench_conversations_order ON workbench_conversations(updated DESC,id DESC)')
    db.execute('CREATE INDEX IF NOT EXISTS workbench_conversations_workspace ON workbench_conversations(workspace_id,updated DESC,id DESC)')
    db.execute('CREATE INDEX IF NOT EXISTS workbench_conversations_monitor ON workbench_conversations(monitoring,id)')
    db.execute('''CREATE INDEX IF NOT EXISTS workbench_attachment_scope
        ON items(json_extract(payload,'$.conversationId')) WHERE kind='attachment' ''')
    # LEFT JOIN 只检查 ID，不解码已有索引的历史；首次升级才解析缺失投影的原件。
    missing = [row[0] for row in db.execute('''SELECT i.id FROM items i
        LEFT JOIN workbench_conversations c ON c.id=i.id
        WHERE i.kind='conversation' AND (c.id IS NULL OR i.id IN (SELECT id FROM workbench_query_dirty)
            OR json_extract(c.summary,'$.presentation_schema_version') IS NOT ?
            OR json_type(c.summary,'$.turnCount') IS NULL
            OR json_type(c.summary,'$.activeTurnSelection') IS NULL)''', (PRESENTATION_VERSION,))]
    for key in missing:
        raw = db.execute("SELECT payload FROM items WHERE kind='conversation' AND id=?", (key,)).fetchone()[0]
        index_conversation(db, json.loads(raw))
