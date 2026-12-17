"""合成私聊回归：首轮找到的是文件列表，用户追问的是随后真实发出的讲解。"""
from dataclasses import replace

import pytest

from shinku.memory.projection.recall_followup import asks_to_recheck, image_links, named_images
from types import SimpleNamespace
from test_context_projection import NOW, engine, put, req
from test_recent_dialogue_priority import pair


def ref(name, source, kind="direct"):
    return dict(kind="image", reference=name, ready="true", reference_kind=kind, source_message_id=source)


def visible(view):
    return {row["record_id"] for row in view.records if row["text"]}


def test_retry_restores_discussion_and_origin_versions_without_current_catalog(tmp_path, monkeypatch):
    store, projector = engine(tmp_path, retrieval_strategy="model", source_limit=6)
    old = 5 * 86400
    listed = pair(store, "list", "有个 Atlas 系列的图。", "收到了 atlas.png 和 second.png 两个名字。", age=old)
    first = put(store, "page", "收到这张了吗？", age=old-2, attachment_refs=[ref("atlas.png","page")])
    second = put(store, "more", "剩下那张也发来了。", age=old-10, attachment_refs=[ref("second.png","more")])
    facts = put(store, "more:assistant", "灯的电源接在左边的铜片上。", age=old-11,
                sender="bot", role="assistant", requester_id="owner", delivery_status="sent",
                delivery_content_complete=True, delivery_message_ids=["ack"], attachment_refs=[
                    ref("atlas.png","page","inherited"),ref("second.png","more")])
    # 旧格式的不完整附件记录不应阻断同会话的有效证据。
    put(store, "legacy:assistant", "旧记录", age=old-30, sender="bot", role="assistant",
        requester_id="owner", attachment_refs=["legacy", None])
    prior = pair(store, "recent", "你以前讲过它吧？", "好像只见过 Atlas 的名字。")
    ask = req("老师你再好好想想", allowed_scopes=("private:owner","private:master"))
    # 短问本身即使完全没有目录命中，也能从上一次真实问答开始。
    monkeypatch.setattr(projector.archive, "discover", lambda *a,**kw: ((), {}, []))
    view = projector.project(ask)
    assert facts.text in view.rendered and facts.record_id in visible(view)
    assert listed[1].text in view.rendered
    assert {r.record_id for r in (*prior,*listed,first,second,facts)} <= {h[0] for h in view.source_dependencies}
    assert view.diagnostics['candidate_reads'] <= projector.policy.candidate_limit
    for options in (dict(allowed_scopes=("private:owner",)),dict(reply_message_ids=("different",)),
                    dict(flow_reason="topic_changed"),dict(start_at=NOW-400)):
        assert facts.record_id not in visible(projector.project(replace(ask,**options)))

    # 同名图片另有一组独立的送达回执时，不能自选其中一组。
    twin = put(store,"another", "新版本的图", age=old-4, attachment_refs=[ref("atlas.png","another"),ref("second.png","another")])
    twin_answer = put(store,"another:assistant","来自另一组的答案",age=old-3,role="assistant",sender="bot",
                      requester_id="owner",delivery_status="sent",delivery_message_ids=["second-ack"],
                      delivery_content_complete=True,attachment_refs=twin.metadata["attachment_refs"])
    assert not {facts.record_id,twin_answer.record_id} & visible(projector.project(ask))
    store.forget(scope=twin_answer.scope,record_id=twin_answer.record_id,query="",now=NOW)
    store.forget(scope=first.scope,record_id=first.record_id,query="",now=NOW)
    assert facts.record_id not in visible(projector.project(ask))


def test_text_followup_uses_previous_question_without_files(tmp_path):
    store, projector = engine(tmp_path, retrieval_strategy="model", source_limit=6)
    old = pair(store, "prior", "帮我核对一下琥珀徽章的颜色。", "琥珀徽章的颜色是深绿色。", age=3*86400)
    pair(store, "recent", "那个琥珀徽章的颜色还记得吗？", "没有印象了。")
    view = projector.project(req("你再查查吧", allowed_scopes=("private:owner","private:master")))
    assert old[1].text in view.rendered


@pytest.mark.parametrize("text", ["别再想想", "我再想想", "你再想想下周去哪里", "不麻烦你再查查吧"])
def test_new_subject_or_user_pause_does_not_reopen_previous_material(text):
    assert not asks_to_recheck(text)


def test_quoted_image_names_keep_complete_boundaries_and_legacy_metadata_is_optional():
    assert named_images("请核对 `设计 alpha.png`、“侧面 草图.jpg” 和 rear.webp。") == {
        "设计 alpha.png", "侧面 草图.jpg", "rear.webp"}
    for refs in (None, {"reference": "old"}, "old", [None, "bad"]):
        assert image_links(SimpleNamespace(metadata={"attachment_refs": refs})) == {}
