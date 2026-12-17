"""记忆配置的真实解析、装配与只读状态回归；全部使用合成配置。"""
from dataclasses import fields, replace
import json
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from shinku.api.memory_admin import build_memory_admin_router
from shinku.memory import MemoryPolicy, MemoryRouter, MemorySearchTool, MemoryService, MemoryStore
from shinku.memory.embedding_factory import build_embedding_provider
from shinku.memory.lifecycle_policy import LifecyclePolicy
from shinku.memory.projection.contracts import ProjectionPolicy
from shinku.qq.assembly_memory import MemoryAssemblyDependencies, build_memory_service
from test_context_projection import NOW, put
from test_private_dialogue_continuity import turn


@pytest.mark.parametrize("key", ["SHINKU_MEMORY_SEMANTIC_ENABLED",
    "SHINKU_MEMORY_CURRENT_UNDERSTANDING_ENABLED", "SHINKU_MEMORY_DETERMINISTIC_GUARDS"])
def test_misspelled_memory_flag_is_rejected_with_field_name(key):
    with pytest.raises(ValueError, match=key):
        MemoryPolicy.from_environment({key: "treu"})


@pytest.mark.parametrize("value", ["true", 1, None])
def test_direct_policy_cannot_treat_non_boolean_switch_as_enabled(value):
    with pytest.raises(ValueError, match="semantic_enabled"):
        MemoryPolicy(semantic_enabled=value)


def test_projection_flag_accepts_surrounding_environment_whitespace():
    assert ProjectionPolicy.from_environment({"SHINKU_CONTEXT_PROJECTION_ENABLED": " true "}).enabled


@pytest.mark.parametrize("field", [f.name for f in fields(MemoryPolicy) if isinstance(f.default, bool)])
def test_every_memory_switch_rejects_ambiguous_environment_values(field):
    key = "SHINKU_MEMORY_" + field.upper()
    with pytest.raises(ValueError, match=key):
        MemoryPolicy.from_environment({key: "unexpected-value"})


@pytest.mark.parametrize("raw,expected", [("true", True), (" YES ", True), ("1", True), ("On", True),
    ("false", False), (" NO ", False), ("0", False), ("Off", False)])
def test_three_policy_parsers_agree_on_supported_booleans(raw, expected):
    policy = MemoryPolicy.from_environment({"SHINKU_MEMORY_SEMANTIC_ENABLED": raw,
        "SHINKU_CONTEXT_PROJECTION_ENABLED": raw, "SHINKU_MEMORY_LIFECYCLE_SEMANTIC_REVIEW_ENABLED": raw})
    assert policy.semantic_enabled is expected
    assert policy.projection.enabled is expected
    assert policy.lifecycle.semantic_review_enabled is expected


def test_defaults_numeric_compatibility_and_dormant_configuration_are_preserved():
    assert MemoryPolicy.from_environment({}) == MemoryPolicy()
    policy = MemoryPolicy.from_environment({"SHINKU_CONTEXT_PROJECTION_RETRIEVAL_STRATEGY": " model ",
        "SHINKU_CONTEXT_PROJECTION_SEMANTIC_ENABLED": "true", "SHINKU_MEMORY_LIFECYCLE_MODE": "off",
        "SHINKU_MEMORY_LIFECYCLE_SEMANTIC_REVIEW_ENABLED": "true", "SHINKU_MEMORY_OWNER_CONTINUITY_SECONDS": "99999",
        "SHINKU_MEMORY_RETRIEVAL_LIMIT": "invalid", "SHINKU_MEMORY_SEMANTIC_ENABLED": " "})
    assert not policy.projection.model_retrieval and policy.projection.retrieval_strategy == "model"
    assert not policy.lifecycle.review_enabled and policy.lifecycle.semantic_review_enabled
    assert policy.owner_continuity_seconds == 1800 and policy.retrieval_limit == 5
    assert not policy.semantic_enabled
    # 生命周期空值原本是配置错误；不在统一解析时暗改成默认值。
    with pytest.raises(ValueError, match="invalid_lifecycle_environment"):
        MemoryPolicy.from_environment({"SHINKU_MEMORY_LIFECYCLE_SEMANTIC_REVIEW_ENABLED": ""})


@pytest.fixture
def assembled(tmp_path):
    resources = []
    def build(policy):
        calls = []
        class Runtime:
            def call_aux_json(self, **kwargs):
                pytest.fail("配置装配和状态读取不得派发模型请求")
        def reviewer(runtime):
            calls.append("reviewer_constructed")
            return lambda payload: pytest.fail("配置验证不进行生命周期模型复核")
        deps = MemoryAssemblyDependencies(
            MemoryService=lambda **kwargs: MemoryService(clock=lambda: NOW, **kwargs),
            MemoryStore=MemoryStore, MemoryRouter=MemoryRouter,
            LLMMemoryJudge=lambda *args, **kwargs: pytest.fail("judge未启用"),
            LLMLifecycleReviewer=reviewer, build_embedding_provider=build_embedding_provider)
        config = SimpleNamespace(memory_enabled=True, memory_judge_enabled=False,
            memory_db_path=str(tmp_path / str(len(resources)) / "memory.sqlite3"))
        service = build_memory_service(config, Runtime(), policy, deps=deps)
        resources.append((service, service.projection))
        # 实际装配允许启动合成哈希索引器；状态验证前停止，避免后台线程碰只读断言。
        service.store.stop_embedding_worker()
        worker = service.store._embedding_worker
        if worker is not None:
            worker.join(timeout=5)
            assert not worker.is_alive()
        return service, calls
    yield build
    for service, projection in resources:
        if projection is not None:
            projection.stop()
        service.lifecycle_review.stop()
        service.store.stop_embedding_worker()


def features(service, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("features不得连接记忆库")
    monkeypatch.setattr(service.store, "_connect", forbidden)
    app = FastAPI()
    app.include_router(build_memory_admin_router(service))
    with TestClient(app) as client:
        response = client.get("/memory/features")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    return response.json()


@pytest.mark.parametrize("enabled,strategy,path", [(False, "legacy", "legacy"),
    (False, "model", "legacy"), (True, "legacy", "projected_legacy"), (True, "model", "model")])
@pytest.mark.parametrize("life", ["off", "shadow", "active"])
def test_supported_paths_align_real_assembly_tool_reader_and_configuration(assembled, monkeypatch, enabled, strategy, path, life):
    policy = MemoryPolicy(projection=ProjectionPolicy(enabled=enabled, retrieval_strategy=strategy),
        lifecycle=LifecyclePolicy(mode=life, semantic_review_enabled=True),
        search_keys_enabled=True, current_understanding_enabled=True,
        evidence_package_enabled=True, history_needs_enabled=True)
    service, calls = assembled(policy)
    source = put(service.store, "synthetic-history", "合成蓝玻璃仅用于样品，不代表批准采购。", age=200)
    tool = MemorySearchTool(service)
    arguments = {"mode": "retrieve", "query": "蓝玻璃"}
    if path == "model":
        arguments["recorded_time"] = {"start": "", "end": ""}
    result = tool.execute(call=arguments, context={"qq_turn": turn("核对蓝玻璃", mid="config-check")})
    assert result["ok"] and result["state_updates"]["memory_lookup"]["query_completed"]
    assert any(r["record_id"] == source.record_id for r in result["state_updates"]["memory_inspection"]["records"])
    assert tool.model_retrieval is (path == "model")
    schema = tool.tool_metadata().input_schema
    assert ("recorded_time" in schema.get("required", [])) is (path == "model")
    assert calls == ([] if life == "off" else ["reviewer_constructed"])
    data = features(service, monkeypatch)
    assert all(data["effective"].values())  # 四个旧扩展仍独立可用，不臆造互斥。
    state = data["configuration"]
    assert state["retrieval_path"] == path and state["lifecycle_mode"] == life
    assert state["features"]["model_retrieval"]["effective"] is (path == "model")
    assert state["features"]["lifecycle_review"]["effective"] is (life != "off")
    assert service.lifecycle_review._worker is None  # effective不等于后台线程已经启动。


@pytest.mark.parametrize("embedding", [False, True])
@pytest.mark.parametrize("projection_semantic", [False, True])
def test_vector_retrieval_and_projection_model_are_independent(assembled, monkeypatch, embedding, projection_semantic):
    service, _ = assembled(MemoryPolicy(semantic_enabled=embedding, semantic_provider="hashed",
        projection=ProjectionPolicy(enabled=True, semantic_enabled=projection_semantic)))
    state = features(service, monkeypatch)["configuration"]
    assert state["features"]["embedding_retrieval"]["effective"] is embedding
    assert state["features"]["projection_semantic"]["effective"] is projection_semantic
    assert state["execution_health"] == "not_evaluated"


def test_missing_projection_does_not_silently_fall_back_to_legacy(assembled, monkeypatch):
    service, _ = assembled(MemoryPolicy(projection=ProjectionPolicy(enabled=True, retrieval_strategy="model")))
    service.projection = None
    result = MemorySearchTool(service).execute(call={"query": "旧事", "recorded_time": {"start": "", "end": ""}},
        context={"qq_turn": turn("核对旧事")})
    assert result["status"] == "error" and result["state_updates"]["memory_lookup"]["status"] == "read_failed"
    state = features(service, monkeypatch)["configuration"]
    assert state["retrieval_path"] == "model"
    assert state["features"]["model_retrieval"]["inactive_reasons"] == ["projection_unavailable"]


def test_dormant_children_report_reasons_without_exposing_configuration_values(assembled, monkeypatch):
    service, _ = assembled(MemoryPolicy(
        projection=ProjectionPolicy(retrieval_strategy="model", semantic_enabled=True),
        lifecycle=LifecyclePolicy(mode="off", semantic_review_enabled=True, defer_l1_embeddings=True)))
    service.policy = replace(service.policy, master_user_ids=("synthetic-sensitive-id",),
        embedding_cache_dir="/synthetic/private/model-path")
    state = features(service, monkeypatch)["configuration"]
    assert "projection_disabled" in state["features"]["model_retrieval"]["inactive_reasons"]
    assert "projection_disabled" in state["features"]["projection_semantic"]["inactive_reasons"]
    assert "lifecycle_off" in state["features"]["lifecycle_review"]["inactive_reasons"]
    assert "lifecycle_not_active" in state["features"]["deferred_l1_embeddings"]["inactive_reasons"]
    assert "synthetic-sensitive-id" not in json.dumps(state)
    assert "/synthetic/private/model-path" not in json.dumps(state)


def test_requested_features_distinguish_missing_dependencies_from_disabled_switches(assembled, monkeypatch):
    service, _ = assembled(MemoryPolicy(semantic_enabled=True, semantic_provider="hashed",
        lifecycle=LifecyclePolicy(semantic_review_enabled=True),
        projection=ProjectionPolicy(enabled=True, semantic_enabled=True)))
    service.projection.semantic.model = None
    service.lifecycle_review.reviewer = None
    service.store.semantic_enabled = False
    state = features(service, monkeypatch)["configuration"]["features"]
    for name, reason in [("projection_semantic", "projection_model_missing"),
                         ("lifecycle_review", "reviewer_missing"),
                         ("embedding_retrieval", "embedding_provider_unavailable")]:
        assert state[name] == {"configured": True, "effective": False, "inactive_reasons": [reason]}


@pytest.mark.parametrize("mode", ["off", "shadow", "active"])
def test_deferred_embeddings_require_active_lifecycle_and_available_vectors(assembled, monkeypatch, mode):
    service, _ = assembled(MemoryPolicy(semantic_enabled=True, semantic_provider="hashed",
        lifecycle=LifecyclePolicy(mode=mode, defer_l1_embeddings=True)))
    state = features(service, monkeypatch)["configuration"]["features"]["deferred_l1_embeddings"]
    assert state["configured"] is True and state["effective"] is (mode == "active")


def test_degraded_backend_remains_explicit_and_raw_provider_errors_are_not_exported(assembled, monkeypatch):
    service, _ = assembled(MemoryPolicy(semantic_enabled=True, semantic_provider="hashed"))
    service.store.embedding_status = "fallback_hashed"
    service.store.embedding_error = "/synthetic/private/cache/model failed"
    data = features(service, monkeypatch)
    assert data["configuration"]["embedding_degraded"] is True
    assert data["configuration"]["embedding_backend"] == "fallback_hashed"
    assert "/synthetic/private/cache" not in json.dumps(data)
