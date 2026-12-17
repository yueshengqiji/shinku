"""记忆配置的公共解析与只读说明，不装配组件、不访问数据库或模型。

策略类调用 boolean_value 解析开关，各策略持有自己的生效条件；管理 API
调用 configuration_status 将已装配对象与这些条件对照。报告只说明配置与
组件是否具备，不能证明后台线程在运行、模型请求成功或记忆回答正确。
"""


def boolean_value(raw, *, error: str) -> bool:
    """只接受约定的布尔写法；错误只含字段位置，不回显原始配置值。

    缺省和空字符串是否沿用默认值由各配置入口决定，保留原有兼容约定。
    """
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(error)


def _feature(configured, **requirements):
    """requirements 的键为缺项原因，值为对应前置条件是否满足。"""
    reasons = ([name for name, ready in requirements.items() if not ready]
               if configured else ["disabled"])
    return {"configured": bool(configured), "effective": not reasons, "inactive_reasons": reasons}


def configuration_status(service):
    """按已有属性报告支持路径及停用原因；不枚举身份、模型路径或错误原文。"""
    policy = getattr(service, "policy", None)
    if policy is None:
        return {"schema_version": 1, "state": "unavailable"}
    projection = getattr(service, "projection", None)
    review = getattr(service, "lifecycle_review", None)
    store = service.store
    model_available = getattr(getattr(projection, "semantic", None), "model", None) is not None
    embedding_available = bool(getattr(store, "semantic_enabled", False))
    # 路径由配置决定。主模型读取缺少组件时报告不可用，不悄悄换成旧检索。
    path = ("model" if policy.projection.model_retrieval else
            "projected_legacy" if policy.projection.enabled else "legacy")
    features = {
        "model_retrieval": _feature(policy.projection.retrieval_strategy == "model",
            projection_disabled=policy.projection.enabled,
            projection_unavailable=projection is not None),
        "projection_semantic": _feature(policy.projection.semantic_enabled,
            projection_disabled=policy.projection.enabled,
            projection_unavailable=projection is not None,
            projection_model_missing=model_available),
        "embedding_retrieval": _feature(policy.semantic_enabled,
            embedding_provider_unavailable=embedding_available),
        "lifecycle_review": _feature(policy.lifecycle.semantic_review_enabled,
            lifecycle_off=policy.lifecycle.enabled,
            review_unavailable=review is not None,
            reviewer_missing=getattr(review, "reviewer", None) is not None),
        "deferred_l1_embeddings": _feature(policy.lifecycle.defer_l1_embeddings,
            lifecycle_not_active=policy.lifecycle.mode == "active",
            embedding_disabled=policy.semantic_enabled,
            embedding_provider_unavailable=embedding_available),
    }
    backend = str(getattr(store, "embedding_status", "unknown"))
    backend = backend if backend in {"disabled", "configured", "huggingface", "hashed", "fallback_hashed", "unsupported"} else "unknown"
    return {"schema_version": 1, "state": "observed", "retrieval_path": path,
            "features": features, "lifecycle_mode": policy.lifecycle.mode,
            "embedding_backend": backend, "embedding_degraded": backend == "fallback_hashed",
            "execution_health": "not_evaluated"}
