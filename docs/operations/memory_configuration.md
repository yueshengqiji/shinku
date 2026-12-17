# 记忆配置组合与排查入口

配置解析入口为 `MemoryPolicy.from_environment()`。该入口组合 `ProjectionPolicy`
与 `LifecyclePolicy`；QQ 装配由 `qq/assembly_memory.py` 创建组件。
`GET /memory/features` 仅向本机返回当前进程的配置与组件状态，不查记忆正文、
不初始化模型、不自动调整开关。源码默认值不能代替运行进程的状态。

## 三种检索路径

| `SHINKU_CONTEXT_PROJECTION_ENABLED` | `SHINKU_CONTEXT_PROJECTION_RETRIEVAL_STRATEGY` | 报告路径 | 行为 |
| --- | --- | --- | --- |
| false | legacy 或 model | legacy | 旧路由/检索；model 作为预留子配置时尚不生效 |
| true | legacy | projected_legacy | 旧路由决定历史需要，并启用统一上下文投影 |
| true | model | model | 主对话模型通过作用域绑定的 memory_search 请求历史，启用 recorded_time/source_ids 契约 |

总开关与 model 策略的组合条件统一由 `ProjectionPolicy.model_retrieval` 提供，
工具 schema、MemoryService.inspect、路由与发布前来源检查均复用它。
如果配置选择 model 但投影组件初始化失败，仍报告 model 路径及
`projection_unavailable`；读取失败不会静默退回旧策略。

这些是对既有配置的分类，没有新增一个会重写其他开关的“预设模式”。
默认仍是投影关闭、legacy 检索、生命周期 shadow。

## 独立开关与前置条件

| 开关/参数 | 生效条件 | 说明 |
| --- | --- | --- |
| `SHINKU_MEMORY_SEMANTIC_ENABLED` | 启用且向量提供器可用 | 本地向量检索，与下面的投影模型处理不同 |
| `SHINKU_CONTEXT_PROJECTION_SEMANTIC_ENABLED` | 投影已启用，组件及模型适配器存在 | 对已读来源做模型处理；不要求本地向量开关开启 |
| `SHINKU_MEMORY_LIFECYCLE_SEMANTIC_REVIEW_ENABLED` | lifecycle.mode 非 off，复核器存在 | 生效条件由 `LifecyclePolicy.review_enabled` 提供；off 时保留子配置，不装配复核器或启动队列 |
| `SHINKU_MEMORY_LIFECYCLE_DEFER_L1_EMBEDDINGS` | lifecycle.mode 为 active，向量检索可用 | 将 L1 持久向量生成延后；off/shadow 下该配置休眠 |
| `SHINKU_MEMORY_SEARCH_KEYS_ENABLED` | 开关与索引组件就绪 | 独立索引能力 |
| `SHINKU_MEMORY_CURRENT_UNDERSTANDING_ENABLED` | 开关与当前理解组件就绪 | 独立当前理解能力 |
| `SHINKU_MEMORY_EVIDENCE_PACKAGE_ENABLED` | 开关与证据读取器就绪 | 独立证据包能力 |
| `SHINKU_MEMORY_HISTORY_NEEDS_ENABLED` | 开关与工作台就绪 | 独立历史需要工作台 |

后四项保留独立入口和原有优先级，组合开启不代表冲突，也不代表每次查询都会
使用所有组件。不能仅凭某条主检索路径没有调用它就删除该功能。
生命周期的 off/shadow/active 均可与三种检索路径组合，模式本身不赋予回收授权。

## 配置校验规则

- 三类策略的布尔解析共用同一实现：接受 `true/false`、`1/0`、`yes/no`、
  `on/off`，忽略大小写和两侧空白。其他非空值报错，错误包含字段位置，不回显原值。
- MemoryPolicy 直接构造时，开关必须是 bool，不能传字符串 `"false"` 或整数。
  projection/lifecycle 必须是对应策略对象。
- 兼容缺省语义：MemoryPolicy 与 ProjectionPolicy 的空环境值沿用默认；
  LifecyclePolicy 的显式空值保持报错。投影策略名称允许两侧空白，名称仍区分大小写。
- 原有数值规则保持：MemoryPolicy.from_environment 的数值回退/限幅仍保留，
  ProjectionPolicy/LifecyclePolicy 继续使用原有预算、阈值和枚举校验。
  本轮没有宣称所有数字参数都改成严格拒绝。
- 允许预填休眠子配置，例如 projection.enabled=false 与 retrieval_strategy=model、
  lifecycle.mode=off 与 semantic_review_enabled=true；在状态中说明原因，不自动开启总开关。

## 读取状态与定位问题

既有 `configured`、`initialized`、`effective` 和 `context_projection` 字段保持。
新增 `configuration` 包含：

- `retrieval_path`：当前策略选择的路径，不是本次请求的实际轨迹。
- `features`：相关能力的 configured/effective/inactive_reasons。
  `disabled` 表示子开关关闭；`projection_disabled`、`lifecycle_off`、
  `lifecycle_not_active` 表示前置开关或模式未满足；`projection_unavailable`、
  `projection_model_missing`、`reviewer_missing`、`embedding_provider_unavailable`
  表示配置请求了能力但组件未具备。
- `embedding_backend` 与 `embedding_degraded`：明确区分已有提供器状态，
  `hashed` 是显式选择的哈希提供器，`fallback_hashed` 是原有降级路径。
  本入口不会更换提供器，哈希后端也不代表真实语义模型已验证。
- `execution_health=not_evaluated`：effective 只说明配置与组件前置条件满足，
  不证明后台线程已启动、模型健康、检索完整或实际回答正确。

查运行问题时先确认当前进程的配置路径与缺项原因，再使用
[单轮诊断与候选核验](memory_diagnostics.md) 绑定具体请求和加载版本。
本说明和配置校验本身不执行配置切换、服务重启或生产数据维护。
