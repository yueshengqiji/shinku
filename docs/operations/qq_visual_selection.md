# QQ 图片选择、正式答复与自主预算

入口为 `task_interaction.run_task_chat_decision` 和兼容入口
`chat_decision._request_chat_decision`。`visual_selection` 管理阶段协议；
`NapCatTurnDispatcher` 持有图片来源、缓存、版本与剩余引用次数。

本轮直接附件和已取得的引用图走图片输入。历史图只有在本轮明确指向、精确引用，
或紧接可核验图片的短追问或同一发送者短反应时，才开启选图协议。普通文字直接走
聊天入口，该轮跳过选图后，旧图仍可在后续通过明确指称或引用使用。

选图阶段没有图片正文，也不提供工具。`request_selection(structured=True)`
只接受完整 JSON 根对象；有效的 `visual_context` 不要求聊天正文，不经过聊天
流的完整重写救援。重复键、截断、围栏和附加正文不能靠 JSON 修补变成合法选择。
模型选择后，宿主仍校验当前会话、候选范围、图片版本与读取预算，才附图答复。
这不授权跨会话访问、执行工具或提交任务。

`call_phase="visual_selection"` 只由可信调用点传入，不接受响应中的阶段声明。
普通群聊可选插话仍最多两次请求；存在真实候选时可声明一次独立选图过渡。
只有选中来源、核验成功且装入就绪图片，预算宿主才允许一次正式主答复和原有
归属审查，整轮最多三次物理请求。配置的更小请求上限仍有效，token/工具/时间
总额不重置。一个阶段不能追加第二次派发、重写、重试或借表达线程解除限制。

无需图片的可选群聊复用通过接口校验的 final/wait 正文，仍保留原两次上限、
归属审查与沉默选择，不能夹带工具、契约或权限字段。明确请求和私聊沿原流程
恢复本轮接口，`none` 不作为“无需工具”的固定分类。真实歧义才询问哪张图片；
不能因协议失败、预算或网络问题反复要求用户选图。

错误分别记录 `visual_selection_budget_exhausted`、`visual_selection_timeout`、
`visual_selection_incomplete`、`visual_selection_transport_failed` 及原协议错误。
结构无效时保留原一次协议纠正机会，但不能越过群聊单阶段派发和总预算。
历史图片来源失效、选图线路未取得完整结果，或一次纠正后协议仍缺字段或无效时，
私聊、明确受话或已确认接续的文字回合可以丢弃可选候选，沿原接口和原预算继续正式
答复。硬预算、正文来源守卫和自主插话的审查额度仍有效。
明确指称或引用图片、刚发完自己的图就追问等有直接图片依据的回合保留原失败提示。
回退记录 `visual_selection_fallback`，由正式请求处理原文字；失败选图的正文和图片不参与答复。

每次 `model_input` 记录该次调用准备的图片数量、直接/继承来源类别与阶段；
它不是初始 turn 快照，也不单独证明供应商已接收。实际请求次数以
`provider_request` 为准。`visual_selection.cached_image_count` 记录就绪缓存复用，
`reads` 只计重新加载，不能据 `reads=0` 推断没有附图。自主评估另外记录
`visual_calls` / `visual_requests`，与主答复、归属审查分开。

固定回归 `tests/test_visual_selection_runtime.py` 使用真实 OpenAI SDK、内存 HTTP
传输、真实 QQ 媒体适配器和本地发送回执，验证整个入口及边界。离线通过不代表
真实模型的 OCR、翻译或推理质量已经验收。
