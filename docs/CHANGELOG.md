# 更新日志

## 2026-12-18 开发者预览

本次汇总自 [11 月 1 日公开快照](https://github.com/yueshengqiji/shinku/commit/2768100c890370fc41f596b6077efde5fc5ae8e6) 以来的变更。
仍处于 Alpha 阶段，使用源码提交号定位版本。

### 升级前先备份

1. 停止所有使用同一工作台数据库的进程，备份整个数据目录，包括文件归档。
2. 更新后端和客户端。新后端第一次打开旧库时，会把整段会话拆成逐轮记录并迁移到版本 2。启动后重新加载网页，用 `angelos doctor` 检查终端连接。
3. 旧版无法直接打开新库。需要回退时先停写，恢复升级前的完整备份，或按[兼容导出说明](operations/angelos.md#工作台数据库版本与兼容导出)生成新文件并隔离核验。导出只覆盖工作台数据库，任务账本、独立记忆和外部文件需分别处理。

### Angelos

- **继续之前的话题。** 同一会话和工作区内，宿主按可用上下文预算提供近期有效问答，保留已有的对话摘要。话题短暂岔开后，模型可以看到先前讲到哪里，也可以用 `read_task_records` 按需回读。已撤销内容和旧操作授权不能借此恢复。
- **在网页和终端之间切换。** [Angelos CLI](operations/angelos_cli.md) 可以接回会话、观察正在进行的任务、回答问题并查看工具回执。工作台分页读取较早记录，查看历史不会重新执行任务。
- **并行核对资料。** 交互终端输入 `/agents on` 后，下一次直接提交可使用最多两个单层[只读子代理](operations/angelos_subagents.md)。它们能搜索和读取父任务授权范围内的材料，不能写文件或执行 Shell。主代理负责复核报告，用量计入父任务预算。

### 真红与 QQ

- `shinku chat` 支持 `/history` 回看、`/attach` 添加附件、`F3` 粘贴图片和 `/tasks` 查看关联的 Angelos 任务。安装方式见[终端聊天](../README.md#真红终端聊天)。
- QQ 对[历史图片](operations/qq_visual_selection.md)核验会话、来源、版本和读取预算。[公开查询](operations/public_query_reliability.md)区分带引用的正常正文、协议错误、空输出和传输失败，保留各自的诊断信息。
- [记忆配置](operations/memory_configuration.md)和[单轮诊断](operations/memory_diagnostics.md)分别说明哪些组件已启用，以及召回结果如何进入本轮上下文。

### 本地文件与验证

终端默认从 `~/.local/share/shinku/portrait.png` 读取自备头像，也可传入 `--portrait`。
日记工具默认写入 `~/.local/share/shinku/journal`，可用 `SHINKU_JOURNAL_DIR` 指定目录。
公开源码不附带私人素材、账号、历史对话或运行数据库。

本次离线验证范围见[发布验收](RELEASE_AUDIT.md)。真实模型表现、外部工具和 QQ 送达需要在使用者自己的环境中验证。
