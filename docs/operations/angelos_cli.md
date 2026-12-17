# Angelos CLI

Angelos CLI 是现有工作台的终端客户端。终端和网页使用同一个服务、工作区、会话、
模型、权限和任务记录。基础CLI只依赖Python 3.11+标准库，终端Markdown与多行交互输入
分别使用可选的Rich与prompt-toolkit，不在终端进程里另开Agent，
也不直接读取宿主数据库或供应商凭据。

## 安装与连接

在源码仓库运行：

```sh
python scripts/install_angelos_cli.py
~/.local/bin/angelos doctor
```

安装器把公开客户端冻结到 `~/.local/share/angelos-cli/releases/`，创建
`~/.local/bin/angelos`。不需要管理员权限，不修改 shell 配置、不启动或重启宿主。
已有其他程序占用 `angelos` 时拒绝覆盖；升级保留旧快照与原启动器备份。若
`~/.local/bin` 已在 PATH 中，可直接输入 `angelos`。指定其它位置可用 `--prefix`。

使用完整 Python 包安装时也有 `angelos` console script；源码入口为
`PYTHONPATH=src python -m shinku.angelos_cli`。原 `python -m shinku.angelos` 仍是服务器启动器。

默认连接 `http://127.0.0.1:8770`。可用 `--endpoint` 或 `ANGELOS_URL` 指定其它本机端口。
首版仅连接本机 HTTP，忽略环境代理，拒绝重定向。服务进程令牌只在内存，不存进
客户端配置或输出；服务重启导致 `session_token_required` 时重新进入 CLI，已有任务先查询。

## 答复排版

交互终端里，答复正文为白色，`**粗体**`呈亮黄色，反引号内的命令/路径呈亮青色，
列表、引用、标题、表格和代码块按Markdown排版。代码块按声明的语言着色。
最终答复、`/history`、`/watch`和接回会话共用显示入口；重点只按明确标记强调，
任务是否完成仍由宿主状态和回执决定。正文链接显示为文字，不生成终端OSC超链接。

完整包可通过 `pip install '.[cli]'` 安装终端增强依赖（`rich>=15,<16` 与
`prompt-toolkit>=3.0.40,<4`）；使用独立快照安装器时，应先在执行安装器的同一个Python环境中
安装所需可选依赖，再运行安装器（当前解释器缺少任一项时，安装器会只读探测同工作区
`.venv-linux`/`.venv` 中依赖更全的解释器，不会自动联网安装依赖）。缺少Rich时正常显示原始
Markdown文本，缺少 `prompt-toolkit` 时自动降级为标准库单行输入与 `/paste` 模式。

管道、文件重定向、`TERM=dumb`使用原文；`--json`保留原始字段和Markdown标记。
`NO_COLOR=1`或`CLICOLOR=0`保留终端排版并关闭ANSI样式，不影响正文复制或脚本解析。

## 从当前目录开始

```sh
cd /path/to/project
angelos
```

直接运行 `angelos` 时，启动列表默认显示全部工作区的最近会话，每条标注所属工作区。
用序号接回，列表有后续页时用 `n` 翻页、用 `p` 返回。指定 `--workspace` 时只列该工作区。
按 Enter 新建时，CLI 按当前真实目录匹配工作区。同一目录有多个工作区时明确选择，
也可选择 `0` 新建独立工作区。接回已有会话会显示其真实工作区说明。选择会话不会自动
恢复一个已停止的任务；正在执行的任务只接回观察。

脚本模式遇到目录歧义时返回 `workspace_ambiguous`，不会任选一个工作区：

```sh
angelos workspaces
angelos workspaces --create --name "我的项目"
angelos --workspace WORKSPACE_ID run "检查项目的测试入口，先不要修改文件。"
angelos -C /path/to/project sessions
angelos sessions --all
angelos chat --session SESSION_ID
```

显式 `--session` 使用该会话已有的工作区，不会因为命令的当前目录不同而偷偷迁移它。
同时指定 `--workspace` 和 `--session` 时，两者必须匹配。新建工作区只是目录登记，
执行权限由宿主决定，档位在网页和所有 CLI 会话间共享。可在另一终端用
`angelos permissions` 查询，或用 `angelos permissions he` 显式切换。支持
`zayin`（仅对话）、`he`（只读）、`waw`（执行前批准）和 `aleph`（无需批准）。

ALEPH 的工作区文件工具可以按次扩展操作目录。外部读取和跨区补丁在调用参数里写
`scope_reason`，说明目标与当前任务的关系。终端显示 `[scope]` 回执，包含操作、路径、理由和结果；
在原轮次的 `/tools` 可查询原始调用。工作区根下的 `private/` 定点文件操作也走这条记录。

从项目目录执行以下命令可替换或清空该工作区的额外可写根。多个根在同一条命令中重复
`--set-write-dir`。新任务取得提交时的目录快照。历史任务恢复沿用原边界。

```sh
angelos workspaces --set-write-dir /absolute/path/to/related-project
angelos workspaces --clear-write-dirs
```

切换后旧任务的授权按宿主检查点失效，已发生的操作保留。

## 交互输入

安装了可选 `prompt-toolkit` 且处于交互 TTY（非 `TERM=dumb`、未设 `ANGELOS_CLI_PLAIN_INPUT=1`）时，
进入全屏聊天界面。底部两行留给输入框，任务进度和 Markdown 回复显示在上方记录区。
用 `PageUp`、`PageDown` 翻阅记录，回到末尾后继续跟随新输出。
`Enter` 发送，`Alt+Enter` 或 `Ctrl+J` 换行，首行输入 `/` 触发斜杠命令补全；
终端直接粘贴（Bracketed Paste）的内容自动按正文提交，不会解释成 CLI 命令；输入时 `Ctrl-C` 清空
当前草稿，空输入时 `Ctrl-D` 退出。会话内输入历史仅存于内存。

任务运行时输入框保持可用。要交代下一件事，直接输入正文按 **Enter**，宿主会在本会话前一项成功后依次启动。
要改变正在做的事，例如“先别改文件，给我看差异”，输入后按 **Ctrl+S**。宿主登记后，下一次模型决策会收到原文；
如果模型已在生成，宿主会拦下已过时且尚未派发的动作。已经开始执行的操作仍可能完成。
按 **Ctrl+O** 会保留当前会话的草稿和光标，再打开会话选择器。宿主查询较慢时仍可切换聊天或对当前轮次发送 `/cancel`。迟到的回执显示在发起命令的会话；连续选择时以最后一次为准。关闭 CLI 后，宿主已确认排队的消息继续由宿主处理。
前一项等待回答时队列等待；前一项失败、取消或部分完成时，队列暂停。

缺少 `prompt-toolkit`、处于 `TERM=dumb` 或显式设置 `ANGELOS_CLI_PLAIN_INPUT=1` 时，自动降级为
标准库逐行输入；多行任务仍可使用 `/paste`（结束时单独一行 `/send`，`/abort` 放弃本次粘贴），
兼容既有操作方式。

| 命令 | 行为 |
| --- | --- |
| `/status`、`/watch` | 查看当前轮次、重新观察进度 |
| `/history`、`/tools`、`/usage` | 最近20轮、真实工具回执、会话用量 |
| `/answer 答案` | 回答宿主当前问题，携带当前问题与尝试/版本 |
| `/supplement 要求` | 显式补充要求，宿主检查是否可接收 |
| `/steer 正文`、`/queue 正文` | 分别插入当前执行轮次、排队等待后续执行。第一版支持文字 |
| `/queue` | 列出会话输入、消息 ID 和投递状态。网页的“输入箱”可查看同一份记录 |
| `/withdraw 消息ID`、`/release 消息ID` | 撤回尚未启动的排队项、放行暂停的队首 |
| `/approve ID`、`/deny ID` | 在常驻输入框中处理已经展示的工具批准请求 |
| `/resume` | 明确继续旧任务，宿主检查恢复资格 |
| `/cancel` | 明确请求取消，已发生的效果不自动回滚 |
| `/code [步骤号]` | 在 Vim 中只读打开当前完整文件，跳到该步骤对应的行，左侧边栏标出位置，按 `q` 返回 |
| `/edit [步骤号]` | 用 Vim 编辑该步骤对应文件的当前版本，`:wq` 退出后由宿主保存 |
| `/artifacts` | 查看当前产物与原交付副本引用 |
| `/back` | 返回启动时的会话选择页，刷新最近会话，按序号切换或搜索标题；Ctrl-C / Ctrl-D 返回原聊天 |
| `/sessions`、`/attach ID`、`/new` | 列出会话、切换已有会话、准备新会话 |
| `/workspace`、`/workspaces` | 交互选择已登记工作区；下一条普通消息在该区新建会话，旧会话保留 |
| `/workspace ID` | 通过稳定工作区 ID 选择；不存在的 ID 拒绝，Enter 取消保持原会话 |
| `/models [关键词]` | 列出宿主已配置的模型，可按供应商或模型 ID 过滤；不验证账号实时可用性 |
| `/models --refresh providerID` | 请求该供应商的实时目录，刷新成功后重列；失败保留旧目录并标为陈旧 |
| `/model`、`/model 序号或provider/model` | 查看或显式选择模型；已接回会话时只改该会话，尚无会话时改新任务默认值 |
| `/permissions`、`/permissions 档位` | 查看或切换整个宿主的共享权限 |
| `/requests` | 查看本机提交定位记录，按原键核对待确认的排队和插入 |
| `/help`、`/quit` | 帮助、退出终端 |

模型序号对应最近一次 `/models` 显示的列表，跨会话后须重新列出。模型目录不等于
上游账号验证；旧客户端的硬编码 `--verified` 标签不再使用，也不自动发生成请求探测。
例如 `/models --refresh antigravity-local`。刷新复用宿主的目录缓存和选择校验，
不切换模型、不发生成请求。显示的时间是本客户端收到刷新成功的时间，不代表模型逐个实测时间。
刷新过程中旧编号失效；成功时使用新列表编号，失败不自动重试，宿主忙碌时稍后显式再刷新。

共享网关可能在同一个 `/v1/models` 返回多个来源。宿主通过
`SHINKU_ANGELOS_DISCOVERY_OWNERS_JSON` 显式绑定本地供应商 ID 与网关 `owned_by`，
例如 `{"route-a":["owner-a"],"route-b":["owner-b"]}`。刷新、显示、选择与容量读取共用
这份范围；不从模型名猜来源。未声明映射的混合来源响应拒绝刷新并保留原缓存。
已声明映射的路由在启动时弃用缺少来源的旧缓存，也不回退到共用注册表的无来源目录；
刷新前只显示显式配置的默认模型。该过程不写注册表、不改已选模型、不自动联网。

`model_native_tools_unsupported` 表示宿主当前策略没有为该端点/模型启用原生工具，
不是上游已经返回“不支持”的证据。默认选择与会话选择共用供应商能力声明；自定义
供应商在 `SHINKU_PROVIDER_PRESETS_JSON` 声明 `native_tools` 后，沿用供应商配置规则
为本次端点、端口和模型生成精确白名单。`SHINKU_ANGELOS_NATIVE_TOOL_PROVIDER_ALLOWLIST`
保留为显式补充，不再覆盖这份派生策略。目录命中本身不授予工具能力；未声明且没有
内置能力画像或显式白名单的组合仍拒绝选择。声明不等于该模型已通过真实生成验收。

需要工具批准时显示具体工具、参数及本次绑定。常驻输入框使用 `/approve ID` 或 `/deny ID`。逐行模式使用 `y` 或 `n`，回车返回会话。宿主权限或批准记录变化后旧批准失效。逐行模式下 `Ctrl-C` 可断开观察；
退出终端或关窗口不会隐式取消后台任务，随后可重新 `attach`。提交期间中断时结果可能不明确，
CLI 保留定位并提示查询，不声称请求没有执行。

### 在当前终端看代码和编辑

输入 `/code` 会列出本轮可看的步骤。回车选最近一次修改，没有修改时选最近一项。也可以直接输入 `/code 18`。Vim 打开当前文件，跳到第一个可核对的位置，上下滚动可看全文。补丁原件过期后，宿主用执行账本中保留的编辑文本定位。左侧边栏用 `>` 标记读取行、`~` 标记改动行、`-` 标记删除处的相邻行、`+` 标记待插入处。正文保留语法配色。无法唯一定位时仍可看全文，界面会说明位置未核实。当前文件不可读时可回看仍保留的归档片段。

输入 `/edit 18` 打开当前工作区中对应文件的草稿。用平常的 Vim 配置编辑，`:wq` 退出并提交保存，尚未写过草稿时 `:q!` 放弃。当前工作区和权限档位须允许编辑。如果打开后磁盘版本变化，宿主会拒绝覆盖，终端会显示保留的草稿路径。

任务运行中直接输入 `/code` 或 `/edit`。使用逐行模式时先按 `Ctrl+C` 暂离观察。退出 Vim 会接回同一任务，后台可以继续执行。这两个命令需要 CLI 与宿主都包含代码查看接口。

## 一次性任务与接续

```sh
angelos run "检查最近一次失败，先不要修改。"
angelos run --stdin --json < task.md
angelos run --session SESSION_ID "继续核对这两项。"
angelos run "生成合成报告" --detach --json

angelos attach SESSION_ID
angelos status SESSION_ID/TURN_ID --json
angelos cancel SESSION_ID/TURN_ID
angelos resume SESSION_ID/TURN_ID
angelos answer SESSION_ID/TURN_ID "中文"
angelos tools SESSION_ID/TURN_ID
```

任务定位是 `会话ID/轮次ID`，在发送前写入本机记录并显示。宿主真正创建任务后也会显示
Agent task_id；本客户端见过的 task_id 可直接用于 `status` 等命令。定位记录在
`${XDG_STATE_HOME:-~/.local/state}/angelos-cli/`，仅包含端点、ID、摘要等元数据，不含正文、
令牌和模型凭据；`--state-dir` 可覆盖。没有记录的网页任务，请使用其会话/轮次引用。

发送 `/queue 正文` 或 `/steer 正文` 前，客户端把请求键、会话、目标轮次、尝试编号及正文摘要写入本机。重新进入会话会核对待确认的输入。用 `/requests` 或 `angelos requests --json` 也能单独查询，即使原操作已滑出输入箱最近 16 条记录。恢复只向宿主发 GET。

输入箱记录的 `state` 表示本机的确认情况，`host_state` 表示已取得的宿主回执。对插入而言，`received` 是宿主收件，`provided` 是该指令已交给模型。查询返回 `lookup=not_found` 表示宿主目前查无记录，`unavailable` 表示本次核对失败；这两种情况都会保留定位供下次查询。已持久化的终态可离线查看。

`angelos requests --json` 可找回提交定位。连接超时、服务器异常或响应丢失时，不自动
再次 POST；能读取原轮次时继续观察，无法确认时以未知结果退出。用户显式使用
`--request-key KEY --session ID` 重提相同内容时沿用服务器去重，不同内容使用同一键会拒绝。
创建工作区/会话的响应丢失可能留下空记录，也不会自动重复创建。

默认最多观察300秒；`--wait-timeout 0` 持续观察，`--wait-timeout 60` 缩短观察窗口。
该时间只控制客户端等待，不取消任务，也不修改宿主执行预算。单次 HTTP 默认15秒超时，
可用 `--timeout` 设置。进度用已有精确轮次条件查询刷新，不反复拉整段会话；回执摘要按ID去重。
执行结束早于正文落盘时等待同轮结果归档，不提前返回空正文的“成功”。

非交互运行遇到待答或待批准会退出并返回相应数据，不无人值守批准工具：

```sh
angelos approvals SESSION_ID/TURN_ID --json
angelos approve SESSION_ID/TURN_ID APPROVAL_ID --revision REVISION
angelos deny SESSION_ID/TURN_ID APPROVAL_ID --revision REVISION
angelos attach SESSION_ID --json
```

## 产物与脚本输出

```sh
angelos artifacts SESSION_ID/TURN_ID --json
angelos download SESSION_ID/TURN_ID 0 --output ./received-report.md
angelos download SESSION_ID/TURN_ID 0 --attempt 1 --result-hash RESULT_HASH --output ./original-report.md
```

产物编号从0开始。当前文件和历史副本使用不同接口，当前文件已变化时不会偷偷回退。
下载复用宿主的权限及哈希核对，本地目标必须明确指定且不存在；下载不执行模型，也不把
模型正文中的路径当作可取回文件。是否可见产物取决于当前服务的真实回执，CLI不补造。

`--json` 对有效命令在 stdout 输出一个JSON对象，进度写 stderr，可直接接入脚本。
任务执行状态、答复、验收状态、问题和产物分别保留；收到答复不等于整项验收通过。

| 退出码 | 任务查询/观察的含义 |
| --- | --- |
| 0 | completed 或无执行任务的 replied；验收细节仍看 verification |
| 1 | 请求被拒、任务失败/受阻，或其它明确错误 |
| 2 | 命令参数或输入方式不合适 |
| 3 | 等待用户回答或批准 |
| 4 | 连接、提交结果或当前状态无法确认 |
| 5 | partial，部分完成 |
| 6 | canceled，已取消 |
| 7 | 仍在执行，例如 detach 或观察时间耗尽 |
| 130 | 用户中断 CLI，任务未隐式取消 |

列表、下载和审批等操作的0仅表示该操作成功，不表示任务完成。帮助和参数解析错误沿用
标准命令行行为。交互聊天使用固定输入区，一次性命令沿用终端标准输出。

### 启动页与配色

运行 `angelos`，首页显示最近有任务的会话及其最新请求、宿主状态和原因。下方最多显示五个会话，优先列出当前目录的工作区。输入序号接回会话，空回车新建，`Ctrl+D` 退出。输入 `/关键词` 搜索所有可见会话的标题，或输入 `/` 再键入标题。输入 `a` 浏览完整列表，`n`、`p` 翻页。显式指定 `--workspace` 时，所有视图都限定在该工作区。接回会话后，可用 `/resume` 请求恢复符合条件的任务。

启动页从 `${XDG_CONFIG_HOME:-~/.config}/angelos/theme.json` 读取可选的 JSON 对象。使用 `#RRGGBB` 指定颜色，改后重新打开 CLI 生效。例如以下配置只改变标题、待处理项和失败状态的颜色。

```json
{"accent": "#82ADFF", "attention": "#F4C34F", "error": "#F08080"}
```

`muted` 控制辅助信息，`wing_shadow`、`wing_blue`、`wing_gold` 和 `wordmark` 独立控制横幅。会话标题使用终端前景色。无色终端保留完整的文字状态。

## 从真红终端管理工作台会话

在支持工作台协议的 `shinku chat` 里，可以说「在样例项目新开两个 Angelos 会话，一个整理文档，一个核对索引，都先只读」。真红的主模型在当前聊天轮选择工作台操作。终端把各分支的原话和共同要求交给本机 Angelos，显示工作台实际返回的编号。也可以先开空会话，随后再下达任务。

- `/tasks` 查看当前真红对话关联的分支。可以直接说「给整理文档那个补充……」或回答它正在等待的问题。需要批准时，进入工作台核对原请求。
- `/angelos 1` 在同一终端打开第 1 个分支的指定轮次，`/angelos` 直接进工作台选择页。在工作台会话内输入 `/shinku` 或「回真红」返回，入口选择页可以用 Ctrl+D 返回。
- 使用同一个 `shinku chat --session 会话名` 重新进入，可以核对任务进度和结果。显示和轮询由终端负责，关闭窗口后任务由 Angelos 继续执行。工作台的独立入口也支持 `angelos chat --session 会话ID --turn 轮次ID`。

明确指定的工作区按已登记名称或 ID 匹配。同名需要给 ID。省略工作区时使用启动目录的唯一匹配，目录尚未登记则使用工作台的默认工作区。受理行显示实际工作区。终端使用本机 `ANGELOS_URL` 或默认 8770 地址，并沿用 Angelos 的执行权限和审批。原聊天和工作台各自保存历史，终端在本机用户状态目录保存它们的关联及短回执。带附件的真红消息走原有附件链路。
