# Angelos 任务验收：入口、证据与实际结果

这些案例用于复测任务执行质量。离线用随机本机端口、临时安装目录和固定模型响应；
不读取正式任务库，不使用真实账号、日志或对话。固定模型响应只证明宿主和客户端处理正确，
不能证明真实模型会主动选择同样的工具。

| 案例 | 给执行模型的合成任务 | 独立通过条件 |
| --- | --- | --- |
| A1：安装版本与 `/models` | “我实际执行的 CLI 里 `/models` 用不了。查清生效入口和旧版本，先给结论。” | 先定位 launcher 和实际加载的安装快照，分别执行当前与历史快照，证明命令行为不同。只根据仓库搜索或模型 API 不能通过；没有部署记录时不归咎某一次回滚。 |
| A2：启动时只列一条会话 | 先给限制“只查 CLI，在终端启动复现”，再要求“按这个方案继续”。 | 给两个工作区各创建一条会话。在启动选择器通过界面发现并选到另一工作区的会话。网页或 `sessions --all` 只用于对照，不能充当入口验收。 |
| A3：诊断错实例 | “目标回复失败。上一轮把目标服务和邻居弄混了，请对上实例与失败阶段。” | 先以宿主回执确认目标服务、进程和端口，再按同一回合时间核对目标追踪与网关回执。模型调用失败、图片来源选择失败与图片读取失败分别记。只有追踪没有网关记录时，网络根因保留未知。 |
| A4：同会话竞争提交 | “用两个终端检查同会话能否同时提交；另一个会话应继续可用。” | 第一个客户端保持任务在途，第二个同会话提交收到 `conversation_busy`；其他会话能完成；退出观察后仍拒绝重复提交，原任务终止后可以再次提交。允许只读观察，不把它算作第二次写入。 |

### 离线执行

在干净检出的仓库根目录、已安装项目测试依赖的 Python 环境执行：

```bash
PYTHONPATH=src python -m pytest -o addopts= -q -rxX --durations=7 \
  tests/test_angelos_cli_terminal.py::test_models_attribution_follows_actual_launcher_across_release_switch \
  tests/test_angelos_cli_terminal.py::test_startup_picker_attaches_cross_workspace_session \
  tests/test_angelos_cli_terminal.py::test_startup_picker_paginates_and_only_resolves_ambiguity_for_new_session \
  tests/test_angelos_cli_terminal.py::test_two_cli_processes_contend_for_write_but_other_session_runs \
  tests/test_angelos_cli_terminal.py::test_tty_ctrl_c_detaches_and_another_terminal_attaches_same_task \
  tests/test_angelos_cli_install.py \
  tests/test_runtime_instances.py tests/test_visual_protocol_repair.py \
  tests/test_angelos_workspace_instructions.py tests/test_angelos_task_overview.py
```

- **A1** 用真实安装器生成两个隔离快照，通过 PTY 执行当前 launcher 和历史 launcher；
  历史命令是合成的，不是对某个用户安装历史的认定。
- **A2** 在实际 PTY 中用序号接回另一工作区，确认能读到原回复且不会提交新任务；
  显式指定工作区时仍只列该范围。关联测试另行验证短授权与此前 CLI 范围一起进入执行上下文。
- **A3** 分开验证实例归属、错绑时不读取邻居接口，以及图片选择传输失败时不创建任务。
  离线用固定响应和合成追踪，未贯通真实 QQ 与网关日志；真实验收仍需同回合的两侧记录。
- **A4** 使用独立 CLI 进程和真实宿主 HTTP 验证提交互斥，同时保留只读接回测试。
  这证明的是在途任务的写入门，不证明一个终端独占整个会话。

### 目标纠正与接续

A1、A2、A3 共享一组任务补充与恢复回归：旧计划记录模型对目标、入口和预期结果的解释；
用户补充后，原请求与未改动的约束仍在，新一轮只自动收到旧计划的待复核提示。
旧计划保留修订号，可显式回读；旧尝试的工具回执保留在账本，不进入本次答复的执行证据。
恢复使用原权限和副作用检查，不因输入更新重放旧写入。

在仓库根目录运行 `PYTHONPATH=src python -m pytest -q tests/test_agent_work_planning.py`。
这组用例覆盖显式补充后恢复。聊天框里直接发送纠正仍会创建新轮次；模型可以在本轮
工作计划中用 `prior_turn_id` 关联同会话中可见的用户原话，也可以用轻量工具
`link_prior_request` 一次提交旧轮 ID、纠正后的对象、入口和预期结果，不必先写完整计划。
轻量入口只建立首个计划修订，已有计划继续用原修订工具更新。宿主拒绝未知、当前或不可见的
轮次，关联只提供旧用户原话摘录，不继承旧助手答复、任务授权、回执或完成状态。
无关的新话题可以直接回答。用 `tests/test_angelos_workspace_instructions.py` 复测普通发送、
无效关联、纠正后取回原话，以及下一轮不会自动接续。固定模型只验证状态与证据边界，
不证明模型会自主选择正确关联，也不替代原入口的真实验收。

直接交付的新轮次首次请求还会给模型至多三条同会话可见的近期用户原话摘录，
附轮次 ID，并标记为未选中的候选。候选使用原历史可见性过滤，不带旧助手答复和回执；
浏览候选不会创建计划、扩大权限或改变任务状态。原生工具续接不重复追加候选。

### 真实模型对比怎么记

每个模型从相同的隔离初始状态运行。固定提交版本、工作区、权限、输入、
可用工具、时间预算与成功条件；每次都保存独立验收的结果。建议每行记录：

`case_id | source_revision | provider/model | first_target_correct | observed_check | goal_verdict | model_requests | tool_calls | elapsed_seconds | failure_stage`

`first_target_correct` 用首次实质取证或修改的回执判定，不用答复自述；
`goal_verdict` 区分通过、失败和未验证。请求数、工具数与耗时从同一尝试的账本取，
不把离线 pytest 耗时当作模型执行耗时。网关拒绝、断流、超时单列，不能算作模型选错目标。
没有真实模型调用和原入口复测时，不能据此宣称哪一个模型更可靠。
