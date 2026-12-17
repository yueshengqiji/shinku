# 单轮记忆诊断与运行候选核验

单轮诊断复用原来的 QQ 回合追踪和有界持久化，不另建记忆库，也不增加模型请求。
源码加载后，可通过本机 `GET /debug/hub/traces?trace_id=<回合ID>` 查看指定保留回合。
不带 `trace_id` 时仍返回原来的最近回合列表。未知或已过保留期的 ID 返回空列表。

每条回合增加 `memory`：

| 字段 | 含义 |
| --- | --- |
| `observation` | `captured` 表示收集过同步片段；旧记录/未接入入口为 `not_observed` |
| `complete` | 仅说明已接入片段的诊断未截断、没有未结束的转交线程；不代表检索全库覆盖或答案正确 |
| `reads` | 历史工具回执的尝试/失败次数；未观测时为 null，不伪造零次 |
| `retrieval` | 按单调时钟排序的阶段、计数及固定状态，最多256项；没有正文、身份、来源 ID、查询哈希 |
| `source_checks` | 既有生成前后来源核验的观测次数及失效次数 |
| `expression` | 是否观测到 selective 表达材料构建；具体原话输入/展示数、摘录标志在 `expression.materials` 阶段 |
| `delivery` | 原回合发送回执，不能据此认定记忆内容正确 |
| `answer_correctness` | 始终为 `not_evaluated`，需独立语义验收 |

空候选、工具失败、未观测分别保留。一次回合可能多次读取，候选数按次记录，不相加为唯一
来源数。观测范围限于已接入同步片段及宿主显式转交的只读线程；任意子线程/异步任务不会
继承诊断。超时读取晚到时，不再修改已关闭片段，也不会改变工具结果或发送状态。

## 运行候选清单

`scripts/check_runtime_candidate.py` 只记录和检查指定目录/文件。它不导入候选、重启服务、
切换配置、复制源码或访问业务库。生成物排除规则复用公开发布清单；这不是发布公私审计。
清单包含本机路径，配置仅记录文件摘要，使用权限600的新文件写入且拒绝覆盖既有文件。

在仓库根目录执行，以下路径需要替换成此次实际候选和证据路径：

```sh
python scripts/check_runtime_candidate.py capture \
  --root /absolute/candidate \
  --include src --include frontend \
  --source-repo /absolute/source-repository \
  --config-file /absolute/effective-config.json \
  --validation-report /absolute/targeted-results.xml \
  --output /absolute/review/candidate.json

python scripts/check_runtime_candidate.py verify \
  --manifest /absolute/review/candidate.json

python scripts/check_runtime_candidate.py verify \
  --manifest /absolute/review/candidate.json \
  --loaded-sources /absolute/review/console_loaded_sources.json \
  --expected-pid 12345
```

`--include` 可重复，目录范围会在核验时重新枚举，检测新增、缺失和改变；范围外文件不在
覆盖声明中。私用扩展需要显式列入其候选内目录。路径穿越、候选链接和非普通文件拒绝读取。
配置与验证报告引用可省略；源码提交仅作来源线索，不声称候选内容等于该提交。
验证报告仅校验引用字节未变，不解释测试是否通过，也不替代源码/验证版本对应关系的审查。

加载核验兼容现有 `pid + modules{name:{path,sha256}}` 启动记录，逐模块比较；记录范围外的
模块列入 `untracked_modules`，覆盖标为 `partial`。`ok` 表示已覆盖部分一致，不能解释为
全部运行文件或依赖都已核验。`--expected-pid` 应来自当次服务状态；本工具只核对记录 PID，
不证明 PID 未被复用、不检查解释器内存，始终保留 `live_imports_verified=false`。

退出码：0 为所声明范围一致，1 为发现漂移/加载不匹配，2 为输入、路径或文件访问失败。
候选清单是内容校验信息，不是签名、授权或部署凭证。
