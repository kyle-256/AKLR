# 自动化公共能力

这里只放 gh-aw 和 GitHub Actions 无法覆盖的内容。权限、路由、派发、串行、决策记录和评论都由 gh-aw 完成，见 `workflows/shepherd.md`。

## 场景使用的接口

| 文件 | 能力 | 为什么需要自研 |
| --- | --- | --- |
| `target.py` | `Target`：一个目标是什么 | 领域定义，Worker 不经过 gh-aw |
| `result.py` | `Result`、`Outcome`：目标如何结束，是否达标 | 同上。Actions 只有 Job 的成败 |
| `scenario.py` | `Scenario`：场景的基类，负责计划、分组和跳过已完成的目标 | Actions Matrix 只负责并行，不了解目标 |
| `progress_reporter.py` | `ProgressReporter`：任何脚本上报阶段、保存和读取恢复点 | gh-aw 看不到 Worker 脚本内部的进度 |

## 框架内部

| 文件 | 能力 | 为什么需要自研 |
| --- | --- | --- |
| `report.py`、`markdown.py` | `RunReport`：逐目标报告 | gh-aw 只报告它自己的 Run |
| `progress_publisher.cjs` | `ProgressPublisher`：运行脚本，进度变化时上传结果快照并通知 Dashboard | Step 运行中只有 JavaScript 的 Artifact SDK 能上传 |
| `snapshots.py` | `Snapshots`：读取每组最新的快照，汇总结果和恢复点 | Actions 不能按版本选择 Artifact |
| `dashboard.py` | `Dashboard`：每个帖子一条评论，汇总各 Run 的进度 | gh-aw 的状态评论只覆盖它自己的 Run，更新评论需要运行 Agent |
| `worker_run_history.py` | `WorkerRunHistory`：查询 Worker Run 及其是否达标 | gh-aw 不提供历史 Run 的查询 |
| `delegation_policy.py` | `DelegationPolicy`：同一请求只委派一次，何时唤醒 Shepherd | `concurrency` 只排队，`skip-if-match` 只查 Issue 和 PR，Work Queue 的 Worker 必须是 gh-aw 工作流，且不能与 Ledger 同时使用 |
| `run_controls.py` | `RunControls`：暂停、恢复、取消、重试 | gh-aw 没有取消或重跑 Run 的输出 |
| `github_repository.py` | `GitHubRepository`：用 `gh` 读写一个仓库 | 供上述脚本和固定流程共用 |
| `files.py` | `replace_file`：一次写完一个文件 | 快照可能在写入途中复制文件 |

`actions/plan`、`actions/run` 和 `actions/finish` 把它们组合成 Worker 工作流的步骤，`workflows/shepherd-events.yml` 把 GitHub 事件接到 `delegation_policy.py` 和 `run_controls.py`。

| 场景 | 使用的能力 | 状态 |
| --- | --- | --- |
| Kernel 优化 | 全部 | 已接入，Worker 为模拟 |
| Inference E2E、Kernel 淘汰 | 全部 | 未实现 |
| Release、Stack 升级 | `github_repository.py` | 已接入，双周判断在 `scripts/release_schedule.py` |
