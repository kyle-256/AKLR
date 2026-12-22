# 自动化公共能力

这里只放 gh-aw 和 GitHub Actions 无法覆盖的内容。权限、路由、派发、串行、决策记录和评论都由 gh-aw 完成，见 `workflows/shepherd.md`。

| 文件 | 能力 | 为什么需要自研 |
| --- | --- | --- |
| `contract.py` | `Target`、`Result`、`Outcome`：目标是什么，如何结束，是否达标 | AKLR 的领域契约 |
| `scenario.py` | `Scenario`：场景的扩展点，自带 `plan` 和 `report` 命令 | 目标的分组、断点跳过和逐目标报告是领域规则 |
| `delegations.py` | `Delegations`：同一请求只委派一次、何时唤醒 Shepherd、暂停/恢复/取消/重试 | gh-aw 的 `concurrency` 只排队，`skip-if-match` 只查 Issue 和 PR，都查不到历史 Run |
| `progress.py` | `ProgressReporter`：任何脚本都可用它上报阶段、保存和读取恢复点，Python 直接调用，其他语言用命令行 | gh-aw 不了解 Worker 脚本内部的进度 |
| `publish.cjs` | `ProgressPublisher`：进度一有变化就上传快照，成功后通知 Dashboard | Step 运行中只有 JavaScript 的 Artifact SDK 能上传 |
| `text.py` | `as_code`：把 Agent 或脚本写的文字安全地显示在评论里 | `add-comment` 只净化 Agent 自己发的评论 |
| `dashboard.py` | `Dashboard`：每个帖子一条评论，汇总各 Run 的进度 | gh-aw 的状态评论只覆盖它自己的 Run，刷新需要运行 Agent |
| `schedule.py` | `FortnightlySchedule`：按固定起点判断双周 | gh-aw 的 `bi-weekly` 编译为 `*/14`，每月重新计数，不能固定到发布周 |
| `github_api.py` | `GitHubApi`：用 `gh` 读写一个仓库 | 供上述脚本和固定流程共用 |

`actions/plan`、`actions/run` 和 `actions/finish` 把它们组合成 Worker 工作流的步骤，`workflows/shepherd-events.yml` 把 GitHub 事件接到 `delegations.py`。

| 场景 | 使用的能力 | 状态 |
| --- | --- | --- |
| Kernel 优化 | 除 `schedule.py` 外全部 | 已接入，Worker 为模拟 |
| Inference E2E、Kernel 淘汰 | 与 Kernel 优化相同 | 未实现 |
| Release、Stack 升级 | `schedule.py`、`github_api.py` | 已接入 |
