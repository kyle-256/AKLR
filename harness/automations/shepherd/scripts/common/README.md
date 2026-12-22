# 自动化公共能力

这里只放 gh-aw 和 GitHub Actions 无法覆盖的内容。**接入场景只需要读 `scenario.py` 和 `progress/reporter.py`**，其余是框架内部，由 `actions/` 和 `workflows/` 调用。

```text
scenario.py           一个场景：Target 是什么，Result 如何，Scenario 怎样分组和报告
progress/             执行中的进度，按数据流向排列
  reporter.py           脚本上报阶段和恢复点
  publisher.cjs         上传结果目录的快照，并通知 Dashboard
  snapshots.py          读取快照，恢复结果和恢复点
  dashboard.py          在帖子里显示进度
runs/                 一次次 Worker Run
  worker_run.py         一个 Run 的状态：是否结束、达标、获准执行
  delegation.py         同一请求只委派一次，何时唤醒 Shepherd
  command.py            暂停、恢复、取消、重试
github.py             GitHub API 和评论用的 Markdown
```

## 为什么 gh-aw 不能替代

| 能力 | 原因 |
| --- | --- |
| `scenario.py` | Worker 不经过 gh-aw。Actions 只知道 Job 的成败，不知道目标和是否达标 |
| `progress/` | gh-aw 看不到 Worker 脚本内部，状态评论只覆盖它自己的 Run。Step 运行中只有 JavaScript SDK 能上传，所以 `publisher.cjs` 不是 Python。Actions 不能按版本选择 Artifact，所以需要 `snapshots.py` |
| `runs/delegation.py` | `concurrency` 只排队，`skip-if-match` 只查 Issue 和 PR，Work Queue 的 Worker 必须是 gh-aw 工作流，且不能与 Ledger 同时使用 |
| `runs/command.py` | gh-aw 没有取消或重跑 Run 的输出 |

固定流程（Release、Stack 升级）只使用 `github.py`。Kernel 优化使用全部能力，其 Worker 目前为模拟。Inference E2E 和 Kernel 淘汰尚未实现。
