# 自动化公共能力

按使用位置分成三组。每组只有一个入口，看入口就能知道它提供什么。

| 位置 | 在哪里运行 | 入口 |
| --- | --- | --- |
| `worker/` | Worker 工作流的 `plan`、`worker`、`report` Job | `from common.worker import ...` |
| `orchestration/` | GitHub 侧：受理、预检、控制、唤醒、展示 | `new Shepherd({github, context, core})` |
| `schedule.py`、`github_api.py` | 任意 Python 脚本 | 直接导入 |

Worker 侧用 Python，因为它与 AKLR 工具同环境运行。GitHub 侧用 `.cjs`，因为 `actions/github-script` 提供了已登录的 API 客户端，
而它只能直接加载 JavaScript。

## worker：计划、结果和报告

```text
Scenario.plan() ──> Plan ──> Worker 脚本 ──> Result ──> Report
                     │          │
                  Target     ResultRecorder、ProgressReporter
```

| 类 | 职责 |
| --- | --- |
| `Scenario` | **场景的扩展点。** 声明目标类型、分组、约束和报告列，自带 `plan` 和 `report` 命令 |
| `Target` | **场景的扩展点。** 一个工作单元，场景继承后增加自己的字段和检查 |
| `Plan` | 一次委派要做什么：请求、父 Run、续派来源、目标 |
| `RunAttempt` | 结果出自哪个请求、哪个 Run、第几次尝试 |
| `Result`、`Outcome`、`Status` | 目标如何结束，是否达标，是否需要决策 |
| `ResultRecorder` | 保存每个目标的结果，判断此前是否已完成 |
| `ProgressReporter` | 上报阶段和恢复点 |
| `RunArtifacts` | 读取并核对一个 Run 的计划和结果 Artifact |
| `Report` | 汇总结果，生成报告和后续 Job 的输出 |

接入一个场景只需声明差异：

```python
@dataclass(frozen=True, kw_only=True)
class ExampleTarget(Target):
    model: str


class ExampleScenario(Scenario):
    name = "example"  # scenarios.json 中的名称
    report_title = "Example report"
    target_type = ExampleTarget

    def columns(self, target, result):
        return {"Model": target.model}
```

执行方式不在公共代码内，由场景自己的 Worker 脚本决定。

## orchestration：GitHub 侧

工作流只调用 `Shepherd` 的方法，每个方法交给一个类处理。

| 方法 | 类 | 用途 | 所需权限 |
| --- | --- | --- | --- |
| `acceptRequest()` | `RequestIntake` | 命令或标签变成请求 | `actions: write`、`pull-requests: read` |
| `admitPlanning()` | `RequestGate` | 模型启动前拦截重复请求和过期通知 | `actions: read`、`issues: read` |
| `checkPlan()` | `RequestGate` | 占用资源前检查 Issue、交付授权和重复委派 | `actions: read`、`issues: read` |
| `runScript()` | `ProgressPublisher` | 执行 Worker 脚本并发布实时进度 | 无 |
| `recordConclusion()` | `Repository` | 结论写回原帖，重试时更新 | `issues: write`、`pull-requests: write` |
| `controlRun()` | `RunControl` | 暂停、恢复、取消、重试 | `actions: write`、`issues: write`、`pull-requests: write` |
| `wake()` | `Waker` | 需要决策时唤醒 Shepherd | `actions: write`、`issues: read`、`pull-requests: read` |
| `followDashboard()` | `Dashboard` | 刷新 Dashboard | `actions: read`、`issues: write`、`pull-requests: write` |

它们共用以下类：

| 类 | 职责 |
| --- | --- |
| `Repository` | 全部 GitHub API 调用 |
| `ScenarioRegistry` | 读取 `scenarios.json`，由 Run 找到场景 |
| `Delegation`、`Delegations` | 由 Run 标题识别委派，按请求查找委派 |
| `RunCommands` | 解析控制命令，读取可信的命令历史 |
| `ProgressSnapshot`、`ProgressReader` | 校验和读取进度快照 |

`checkPlan`、`runScript`、`recordConclusion` 分别由 `actions/preflight`、`actions/run`、`actions/record` 封装，Worker 工作流使用这些 Action。

## 固定流程和其他脚本

| 类 | 职责 |
| --- | --- |
| `FortnightlySchedule` | 双周判断。cron 无法表达隔周 |
| `GitHubApi` | 用 `gh` 读取一个仓库，支持分页 |

## 各场景的使用情况

| 场景 | 类型 | `worker/` | `orchestration/` | `schedule.py`、`github_api.py` | 状态 |
| --- | --- | --- | --- | --- | --- |
| Kernel 优化 | 动态 | 使用 | 使用 | - | 已接入，Worker 为模拟 |
| Inference E2E | 动态 | 使用 | 使用 | 按需 | 未实现 |
| Kernel 淘汰 | 动态 | 使用 | 使用 | 按需 | 未实现 |
| Release | 固定 | - | - | 使用 | 已接入 |
| Stack 升级 | 固定 | - | - | 使用 | 已接入 |

固定流程由 Actions 直接推进，没有请求、委派和续派，因此不使用前两组。
