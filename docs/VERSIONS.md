# 两版实验代码

`main` 和 `current` 已同步 2026-12-09 的三数据集正式实验和网络仿真入口。目标机的接续步骤见 [AGENT_HANDOFF.md](../AGENT_HANDOFF.md) 和 [迁移说明](MIGRATION.md)。`legacy` 继续保存旧实验算法。

以下记录 2026-11-27 两条分支首次交付时的算法差异。原 current 的迁移说明版本为 `f3c8bbe`。

| 项目 | legacy：旧实验版 | current / main：新版 |
| --- | --- | --- |
| 来源 | `squality_overview_fault_only_20261122_113339_runtime` 完整冻结运行时 | 2026-11-27迁移时的当前工作区运行时 |
| 对应历史 | 11月21日SQuALITY实验2同一份调度与备份核心；11月22日增加LMCache/故障点容差校验 | 后续ToolAgent/SQuALITY的CPU-aware调度与完成计划恢复 |
| Lumen分卡 | 完整恢复输入长度，不抵扣CPU备份 | 扣除连续READY CPU前缀后均衡 |
| Ours分卡/拆组 | 估计前缀共享，不抵扣CPU备份 | 同时考虑READY CPU与前缀共享，避免重复扣减 |
| Ours的group-ratio排序 | 仅扣前序请求可共享的前缀 | 同时考虑READY CPU和前序共享，按有效缺失量排序 |
| 故障时计划 | 预测与故障输入精确匹配才复用，失配则重新分卡/排序 | 使用已完成保护对应的计划，保留旧请求分卡/相对顺序，只追加未覆盖请求 |
| 池替换 | 原有reselect，允许主动替换 | 支持reselect/retain-active；迁移入口默认retain-active |
| 故障前备份 | 历史后台线程实现；按旧路径执行 | 当前后台线程实现；包含后续保护/选块/发布优化 |

两版都已经使用后台异步备份，**这里的legacy不是更早的串行备份版**，也不是11月3日32B迁移包或11月12日旧GitHub内容。`archive/pre-a6000-update-20261127` 只用于保存更新仓库之前的内容，不属于本次两版算法对照。

## 用独立目录保留两版

采用两个目录，分别配置Python、模型、旧数据包路径。这样不会在同一目录切换分支时误用旧配置或结果。

```bash
git clone --branch current https://github.com/fishcsc/failure-recovery.git failure-recovery-current
git clone --branch legacy https://github.com/fishcsc/failure-recovery.git failure-recovery-legacy
```

在每个目录按本分支README准备环境和数据。两版共用既有Python和模型，可以链接同一份数据，**输出目录必须分开，不能同时争用同四张卡**。

```bash
# 新版
cd failure-recovery-current
bash scripts/run.sh experiment2 --dataset squality --scenes 3 --output runs/current_exp2_001

# 旧版（在另一个终端中，等上一组结束再启动）
cd failure-recovery-legacy
bash scripts/run.sh experiment2 --dataset squality --scenes 3 --output runs/legacy_exp2_001
```

overview和实验1分别把 `experiment2` 换成 `overview`、`experiment1`。两版都先运行各自的 `preflight` 和 `smoke`，再正式启动。`--pool-policy retain-active` 仅新版支持；旧版不能通过传参数得到新版保留策略。

## 如何比较

比较完整历史/当前方案时保留各自默认设置，并说明包含调度、计划绑定、备份管理及默认替换策略差异。若要单独隔离算法差异，在新版显式使用 `--pool-policy reselect`，避免把retain效果混进来。故障前正常性能必须比较独立在线窗口，不能使用回放时钟。

两版的迁移入口采用相同实际Full定义、LMCache CPU约束、输入和指标口径，并在目标机录制新参考。因此旧版保留了历史**核心算法和处理路径**，不声称自动复现历史绝对耗时、历史GPU容量预算或原故障现场。三现场同seed只是相同计划故障秒数，跨版本现场能否完全相同仍应核对请求ID和进度。

旧版 `LEGACY_PROVENANCE.json` 记录每个原始文件SHA256、来源及仅用于迁移的改动。新版/旧版分别保留各自 `MANIFEST.json`。每个输出会再次冻结代码，重启不会混用另一分支的新代码。目标A6000的真实GPU验证仍需要在该服务器完成。
