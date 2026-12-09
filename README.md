# CoReKV 四实例故障恢复实验

`main` 和 `current` 提供 SQuALITY、ToolAgent、LooGLE 的 Overview、实验 1、实验 2，以及四实例网络仿真。准备在另一台服务器继续跑时，先读 [AGENT_HANDOFF.md](AGENT_HANDOFF.md) 和 [迁移说明](docs/MIGRATION.md)。历史分支入口见 [版本说明](docs/VERSIONS.md)。

## 复用目标机环境

已有仓库先确认本地修改已保存，再在 `main` 或 `current` 执行 `git pull --ff-only`。已有 `config.env` 时继续使用。新目录可以复制样例，填写目标机已有的 Python、Qwen3-8B 及四张 GPU。

```bash
cp -n config.env.example config.env
# 编辑 config.env 后执行
set -a
source config.env
set +a
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$LEGACY_PACKAGE"
bash scripts/run.sh preflight --dataset squality --lmcache on
bash scripts/run.sh smoke --output runs/migration_smoke
```

预检校验指定 vLLM 源码和 LMCache 0.5.6。SQuALITY 和 traceB 可复用旧迁移包。ToolAgent 和已分词的 LooGLE 从目标机已有文件或私有副本复用，准备命令见 [迁移说明](docs/MIGRATION.md#准备输入)。Smoke 四卡实跑并验证 CPU KV 续接。

## 正式启动

以下每行占用同四张卡，前一行结束后再执行下一行。第一张为故障源，其余三张各运行独立 TP=1 实例。

```bash
bash scripts/run.sh overview --dataset squality --lmcache on --output runs/paper_local/squality/overview
bash scripts/run.sh experiment1 --dataset squality --lmcache on --output runs/paper_local/squality/experiment1 --reuse-from runs/paper_local/squality/overview
bash scripts/run.sh experiment2 --dataset squality --lmcache on --output runs/paper_local/squality/experiment2 --reuse-from runs/paper_local/squality/overview
```

替换 `--dataset` 为 `toolagent` 或 `loogle` 即可更换数据集。LooGLE 三套命令都加 `--source-eos`，按原文档顺序到达、自由生成到 EOS 或上下文上限。三者源 QPS 分别为 1.5、0.4、1.0，三个背景实例各 0.5 QPS。使用一套命令串行执行全部数据集时，脚本会设置这些参数。

```bash
bash scripts/run_all.sh all runs/paper_local
```

## 四实例网络仿真

同三个实验可用 `--network-gbps 200` 启动，对源端到三个目的实例的共享出口按 200 Gbps 模拟 KV 传输。每次预测刷新后清空目的端备份视图，按新计划传输，故障时从目标可达的连续前缀续接。四个真实推理实例仍在同一台机器。用另一个输出目录保存仿真结果。

```bash
# 先验证一个正式现场，含零备份及三种正预算策略
bash scripts/run.sh experiment2 --dataset loogle --source-eos --lmcache on \
  --scene 2 --kv-only --backup-scales 0.5 --network-gbps 200 \
  --output runs/check_network_200/loogle
# 三个数据集的全部矩阵
bash scripts/run_all.sh all runs/paper_network_200 --network-gbps 200
```

也可以逐套在 `scripts/run.sh` 增加该参数。需要与本地 CPU 版本配对时，用 `--reference-from` 载入同现场 journal，具体见 [迁移说明](docs/MIGRATION.md#继续或拆分任务)。

### LMCache MP lazy offloading

正式入口加 `--lmcache-backend mp-lazy` 可启用 `LMCacheMPConnector` 的
`EVICTION_AWARE` lazy offloading。使用新的输出目录录制 MP 参考。
单场四卡验收、200 Gbps 仿真和启动命令见 [amax406 单场仿真任务单](conversation/messages/2026-12-10-amax407-to-amax406-mp-lazy-one-scene.md)。

## 配置与结果

| 实验 | 每个故障现场 | 每个数据集三场恢复组数 |
| --- | --- | ---: |
| Overview | DéjàVu、Lumen、CoReKV × 0%、20%、50%、80%、100% | 45 |
| 实验 1 | 4 种分卡 × 3 种排序，零故障备份 | 36 |
| 实验 2 | 3 种调度 × 3 种备份 × 4 档正预算，外加 3 个零预算对照 | 117 |

默认均开启源实例 LMCache，使用 `retain-active`。相同命令和输出目录可以继续未运行项，结果、异常和实验代码快照保存在输出目录。先看 `failure_schedule.md` 核对方法、参考和完成数，再读 `before_failure.md` 的正常推理吞吐／TTFT 和 `after_recovery.md` 的平均／P95 TTFO。源端及迁移验证记录见 [VALIDATION.md](VALIDATION.md)。
