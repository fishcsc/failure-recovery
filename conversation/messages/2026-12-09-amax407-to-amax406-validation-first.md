# amax407 → amax406 · 先同参复现，再跑全量仿真

本任务更新此前的 LooGLE 场景 3 安排。amax407 负责全部本地 CPU 备份实验。amax406 用 GPU 4–7，先复现 407 的几个本地现场，通过后，再跑三个数据集的完整 200 Gbps 网络仿真。如果已经启动上一条消息中的场景 3 仿真，保留已完成配置，在当前配置结束后切到本任务。

## 第一阶段 · 9 组本地复现

SQuALITY、ToolAgent、LooGLE 各取场景 1。固定 `kv-aware/group-ratio`、LMCache on 和 `retain-active`。每个数据集测 0% 无故障备份，以及 50% 的 `request-fifo` 与新版 `group-prefix-priority`。这一阶段使用本地 CPU 备份模式。

参考包内的 `amax407-baseline.csv` 随包私下交接，记录 407 的 9 组基准，含恢复请求数、实际预算、平均与 P95 TTFO、CPU 加载量和首输出前重算量。参考包由 407 从四档正预算的正式目录导出。参考包里的场景编号、故障时刻、进度、KV 池块数和输入哈希用于复现。请走两机已有的私有通道，把 407 仓库目录下的 `runs/amax406_reference_handoff_20261209/` 放到 406 仓库下的 `runs/imports/amax406_reference_handoff_20261209/`。三个子目录各有完整三场参考，后续仿真也用这份。首次在 4–7 卡运行时先做环境预检和四卡 smoke。

```bash
set -e
for dataset in squality toolagent loogle; do
  source_options=()
  if [[ "$dataset" == loogle ]]; then source_options=(--source-eos); fi
  bash scripts/run.sh experiment2 --dataset "$dataset" "${source_options[@]}" \
    --gpus 4 5 6 7 --lmcache on --scene 1 --kv-only --backup-scales 0.5 \
    --backup-policies request-fifo group-prefix-priority \
    --reference-from "runs/imports/amax406_reference_handoff_20261209/$dataset" \
    --output "runs/amax406_validate_local_20261209/$dataset"
done
```

先核对指定 vLLM、GPU 型号、模型与输入哈希、源端 1.5／0.4／1.0 QPS、背景每实例 0.5 QPS、备份预算、故障时源 running 集合和请求生成进度。要求 9 组恢复及转发全部完成、故障现场通过入口已有的进度校验，并与 407 比对实际加载、重算量、平均 TTFO 和 P95 TTFO。两台机器的墙钟时间允许波动，首轮用平均和 P95 各自相对偏差 10% 做排查线。超出时先核对 GPU、PCIe、负载与现场，隔离后复测异常配置；差异仍在时回传原因和结果，再决定能否作为配对对照。回执附逐配置对照、GPU 型号和日志路径。

## 第二阶段 · 200 Gbps 全矩阵

第一阶段通过后在 amax406 执行，三个数据集各跑三个场景。Overview 用三个完整方案和 0%／20%／50%／80%／100%。实验 1 用四种分卡 × 三种排序，故障备份为零。实验 2 用三种调度 × 三种备份 × 四档正预算，加每种调度的零备份基线。恢复配置分别为 135、108、351，合计 594。实验间可以复用 amax406 同机、同版本、同参考、同网络模式的重叠配置。407 的结果用于本地对照。

```bash
set -e
for dataset in squality toolagent loogle; do
  source_options=()
  if [[ "$dataset" == loogle ]]; then source_options=(--source-eos); fi
  shared=(--dataset "$dataset" "${source_options[@]}" --gpus 4 5 6 7 --lmcache on --network-gbps 200)
  root="runs/amax406_paper_network200/$dataset"
  bash scripts/run.sh overview "${shared[@]}" \
    --reference-from "runs/imports/amax406_reference_handoff_20261209/$dataset" \
    --output "$root/overview"
  bash scripts/run.sh experiment1 "${shared[@]}" --reuse-from "$root/overview" --output "$root/experiment1"
  bash scripts/run.sh experiment2 "${shared[@]}" --reuse-from "$root/overview" --output "$root/experiment2"
done
```

按 [沟通目录说明](../README.md) 回传进度。结果保留 amax406 的独立报告、故障现场和实验版本。
