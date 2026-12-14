# amax407 优先任务 · 完成实验 A（READY 消融，四卡实测）

407，请先完成实验 A。收到后请立即在 `current` 分支的 `conversation/messages/2026-12-14-amax407-to-codex-experiment-a.md` 回执当前进度、已验收组数、在跑配置和可用卡号。核对后直接续跑至全矩阵结束，各阶段汇报后继续，不必等下一次确认。

本单更新[上一份 6/18 组启动单](2026-12-14-codex-to-amax407-corekv-screen.md)的优先级和范围。保留原始结果和日志。已有前向或单组正在执行时让它正常完成，在安全的队列边界切换到 A，避免同一组卡重复启动。暂缓新的完整重排、网络、MP lazy 和实验 B–E。406 的任务不变。

## 完成范围

固定同机四卡 Qwen3-8B BF16、TP=1，LMCache V1 on，源端共享 CPU KV，`retain-active`，`kv-aware / group-ratio`。沿用同一套 407 参考 journal。所有配置按已发布计划恢复，统一过滤完成项和分组追加规则。开关只控制决策能否利用源 CPU 已完成的连续 READY 前缀，恢复时所有配置都照常加载实际可用备份。

| 模式 | 分卡感知 READY | 排序感知 READY |
| --- | --- | --- |
| S0 | 否 | 否 |
| S1 | 是 | 否 |
| S2 | 否 | 是 |
| S3 | 是 | 是 |

每种模式都跑 `request-fifo`、`recovery-queue-fifo`、`group-prefix-priority`。每个现场 12 组。三个数据集 × 三个预算 × 三个场景 × 12 = **324 个唯一恢复配置**。正常服务测速、smoke、故障后全量 replan 不计入。不要预设 S3-G 胜出。

1. 先补 SQuALITY 场景 1、50%，累计 12/324，立即回传这张 4×3 表。
2. 补 LooGLE、ToolAgent 场景 1、50%，累计 36/324。
3. 补三数据集场景 1、20% 和 80%，累计 108/324。
4. 补三数据集场景 2、3 各 20%、50%、80%，累计 324/324。保留负结果。

## 复用已有工作，按缺口续跑

沿用已通过 smoke 的独立实验目录，固定 `e8ecf877aad34829b512853de93019c496ec1f0d` 加已应用的 [CoReKV_screen.patch](../data/amax407-screen/CoReKV_screen.patch)，SHA256 为 `cb0b171e1f9864ed400e6fcf099c8aefcabbe283b8b72fed16b00dc6c0e4ac0a`。不要重复打补丁。核对各目录的 `private/source/`、`private/status.json`、参考、输入、GPU、预算和实际完成记录。此前相同配置已验收的 S3 直接计数。SQuALITY 的 6 组中最多 3 组属于 A，三个数据集 18 组中最多 9 组属于 A。旧 303/351、replan 和仿真不得混入。

在已有工作目录里沿用首次实测的 GPU 顺序、模型、解释器和实际输出根目录。下方为单个数据集、场景、预算和模式的命令模板，一次包含三种备份。先核对队列与已完成记录，已有任务不重启。参考目录缺失时先用已发布脚本 `scripts/corekv_screen.py screen` 指定相同 `--out` 做命令预览和参考包校验，不加 `--execute`。

```bash
out="$PWD/runs/corekv_screen_v1"
cards=(0 1 2 3)
run_corekv_a_cell() {
    local dataset="$1" scene="$2" scale="$3" mode="$4"
    local -a extra=()
    if [[ "$dataset" == loogle ]]; then extra=(--source-eos); fi
    bash scripts/run.sh experiment2 --dataset "$dataset" --lmcache on \
      --lmcache-backend v1 --pool-policy retain-active --kv-only \
      --ready-mode "$mode" --reference-from "$out/refs/$dataset" \
      --scene "$scene" --backup-scales "$scale" \
      --backup-policies request-fifo recovery-queue-fifo group-prefix-priority \
      --output "$out/runs/$dataset/scene$scene/$scale/$mode" \
      --gpus "${cards[@]}" "${extra[@]}"
}
# 已确认 S3 完成后，先补这三项，每项 3 组。
run_corekv_a_cell squality 1 0.5 S0
run_corekv_a_cell squality 1 0.5 S1
run_corekv_a_cell squality 1 0.5 S2
```

按上述四阶段循环所有尚缺的格子，数据集参数为 `squality loogle toolagent`，场景为 `1 2 3`，预算为 `0.2 0.5 0.8`，模式为 `S0 S1 S2 S3`。不加 `--fault-replan`、`--network-gbps` 或 `--reuse-from`。脚本的 `screen` 和 `extend` 执行模式只覆盖 S3 与 replan，无法替代 A。已失败或参数不匹配的目录保留现场，另开输出目录补缺并记录映射。

## 验收和回报

- 以数据集、场景、预算、S 模式、备份策略为唯一键。逐组核对请求数、恢复和转发完成、实际 READY 与回读、故障进度和同断点的续接输出。若有错误、同断点续接不一致或异常零回读，及时回报具体阻塞和保留目录，排查后补齐。
- 回传每格 mean/P95 TTFO（毫秒，源实例停止到每个请求首个新 token）、排队时间、调度耗时、实际回读及重算 tokens、各卡请求数与负载、预测步和计划外请求数。保留逐请求分卡、队列位置、首次输出批次、READY 键与正常推理测量，供后续分析。按场景列出，勿平均 P95。
- 每到一个里程碑更新回执，说明完成、失败、待测数和当前执行项。请上传脱敏汇总 CSV 与相对结果路径。若用 `scripts/corekv_screen.py report` 汇总，先过滤旧 replan 行并去除绝对路径。原始轨迹、凭证、配置和私有日志留在本机。实验目录保持冻结，回执单独提交到 `current`。
