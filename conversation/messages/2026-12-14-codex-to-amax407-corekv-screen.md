# 给 amax407 的任务 · 四卡实测 CoReKV 备份与恢复顺序

407 收到后请在已分配的四张空闲 GPU 上开始，回报卡号和启动状态。先跑四卡 smoke，再跑 **SQuALITY 场景 1、50% 的 6 组**。验收后沿用输出目录补 LooGLE 和 ToolAgent，共 18 组。406 的任务保持原样。

在同一台机器上运行四个 Qwen3-8B BF16、TP=1 实例。第一张卡是源，另外三张是幸存实例。按 407 参考 journal 重放真实模型前向，在指定进度协调停止源实例，保留 CPU 内存，用实际备份的 KV 在幸存卡上续接。这里验证的是单实例停服后的恢复，不覆盖整机宕机、突然断电或源进程被强杀。

## 1. 单独建工作目录

从 407 上已有 `config.env` 和已校验数据的仓库根目录执行。保留原来的工作区、未提交修改、冻结源码及结果。先用 `nvidia-smi` 确认分配给本任务的四张卡空闲。默认读 `config.env` 的 `GPUS`，可事先设置 `SCREEN_GPUS` 指定四个物理编号，空格分隔。整轮固定卡号和顺序。

```bash
set -euo pipefail
src=$(git rev-parse --show-toplevel)
cd "$src"
git fetch origin refs/heads/current
base=e8ecf877aad34829b512853de93019c496ec1f0d
work="${src}-amax407-screen-20261214"
test -f config.env
test ! -e "$work"
git worktree add --detach "$work" "$base"
cp config.env "$work/config.env"
cd "$work"
test "$(git rev-parse HEAD)" = "$base"
set -a
source ./config.env
set +a
read -r -a cards <<< "${SCREEN_GPUS:-${GPUS:?请先在 config.env 填写 GPUS}}"
test "${#cards[@]}" -eq 4
nvidia-smi
printf 'Worktree %s\nGPU %s\n' "$PWD" "${cards[*]}"
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$src"
out="$PWD/runs/corekv_screen_v1"
mkdir -p "$out"
bash scripts/run.sh preflight --dataset squality --lmcache on --lmcache-backend v1 \
  --gpus "${cards[@]}" 2>&1 | tee "$out/preflight.log"
```

`prepare_data.py` 会从旧目录链接输入并校验 SHA256。先准备 SQuALITY 和背景 traceB，扩展前补齐另外两套。 [输入清单](../../data/manifest.json) · [407 生效配置](../data/amax407-local-validation/runtime-parity.md) · [迁移说明](../../docs/MIGRATION.md)。环境要求 vLLM 源码通过指纹检查、LMCache 0.5.6。请核对新目录中模型和 Python 的绝对路径。

## 2. 加载本轮补丁，检查四卡续接

[CoReKV_screen.patch](../data/amax407-screen/CoReKV_screen.patch) 已随 `current` 发布，下面的命令直接从 Git 提取补丁。已完成第 1 步、正在等补丁的 407 可在同一 Bash 会话和新工作目录中从此处继续。确认仍在固定版本上，补丁只应用一次，勿叠加旧版 `Experiment_A.patch`。

```bash
test "$(git rev-parse HEAD)" = "$base"
git fetch origin refs/heads/current
patch="$out/CoReKV_screen.patch"
git show "FETCH_HEAD:conversation/data/amax407-screen/CoReKV_screen.patch" > "$patch"
printf '%s  %s\n' \
  cb0b171e1f9864ed400e6fcf099c8aefcabbe283b8b72fed16b00dc6c0e4ac0a \
  "$patch" | sha256sum -c -
git apply --check "$patch"
git apply "$patch"
"$BENCH_PYTHON" -m unittest discover -s tests -p test_ready_ablation.py -v
bash scripts/run.sh smoke --dataset squality --lmcache on --lmcache-backend v1 \
  --gpus "${cards[@]}" --output "$out/smoke" 2>&1 | tee "$out/smoke.log"
```

Smoke 会跑无备份和有备份两组。确认 `smoke/private/status.json` 无错误、两组均完成、正预算实际 `loaded_tokens > 0`、逐请求 `continuations` 哈希一致，恢复和转发都完成。失败先保留报错并排查，不启动正式矩阵。

## 3. 先跑 6 组

```bash
run_corekv_407() {
  "$BENCH_PYTHON" scripts/corekv_screen.py "$1" "$2" --out "$out" --gpus "${cards[@]}" \
    2>&1 | tee -a "$out/$1-$2.log"
}
run_corekv_407 first --dry-run
run_corekv_407 first --execute
"$BENCH_PYTHON" scripts/corekv_screen.py report --out "$out"
```

`first --dry-run` 应打印两次 `1 selected scenes × 3`。正式运行有独立的正常推理测速。采用本地 LMCache V1、`retain-active`、`kv-aware/group-ratio`，固定场景 1、50% 物理块预算。只导入参考现场，所有时延重新实测。不加 `--network-gbps`、`--reuse-from` 或 MP lazy 参数。

| 故障前备份选择 | S3 沿用已发布计划，追加新请求 | replan 在故障时对全部请求重新分卡、排序 |
| --- | --- | --- |
| `request-fifo` 按源请求顺序 | 1 组 | 1 组 |
| `recovery-queue-fifo` 按预测队列轮转 | 1 组 | 1 组 |
| `group-prefix-priority` 优先保护靠前组的共享前缀 | 1 组 | 1 组 |

先看 replan 列中三种备份的平均 TTFO，再横向看同一种备份沿用计划和重排的差异。TTFO 从源实例停止到各中断请求输出首个新 token，包含调度耗时。`schedule_ms` 无需再次相加。

## 4. 验收后补到 18 组

打开 `$out/screen.csv`。首轮应有 6 个不同的策略组合，每组 `n=102`。每个执行方式对应 `$out/runs/squality/scene1/0.5/{S3,replan}/private/status.json`，应有 3 项成功、`errors` 为空。`planned` 按三场登记，本轮只选一场。确认 `budget_bytes` 对应下表，`loaded_tokens`、`ready_keys` 为正，S3 确实复用了计划，replan 未复用。若同一进度的续接哈希不同，或实际读回为零，先停下排查并回报。

```bash
run_corekv_407 screen --dry-run
run_corekv_407 screen --execute
"$BENCH_PYTHON" scripts/corekv_screen.py report --out "$out"
```

同一根目录将跳过成功的 6 组，只补 12 组。不同输出根目录代表独立运行。失败项不会自动重跑，查明原因后使用新的输出根目录，保留失败现场。先完成本轮，暂不扩展其他场景或预算。

| 场景 1 数据集 | 源 QPS | 每组中断请求数 | 每组预算（字节） |
| --- | ---: | ---: | ---: |
| SQuALITY | 1.5 | 102 | 13,509,328,896 |
| LooGLE | 1.0 | 29 | 12,374,507,520 |
| ToolAgent | 0.4 | 15 | 10,130,817,024 |

三个幸存实例各接收 0.5 QPS 的 traceB。脚本为 LooGLE 自动加 `--source-eos`。按现场核对 `progress_hash`、`ready_hash`、`prefix_hash`、`route_hash` 和 `continuation_hash`。进度或可用块不同的对照只能报告端到端效果，不能把差异全归因于重排。SQuALITY 的旧 0% 场景有 103 条请求，不能拿来直接核验这 102 条续接。

## 5. 回报

收到任务、首轮 6 组结束、全部 18 组结束或出现阻塞时，在 `current` 的 `conversation/messages/` 按 [交接约定](../README.md) 另写 `YYYY-MM-DD-amax407-to-codex-corekv-screen.md` 并更新进度。回执在 `current` 提交，实验目录保持 detach。区分已领取、预检通过、已启动和实际完成数。回传基线提交、补丁 SHA256、卡号与型号、模式、场景、相对输出路径和汇总表。保留各组 `private/source/`、`private/status.json`、`result.json` 供本机复核。

汇总按数据集、备份策略和执行方式列出请求数、平均及 P95 TTFO（ms）、调度时间、排队时间、实际 CPU 加载 token、首输出前重算 token 和计划外请求数。原始输入、模型、`config.env`、私有路径和完整日志留在本机。不要直接上传含绝对路径的 `screen.csv`。
