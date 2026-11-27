# 四卡 A6000 故障恢复实验

**本分支是新版。** 两版分别在 [`current`](https://github.com/fishcsc/failure-recovery/tree/current) 和 [`legacy`](https://github.com/fishcsc/failure-recovery/tree/legacy)，`main` 保持新版。区别、历史来源和同时部署方式见 [两版说明](docs/VERSIONS.md)。

本仓库是 2026-11-27 的独立实验代码，支持 **overview、实验 1（调度）、实验 2（备份）**，以及 SQuALITY、ToolAgent 两个输入。目标机已安装 `failure_recovery_qwen3_32b_a100_20261103` 迁移包时，可以复用其 Python 环境、vLLM 源码和数据。**不要覆盖旧包，也不要重新安装整个 CUDA/vLLM 环境。**

更新前的仓库代码保存在 [`archive/pre-a6000-update-20261127`](https://github.com/fishcsc/failure-recovery/tree/archive/pre-a6000-update-20261127)。

默认四个 TP=1 实例，第一张卡是故障源。A6000 按 **Qwen3-8B** 配置，模型需在目标机本地。旧包的 Qwen3-32B 默认值不适用于此处的单卡 48 GB 设置。

## 1. 首次更新

已有仓库先保存本地改动再 `git pull --ff-only`。没有则执行：

```bash
git clone https://github.com/fishcsc/failure-recovery.git
cd failure-recovery
cp config.env.example config.env
# amax407的Python/模型路径已填好；编辑 config.env，填写旧迁移包 LEGACY_PACKAGE 的位置
```

amax407 已确认 `BENCH_PYTHON=/data2/scchen/envs/fault_vllm/bin/python`，`MODEL=/data2/scchen/tp_error/models/Qwen3-8B`，Torch为 `2.13.0+cu129`，模型为未量化BF16。示例已填入这些值。`LEGACY_PACKAGE` 指向已经解压的旧包；其他服务器按实际位置改路径。

```bash
set -a
source config.env
set +a
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$LEGACY_PACKAGE"
# 默认链接旧包的 SQuALITY/traceB；可加 --copy，之后即可独立移动新旧目录。

bash scripts/run.sh preflight --lmcache off
```

此时检查数据、模型、GPU 和 vLLM 的两处关键源码。检查不会创建推理引擎。旧迁移包的 4065 个 vLLM 源文件已与本次源环境逐个核对，完全一致，因此无需新增 vLLM 补丁。代码哈希检查不通过时先阅读 [迁移说明](docs/MIGRATION.md)，不要直接跳过。

公开仓库不分发实验数据。SQuALITY/traceB复用旧包；ToolAgent在amax407已有时指定路径，或从源服务器私下复制。缺少ToolAgent不影响先运行SQuALITY：

```bash
# 方式一：目标机已有ToolAgent
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$LEGACY_PACKAGE" --toolagent-trace /目标机已有/toolagent_trace.jsonl

# 方式二：在amax407的本仓库目录执行。若源主机别名不同，替换amax406。
scp scchen@amax406:/data1/scchen/tp_error/kv_backup/request_count/data/toolagent_trace.jsonl data/toolagent_trace.jsonl
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$LEGACY_PACKAGE"
```

实验 1 和开启 LMCache 的 overview 还需要 **LMCache 0.5.6**。已安装可直接检查：

```bash
bash scripts/run.sh preflight --lmcache on
```

未安装时，amax407 运行 `bash scripts/install_lmcache.sh`。脚本检测 cu129 后固定官方 v0.5.6 源码，以 `LMCACHE_CUDA_MAJOR=12`、`--no-build-isolation` 针对现有 Torch 编译，避免装入源服务器的cu13 wheel。如果提示缺少开发工具链，先设 `CUDA_HOME=/实际/CUDA12.9目录`，不能只依赖Torch的CUDA运行库。脚本约束现有Torch完整版本，不升级CUDA/Torch或单独升级 Hugging Face / Transformers。[官方源码的CUDA版本选择](https://github.com/LMCache/LMCache/blob/v0.5.6/setup_extensions/build_profiles/cuda.py)、[官方安装说明](https://docs.lmcache.ai/getting_started/installation.html)。

## 2. 先做目标机验证

```bash
"$BENCH_PYTHON" -m unittest discover -s tests -v
bash scripts/run.sh experiment2 --dataset squality --dry-run --output runs/check_exp2
bash scripts/run.sh smoke --output runs/smoke_001
```

`dry-run` 准备真实输入和矩阵，不占 GPU。`smoke` 用四张卡运行真实模型，验证同一故障现场的无备份/前缀备份恢复，要求有实际 CPU KV 加载、全部恢复和后续转发完成，并逐请求比对续接 token 的 SHA256。Smoke 使用零进度容差，验证功能，不能用其小样本判断性能。四卡正式实验请在 smoke 成功后启动。检查失败时保留输出，不自动反复重试直到匹配。

## 3. 正式命令

以下默认使用 `config.env` 的 GPU 0/1/2/3，源请求文件顺序、恒定到达。**源 QPS：SQuALITY 1.5，ToolAgent 0.4；三个背景实例分别为 traceB 0.5 QPS。** 总 QPS 分别为 3.0、1.9。可用 `--source-qps`、`--background-qps` 覆盖；这不是每卡分同一个总 QPS。

```bash
# Overview：默认 LMCache off/on 都跑，实际 Full 的 0、0.2、0.5、0.8、1 倍
bash scripts/run.sh overview --dataset squality --scenes 3 --output runs/squality_overview_001

# 实验1：4种分卡 × 3种卡内排序，CPU备份为0；默认源实例开启 LMCache
bash scripts/run.sh experiment1 --dataset squality --scenes 3 --output runs/squality_exp1_001

# 实验2：3种调度 × (零备份 + 3种备份×3种正预算)，默认关闭 LMCache
bash scripts/run.sh experiment2 --dataset squality --scenes 3 --output runs/squality_exp2_001

# 更换数据集，其他设定保持相同；源QPS自动改为0.4
bash scripts/run.sh overview --dataset toolagent --scenes 3 --output runs/toolagent_overview_001
```

Overview 每现场每模式 15 组，“全部重算”复用 DejaVu 的零预算，三现场两模式 **90 组恢复**。实验 1 **36 组恢复**。实验 2 完整交叉 **90 组恢复**，加 `--kv-only` 可只固定 `kv-aware/group-ratio` 对比备份，共 **30 组恢复**。这些数量不包含参考录制及独立正常推理测速。可加 `--lmcache off/on/both` 明确覆盖默认模式，`--gpus 0 1 2 3` 覆盖卡号。

后台顺序执行，同四张卡不会同时开多套矩阵：

```bash
# 将 /absolute/path/failure-recovery 替换为实际仓库位置
tmux new-session -d -s corekv 'cd /absolute/path/failure-recovery && bash scripts/run_all.sh all runs/formal_001 >runs_formal_001.log 2>&1'
tmux attach -t corekv
# Ctrl-b d 退出观察，实验继续
```

`run_all.sh all` 依次跑 SQuALITY 的实验2→实验1→overview，再跑 ToolAgent 同三套。只跑一个数据集将 `all` 改为 `squality` 或 `toolagent`。GPU 忙时每 30 秒明确打印等待，不会终止其他任务。默认每场景一份正常 vLLM 基线及各实际保护配置的独立测速，整套耗时可能较长。

## 4. 设定与输出

| 项目 | 默认值 / 说明 |
| --- | --- |
| 模型 / 实例 | Qwen3-8B，4个独立 TP=1；GPU列表第一张故障 |
| 上下文 / Batch / Seqs | 40960 / 8192 tokens / 256 |
| GPU利用率 / KV块 | 0.90 / 16 tokens；APC始终开启，正常/恢复共享前缀池 |
| 到达 | file_order + constant，原始零基行号保留为 TA/TB 编号 |
| 时间 | 预热60秒，推理到达300秒，恢复排空最多额外600秒 |
| 故障 | seed=20261022，预热后[10,180]秒抽样，默认3个现场 |
| 回放 | 真执行参考到达/推理轨迹，仅故障点核对源running ID；Decode进度误差≤3 tokens，Prefill精确 |
| 分卡 | balanced 和 kv-aware 分卡均扣 READY CPU；Ours卡内group-ratio也扣 READY CPU |
| 备份 / 恢复 | 全部prefix；后台异步备份；retain-active；按需串行加载；保留已生成tokens并续接 |
| 备份周期 | 通常16步更新预测计划，期间仍处理增量KV备份，不是16步才复制一次 |
| 预算 | 本场景源running实际完整KV块按Hash去重的 Full；不是GPU最大池，也不是CPU READY量 |
| LMCache | 只在故障源开启，LMCache容量+故障备份预算=2×源GPU KV池；幸存实例只APC |

每套输出只看三个顶层文件：

- `before_failure.md`：独立在线的正常吞吐、TTFT、TPOT、Step时间和对原生下降比例，逐 GPU 列出。
- `failure_schedule.md`：故障参考、实际Full、备份预算、各组合明细链接及失败原因。
- `after_recovery.md`：各现场平均/P95 TTFO、恢复TPOT及各幸存卡实际Prefill量。

每个恢复组合也保留同名三份 Markdown，包含请求状态、备份区间、目标 GPU、组/队列和恢复批次。`private/` 保存代码快照、配置/环境、进度、参考轨迹及详细 JSON，通常不用打开。

TTFO 是**源停止→每个请求首个新续接 token**。故障前正常 TTFT 是**到达→首token**，两个指标不能混用。只把相同 mode/预算/参考下的方法配对。Overview 的“全部重算”允许幸存卡已有 APC，仅禁止恢复源检查点。

相同命令和输出目录重启会继续尚未执行的项，保留已有成功/失败项。代码在首次启动时冻结到 `private/source`，中途 `git pull` 不会改变已冻结实验；换版本或参数请换新目录。失败项不会自动重试或混入成功均值。退出非零表示存在失败或未完成项。

详细流程、策略定义及迁移边界见 [docs/MIGRATION.md](docs/MIGRATION.md)。源端验证及不能代替目标机实测的部分见 [VALIDATION.md](VALIDATION.md)。
