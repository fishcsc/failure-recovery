# 四卡A6000故障恢复实验：旧实验版 legacy

此分支保留**旧SQuALITY实验算法**，来源为 `squality_overview_fault_only_20261122_113339_runtime` 冻结代码。它与11月21日实验2的 `scheduling.py` 和 `cpu_kv.py` 完全一致，同时包含11月22日的LMCache接入与故障点校验。不是11月3日32B迁移包，也不是更早的串行备份版。

新版位于 [`current`](https://github.com/fishcsc/failure-recovery/tree/current) / [`main`](https://github.com/fishcsc/failure-recovery/tree/main)。完整差异见 [两版说明](docs/VERSIONS.md)。本分支保持旧算法，移植入口仅用于在amax407组织同样的overview、实验1、实验2。

## 核心区别

| 项目 | 此旧版 | 新版 |
| --- | --- | --- |
| balanced分卡 | 完整恢复输入，不扣CPU备份 | 扣READY CPU前缀 |
| KV组分卡/拆组 | 考虑前缀共享，不扣CPU备份 | 同时考虑CPU与共享 |
| group-ratio排序 | 只考虑前序共享 | 同时考虑READY CPU |
| 故障计划 | 输入精确匹配才复用，失配则重算 | 绑定完成保护计划，仅追加新请求 |
| 备份替换 | 原有reselect，可主动替换 | 支持reselect/retain-active，迁移默认retain |

两版都使用后台异步备份，不能把此对照解释为“串行与并行”。如果只研究调度改动，新版加 `--pool-policy reselect`，使池替换口径一致。此旧版不支持retain。

## 在amax407准备

```bash
git clone --branch legacy https://github.com/fishcsc/failure-recovery.git failure-recovery-legacy
cd failure-recovery-legacy
cp config.env.example config.env
# Python和模型路径已填好，只需补充LEGACY_PACKAGE旧迁移包的实际解压路径
set -a
source config.env
set +a
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$LEGACY_PACKAGE"
```

已确认环境为 `/data2/scchen/envs/fault_vllm/bin/python`，Torch `2.13.0+cu129`；模型为 `/data2/scchen/tp_error/models/Qwen3-8B`，未量化BF16。复用旧包的vLLM、SQuALITY和traceB，不重装Torch/vLLM。公开仓库不分发数据和模型。ToolAgent另用目标机已有文件：

```bash
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$LEGACY_PACKAGE" --toolagent-trace /已有的/toolagent_trace.jsonl
# 或在目标机本仓库目录私下复制，再跑prepare_data校验；源主机别名按实际替换
scp scchen@amax406:/data1/scchen/tp_error/kv_backup/request_count/data/toolagent_trace.jsonl data/toolagent_trace.jsonl
```

LMCache与新版复用同一环境。未安装时 `bash scripts/install_lmcache.sh` 会针对cu129和既有Torch编译固定的官方LMCache0.5.6；须有CUDA12.9的nvcc工具链，必要时设置 `CUDA_HOME`。不安装源端cu13 wheel、不升级Torch。见 [迁移与验证](docs/MIGRATION.md)。

```bash
"$BENCH_PYTHON" -m unittest discover -s tests -v
bash scripts/run.sh preflight --lmcache off
bash scripts/run.sh preflight --lmcache on
bash scripts/run.sh smoke --output runs/legacy_smoke_001
```

Smoke用真实模型，检查实际加载CPU KV、同现场精确进度、全部恢复/转发完成，以及有/无备份续接token SHA256一致。目标GPU smoke仍需要在amax407执行，CPU测试不能代替它。

## 正式运行

```bash
bash scripts/run.sh overview --dataset squality --scenes 3 --output runs/legacy_overview_001
bash scripts/run.sh experiment1 --dataset squality --scenes 3 --output runs/legacy_exp1_001
bash scripts/run.sh experiment2 --dataset squality --scenes 3 --output runs/legacy_exp2_001
# ToolAgent只需将 --dataset squality 改为 --dataset toolagent
```

| 实验 | 矩阵 | 默认三现场恢复组数 |
| --- | --- | --- |
| overview | 全部重算、DejaVu(equal/source/FIFO)、Lumen(balanced/source/FIFO)、Ours(KV/group-ratio/共享组)；0/.2/.5/.8/1倍；LMCache关/开 | 90；全部重算复用DejaVu零预算 |
| 实验1 | 4种分卡×source/shortest/group-ratio；无备份，LMCache开启 | 36 |
| 实验2 | equal/source、balanced/source、KV/group-ratio × 零备份及equal/FIFO/共享组的.2/.5/1倍预算；LMCache关闭 | 90；--kv-only缩为30 |

默认GPU0123，四个TP=1实例，第一张故障。SQuALITY源1.5QPS，ToolAgent源0.4QPS，三个traceB各0.5QPS，均file_order/constant。上下文40960、batch8192、seq256、GPU利用率0.9、KV块16tokens。预热60秒，seed20261022在预热后[10,180]秒抽故障，到达300秒，恢复最多额外600秒。APC对所有请求开启，恢复续接生成。

预算在此迁移入口统一为**目标机当前running的实际唯一完整KV块**，并非历史overview的最大GPU池；LMCache+备份上限仍是2倍源GPU KV池。默认会重新录制现场，不读取源机历史backups。因此保留旧算法不等于复现历史绝对数值。故障只校验源running和进度，Decode容差3tokens，Prefill精确。

后台执行：

```bash
# 将路径替换为目标机实际克隆位置
tmux new-session -d -s corekv-legacy 'cd /实际路径/failure-recovery-legacy && bash scripts/run_all.sh all runs/legacy_formal_001 >legacy_formal_001.log 2>&1'
```

输出顶层仍是 `before_failure.md`、`failure_schedule.md`、`after_recovery.md`，各恢复组合保留同名逐请求/备份/分组/分卡/批次明细。`private` 保存代码快照、故障参考、环境和详细记录。正常吞吐/TTFT/TPOT独立在线测，不用回放时钟。TTFO是源停止到各请求首个新续接token。

同输出目录重启保留成功和失败项，继续未执行项；换代码/参数请换目录。单项失败记录原因后继续，不反复重试筛结果。不要同时在同四张卡上运行两个版本。
