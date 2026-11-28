# 四卡A6000故障恢复实验：legacy_v2

基于 [legacy](https://github.com/fishcsc/failure-recovery/tree/legacy) 的独立变体。只加入完成备份计划绑定、故障遗漏请求队尾追加，以及三种方法的正常预规划。保留旧分卡/拆组/group-ratio成本口径、共享组两阶段选块和reselect替换。

| 行为 | legacy_v2 |
| --- | --- |
| 正常预规划 | DejaVu、Lumen、Ours有备份时都约每16步生成计划，仍使用旧成本，不抵扣CPU |
| 故障计划 | 采用冻结READY目录内绑定的完成计划，旧请求分卡及相对顺序保持 |
| 遗漏请求 | DejaVu延续轮询；Lumen/Ours按当前缺失量均衡，追加到已有队尾 |
| 备份池 | 保留legacy的reselect，允许主动替换，不加入retain-active |
| 备份流水线 | 保留legacy的后台异步与前台引用管理，不增加逐Step同步等待 |

“追加时按缺失量”只适用于故障时遗漏的新请求及其目标负载估计，不会把正常预规划的分卡/排序改成current的CPU-aware算法。详见 [legacy_v2流程与边界](docs/LEGACY_V2.md)、[三版比较](docs/VERSIONS.md)。

## 在amax407准备

```bash
git clone --branch legacy_v2 https://github.com/fishcsc/failure-recovery.git failure-recovery-legacy_v2
cd failure-recovery-legacy_v2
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
bash scripts/run.sh smoke --output runs/legacy_v2_smoke_001
```

Smoke用真实模型，检查实际加载CPU KV、同现场精确进度、全部恢复/转发完成，以及有/无备份续接token SHA256一致。目标GPU smoke仍需要在amax407执行，CPU测试不能代替它。

## 正式运行

```bash
bash scripts/run.sh overview --dataset squality --scenes 3 --output runs/legacy_v2_overview_001
bash scripts/run.sh experiment1 --dataset squality --scenes 3 --output runs/legacy_v2_exp1_001
bash scripts/run.sh experiment2 --dataset squality --scenes 3 --output runs/legacy_v2_exp2_001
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
tmux new-session -d -s corekv-legacy_v2 'cd /实际路径/failure-recovery-legacy_v2 && bash scripts/run_all.sh all runs/legacy_v2_formal_001 >legacy_v2_formal_001.log 2>&1'
```

输出顶层仍是 `before_failure.md`、`failure_schedule.md`、`after_recovery.md`，各恢复组合保留同名逐请求/备份/分组/分卡/批次明细。`private` 保存代码快照、故障参考、环境和详细记录。正常吞吐/TTFT/TPOT独立在线测，不用回放时钟。TTFO是源停止到各请求首个新续接token。

同输出目录重启保留成功和失败项，继续未执行项；换代码/参数请换目录。单项失败记录原因后继续，不反复重试筛结果。不要同时在同四张卡上运行两个版本。
