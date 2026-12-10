# amax406 · 按 Overview 源负载做 CPU 容量对照

请用 GPU 4–7 为 SQuALITY 和 LooGLE 做正常推理 CPU 缓存容量对照。此任务按用户 2026-12-10 的修正，源工作负载使用当前 Overview 的输入文件、过滤规则、原始行序、固定 QPS、输出和引擎设置。入口直接复用 `workload.load_trace`。四张卡各跑一档容量的独立源实例，以测量源实例正常推理性能。该并行方式沿用容量对照实验，每个容量都向一张卡完整发送同一条源请求流，测量期间 CPU KV 来自各自的独立 MP 服务。

先核对 GPU 占用，与现有四卡仿真任务串行使用 GPU。407 仍处于用户要求的暂停状态。

## 工作负载

| 数据集 | 源 QPS | 顺序和输出 | 300 秒提交请求数 |
| --- | ---: | --- | ---: |
| SQuALITY | 1.5 | 已分词文件原行序，输出长度沿用该条轨迹 | 450 |
| LooGLE | 1.0 | 原文档与问题行序，自由生成至 EOS 或上下文上限 | 300 |

两个输入都要符合 [manifest](../../data/manifest.json) 的 SHA256。使用所有符合 Overview 过滤规则的请求，依次发送需要的前 300 秒部分。数据准备保存每条原始行号与到达时间，容量间请求和时序一致。达到文件末尾时如果请求数不足，入口报错。SQuALITY 总共 635 条，固定 1.5 QPS 单次发送约 423 秒。LooGLE 总共 2,774 条。此任务使用 Overview 的 **300 秒**到达时长、**60 秒预热**和**60 秒统计窗口**，默认统计第 **240–300 秒**，同时提供全程曲线。某个 Overview 故障场景的正常测速窗口在对应故障时刻前 60 秒，汇总时应注明窗口端点。

旧 ToolAgent 容量长测的脚本选了输入长度 8,192–10,240 范围内的 38 个前缀组，每组取前三条，循环轮换访问。这是重复访问负载，旧表需附带该口径。此次两个数据集的源负载按 Overview 原序运行。

## 运行条件和输出

- 指定 vLLM 和 LMCache 0.5.6，BF16 Qwen3-8B。开启 GPU APC、分块预填充，GPU KV 为 11,780 个 16-token 块。上下文 40,960、批 token 8,192、最大序列数 256、GPU 利用率 0.90、引擎 seed 20261019。
- 使用 `LMCacheMPConnector`，`lazy_offload=True`、`EVICTION_AWARE`、`max_deferral_seconds=0`。本地 CPU、LRU、256-token chunk。启动日志要求 `MP LAZY VERIFIED`，实际连接器和配置保存到 `engine.json`。引擎运行原生 add_request／step，采集队列与性能记录。
- 容量为 **5.43、17.01、28.60、51.77 GiB**。先测四张物理卡各自的原生 vLLM APC 基线，再测四轮容量配置，逐轮轮换容量与 GPU。每档最终在四张卡各跑一次。
- QPS 按上表固定。即使 CPU 容量影响不明显，仍保留结果及命中、回读、排队数据，如实判断该 Overview 负载下容量是否形成瓶颈。
- 吞吐只统计输出 token。CPU 回读量为同一实测窗口中的 MP `num_chunks_loaded` 差值乘 256。吞吐、TTFT 到达集合和 running／waiting 均使用相同的实测起止边界。读取在 step 间进行，准确边界写到 CSV。
- 每卡独立源负载容量对照没有背景 traceB。结果用于源实例缓存容量分析。Overview 四实例的背景负载仍按原正式实验口径记录。

## 准备和执行

先更新 `current` 并使用本机模型与环境。LooGLE 文件缺失时可按 [重建说明](../data/amax407-local-validation/runtime-parity.md#补齐-loogle-的精确输入) 生成并核对 SHA256。所有输出用新目录，以保留已经跑过的结果。

```bash
git pull --ff-only
set -a
source config.env
set +a
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export VLLM_BATCH_INVARIANT=1 TOKENIZERS_PARALLELISM=false
"$BENCH_PYTHON" -m unittest discover -s tests -p test_normal_capacity.py -v
```

`--prepare-only` 只写入输入和参数。先核对 SQuALITY 的 450 条、LooGLE 的 300 条，以及配置中原序、QPS 和 EOS 设置。

```bash
set -e
for dataset in squality loogle; do
  "$BENCH_PYTHON" deployment/run_normal_lazy_capacity.py run --dataset "$dataset" \
    --model "$MODEL" --gpus 4 5 6 7 --prepare-only \
    --output "runs/amax406_overview_load_capacity/$dataset"
done
```

准备通过后原命令去掉 `--prepare-only`，四轮及原生对照串行执行。每轮各卡先加载和内核预热，再统一开始请求时钟。到达结束后最多继续 600 秒观察已提交请求的 TTFT，排空期间的输出不计入 240–300 秒吞吐。

```bash
set -e
for dataset in squality loogle; do
  "$BENCH_PYTHON" deployment/run_normal_lazy_capacity.py run --dataset "$dataset" \
    --model "$MODEL" --gpus 4 5 6 7 --no-plot \
    --output "runs/amax406_overview_load_capacity/$dataset"
done
```

每个数据集是一次四卡原生对照加四轮容量测试，至少 25 分钟请求到达时间，另加模型加载、预热和末尾排空。两数据集依次运行。

## 曲线和回执

原始曲线数据及 CSV 默认生成。matplotlib 已可用的环境可以执行下列命令补 PNG／PDF，测量环境不需要为画图升级推理依赖。

```bash
for dataset in squality loogle; do
  "$BENCH_PYTHON" deployment/run_normal_lazy_capacity.py plot \
    --output "runs/amax406_overview_load_capacity/$dataset"
done
```

回传 `means.json`、`measurements.csv`、`gpu_matched_comparison.csv`，以及 `normal_inference_timeseries`、`queue_timeseries`、`cpu_timeseries`。CSV 含实际窗口、输出吞吐、平均／P95 TTFT、CPU 回读 tokens、平均 running／waiting、尚未返回首 token 的数量。保留每个 worker 的 `metrics.json`、原生请求与输出记录、MP counters 和启动命令。请在 `conversation/messages/` 回报准备核验、实际开始时间和最终结果，注明这次使用 Overview 源负载单实例容量对照。
