# amax406 · 两套正常推理 CPU 容量对照

按用户最新要求，SQuALITY 和 LooGLE **各测两套**。第一套用当前 Overview 的源负载，第二套筛选真实前缀组循环访问。两套结果写入独立目录并分表报告。用 GPU 4–7，每张卡独立跑一个 TP=1 源实例和一份 LMCache MP 服务，四档容量并行。与四卡仿真任务串行使用 GPU，接续前核对当前任务和输出。407 保持用户指定的暂停状态。

## 两套负载

| 设置 | `overview-source` | `selected-cycle` |
| --- | --- | --- |
| 请求选择 | 复用 Overview 的 `workload.load_trace` 和过滤规则，保留全部有效请求的文件原序，整份读完后按相同顺序重发 | 按文档首次出现顺序选真实前缀组，每组前三条问题，公共前缀工作集目标约 40 GiB |
| 请求访问 | 整份原序流循环，循环内原始行号和顺序保持一致 | 每轮依次访问各组，每组发送一个问题，下轮轮换该组问题，三个问题循环 |
| 到达时长 | 2,400 秒 | 2,400 秒 |
| 预热／主统计窗口 | 600 秒预热，统计 600–2,400 秒 | 600 秒预热，统计 600–2,400 秒 |
| QPS | SQuALITY 1.5，LooGLE 1.0 | SQuALITY 1.5，LooGLE 1.0 |
| 输出 | SQuALITY 轨迹原输出长度；LooGLE 自由生成至 EOS 或上下文上限 | 相同 |

预计输入如下，实际选择保存在每套 `workload.json`。

- Overview 原序长测版，SQuALITY 全部 **635 条有效原请求**依次发送，结束后从第一条重新开始，共 **3,600 次**提交；原文件完整走 5 遍，再发送第六遍的前 425 条。每次重复有独立请求 ID，记录 `trace_cycle` 和原始行号。LooGLE 全部 **2,774 条**按原序，40 分钟只用到前 **2,400 条**，本轮会保持单次遍历。
- 筛选循环版，SQuALITY **42 组／126 个问题模板、39.656 GiB 公共前缀工作集**，LooGLE **15 组／45 个问题模板、39.234 GiB 工作集**。40 分钟分别计划发送 **3,600／2,400 次请求**。每次请求有独立 ID，真实 prompt token 和输出规则来自对应模板。

为满足用户要求的较长稳定性观察，本次把原序版从 300 秒扩展为 40 分钟，SQuALITY 全文件循环补足持续输入。QPS、原始输入、循环内顺序和输出语义沿用 Overview。相对于原先 300 秒正常阶段，这次明确增加了运行时长及 SQuALITY 跨轮重复访问，结果须标为“Overview 原序负载的长测扩展”。筛选版则每次重复访问约 40 GiB 的小工作集。旧 ToolAgent 容量表采用 38 组、每组 3 条的循环负载。两套新测试都固定上表 QPS，不按容量改变负载。

## 共用运行条件

指定 vLLM、LMCache 0.5.6、本地 BF16 Qwen3-8B。开启 GPU APC、分块预填充；GPU KV 固定 11,780 个 16-token 块，上下文 40,960、批 token 8,192、最大序列数 256、GPU 利用率 0.90、seed 20261019。输入 SHA256 按 [manifest](../../data/manifest.json) 核对。

LMCache 使用 **MP lazy offloading**、`EVICTION_AWARE`、`max_deferral_seconds=0`、LRU 和 256-token chunk。源日志要求有 `MP LAZY VERIFIED`，生效连接器与参数保存在 `engine.json`。容量测试跑原生 add_request／step，记录正常推理性能。

每套先测四张卡各自的**原生 vLLM APC 基线**，再跑四轮 **5.43、17.01、28.60、51.77 GiB** 容量配置。每轮容量换卡，每档最终在四张卡各跑一次，最后取四轮平均，并提供同 GPU 的原生对照。

四卡分别承载四档独立源负载，各自接收完整源 QPS。此容量对照测源实例，不添加背景 traceB。Overview 四实例含背景的正常性能属于对应正式实验表。本任务两套均报告源实例的吞吐、TTFT、CPU 回读和排队。

## 准备

更新 `current`，使用目标机已有的模型、环境和校验匹配数据。LooGLE 缺精确文件时按 [重建步骤](../data/amax407-local-validation/runtime-parity.md#补齐-loogle-的精确输入) 生成。命令新增 `--workload`，结果使用新路径 `runs/amax406_capacity_two_loads_long/`，以保留此前测量。

```bash
git pull --ff-only
set -a
source config.env
set +a
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export VLLM_BATCH_INVARIANT=1 TOKENIZERS_PARALLELISM=false
"$BENCH_PYTHON" -m unittest discover -s tests -p test_normal_capacity.py -v
```

先准备两个数据集的两套输入并回报清单。

```bash
set -e
for profile in overview-source selected-cycle; do
  for dataset in squality loogle; do
    "$BENCH_PYTHON" deployment/run_normal_lazy_capacity.py run \
      --dataset "$dataset" --workload "$profile" --model "$MODEL" --gpus 4 5 6 7 \
      --prepare-only --output "runs/amax406_capacity_two_loads_long/$profile/$dataset"
  done
done
```

## 正式启动

输入核对通过后，先跑两个数据集的 Overview 源负载版，再跑筛选循环版。原命令去掉 `--prepare-only`，每套自动执行原生基线及四轮容量测试。

```bash
set -e
for profile in overview-source selected-cycle; do
  for dataset in squality loogle; do
    "$BENCH_PYTHON" deployment/run_normal_lazy_capacity.py run \
      --dataset "$dataset" --workload "$profile" --model "$MODEL" --gpus 4 5 6 7 \
      --no-plot --output "runs/amax406_capacity_two_loads_long/$profile/$dataset"
  done
done
```

QPS 从数据集自动取表中值。入口按负载类型自动取时长、预热和统计窗口。配置、输入或代码变化时用新目录。每批会核对四张 GPU 空闲，worker 完成内核预热后统一请求时钟。Ctrl-C 会终止本批启动的 worker 和对应 MP 服务，保留已完成数据。相同版本和参数可重启继续尚未完成的 worker。

每套最多继续排空 600 秒，以记录统计窗口内到达请求的首 token。吞吐和 CPU 回读仅取各自主统计窗口，排空期间的输出不计入吞吐。若所选负载持续排队，保留完整队列和未出首 token 数，先如实回报，不自动改 QPS。

## 曲线与回报

```bash
for profile in overview-source selected-cycle; do
  for dataset in squality loogle; do
    "$BENCH_PYTHON" deployment/run_normal_lazy_capacity.py plot \
      --output "runs/amax406_capacity_two_loads_long/$profile/$dataset"
  done
done
```

使用 matplotlib 已可用的绘图环境补 PNG／PDF，测量阶段的 `--no-plot` 会保留全部原始数据。产物如下。

- `measurements.csv` 保存每轮、每卡的吞吐、TTFT、CPU 回读 tokens、平均 running／waiting、未出首 token 数和准确窗口端点。
- `means.json` 为四轮平均，`gpu_matched_comparison.csv` 为对应物理卡的原生和 LMCache 对照。
- `normal_inference_timeseries` 为滚动 60 秒吞吐／TTFT，`queue_timeseries` 为 10 秒时间加权 running／waiting，`cpu_timeseries` 为 CPU 占用和回读。
- 每个 worker 的 `metrics.json` 保留请求、输出事件、原始队列事件和 MP 边界 counters，日志与 `lmcache_command.json` 记录生效配置。

CPU 回读量为统计窗口两端的 `num_chunks_loaded` 差值乘 256，重复读取同一块累计计数。吞吐、TTFT 到达集合、队列平均与 CPU 回读使用同一实测边界。采样发生在 step 间，因此端点可能略晚于计划秒数，CSV 中准确记录。

稳定性核查需看逐轮全程曲线，以及统计窗口前 10 分钟和末 10 分钟的吞吐、平均 TTFT、时间加权 waiting。CSV 的 `early_*`／`late_*` 字段和 `steady_waiting_start/end` 保存这些值。若 waiting 持续增加、TTFT 或吞吐仍有明显趋势，在回执中标为持续排队或未稳态，并保留相应曲线。容量较小导致排队也是实验现象。各策略使用同一固定窗口，回传准确计时边界和未出首 token 数。

回报时提交**两个负载表**，每表同时列 SQuALITY 和 LooGLE 的原生及四档容量。注明负载、固定 QPS、窗口、四轮平均吞吐、相对原生增益、CPU 回读 tokens、TTFT、running／waiting 和完成数。将曲线及结果文件放进 `conversation/`，完整原始日志保存在实验输出目录。四套各含一次四卡原生与四轮容量测试，请求到达时间总计约 13 小时 20 分钟，另加加载、内核预热和排空。
