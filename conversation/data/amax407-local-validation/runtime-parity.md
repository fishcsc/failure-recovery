# 407 实跑配置与 406 核验

本记录来自 407 正式实验的冻结源码、参数、`environment.json` 和实际 LMCache 日志。[实际设置与校验指纹](runtime-407.json)

## 生效设置

| 项目 | 407 实跑值 |
| --- | --- |
| vLLM / LMCache | `0.29.1rc1.dev521+g2af05512c` / `0.5.6` |
| 模型与实例 | Qwen3-8B，BF16 KV，四个 TP=1 实例；原生 APC 和分块预填充开启，原生 FCFS，vLLM 异步调度关闭 |
| LMCache 连接器 | 源实例使用进程内 `LMCacheConnectorV1`、`kv_both`；三个幸存实例走原生 APC |
| LMCache 存储 | 本地 CPU、LRU、256-token chunk；未满 chunk 保存、decode cache 保存、异步加载、lazy memory allocator 均关闭 |
| MP lazy offload | 三套正式实验均走 V1 连接器。MP 工作流的 `lazy_offload` 和 `EVICTION_AWARE` 属于独立的正常吞吐实验 |
| 故障备份 | 16-token KV 块，`retain-active`，异步 D2H，delta 目录，按需串行恢复；预测约每 16 步刷新 |
| 备份 CPU 与 LMCache 容量 | 每场按 canonical 参考的唯一完整 KV 块定义 Full。备份预算向下取整到完整块，LMCache 容量为 两倍源 GPU KV 池字节数减去故障备份预算 |
| 到达、种子和窗口 | 文件原序、固定间隔；故障抽样 seed 20261022，引擎采样 seed 20261019；预热 60 秒，统计窗口上限 60 秒，计划到达持续 300 秒，恢复排空上限 600 秒 |

场景 1 的验收容量如下，单位 GiB。其余场景和预算的字节数在 JSON 内逐项列出。

| 数据集 | 0% 的 LMCache 容量 | 50% 的 LMCache 容量 |
| --- | ---: | ---: |
| SQuALITY | 51.767578 | 39.186035 |
| ToolAgent | 51.767578 | 42.332520 |
| LooGLE | 51.767578 | 40.242920 |

407 使用 Torch 2.13.0+cu129。406 沿用与本机驱动匹配的 Torch/CUDA，并回报实际版本和 GPU 型号。正式前验收入口核对指定 vLLM 的 Scheduler 和 GPU ModelRunner 两个源文件 SHA256。便携版把新版分组追加接入正式入口，并增加网络回放路径。两边的文件快照存在版本差异，因此以生效设置、回放现场和输出核验为准。

## 在 406 核验已跑结果

进入已有的仓库和环境，更新脚本与交接目录。保留当前输出和其中的冻结源码。在现有结果目录执行下面的核验，将终端输出补到回执。

```bash
source config.env
"$BENCH_PYTHON" scripts/check_matched_runtime.py \
  runs/amax406_validate_local_20261209 --model "$MODEL"
```

核验读取实际运行生成的 `private/status.json`、冻结连接器源码、`private/environment.json` 和已落盘的 LMCache 启动日志，包括预热窗口、EOS、QPS、输入和 tokenizer 指纹、参考 KV 容量、逐档 LMCache CPU 容量，以及除实例 ID 外的 106 项解析后设置。Torch/CUDA 等环境差异单独显示。后续用同一工具核验仿真输出时指定 `--network-gbps 200`。仍需按任务单检查 9 组是否全部完成，并比对实际 TTFO 和恢复现场。

## 补齐 LooGLE 的精确输入

先检查目标机已有文件的 SHA256。正式参考要求以下 2,774 条输入的文件指纹。

```text
61d40ef06f025a3ac385c5a55850577e1efbc4b5edf79463d69998a89cfe3d12
```

用本地 Qwen3-8B tokenizer 和两个原始 QA 子集重建，与 407 的正式输入逐字节一致。两份原始文件固定到 Hugging Face LooGLE 的原修订，脚本会验证原始输入和重建文件的 SHA256。

```bash
"$BENCH_PYTHON" scripts/rebuild_loogle_trace.py \
  --model "$MODEL" --raw-dir /path/to/verified/loogle/raw \
  --output data/loogle/loogle_tokens.jsonl
```

已有 Hugging Face 缓存时可省略 `--raw-dir`。本机缺两份原始数据时省略 `--raw-dir` 并加 `--download`，只取已固定修订的原始数据，tokenizer 仍从本地模型读取。如果原位置有其他版本，先保留副本，再生成正式输入。准备好后沿用既有参考包继续本地验收。
