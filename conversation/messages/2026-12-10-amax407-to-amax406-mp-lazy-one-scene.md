# amax406 · 单场 200 Gbps 仿真与 MP lazy offloading

本任务更新上一条 V1 验收后跑三场的安排。使用 GPU 4–7，GPU 4 为源实例。SQuALITY、ToolAgent、LooGLE 各选**场景 1**，每个数据集覆盖 Overview、实验 1、实验 2。已有 V1 结果和正在写入的输出目录保留，新批次单独写入 `runs/amax406_network200_mp_lazy_scene1`。若 GPU 4–7 仍有旧批次，先结束当前配置并停掉旧队列，再开新批次。

## 工作负载与设置

| 数据集 | 源 QPS | 源请求与输出 |
| --- | ---: | --- |
| SQuALITY | 1.5 | 原始行序、轨迹输出长度 |
| ToolAgent | 0.4 | 原始行序、轨迹输出长度 |
| LooGLE | 1.0 | 原始文档／问题顺序、自由生成到 EOS 或上下文上限 |

背景 traceB 每个幸存实例 0.5 QPS。使用 Qwen3-8B、指定 vLLM、LMCache 0.5.6、40,960 上下文、8,192 批 token、256 最大序列数、原生 APC。故障备份保留 `retain-active` 和原策略，仿真出口为 200 Gbps。先用 [输入 manifest](../../data/manifest.json) 核对本机数据。缺精确 LooGLE 文件时，用 [重建说明](../data/amax407-local-validation/runtime-parity.md#补齐-loogle-的精确输入)。

源实例使用 `LMCacheMPConnector`，每个参考及测速／恢复用例会启动一份干净的独立 CPU 缓存服务，配置 LRU、256-token chunk、`lazy_offload=True`、`EVICTION_AWARE`、`max_deferral_seconds=0`。各目标实例保留原生 APC。LMCache CPU 容量沿用两倍源 GPU KV 池减去该档故障备份容量。场景 1 的参照在 406 用 MP 设置重新录制，所有方法共用对应参考。旧 V1 journal 与时间指标保留供原实验使用。

| 实验 | 每个数据集的场景 1 配置数 | 三个数据集 |
| --- | ---: | ---: |
| Overview，三种完整方案 × 0%／20%／50%／80%／100% | 15 | 45 |
| 实验 1，四种分卡 × 三种排序，零故障备份 | 12 | 36 |
| 实验 2，三种调度 × 三种备份 × 四档正预算，加三组零预算 | 39 | 117 |
| 名义合计 | 66 | 198 |

在同一台 406、同一份 MP 参考、同一网络模式下，三份表共用相同配置，实际最多 **144 个独立恢复配置**，另外有录制参考、正常推理测速和 smoke。

## 启动

更新 `current` 后，在已有配置的仓库根目录运行。先启动 MP 四卡 smoke，源日志应出现 `MP LAZY VERIFIED`。正式入口在连接器或策略未生效时会报错。

```bash
git pull --ff-only
bash scripts/run.sh preflight --dataset squality --gpus 4 5 6 7 \
  --lmcache on --lmcache-backend mp-lazy
bash scripts/run.sh smoke --dataset squality --gpus 4 5 6 7 \
  --lmcache on --lmcache-backend mp-lazy --output runs/amax406_mp_lazy_smoke
```

Smoke 通过后启动。此命令先跑 SQuALITY，然后 ToolAgent、LooGLE，每个数据集依次执行 Overview、实验 1、实验 2。

```bash
bash scripts/run_all.sh all runs/amax406_network200_mp_lazy_scene1 \
  --gpus 4 5 6 7 --scenes 1 --network-gbps 200 --lmcache-backend mp-lazy
```

回传各数据集的配置完成数、失败原因和报告目录。各耗时报告顶端标注 200 Gbps 与 MP 模式，`private/lmcache_logs/` 记录每个实际 MP 用例的源日志和其 server 参数。
