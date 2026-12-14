# 四实例 KV 备份的网络仿真

源实例通过一个共享出口把 KV 块送往三个幸存实例。故障时停止发送，只承认已完整到达指定实例、且仍在目标清单内的副本。这个实验回答两个问题：带宽能否支持每轮重传？相邻恢复计划有多少相同副本时值得保留？

## 结果

**50% 备份预算、50 Gbps 共享出口下，跨轮保留的收益取决于两轮清单的重合程度。** 轮内更换 5% 的副本、跨轮更换 10% 时，跨轮保留的平均送达率为 98.95%，轮内补发为 64.91%。跨轮更换 50% 时，保留的送达率降至 89.32%。全部更换时，保留和轮内补发均为 64.91%。

![50% 预算下的 KV 副本送达率随带宽和跨轮更换比例变化](results/coverage.svg)

图中每个点等权汇总 3 个数据集 × 3 个场景 × 16 种计划刷新偏移。左图横轴为对数刻度。右图只改变跨轮更换比例，两种每轮清空的策略不使用上轮副本，因此曲线水平。下表采用跨轮更换 10%、轮内更换 5%、每个物理块一个目标的假设。

| 共享出口 | 清空重传 | 轮内增量补发 | 跨轮保留 |
| --- | ---: | ---: | ---: |
| 25 Gbps | 49.52% | 50.57% | 98.59% |
| 50 Gbps | 63.33% | 64.91% | 98.95% |
| 100 Gbps | 76.88% | 79.02% | 99.07% |
| 200 Gbps | 85.40% | 87.58% | 99.07% |

例如，SQuALITY 场景 1 的 50% 预算为 5,726 块，每块 2,359,296 字节。50 Gbps 下完整发送一轮的理论串行时间为 2.1615 秒。若刷新后只有约 0.926 秒就发生故障，从空目标开始最多只能送完约 43%。即使带宽很高，刚刷新就故障仍会限制送达率。

**适用范围**　时间轴、预算和故障进度取自 [407 的三个参考包](../../conversation/data/amax407-local-validation/README.md)。公开 journal 缺少每轮 READY 时间、块键及映射，本目录用受控的副本变化做独立敏感性分析。本结果不含真实跨机传输、GPU 恢复时延或 TTFO。这里的 incremental 和 retained 是独立实现，尚未与服务器上同名发布包逐项对齐。不能把本表用于判定哪种请求备份策略更优。

## 如何复现

在本仓库根目录使用 Python 3.10 或更新版本。仿真只用标准库。运行测试还需 Git。已发布数据由 Python 3.12 生成。

```bash
python3 -m unittest discover -s simulations/kv_network -v
python3 simulations/kv_network/sweep.py --jobs 4 --details --out runs/kv_network
for name in summary scenes sensitivity; do
  cmp "runs/kv_network/$name.csv" "simulations/kv_network/results/$name.csv"
done
gzip -dc simulations/kv_network/results/phases.csv.gz | cmp - runs/kv_network/phases.csv
```

快速检查可加 `--quick`，仅运行 SQuALITY 场景 1、50% 预算的 192 个组合。自定义参数示例为 `--rates 10 25 50 100 --delay-us 50`。可选的 `python3 simulations/kv_network/plot.py` 使用 matplotlib 从已发布的汇总表重绘 SVG。

| 文件 | 口径 |
| --- | --- |
| [summary.csv](results/summary.csv) | 20%、50%、80% 预算，四档带宽，三种传输方式 |
| [scenes.csv](results/scenes.csv) | 保留数据集与场景，单行汇总 16 种刷新偏移 |
| [sensitivity.csv](results/sensitivity.csv) | 50% 预算和 50 Gbps，改变计划更换比例和跨目标重复发送比例 |
| [phases.csv.gz](results/phases.csv.gz) | 5,184 个主实验组合和 2,160 个附加组合，含三个目标各自送达量 |

## 模型和指标

1. [sweep.py](sweep.py) 校验每个压缩包的 SHA256，读取 SQuALITY、ToolAgent、LooGLE 各三场。所选预算下使用对应的 LMCache on 源实例 journal。块数取同一场 canonical 的完整物理块数乘预算比例，向下取整。固定源端池填满，目标端容量充足。
2. 每 16 个前向步刷新一次。以源实例最后 128 步记录为时间轴，保留实际故障时刻。分别假设故障前最后一次发布位于末步、倒数第 2 步，直至倒数第 16 步结束时。向前排出共 8 轮，从最早一轮空缓存开始。16 种偏移用于覆盖未知的发布相位，不能当作 16 次独立故障。
3. 模拟块按序轮转分给目的实例 1、2、3。每轮开始替换固定比例的物理块，轮内第 8 步后再替换指定比例，若故障先发生则跳过该次替换。替换生成全新键。用固定种子配对各方式的变化位置。额外副本实验把前 25% 的块再复制到另一个实例。真实系统的分组、分卡和发布延迟需用下方采集流程验证。
4. [link.py](link.py) 按有序清单串行占用共享源出口。同一目标同一块只传一份，另一目标需要单独传输。每块序列化时间为块字节数乘 8 除以链路比特率，另加固定单向延迟 10 微秒，延迟与后续发送可并行。已开始的传输即使失效也会占用出口直至该块序列化完成。未建模拥塞控制、丢包、背景网络竞争和故障后再转发。
5. **clear** 每轮清空目标，按轮首清单发送，轮内新增选择留待下轮。**incremental** 每轮清空，轮内更新清单并补发缺失副本。**retained** 继续执行增量更新，跨轮保留仍匹配的已到达和在途副本。所有方式以故障时仍需要的目标与块键配对计分。
6. `coverage_pct` 是已送达的有效副本数除以故障时需要的副本数，按场景和偏移等权平均。它不保证前缀连续。`full_pct` 为全部目标副本到齐的组合比例。`traffic_gib` 为从最早一轮到故障的平均总发送量，含最终未传完的字节和失效流量。`cold_limit_pct` 为最后一轮从空缓存开始的带宽上界，不约束跨轮保留。

## 可选的四卡真实发布记录

[capture.patch](capture.patch) 为固定版 [e8ecf87](https://github.com/fishcsc/failure-recovery/tree/e8ecf877aad34829b512853de93019c496ec1f0d) 增加采集，默认不生效。它按每次发布时的实际目标队列和 READY 块记录事件，保留原版的清空重传路径。[replay_capture.py](replay_capture.py) 固定故障后的实际分卡，比较三种传输方式下能使用的连续前缀。采集开销会影响运行时间，这些运行仅用于分析传输。该路径已通过模拟发布和回放测试，尚未在 GPU 上验证。

从已配置好模型、四张空闲 GPU 和 SQuALITY、traceB 的当前仓库根目录运行。脚本复用本机 config.env 和公开参考包。用独立 worktree，勿与本地筛选补丁混用。以下命令实际启动四卡任务。

```bash
set -euo pipefail
src=$(git rev-parse --show-toplevel)
sim="$src/simulations/kv_network"
work="${src}-network-capture"
test ! -e "$work"
git worktree add --detach "$work" e8ecf877aad34829b512853de93019c496ec1f0d
cp "$src/config.env" "$work/config.env"
cd "$work"
git apply --check "$sim/capture.patch"
git apply "$sim/capture.patch"
set -a
source config.env
set +a
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$src"
bash scripts/run.sh preflight --dataset squality --lmcache on
ref="$PWD/runs/refs"
mkdir -p "$ref"
bundle=conversation/data/amax407-local-validation/squality.tar.xz
echo "c31763d9dc5b4554743c32acb986151cbe35dd433c4c1a83011346e12cc699e5  $bundle" | sha256sum -c -
tar -xJf "$bundle" -C "$ref"
bash scripts/run.sh experiment2 --dataset squality --lmcache on --lmcache-backend v1 \
  --kv-only --pool-policy retain-active --scene 1 --backup-scales 0.5 \
  --backup-policies request-fifo recovery-queue-fifo group-prefix-priority \
  --reference-from "$ref/squality" --network-gbps 50 --output runs/record
"$BENCH_PYTHON" "$sim/replay_capture.py" runs/record > runs/captured_prefixes.csv
```

正式入口附带一组零预算对照和正常推理测速。采集记录保存在本地 `private/lmcache_logs/<case>/source.network.jsonl.gz`。回放先以原带宽、零额外延迟核对原版实际分卡后的连续前缀总量，再比较不同速率。每条请求从首块开始计数，遇到第一个缺块即停止。共享前缀可被多条请求使用，因此此处 `usable_pct` 按请求逻辑前缀 token 计算，不能与主表的物理副本送达率直接比较。`cross_round_ready_overlap_pct` 统计新轮首个 READY 清单中也在上一轮末尾同目标清单的副本比例，按副本数加权。原始记录、配置和逐请求日志保留在本机。
