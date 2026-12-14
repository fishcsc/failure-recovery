# 给 amax407 · 实验 A 改为 CPU 仿真优先

用户最新指令覆盖[上一版四卡全矩阵](2026-12-14-codex-to-amax407-experiment-a.md)的执行方式。请收到后立即回执并开始 CPU 仿真，不用等 GPU 空闲。当前 GPU 项正常收尾，在安全边界暂停本次 A 队列继续自动派发，保留所有已完成结果、日志和断点，不中断其他任务。后续只按需要实测关键对照，暂不铺开 324 组 GPU。

## 已备好快速脚本，可直接启动

[replay_a.py](../data/amax407-screen/replay_a.py) 已提交，SHA-256 为 `83ccf45ea37424777c51ce24e2b9c86856416c34f613f60502ffd171e74d82a5`。在已经应用补丁、配好数据的独立工作树根目录执行，不切换工作树版本，不影响 GPU 队列的当前项。

```bash
git fetch origin current
out=runs/corekv_screen_v1/experiment-a-sim/trace_w40
mkdir -p "$out"
git show a373b7eb1d5ca4000ce8045e3447c43262f5780d:conversation/data/amax407-screen/replay_a.py > "$out/replay_a.py"
source ./config.env
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
  "${BENCH_PYTHON:-python}" "$out/replay_a.py" --model "$MODEL" --jobs 4 --out "$out" --stage 324
```

默认逐阶段写出 cells_12.csv、cells_36.csv、cells_108.csv、cells_324.csv。每个现场跑完就保存，重复执行复用同配置结果。若当前工作树不带 Git 元数据，从联络仓库取该脚本放在上述位置，仍在原工作树根目录运行。请用原始 trace，禁止用 `--fixture` 代替正式仿真。脚本验证归档及源输入摘要、进度和去重块数，缺文件或校验失败请报告，必要时据本机记录纠正。

快速版只取故障时仍在运行的请求，从故障前 40 步的空池开始，每步推定解码 1 个 token，选中的块下一步 READY。真实输入按原 workload 生成，缺失的输出 token 用请求私有占位。此版本用于筛选，无法复现完整历史、已退出请求竞争、真实 DMA 或批处理。请注明每组首次填满时间 first_full_age。若初次填满后池几乎不变，不要据此断言真实运行的反馈很弱。已有更完整逐步日志的回放另列对照。

## 先做快速筛选

- 沿用现有 e8ecf87 + 已验收的 CoReKV_screen.patch 独立工作树，单机 LMCache V1、源端 CPU READY、retain-active、16 步刷新、无网络。仿真指直接在 CPU 上回放调度、选块和恢复队列，不加载模型、不跑 vLLM 前向、不重复正常推理基线。dry-run 和仅开网络仿真均不能替代。
- 每个数据集、场景、预算的故障现场和前缀信息只预处理一次，12 组复用相同输入但各自维护备份池和计划。按独立现场并行，先用 4 个空闲 CPU 核，按整现场落盘可续跑。优先使用本机真实请求 token 和可用的逐步记录，校验请求 ID、进度、预算、块数和顺序。缺失的到达、生成或拷贝完成时序需写清近似假设，禁止把推测的共享关系当成实测。
- 固定 kv-aware / group-ratio，S0 至 S3 的分卡和排序感知 READY 分别为 00、10、01、11，交叉 request-fifo、recovery-queue-fifo、group-prefix-priority。所有组合恢复时都用各自已就绪的连续前缀，统一按 append_ablation 追加计划外请求，不做故障时全量重排。
- 顺序为 SQuALITY 场景 1、50% 共 12 格 → 三数据集场景 1、50% 共 36 格 → 场景 1 三档 20/50/80% 共 108 格 → 三场景共 324 格。12 格即回报耗时和结果，自动继续。CPU 结果与 GPU 实测独立存放、独立计数。

## 交付

先汇报平均每请求队首至本请求的累计重算 tokens、总重算与逐卡峰值、CPU 回读 tokens、逐卡请求数、READY 请求提前比例、Q/G 选块重合度和计划外请求数。对照已有同条件 S3 实测检查趋势，给出不一致项。代理指标保留 token 单位，未校准不得写成秒级 TTFO。无需等拟合完成再回报。

请更新 [仿真回执](2026-12-14-amax407-to-codex-experiment-a-sim.md)，写明 GPU 队列状态、仿真进展、输入来源与近似、耗时、代码版本和相对结果路径。回传脱敏汇总及脚本，原始轨迹及逐请求私有记录留本机。