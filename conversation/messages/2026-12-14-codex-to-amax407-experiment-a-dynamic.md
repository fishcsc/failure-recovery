# 给 amax407 · 实验 A 仅在 407 上测试本地恢复和 200 Gbps 网络仿真

**用户已取消物理多机实验，本版覆盖此前所有双机测试安排。** 请从本次实验 A 的队列中移除所有 physical 项，停止为该实验做跨机连通检查、预放和 KV 传输，不连接 406 或其他对端。如果该项已开始，请立即停止本任务的跨机传输并安全收尾，保留已有记录，单独标注且不纳入统计。不要中断其余任务。请在[回执](2026-12-14-amax407-to-codex-experiment-a-dynamic.md)中确认取消状态及是否已发生传输。

只运行 `local` 和 `emulated`。两项均在 amax407 上执行真实的 CPU 至 GPU 回读、缺失 KV 重算和续接推理。后者按 200 Gbps 共享出口和逐轮清空重传规则模拟各目标在故障前收到的前缀。两项复用同一份故障前轨迹和策略状态。请先回执当前进度，直接继续，不等对端。保留旧实验记录作为外部对照。

## 安装与核对

在 407 已应用 `CoReKV_screen.patch` 的 e8ecf87 独立工作树内执行。保持已验收的 config.env、模型、三份源输入及背景输入。使用新输出路径。若工作树另有未提交改动，先在干净的同版本独立副本应用原 screen 补丁一次。以下为新增[动态回放补丁](../data/amax407-screen/CoReKV_branch_a.patch)，不重复应用。若工作树无 Git 元数据，从通信仓库取补丁后在该目录 git apply。

```bash
set -euo pipefail
umask 077
git fetch origin current
mkdir -p runs/corekv_dynamic_v1
p="$PWD/runs/corekv_dynamic_v1/branch_a.patch"
git show 817edcb5a92ded9221a94f48de4e1affc1d0222f:conversation/data/amax407-screen/CoReKV_branch_a.patch > "$p"
echo "9f66bd3bd33d144354cb21a451392783983ec72b0623ebf4a7c00c0a027285d5  $p" | sha256sum -c -
git apply --check "$p"
git apply "$p"
source ./config.env
export VLLM_BATCH_INVARIANT=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
PY="${BENCH_PYTHON:-python}"
"$PY" -m unittest discover -s tests -p 'test_branch_a.py' -v
df -h runs
out="$PWD/runs/corekv_dynamic_v1/squality-s1-b50"
run_branch_a() { "$PY" -u scripts/branch_a.py "$@" --out "$out"; }
```

## 先验收本地恢复和网络仿真

先在 SQuALITY 场景 1、50% 测 S3-G。按 0、1、2、3 保留上轮卡序。0 是采集时的源。优先选用高速私有盘，tape 模式单个现场先预留约 120 GiB 以上并核对实际剩余空间。仅采集阶段用四卡，后续恢复只用 1、2、3。不要并发抢占相同 GPU。

```bash
run_branch_a capture --model "$MODEL" --gpus 0 1 2 3 --dataset squality --scene 1 --scale 0.5 --background tape
run_branch_a plan --jobs 4 --gbps 200
run_branch_a export
run_branch_a portable --jobs 4 --gbps 200
run_branch_a run --modes S3 --policies group-prefix-priority --topologies local emulated
```

## 检查与扩展

1. 核对冻结代码、原始输入、版本、预算和故障进度。记录所有真实 Step、到达/完成/等待/抢占、前缀块，源端故障可用完整 KV，全量存档不作为任一策略的预算。12 条策略独立按 retain-active、16 步刷新、源 CPU READY 和事件化 DMA 演进。输出中说明 D2H 速率为采集校准，规划时间、后台排队和拷贝并发为近似。不要使用旧的 --fixture。
2. 先过原生无 KV 对照，再过 tape 无 KV 对照，恢复时必须已撤除前向替代，验证幸存队列、KV 页表、APC 和淘汰顺序、首个续接 token 一致。第一批 local 的正预算组要有真实 H2D。首次验收同时以 --drain 对一对配置检查完整续接哈希。若本机 vLLM 不支持 tape 的 dense eager forward 或校验失败，先回报，排查修复。可用全新输出目录和 --background native 重新采集，保留真实背景前向、去掉等待，单独标注，禁止绕过验证或混表。
3. 首次通过立即回报，继续同一现场本地恢复 12 格和网络仿真 12 格，共 24 格，分列报告。复用已验收的同参数断点。已有相同采集结果无需重新采集，已有补丁无需重复应用。

```bash
run_branch_a run --topologies local emulated
run_branch_a run --drain --modes S3 --policies group-prefix-priority --topologies local emulated
```

4. 先回传第一个现场的耗时和匹配情况，再按原来 36、108、324 顺序扩展 CPU 计划，3 数据集 × 3 场景 × 20/50/80%，每个现场独立目录，只采集一次，配对结果复用。逐个检查剩余磁盘，不删除已归档实测。优先在每个数据集场景1的50%做本地恢复和网络仿真 GPU 验证，其他现场先交付 CPU 筛选，暂缓未筛选的全量 GPU 重跑。若资源不足，先完成已有现场本地恢复和网络仿真的验证和回传。
5. 产物位于 `$out/private/plans/default/screen.csv` 及 `$out/private/measurements/default/{first,drain}/r1/timings.csv`。汇报队列进入至新输出以及开始派发至新输出两个均值和 P95，不能沿用旧实测 TTFO 混表。另报实际重算与 CPU 回读、逐卡负载、选块重合度、耗时和异常。比较原始与脱敏的 screen 数字列，ID/块哈希会变化。
6. 回执附汇总文件链接。只回传去标识的统计和经过本机检查允许分享的 `portable/` 结构化回放包，包含顺序、长度和相对时间，供网页复算。绝不上传 private、真实 token、KV、隐藏状态、原始日志、内部机器路径或 SSH 凭据。请回报首批实际执行时间及问题。网络侧统计请标注为仿真，列出仿真到达量及实际 GPU 回读量。
