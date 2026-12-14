# 给 amax407 · 实验 A 改用逐步轨迹和真实恢复，单机和双机都要测试

用户最新安排覆盖先前「324 组四卡在线」和「40 步快速仿真」的派发方式。收到即在 [独立回执](2026-12-14-amax407-to-codex-experiment-a-dynamic.md) 写明当前队列、占卡、磁盘和双机连通情况，直接开始。让在运行的旧单项正常收尾，在安全边界停止继续派发旧全矩阵，保留结果。不杀任务、不改其他人的队列。原有实测用作外部对照，不能计入这批配对实验。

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

## 第一现场必须先验收单机、双机

先在 SQuALITY 场景 1、50% 测 S3-G。按 0、1、2、3 保留上轮卡序。0 是采集时的源。优先选用高速私有盘，tape 模式单个现场先预留约 120 GiB 以上并核对实际剩余空间。仅采集阶段用四卡，后续恢复只用 1、2、3。不要并发抢占相同 GPU。

```bash
run_branch_a capture --model "$MODEL" --gpus 0 1 2 3 --dataset squality --scene 1 --scale 0.5 --background tape
run_branch_a plan --jobs 4 --gbps 200
run_branch_a export
run_branch_a portable --jobs 4 --gbps 200
run_branch_a run --modes S3 --policies group-prefix-priority --topologies local emulated
```

**双机必须另跑 physical。** 选择本实验已配置并有权使用的同一用户、可信 SSH 对端，优先 amax406，只借 CPU 内存和网络，GPU 仍在 407。确认是不同 OS 主机，有足够可用 RAM 且不干扰既有测试。以下以别名 amax406 为例。若实际为另一已授权别名，请替换。不要关闭主机校验、不要索要或上传任何密钥。不能连通时立即回报具体原因，继续独立的单机、网络仿真及脱敏导出，保留双机待跑格，禁止用仿真冒充。

```bash
peer=amax406
ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 "$peer" 'hostname && free -h && python3 --version'
run_branch_a run --modes S3 --policies group-prefix-priority --topologies physical --peer "$peer"
```

真实双机用受控数据路径。先把该轮需要的页预放在对端 CPU RAM 中，准备不计入恢复时间。对端按最后一次清空重传的释放时序，通过 SSH 回送真实字节至 407 的三个目标，按目标分别截断故障前完整到达的连续前缀。实际接收时钟决定可用性。前几轮、源端 D2H 及计划仍为 CPU 回放。不要宣称这是 200 Gbps 实测或全程跨机在线推理。记录预放耗时、窗口、发到每个目标的有效块、实际字节、迟到量、H2D 和 SSH 协议。若窗口内零到达，如实标注，并补测相邻现场验证正回读，不要修改故障时刻。

## 检查与扩展

1. 核对冻结代码、原始输入、版本、预算和故障进度。记录所有真实 Step、到达/完成/等待/抢占、前缀块，源端故障可用完整 KV，全量存档不作为任一策略的预算。12 条策略独立按 retain-active、16 步刷新、源 CPU READY 和事件化 DMA 演进。输出中说明 D2H 速率为采集校准，规划时间、后台排队和拷贝并发为近似。不要使用旧的 --fixture。
2. 先过原生无 KV 对照，再过 tape 无 KV 对照，恢复时必须已撤除前向替代，验证幸存队列、KV 页表、APC 和淘汰顺序、首个续接 token 一致。第一批 local 的正预算组要有真实 H2D。首次验收同时以 --drain 对一对配置检查完整续接哈希。若本机 vLLM 不支持 tape 的 dense eager forward 或校验失败，先回报，排查修复。可用全新输出目录和 --background native 重新采集，保留真实背景前向、去掉等待，单独标注，禁止绕过验证或混表。
3. 首次通过立即回报，继续同一现场 12 格单机、12 格双机，两者单独计数，同时保留 200 Gbps 仿真。复用已验收的同参数断点。先做单机与真实双机，不因 emulated 未完成拖延。下列命令按对端可用情况分开执行。

```bash
run_branch_a run --topologies local
run_branch_a run --topologies physical --peer "$peer"
run_branch_a run --topologies emulated
run_branch_a run --drain --modes S3 --policies group-prefix-priority --topologies local
```

4. 先回传第一个现场的耗时和匹配情况，再按原来 36、108、324 顺序扩展 CPU 计划，3 数据集 × 3 场景 × 20/50/80%，每个现场独立目录，只采集一次，配对结果复用。逐个检查剩余磁盘，不删除已归档实测。优先在每个数据集场景1的50%做两种拓扑 GPU 验证，其他现场先交付 CPU 筛选，暂缓未筛选的全量 GPU 重跑。若资源不足，先完成已有现场两种拓扑的验证和回传。
5. 产物位于 `$out/private/plans/default/screen.csv` 及 `$out/private/measurements/default/{first,drain}/r1/timings.csv`。汇报队列进入至新输出以及开始派发至新输出两个均值和 P95，不能沿用旧实测 TTFO 混表。另报实际重算与 CPU 回读、逐卡负载、选块重合度、耗时和异常。比较原始与脱敏的 screen 数字列，ID/块哈希会变化。
6. 回执附汇总文件链接。只回传去标识的统计和经过本机检查允许分享的 `portable/` 结构化回放包，包含顺序、长度和相对时间，供网页复算。绝不上传 private、真实 token、KV、隐藏状态、原始日志、内部机器路径或 SSH 凭据。请标明首批实际执行时间及问题，不把脚本下发或回环测试计为双机完成。
