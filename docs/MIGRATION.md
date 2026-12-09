# 从另一台服务器继续 CoReKV 实验

## 检出代码和配置环境

在已有 `main` 或 `current` 检出目录执行 `git pull --ff-only`。若本机有其他改动或需要保留旧分支，可另建目录。

```bash
git clone --branch current https://github.com/fishcsc/failure-recovery.git failure-recovery-current
cd failure-recovery-current
cp config.env.example config.env
```

在 `config.env` 填写目标机路径。使用已有 Python 环境和未量化 BF16 Qwen3-8B，`GPUS="0 1 2 3"` 按实际卡号调整。四张卡各运行一个 TP=1 实例，第一张为故障源。这套四实例实验需要四张可用 GPU。

使用 vLLM `0.29.1rc1.dev521+g2af05512c`，基础提交为 `2af05512cf94eda87b4eb51e9f1345a12337a36d`。预检按 `environment/vllm-required.json` 校验 Scheduler 和 GPU ModelRunner；CUDA、Torch 与驱动按该服务器可用的组合适配。预检通过即可沿用原环境。默认需要 LMCache 0.5.6。目标为 Torch cu129 且缺少兼容的 LMCache 时，使用仓库的编译脚本和匹配的 CUDA 开发工具链。

```bash
set -a
source config.env
set +a
"$BENCH_PYTHON" -c 'import torch, vllm; print(torch.__version__, torch.version.cuda); print(vllm.__version__, vllm.__file__)'
# 仅在 cu129 环境缺少兼容的 LMCache 时执行
bash scripts/install_lmcache.sh
```

LMCache 安装脚本使用既有 Torch，CUDA 12 编译需有 `nvcc`，可通过 `CUDA_HOME` 指定工具链。只检查 GPU 是否可见可运行 `nvidia-smi)。[LMCache 0.5.6 CUDA 构建配置](https://github.com/LMCache/LMCache/blob/v0.5.6/setup_extensions/build_profiles/cuda.py)

## 准备输入

先在目标机已有迁移包、数据目录或模型缓存查找文件。将 `LEGACY_PACKAGE` 指到原迁移包的解压目录。脚本链接并验证 SQuALITY、背景 traceB，接受已有的 ToolAgent 和 LooGLE 输入。可以用 `--copy` 保留独立副本。只跑 SQuALITY 时可省略另外两份输入。

```bash
"$BENCH_PYTHON" scripts/prepare_data.py --legacy-package "$LEGACY_PACKAGE" \
  --toolagent-trace /private/path/toolagent_trace.jsonl \
  --loogle-trace /private/path/loogle_tokens.jsonl
```

SQuALITY 或 traceB 分散在不同目录时，可给准备脚本加 `--squality-trace` 或 `--background-trace`。如果缺少文件，通过两台服务器之间已有的私有通道复制。LooGLE 使用已分词的 `data/loogle/loogle_tokens.jsonl`，共 2,774 行，由 `shortdep_qa` 和 `longdep_qa` 按原始顺序组成。SHA256 值和其余输入见 [data/manifest.json](../data/manifest.json)。文件已在目标机且不便链接时，可在正式入口用 `--source-trace` 和 `--background-trace` 指定本地路径，再核对 SHA256。

| 输入 | 源 QPS | 到达顺序 | 生成 |
| --- | ---: | --- | --- |
| SQuALITY | 1.5 | 文件原序 | 轨迹目标长度 |
| ToolAgent | 0.4 | 文件原序 | 轨迹目标长度 |
| LooGLE | 1.0 | 数据集文档顺序 | `--source-eos`，到 EOS 或满上下文 |

三个幸存实例各以 0.5 QPS 接收 traceB。按固定间隔开放式到达。LooGLE 正式实验使用 `--source-eos`，正常推理和回放续接沿用 EOS 语义。记录的参考答案长度用于审计。

## 验证目标机

```bash
bash scripts/run.sh preflight --dataset squality --lmcache on
"$BENCH_PYTHON" -m unittest discover -s tests -v
bash scripts/run.sh experiment2 --dataset squality --lmcache on --dry-run --output runs/check_matrix
bash scripts/run.sh smoke --output runs/migration_smoke
```

Dry-run 准备真实输入、矩阵和源码快照，用单独目录。没有 GPU 的环境可为 dry-run 加 `--skip-gpu-check`。Smoke 使用四个真实 GPU 实例和微型输入，测试有／无备份的同现场续接一致性，要求加载 CPU KV、完成全部恢复和转发，以及各请求续接 token 哈希一致。正式矩阵另用新目录。检查出错时先看标准输出和 `private/status.json` 的异常项。

## 运行正式实验

```bash
bash scripts/run_all.sh all runs/paper_local
```

`all` 可替换为 `squality`、`toolagent` 或 `loogle`。每个数据集依次执行 Overview、实验 1、实验 2。脚本遇到失败停在该套，报告仍可读取。采用同一输出目录和同一套参数时会从已经记录的进度继续。只需要一套或某几场时使用以下入口。

```bash
bash scripts/run.sh overview --dataset squality --lmcache on --output runs/local_squality_overview
bash scripts/run.sh experiment1 --dataset squality --lmcache on --output runs/local_squality_exp1
bash scripts/run.sh experiment2 --dataset loogle --source-eos --lmcache on \
  --scene 2 3 --output runs/local_loogle_exp2
```

| 实验 | 固定条件与变化项 | 每数据集恢复组数 |
| --- | --- | ---: |
| Overview | DéjàVu 为 `equal/source/request-fifo`，Lumen 为 `prefill-balanced/source/request-fifo`，CoReKV 对应输出中的 `Ours`，使用 `kv-aware/group-ratio/group-prefix-priority`。各跑 0%、20%、50%、80%、100%，全部重算用同场 DéjàVu 的 0% | 45 |
| 实验 1 | 故障备份为零。分卡为 `equal`、`prefill-balanced`、`kv-aware-no-balanced`、`kv-aware`，排序为 `source`、`shortest`、`group-ratio`，完全交叉 | 36 |
| 实验 2 | 交叉测试 `equal/source`、`prefill-balanced/source`、`kv-aware/group-ratio`。每种调度下使用 `prefix-first`、源到达顺序 `request-fifo`、新版 `group-prefix-priority`。每场每种调度有一个共享零预算对照和四档正预算 | 117 |

每种拓扑共 594 个三数据集恢复配置。这些数不含参考录制和独立正常性能测量。同机同口径重叠配置可以复用。实验 2 可用 `--kv-only` 只跑 `kv-aware/group-ratio`，或用 `--backup-scales 0.8` 补 80% 档和零预算基线。`--lmcache off`、历史备份策略只在要做额外对照时显式选择。

三套共享 `40960 / 8192 / 256` 上下文、批 token 预算和最大并发序列数，APC 开启，故障备份用 `retain-active`。Full 取每场无 LMCache 参考中源端实际 running 的去重完整 KV 块，预算按整块向下取整。开启 LMCache 时，仅故障源启用，CPU 容量为两倍源 GPU KV 池减去该档的故障备份预算。各预算独立录制对应的 LMCache 参考，同场、同档位的策略共享参考。故障保留源端原生 running 队列的检查点，尚在 waiting 和未来到达的请求按转发路径处理，报告分别统计。

`group-prefix-priority` 按预计恢复队首优先备份各组共享前缀，剩余空间再给私有后缀。故障时锁定已完成预测计划中的分卡与相对队序，对缺席请求按前缀成组追加。新版先避免重复排旧队列，再按可复用前缀估计整组分卡负载，必要时试算拆分。`request-fifo` 和 `prefix-first` 沿用原追加规则。实验 1 的 `shortest` 依据前序请求可共享的前缀决定优先级，实验 1 的故障 CPU READY 为零。

## 运行四实例网络仿真

```bash
# 一个现场的功能验收
bash scripts/run.sh experiment2 --dataset loogle --source-eos --lmcache on \
  --scene 2 --kv-only --backup-scales 0.5 --network-gbps 200 \
  --output runs/check_network_200/loogle
# 全部数据集
bash scripts/run_all.sh all runs/paper_network_200 --network-gbps 200
```

也可给任意单套命令加 `--network-gbps 200`。测试 100 Gbps 时改参数并使用另一输出目录。四个 vLLM 实例仍在一台机器跑真实推理，仿真一个源端共享出口到三个目的实例。逻辑上目的端 CPU KV 视图在预测刷新时清空；传输清单按本轮计划冻结，由块映射到目的实例，源端块 READY 后按共享链路带宽串行计时。默认预测周期约 16 个引擎步。只允许在故障时已经送达该目的实例、源端仍有有效槽位、且能组成连续前缀的块参与 H2D。未送达的缺口重算，目的 GPU 自有 APC 可用。新版 CoReKV 分配追加请求时读取各目的实例可用的前缀量。

此选项作用于故障回放；在线正常性能测量保留相同的本地 CPU 备份路径。仿真统计在每个组合的 `failure_schedule.md` 和 `private/scene_*/lmcache_*/<预算>/<配置>/result.json`。其中 `plan.network_backup` 记录末轮预测步、选中的目的端副本数、送达数和按目标分卡可用的前缀量。入口模拟的是 KV 传输的带宽、串行化及送达时刻。PCIe、实际 vLLM 执行和 H2D 仍按本机运行，客户端链路、控制面 RTT 与交换机拥塞未建模。

## 继续或拆分任务

- 同一台机器继续同一套。保留输出目录，用原命令重启，已完成的组合会跳过。`private/source` 保存首次运行的冻结代码。换代码、拓扑或数据时另建输出。失败项保存在 `private/status.json`，重启会保留记录。
- 只负责几个现场。保持 `--scenes 3` 和同一 seed，用 `--scene 2 3` 选择原编号。不同服务器分别用本机目录，每场的各方法一起跑以保持硬件一致。
- 同机复用已完成项。用 `--reuse-from` 指向同机记录的 Overview 等输出。入口核对代码、输入、GPU、模型路径和网络模式。涉及已替换策略或旧快照时，用原路径保存历史结果，当前版本另跑对应配置。
- 跨机复用现场。先在有完整现场的机器导出，再用私有通道复制小目录，并在目标机使用 `--reference-from`。目标机跑新的在线和恢复测量。输入、预热、故障采样等参数保持一致，且所选 GPU 能容纳参考中记录的 KV 块容量。故障 ID 或进度核对失败时，改在该机器录新参考并在该参考上配对各方法。
- 同机配对本地与网络模式。网络命令的 `--reference-from` 可直接指向本地输出目录。更换拓扑会重新计时，参考保留。需要精确配对的档位必须已共享 journal，可在 `failure_schedule.md` 核对。

```bash
# 源服务器导出一个数据集的参考现场
"$BENCH_PYTHON" scripts/reference_transfer.py \
  --from-run runs/paper_local/loogle/overview --output runs/transfer_loogle
# 私下复制 runs/transfer_loogle 到目标服务器后，只运行分配给目标机的场景
bash scripts/run.sh experiment2 --dataset loogle --source-eos --lmcache on \
  --scene 2 3 --network-gbps 200 --reference-from /private/path/transfer_loogle \
  --output runs/paper_network_200/loogle/experiment2
```

同一目录的 `private/status.json` 可以查看计划数、完成数与失败原因。正式实验中断后先核对 `current` 项和 GPU 占用。终端运行可使用 Ctrl-C 停止，参考与成功项仍保留。需要退出终端时可以在 tmux 内执行整套命令。

## 汇报结果

| 文件 | 指标 |
| --- | --- |
| `before_failure.md` | 同档位独立在线推理，逐 GPU 输出吞吐、TTFT、TPOT、step 时间 |
| `failure_schedule.md` | 参考现场、全量和实际预算、分卡、各组与队列、CPU 或网络 KV 覆盖 |
| `after_recovery.md` | 源故障停止到各请求首个新续接 token 的 TTFO，平均和 P95，以及各 GPU 重算量 |

汇总先核对故障场景、数据顺序、QPS、源码快照、LMCache 模式和网络带宽。跨场景总 P95 用逐请求 TTFO 合并计算。正常推理的 TTFT 从请求计划到达到首 token，和故障恢复 TTFO 分别报告。将实际命令和参考来源跟结果一并记录。
