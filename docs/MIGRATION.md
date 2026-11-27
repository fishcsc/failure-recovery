# 从旧迁移包更新至当前四卡实验

## 给目标服务器 Agent 的任务

1. 保存目标机已有改动和结果，在单独目录拉取此仓库。旧包保留，不覆盖原环境。
2. 读取 `README.md`，配置 Python、Qwen3-8B 模型、旧迁移包路径和物理 GPU 编号。
3. 运行数据准备、CPU 单测、`preflight --lmcache off/on`、`smoke`，验证真实 CPU KV 加载与续接。
4. Smoke 成功后，用同四张空闲 A6000 顺序运行 overview、实验1、实验2。默认3个新故障现场，SQuALITY 后再 ToolAgent。不要同时启动两套争用同四张卡。
5. 单项失败保留原因并继续下一项。不要关掉故障校验，不要通过反复抽样或重试筛选有利结果，不要提前承诺 Ours 一定优于其他方法。
6. 汇报三个顶层报告的位置、成功/计划数量、失败原因，以及实际 Full/READY 量、平均和P95 TTFO、故障前源实例与全系统吞吐。

旧迁移包面向 32B/A100，本次默认 8B/A6000。若目标机只有32B模型，先取得8B模型或明确另设实验，不要将32B强行加载到单张48GB卡。不要将源端 `.so`、CUDA库、模型文件复制到 GitHub。

## 环境与数据

旧包的 vLLM 基础提交为 `2af05512cf94eda87b4eb51e9f1345a12337a36d`，源文件与当前实现一致。`environment/vllm-required.json` 记录 Scheduler 和 GPU ModelRunner 的 SHA256，preflight 自动验证。若不通过，通常是导入了系统里的另一个 vLLM、旧 editable 目录移动，或目标机自行修改过源码。先检查：

```bash
"$BENCH_PYTHON" -c 'import vllm; print(vllm.__file__, vllm.__version__)'
"$BENCH_PYTHON" -c 'import torch; print(torch.__version__, torch.version.cuda)'
"$BENCH_PYTHON" -m pip check
```

如需恢复旧源，请用旧包 `environment/vllm-source.tar.gz` 在新目录解压并按旧包安装说明复原 editable 指向。不能直接 `pip install -U vllm` 替代它，因为代码依赖原生块表和调度器接口。

源环境版本列于 `environment/source-versions.json`。旧包 NumPy 2.3.5 与 LMCache 0.5.6 所要求的 `numpy<=2.2.6` 不一致，本次约束文件固定2.2.6。**amax407已确认是 Torch2.13.0+cu129 / CUDA12.9**，不能安装源端的cu13 LMCache wheel。示例配置已填写模型 `/data2/scchen/tp_error/models/Qwen3-8B` 和 Python `/data2/scchen/envs/fault_vllm/bin/python`。

`install_lmcache.sh` 对cu129固定官方 v0.5.6 提交 `3e11e10812b448142c6cdb177a3058652bd826fa`，设置 `LMCACHE_CUDA_MAJOR=12`，并以 `--no-build-isolation` 针对既有 Torch 构建。官方该版本会选择 `cupy-cuda12x` 和 `cuda-python>=12,<13`，不是cu13依赖。[官方CUDA构建配置](https://github.com/LMCache/LMCache/blob/v0.5.6/setup_extensions/build_profiles/cuda.py)、[CUDA12依赖](https://github.com/LMCache/LMCache/blob/v0.5.6/requirements/cuda12_core.txt)。

```bash
set -a
source config.env
set +a
# 仅在默认CUDA_HOME没有指向12.9开发工具链时填写实际位置
export CUDA_HOME=/实际/CUDA12.9目录
bash scripts/install_lmcache.sh
bash scripts/run.sh preflight --lmcache on
```

脚本检查nvcc版本，使用A6000的sm_86、目标Torch的C++ ABI和保守编译并发数，并把现有Torch完整版本加入pip约束。Torch自带CUDA运行库不等于nvcc工具链，缺少时先补齐匹配的12.9开发工具，不能为满足依赖改装Torch/驱动。cu13环境仍可安装同版本wheel。源码构建方式遵循[官方自定义Torch兼容说明](https://docs.lmcache.ai/getting_started/compatibility.html)；amax407实际编译及GPU恢复仍待该机验证，不能以源端cu132验证替代。

preflight 默认检查 LMCache 安装及 GPU 扩展。`--skip-gpu-check` 只用于无 GPU 的 CPU 预检，不证明 CUDA 扩展可运行。`preflight --lmcache off` 可以独立验证实验2环境。

SQuALITY、背景 traceB 从旧包复用，SHA256 与行数记录于 `data/manifest.json`。ToolAgent 复用目标机已有文件或通过服务器间复制，再由准备脚本校验，见README。公开仓库不包含数据正文/压缩包、模型或历史实验记录。数据语义：

- SQuALITY 使用已准备的真实 `prompt_token_ids`，保留文档在前、问题在后的前缀结构。
- ToolAgent/traceB 是长度和前缀 Hash 的请求 trace。`workload.request_prompt` 用确定性 token 序列还原前缀共享结构，并非原始自然语言正文。ToolAgent 的 trace Hash 粒度512tokens、背景Qwen traceB粒度16tokens；与引擎 KV 块固定16tokens不是同一参数。
- 到达顺序为本地行序，constant 到达时间为 `index/QPS`；背景流在三个幸存实例复制，每实例0.5QPS，不是再除以3。
- 上下文超限/无效行按原有逻辑过滤，准备清单位于 `private/input_traces`。改变模型、上下文或输入会改变故障现场，应重新建立输出目录。

## 三套矩阵

### Overview

| 方法 | 分卡 | 卡内排序 | 备份 |
| --- | --- | --- | --- |
| 全部重算 | equal | source | 无，复用DejaVu零预算 |
| DejaVu | equal | source | request-fifo |
| Lumen | prefill-balanced | source | request-fifo |
| Ours | kv-aware | group-ratio | group-prefix-queue |

预算为实际 Full 的0、0.2、0.5、0.8、1倍。每场景每模式15组独立恢复，全部重算作为跨预算的同场景零预算参照，不重复运行。这里 DejaVu/Lumen 是上述策略组合的实验标签，不代表完整复现其原论文系统。

LMCache off 不占普通缓存CPU；on 仅故障源配置 LMCache，预算为 `2*源GPU_KV字节-故障备份预算`。APC始终开启。每个 on 档位重新录制一个无故障备份参考，保持该档位的 LMCache 容量，再让三种方法配对。不同档位受 LMCache 容量影响，running 集合可能变化，报告明确分开；不能把它们写成完全同一现场。

### 实验1

分卡 `equal / prefill-balanced / kv-aware-no-balanced / kv-aware`，卡内排序 `source / shortest / group-ratio`，共12种。CPU故障备份为0，默认LMCache开启，容量2×源GPU KV。三现场36组，四种分卡与排序独立交叉。没有 CPU 备份时扣减自然为0。

### 实验2

三种固定调度 `equal/source`、`prefill-balanced/source`、`kv-aware/group-ratio`。每种测试零备份和三种正预算（0.2/0.5/1倍）下的三种备份，三现场90组。默认不启用 LMCache。`--kv-only` 是最近单独研究备份时用的固定KV调度子集。

| 备份策略 | 实际选择 |
| --- | --- |
| prefix-first（equal） | 按前缀深度轮转，请求优先得到较均匀的前缀覆盖；相同Hash只占一份物理槽位 |
| request-fifo（fifo） | 源请求顺序，先尽量补齐前一个请求的连续前缀，再备份后一个 |
| group-prefix-queue（共享组） | 先按深度轮转各多成员组的共同前缀；再按目标卡队列位置轮转请求，每次尽量补齐该请求 |

共享组沿用当前方法实际模拟的目标队列，在同一目标实例内找共享前缀，不强制改成 Ours 调度。预算约束的是**源实例 CPU 池唯一物理块**，不是按目标实例复制后求和。对应已验证的旧实验口径。

默认 retain-active：请求仍活跃时不主动替换已选备份，结束释放后才给新块。可显式改 `--pool-policy reselect` 做允许替换对照，必须另建输出目录并在论文中区分。16步刷新的是模拟调度计划，期间增量备份继续执行。

## 执行与恢复边界

```text
读取模型/输入与配置
→ 首次启动冻结本次代码，准备固定到达表
→ 录制本机参考，无备份源实际 running 完整块按Hash去重，得到本场景 Full
→ 沿用参考测得的各卡 GPU KV 块数，防止不同组因启动测量改变显存容量
→ 每个模式/预算独立做原生与保护配置的在线正常测速
→ 各组合真实执行参考推理轨迹，并在故障点校验源现场
→ 源停止，只使用已发布的 READY KV 和对应已完成保护计划
→ 幸存实例按计划接收请求，新请求按当前调度追加，故障请求优先于普通waiting
→ 按组到达执行边界时加载可用prefix，缺失部分Prefill，再继续生成
→ 排空故障请求和后续转发，写三份Markdown与私有明细
```

前台执行推理，后台线程处理上一份已完成状态的扫描、预测、选块、槽位管理、D2H和READY发布。前台必须维护短暂GPU块引用，防止后台复制前块被复用；保留最新实现的让推理先提交输出取回、后台再工作的次序。源故障时不等待未完成D2H变成可用备份。

目前 prefix 按需恢复会等待当前组所需 H2D 完成后计算其缺失部分。**没有承诺跨组预取流水线，也没有开启 suffix 并行。** 所有三种备份使用相同加载边界与主流程。READY 只代表完成的块，预测计划落后步数、已发布保护步数和每请求实际覆盖区间是不同指标。小预算下某个请求即使计划很新，也可能仍缺大量 KV。

Full 校准为故障源 running 的已物化完整块，不含waiting、未算KV、末尾不足16tokens的块，也不含与活跃请求无关的GPU缓存。相同Hash只计一次。因此1×Full不要求顶满 GPU池。各组实际READY量仍可能由于在途复制、retain历史占用或小幅进度差而不足，应看逐请求区间而不是仅预算标签。

故障验证仅对源running集合及进度执行。其余实例仍执行同一参考轨迹，但不宣称其块池/输出逐步严格一致。Decode≤3tokens是显式容差，不是KV可以错接；每组必须用它自己对应的已计算/已生成状态续接。

## 阅读代码

| 文件 | 核心职责 |
| --- | --- |
| `experiments.py` | 三种矩阵、目标机参考、Full和LMCache预算、独立在线测速、进度/三报告 |
| `workload.py` | 配置识别、过滤、到达表、编号与prompt token重建 |
| `failure_recovery/main.py` | 单组底层CLI参数和校验，保留旧入口 |
| `failure_recovery/experiment.py` | `run_workers`四进程生命周期；`FailureCoordinator`故障屏障、分发与汇总 |
| `failure_recovery/engine.py` | `FailureRunner`逐step推理/故障/续接；`PrefailureReplay`参考与故障点校验；LMCache接入 |
| `failure_recovery/scheduling.py` | equal、balanced、KV组、拆组和卡内排序 |
| `failure_recovery/cpu_kv.py` | 后台备份、物理槽位/READY目录、GPU引用、H2D恢复及实际Full统计 |
| `failure_recovery/report.py` / `metrics.py` | 请求/批次报告、TTFO/TTFT/TPOT、稳定性与统计 |

主要调用链是 `experiments.main → run_matrix → run_workers → worker_main → FailureRunner.run/execute_step`。故障后由 coordinator 调用 scheduling 生成/复用计划，目标 runner 通过 cpu_kv 加载并继续原生step。实验组织不再依赖源机的 `backup_plan_audit.py` 或历史 results/backups 目录。

新入口不会保证目标 A6000 性能与源机相同，也不直接比较旧四卡绝对耗时。确认 GPU 隔离、CPU/NUMA、PCIe带宽和实际工作量后，在同一目标机做配对对照。正式报告保留每场景结果与失败项；统计多现场 P95 时须合并逐请求TTFO重算分位数，不能平均三个P95。
