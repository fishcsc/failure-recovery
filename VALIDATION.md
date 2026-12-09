# 迁移验证

## 2026-12-09

- 在以 GitHub `main` 为基础的新检出目录中通过 94 项 CPU 单测。包含正式矩阵、EOS 续接的完成判定、分组追加、网络清空重传与连续前缀条件。
- 四份真实输入均通过 SHA256 校验，预检识别 vLLM `0.29.1rc1.dev521+g2af05512c`、Torch cu129 和 LMCache 0.5.6。CPU 检查跳过 GPU 扩展运行。
- 三个数据集的三套实验均用正式输入检查矩阵，本地 CPU 和 200 Gbps 仿真各 9 套 dry-run。每数据集分别生成 45、36、117 个恢复配置。
- 使用历史 SQuALITY 正式实验导出四实例参考 journal，并在 200 Gbps 仿真入口的 dry-run 中成功重新导入。用带配对结果的测试样本验证了同机复用及重复导入。
- 原 200 Gbps 实跑试点使用 LooGLE 场景 2、50% 预算和 `kv-aware/group-ratio`。这次发布将同一仿真规则接入统一矩阵入口。目标机仍需先完成环境预检、四卡 smoke 和单场仿真验证。

## 2026-11-27 迁移验证存档

以下为旧提交的原验证记录。

### 已完成

- **82项CPU回归测试全部通过**。包含沿用的选择/retain/增量目录/后台交接测试，以及矩阵数量、完整块预算、CPU-aware调度、真实 `capture_failure → reference_record` 接口、模拟worker的完整阶段衔接、cu129拒绝cu13 LMCache wheel、数据仅从私有文件准备的测试。
- Python 编译检查、三个Shell入口语法检查通过。
- SQuALITY、ToolAgent、背景traceB的 SHA256 和行数校验通过，旧包大输入可复用。
- **两个数据集 × overview/实验1/实验2共六套真实输入 dry-run 通过**。分别生成90/36/90恢复组配置；不创建GPU引擎，不把dry-run当作恢复成功。
- 源端 LMCache 0.5.6 CUDA扩展 import/preflight 成功。此检查不等于目标机环境检查，也未加载模型。
- 旧迁移包 vLLM 的4065个源文件与当前源码全部一致；本次未添加vLLM源码改动。preflight还会检查目标机的两处关键文件。
- `workload.py`、`metrics.py`、`experiment.py`、`scheduling.py`、`report.py` 与本机当前运行时逐字节一致。`cpu_kv.py` 仅追加已有的实际Full统计函数；`engine.py` 仅改为包内导入该函数；`main.py` 只把模型默认路径改为可配置。这些移植改动没有调整调度、选块、D2H时序或恢复算法。
- 每套新输出首次启动会冻结代码，保留输入/环境/配置哈希；单项失败明确记录并继续，其失败数据不进入成功汇总。

运行：

```bash
"$BENCH_PYTHON" -m unittest discover -s tests -v
```

CPU沙箱没有GPU访问时，导入vLLM可能提示无CUDA runtime / `_C` 不可用；这些CPU测试通过不证明CUDA执行正确。

### 当时留给目标服务器的验证

目前没有目标服务器的远程执行连接，**尚未完成那台四卡A6000的真实smoke或正式实验**。目标Agent应先运行：

```bash
bash scripts/run.sh preflight --lmcache off
bash scripts/run.sh preflight --lmcache on
bash scripts/run.sh smoke --output runs/smoke_001
```

Smoke要求同一源running集合及精确进度、实际CPU KV加载量大于0、故障请求与后续转发全部完成，并逐请求比对有/无备份的续接token SHA256。失败时保留三个Markdown和 `private/status.json` 中的原因，先解决再开启正式矩阵。正式实验使用显式的Decode进度3tokens容差。

未验证项包括目标环境的CUDA12兼容LMCache构建、目标机NUMA/PCIe及内存压力下的吞吐，以及正式三场景的恢复效果。此次不提供未实际测得的A6000性能或“必然优于”结论。
