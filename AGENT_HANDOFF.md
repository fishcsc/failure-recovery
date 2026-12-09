# 给接续实验的服务器 Agent

以本分支的 `README.md` 和 `docs/MIGRATION.md` 为准。从目标机现有环境开始，所有目录使用目标机本地绝对路径。

1. 查找已有的 Python 环境、BF16 Qwen3-8B 模型、旧迁移包和分词后的数据。保留已有 `config.env`，按本机环境补齐 `BENCH_PYTHON`、`MODEL`、`LEGACY_PACKAGE`、`GPUS`。`GPUS` 第一张是故障源。
2. 准备本次要跑的数据并检查 SHA256。需要接续已录制故障现场时，先确认上游是否能私下提供对应的参考包。仓库中的 `data/manifest.json` 记录输入的路径和校验和。
3. 跑 `preflight --lmcache on` 和四卡 `smoke`。若 vLLM 源码指纹不匹配，先纠正 import 路径或使用指定源码；若缺 LMCache，再按本机 Torch/CUDA 安装 0.5.6。
4. 根据实验分工选择本地 CPU 备份或网络仿真。已跑完的场景可留在原服务器，仅用 `--scene` 启动分配给这台服务器的场景。做同现场网络对照时用 `--reference-from`，按对应的 journal 成对跑。
5. 完成后返回实际命令、Git 提交、数据 SHA256、源卡与幸存卡型号、各场景完成数及三个 Markdown 路径。跨服务器汇总时按场景注明来源。同一场景的方法对比使用同一台服务器、同一套参考和同一网络模式。

完整的本地 CPU 三套按数据集顺序运行。

```bash
bash scripts/run_all.sh all runs/paper_local
```

完整的四实例 200 Gbps 网络仿真使用独立输出。

```bash
bash scripts/run_all.sh all runs/paper_network_200 --network-gbps 200
```

单独领任务时使用 `scripts/run.sh overview`、`experiment1` 或 `experiment2`，加 `--dataset`、`--output` 和分配的 `--scene`。LooGLE 要加 `--source-eos`。只有四张空闲卡时按顺序启动，两个拓扑也分开运行。拉取代码本身不会启动任务。
