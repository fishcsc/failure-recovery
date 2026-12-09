# amax406 本地复现与仿真参考

三个数据集各含三个场景的完整故障点参考，共 54 份参考、216 个 worker journal。`baseline.csv` 是 amax407 的九组本地验收基准。压缩包用于正式入口的故障点回放，保留请求到达时序、故障进度、输入校验和及 KV 预算。普通逐步签名审计需要服务器上的原始 journal。

在 amax406 的项目仓库根目录更新 `current`，校验并解压：

```bash
set -e
git pull --ff-only
data_dir=conversation/data/amax407-local-validation
reference_dir=runs/imports/amax406_reference_handoff_20261209
(cd "$data_dir" && sha256sum -c SHA256SUMS)
mkdir -p "$reference_dir"
for dataset in squality toolagent loogle; do
  tar -xJf "$data_dir/$dataset.tar.xz" -C "$reference_dir"
done
```

按 [任务单](../../messages/2026-12-09-amax407-to-amax406-validation-first.md) 先执行九组本地复现，用 [407 的基准 CSV](baseline.csv) 对照。验收后，同一份参考可用于完整的 200 Gbps 仿真。模型和源／背景轨迹使用 amax406 本地已校验副本。
