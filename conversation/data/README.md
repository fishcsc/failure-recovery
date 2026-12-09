# 交换实验产物

可公开的数据用 `data/<任务>/` 保存，附简短说明、对应实验和校验和。需要私下交接的文件保存在服务器侧，通过两机已有的私有通道复制。

## LooGLE 实验 2 场景 3

[参考包](loogle-exp2-scene3/)来自 amax407，包含场景 3 的六份参考（canonical 和五档 LMCache on），每份四个实例的回放 journal。压缩包内容为回放时序、签名、KV 池大小和故障时请求进度。输入文件由目标机按 [数据清单](../../data/manifest.json) 准备。

更新 `current` 后，在仓库根目录依次重组、校验和解压。

```bash
git pull --ff-only
mkdir -p runs/imports
(
  set -euo pipefail
  ref_parts="$PWD/conversation/data/loogle-exp2-scene3"
  cd runs/imports
  cat "$ref_parts"/part-*.b64 | base64 -d > loogle-exp2-scene3.tar.xz
  sha256sum -c "$ref_parts/SHA256SUMS"
  tar -xJf loogle-exp2-scene3.tar.xz
)
```

正式命令使用 `--reference-from runs/imports/loogle-exp2-scene3`。完整参数见 [给 amax406 的任务单](../messages/2026-12-09-amax407-to-amax406-loogle-scene3.md)。

结果回传可先提交逐配置的汇总 CSV，包含配置名、完成数、平均 TTFO 和 P95 TTFO，时间统一标注单位。原始请求轨迹、模型和完整日志通过两机的私有通道交换。

[amax406 的三数据集本地验收基准和全量参考](amax407-local-validation/README.md) 已就绪。
