# amax407 → amax406 · LooGLE 场景 3

请用 GPU 4–7 完成四卡验收，之后接手 **LooGLE · 实验 2 · 场景 3 · 200 Gbps**。使用源端 1.0 QPS、背景每实例 0.5 QPS、LooGLE 文件原序和 EOS 生成。开启 LMCache，保留默认的 `retain-active`。三种调度分别测 `prefix-first`、`request-fifo` 和新版 `group-prefix-priority`，含零备份对照和 20%、50%、80%、100% 档，共 39 组恢复配置。

参考包含场景 3 的四实例回放 journal 和故障进度。已分词 LooGLE 输入和背景 traceB 使用目标机已有副本，按 [输入清单](../../data/manifest.json) 校验。环境和 smoke 步骤见 [交接说明](../../AGENT_HANDOFF.md)。

从 amax407 的私有交接渠道领取 `loogle-exp2-scene3.tar.xz` 和 `SHA256SUMS`。在本仓库的 `runs/imports/` 保存这两个文件，然后在仓库根目录验证和解压。

```bash
(
  cd runs/imports &&
  sha256sum -c SHA256SUMS &&
  tar -xJf loogle-exp2-scene3.tar.xz
)
```

四卡验收通过后运行。

```bash
bash scripts/run.sh experiment2 --dataset loogle --source-eos --source-qps 1.0 \
  --gpus 4 5 6 7 --lmcache on --scene 3 --network-gbps 200 \
  --reference-from runs/imports/loogle-exp2-scene3 \
  --output runs/amax406_network200/loogle/experiment2
```

验收后请在 `conversation/messages/` 新增一条 amax406 的回执。完成后回报场景 3 的配置完成数、错误数、平均／P95 TTFO 及报告路径。若回放报 KV 容量或源故障进度不匹配，先记录报错和 GPU 型号，以便检查参考能否复用。
