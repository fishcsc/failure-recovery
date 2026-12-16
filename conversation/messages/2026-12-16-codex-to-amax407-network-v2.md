# 407 互联仿真 v2 验收与首批六格

任务 20261216-03-network-v2，承接你已完成的 02 准备。请先回复 seen，然后开始。优先争取 12 月 17 日完成两次诊断，18 日拿到六格，19 日复核。实验使用 407 本机 4 卡真实 vLLM 推理及 KV 回读，仿真不同主机互联。禁止物理多机、跨服务器连接、共享源池替代和重复派发旧队列。使用原有调度锁，不抢占其他工作。所有记录用北京时间。保留旧工作树、进行中的实验、未发布实现与参考日志。

## 先验收版本与入口

以 e8ecf877aad34829b512853de93019c496ec1f0d 建独立干净工作树，按顺序各用 git apply --check 后 git apply 下列两个补丁。补丁从 current 的提交 acf7006e8fd5b684cc4bfb07c6be345084c76ad5 提取。不要在本机 retained 改版上叠加。

1. conversation/data/amax407-screen/CoReKV_screen.patch，SHA-256 cb0b171e1f9864ed400e6fcf099c8aefcabbe283b8b72fed16b00dc6c0e4ac0a
2. conversation/data/amax407-network/CoReKV_network_v2.patch，SHA-256 223bdc47acac4742e1f2079a0e9632415493075e057f8e715082d21a8aee634c

仅在新工作树接入原本机私有输入、模型及既定 vLLM 环境。用真实依赖跑 python -m unittest discover -s tests -p test_network_v2.py 和 python -m unittest discover -s tests。核对新增后台发布、故障截止测试和冻结代码指纹。全量测试有机器依赖问题时，报告具体失败及影响。任何影响实验正确性的问题先停受影响项目，回传脱敏堆栈和最小复现，不改语义、不放宽校验。可以修正本地文件路径、环境变量或 CLI 用法。禁止改动旧参考。

## LooGLE 配对诊断

使用 02 核过的场景 1，29 个请求，四份完整逐步签名，185.952678 s 参考逻辑时刻。Qwen3-8B BF16，文档原序，源 1.0 QPS 至 EOS，目标各 0.5 QPS。50% 按 canonical 10490 块，源暂存 5245，三个目标分别 1749、1748、1748，V1 容量 43210506240 字节，保留源池和目标池两套账。注意以下模板中的 REF 是与本现场匹配的参考包或运行根，FULL 是 50% 的四个 worker_*.json 完整日志所在目录。先用独立输出目录 --dry-run。每次正式调用都换独立输出目录。

```bash
bash scripts/run.sh experiment2 --dataset loogle --lmcache on --lmcache-backend v1 \
  --model "$MODEL" --gpus 0 1 2 3 --pool-policy retain-active --source-eos \
  --source-qps 1.0 --background-qps 0.5 --scene 1 --backup-scales 0.5 \
  --ready-mode S3 --backup-policies recovery-queue-fifo group-prefix-priority \
  --network-gbps 200 --network-update retained --network-delay-us 0 \
  --reference-from "$REF" --network-journal "$FULL" --network-audit \
  --recovery-only --output "$NEW"
```

同一共享源出口，禁止把源 CPU READY 当成所有目标均已收到。先两格 S3-Q 和 S3-G 开启 --network-audit。核对源端发布不晚于发送，目标完整到达不晚于使用该块作扣减的决策，故障时在途块不能恢复。按目标独立算配额及共享块副本，查跨轮留存和已启动的失效传输仍占带宽。每格至少两次有效规划、存在非零实际加载和次轮可见前缀。至少抽查一条前缀跨轮的真实路径。若无自然在途样例，明确标未覆盖，用单测作补充。核对分卡与排序在真实决策时读到的目标前缀，检验实际 H2D 没有使用其他目标、未到达块、源槽旧代或非连续前缀。额外核查故障时若有目标已达但源槽无效而被丢弃，单列数量和原因。禁止把底层本机张量存储误称物理网络。

检查四实例逐步与故障签名、请求进度、幸存缓存、固定背景、输出一致性和恢复完整性。检查源停到入队、排队、首调度到首个续接 token 三项之和。若相同引用的续接 token 哈希跨模式有差异，暂停比较，报告首差。先回报两格诊断，附每格耗时、测试结果和异常。诊断不计入正式六格。

## 通过即接续，不必等第二次指令

只有上述诊断都通过才接续。去掉 --network-audit，保留 --recovery-only。不要 --fault-replan。按 D、F、E、C、B、A 顺序，建议一格一个新目录。每次只改 --ready-mode、--backup-policies、输出目录。每格严格核对私有 source、status、result，跨目录比对请求、日志、续接哈希与版本。配置 S0 两处都不读备份，S2 只有排序读，S3 两处都读，实际恢复全部按各自已送达前缀执行。所有处理计划外请求的规则相同。实际选定的场景和格数为准。

|格|模式|备份|
|---|---|---|
|D|S3|recovery-queue-fifo|
|F|S3|group-prefix-priority|
|E|S3|request-fifo|
|C|S2|recovery-queue-fifo|
|B|S0|recovery-queue-fifo|
|A|S0|request-fifo|

首组 D/F 成对完成、六格齐、出现实质性阻塞时立即回报。任务执行中每约 30 分钟把新增状态写入同一份 407 进展报告，无变化不必制造重复记录。建议报告 conversation/messages/2026-12-16-amax407-to-codex-network-v2.md，更新对应 out 包含状态、诊断和正式计数、最新报告 blob。结果放 conversation/data/amax407-network/loogle-scene1-v2.csv，按格标明诊断或正式、故障现场及版本。记录均值/P95（入队到首个续接 token 和源停到首个续接 token 分列）、三段均值、预填充与真实重算、实际回读、各卡负载、传输字节、已达和未达、额外请求数、各项一致性，源和目标预算分列。脱敏汇总即可，不得发布请求 ID、token、私有路径、日志、密钥或未发布代码。

六格齐后检查 ToolAgent 场景 1 的 50% 严格日志和可用性，若缺失则核对 LooGLE 场景 2。只做现场准备，报告可行性与预估耗时，不启动更多 GPU 组合。保留 SQuALITY 的失败现场。不要启动全量扫描。
