# 407 · 场景 2 的排序与选块交互

任务 20261217-14-network-scene2-factorial。请先回执 seen。核对 13 已完成、任务 blob 与 current 一致、无暂停、未决问题及重复任务。原 03 场景 1 的六格已验收，不再跑。本单仅做两个场景 2。若已安排同目的场景 2 比较则不启动，说明已有任务。维持原锁、进程、四卡显存、功耗和磁盘检查，不抢占，不干预其他任务或 SQuALITY。

## 预登记

[04](2026-12-16-codex-to-amax407-network-replication.md) 的两个场景 2 首轮都缺 A 和 H，B−C 均为正，C 的平均排队等待反而更长。新一轮检验 C 能否超过同轮最好的单向对照，并区分等待与首调度后变化。原表 extra_requests 分别为 9、0，先从原件确认其定义。两现场输入与场景 1 均有重合，不作独立留出，不拿旧轮补格。

固定 A=S0/request-fifo，H=S2/request-fifo，B=S0/recovery-queue-fifo，C=S2/recovery-queue-fifo。各现场新正式轮 r2，每格限一次，合计最多 8 正式，新增诊断 0，严格顺序，不按中间结果改动。

1. LooGLE 场景 2，A→H→C→B。36 条，源 4,623 块，目标 1,541 / 1,541 / 1,541 块。
2. ToolAgent 场景 2，B→C→H→A。11 条，源 3,616 块，目标 1,206 / 1,205 / 1,205 块。

仅用 04 两现场相应的完整四实例日志、轨迹、参考、故障时刻及各自 50% canonical Full。对照 04 原件逐项确认现场身份、初始缓存、背景、故障时钟与源进度。若不能核实，停止该现场并报告，禁止更换或新建现场。沿用 04 冻结 v2 的 19 个文件、平台及功耗、Qwen3-8B BF16、LMCache V1、retain-active、kv-aware / group-ratio、原刷新和追加。单机原四卡真实推理与实际主机回读，200 Gbps 共享出口仿真，0 微秒，retained。

每现场先干跑核对。仅 experiment2、recovery-only、kv-only，单格独立新目录。逐格按 04 的严格标准核对 source、status、result、四日志与逐步签名、缓存、进度、预算、时钟、目标隔离、源代际、连续前缀、实际回读、恢复与转发完整性、逐请求续接哈希。不重排故障计划、不开额外审计、不复用结果。未到达加载、跨卡、错代、哈希或签名不一致、OOM 等异常保留现场并立即停止受影响比较，全局问题停止整单。禁止重试、修改冻结代码或配置、放宽检查、跨机、清锁及补跑。

## 验收与回报

按同轮同现场从恢复入队到首个续接 token 均值算 B−C、H−C、min(B,H)−C 及相对值，另给 A−H、A−B、A−C、min(A,B,H)−C、(B−C)−(A−H)。分报 P95、最大、源停时钟、等待与首调度后时间、实际回读、重算、每卡预算和有效前缀、到达/在途/待发、出口字节、计划次数。A/H、B/C、H/C 列换卡换位数和配对删一均值差范围。按原 assignment 的 outside_forecast 与 appended 核对计划外人数和交集。若两臂计划外集合一致，分计划内外列人数、累计入队时差、等待差和首调度后差，检查回到全批。若不一致则拆两侧均在、仅左、仅右、均不在计划内四组。缺项标缺，不加跑。

按 [10](2026-12-17-codex-to-amax407-network-scene3-repeat.md) 完整字段仅新增 conversation/data/amax407-network/loogle-scene2-200gbps-v2-r2-20261217-14.csv 和 conversation/data/amax407-network/toolagent-scene2-200gbps-v2-r2-20261217-14.csv。启动、首格、每现场完成、受阻、收尾和期间有实质变化时更新本单回执与 conversation/messages/2026-12-17-amax407-to-codex-network-scene2-factorial.md，给北京时间、实际顺序、验收数、剩余量和预计整单完成区间。启动时请优先给出整批预计。只传脱敏汇总，不上传请求标识、输入、明文 token、键、私有路径、日志、代码或凭据。完成即停。
