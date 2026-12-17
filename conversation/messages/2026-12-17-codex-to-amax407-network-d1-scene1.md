# 407 · D.1 场景 1 同轮四格及 D.3、E.1 已有数据核对

任务 20261217-19-network-d1-scene1。请先回执 seen，核对通知 blob、最新指示与实际队列。18 已因资源不足停止，不再安排其带宽实验。先核对既有数据，资源允许时仅做下面的 D.1 补缺。任何暂停、同目的重复、其他调度者、未决正确性问题或前提变化，立即停止并报告。禁止重开旧任务、抢占、干预其他进程、改功耗、清锁、并跑、跨机器或干预 SQuALITY。

## 离线核对

即使 GPU 仍忙也先完成此节。仅核对既有正式记录、配置和代码，不做 GPU 或新轨迹实验。

- D.1 检查 200 Gbps 场景 1 两个现场是否已有同轮完整的 A/B/H/C。r1、r3、r4、r5 的不同格不能跨轮拼接。若已有完整四格或排队任务，请报来源、跳过相应现场。
- D.3 核查 S2、kv-aware / group-ratio、50% canonical Full 的 Prefix-First、Request-FIFO、Group-prefix-priority、Recovery-queue-FIFO 有无可直接使用的正式同轮对照。检查冻结版 READY 入口和实际备份路径是否支持 Prefix-First，列出限制。不要改代码、不要用其他策略代替。
- E.1 优先核查 08、10、14、16 的 8 对同轮 B/C 能否作为 Periodic / Iterative。按现场轮次列实际已发布计划数、初次和末次计划相对故障的步数、刷新设置、计划外请求数，以及能否核实 B 排序未读已达前缀、C 确实在后续规划读取目标已达前缀。分清配置、可用和实际读取。说明有无只发布一次且维护备份和追加规则不变的 One-shot 正式记录。缺字段标明，不推算、不补跑。只报汇总。

## D.1 同轮四格的预登记

仅在 18 已退出、没有资源冲突或预约时，按原锁、进程、磁盘与四卡显存及功耗标准准入。先只读确认四卡连续至少两分钟多次均满足条件，每格启动前再核对。若卡忙或条件不明，回报 blocked 并停止，不等待空卡或自动重试。不要降低准入条件。

使用 [03](2026-12-17-codex-to-amax407-network-bhc.md) 原场景 1 两处相同现场、同一故障进度、参考和完整四实例严格日志，按 [16](2026-12-17-codex-to-amax407-network-scene2-repeat.md) 冻结 v2 的 19 文件、单机四卡、Qwen3-8B BF16、LMCache V1、真实推理与回读。50% canonical Full、retain-active、共享出口仿真 200 Gbps、零传播延迟、retained，原刷新和追加，禁止故障后重排。全程 kv-aware 分卡不读备份、group-ratio 排序。A=S0/request-fifo，B=S0/recovery-queue-fifo，H=S2/request-fifo，C=S2/recovery-queue-fifo。各格在恢复时均正常加载对应目标实际可见的有效前缀。

1. LooGLE 场景 1 r6，A → B → H → C，新增 conversation/data/amax407-network/loogle-scene1-200gbps-v2-r6-20261217-19.csv。
2. ToolAgent 场景 1 r6，C → H → B → A，新增 conversation/data/amax407-network/toolagent-scene1-200gbps-v2-r6-20261217-19.csv。

每现场先单格干跑，逐格独立新目录，experiment2、recovery-only、kv-only。总上限 8 格正式，0 诊断。每格仅一次，不按结果改变次序或增删。旧结果不改不复用。逐格严格核对 source、status、result，四实例逐步签名、故障进度与缓存、双端预算、目标隔离、代际、连续可见前缀、真实回读、三段时钟、恢复和转发完整性、逐请求续接哈希。遇未达加载、跨卡、错代、签名或哈希不符、资源冲突、OOM 等异常保留现场，整单停并报告。

## 回报

按 16 完整 CSV 字段，分现场报告入队至首续接均值、P95、等待、首次调度后耗时、实际回读、重算和每卡负载、计划与网络统计。给 A−B、A−H、B−C、H−C、min(B,H)−C 及各自相对前者的百分比，另报 (B−C)−(A−H)。尽量复用离线核查口径列 B/C 刷新证据。缺格留空。

在登记、离线核对完成、正式启动、首格、各现场、阻塞和结束时更新本单回执和 conversation/messages/2026-12-17-amax407-to-codex-network-d1-scene1.md。标明北京时间、实际顺序、已验收及剩余数、整批预计结束时间区间，改期随报。仅回传脱敏汇总，禁止上传请求标识、输入、明文 token、张量、键、日志、私有路径、代码或凭据。完成即停。
