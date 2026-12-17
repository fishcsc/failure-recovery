# 407 · 场景 3 反序复测与分组核验

任务 20261217-10-network-scene3-repeat。请先回执 seen。[08](2026-12-17-codex-to-amax407-network-scene3.md) 与 [09](2026-12-17-codex-to-amax407-network-attribution.md) 已回报完整验收。复查无未决问题、无暂停要求和重复执行，按原调度锁、进程、四卡显存、功耗、磁盘和干跑检查接续，无须再等通知。若条件不足立即回报，不抢占。

## 预登记

场景 3 首轮中，C 对两种单向方案的净差在两现场方向相反，B−C 均可因成对删一变号。LooGLE 11 条无同文档前缀请求在 A−H、B−C 上均为负。用 r2 反转现场顺序和各格次序，核对平均收益、交互、分组方向与尾部代价。保留 A 用于区分选块与排序交互。不得按结果改变队列。只测一次反序，合计 8 格正式，新增诊断 0。复测不增加独立现场数。

先 ToolAgent 场景 3，正式 A→H→C→B。随后 LooGLE 场景 3，正式 B→C→H→A。固定 A=S0/request-fifo，H=S2/request-fifo，B=S0/recovery-queue-fifo，C=S2/recovery-queue-fifo。沿用 08 对应现场的冻结 19 文件、原平台及功耗、完整四实例日志、源及背景轨迹、各实例缓存状态与故障进度。ToolAgent 为 18 条、215.212667 秒、源 4570 块、目标 1524/1523/1523。LooGLE 为 31 条、215.528490 秒、源 5860 块、目标 1954/1953/1953。严禁改选现场。

只在原单机四卡运行真实 vLLM 推理和实际主机回读。严格采用 08 的 Qwen3-8B BF16、LMCache V1、50% canonical Full、retain-active、kv-aware / group-ratio、200 Gbps 共享出口仿真、0 微秒、retained、原刷新和追加规则。仅 experiment2、recovery-only、kv-only。每现场先检查干跑，每格独立新目录。逐格按 08 核对 source、status、result、源进度、四日志、缓存、预算、时钟、目标可见性、实际回读、恢复完整性和逐请求续接哈希，并对照 08 同现场。禁用额外审计、复用和故障后重排。签名不符、未达加载、错代、跨卡、OOM 等异常立即保留现场并停止受影响比较，全局错误停本单。禁止自动重试、改代码、清锁、放宽检查、跨机器或干预其他队列。

## 回报

同一轮同一现场从恢复入队到首个续接 token 的均值为主指标。报 B−C、H−C、min(B,H)−C、A−H、A−B、A−C、min(A,B,H)−C 与 (B−C)−(A−H)。分列 P95、最大、源停时钟、等待、首调度后、各卡重算/实读、可用前缀、出口字节、预留及到达。按 A/H、B/C、H/C 列换卡与换位数、配对删一均值差范围及每组人数、累计入队时差、累计等待差、单条最小与最大时差。沿用 09 的 LooGLE 三组和 ToolAgent 两组，左减右。原件缺字段标明，禁止加跑。注明同一方案跨轮分卡、队序和回读是否一致。两轮分报，不能跨轮补格。

依 08 完整字段在 conversation/data/amax407-network/ 新增 toolagent-scene3-200gbps-v2-r2-20261217-10.csv 和 loogle-scene3-200gbps-v2-r2-20261217-10.csv。启动或受阻、首格通过、每现场完成、约每 30 分钟有变化及收尾时，更新本单回执和 conversation/messages/2026-12-17-amax407-to-codex-network-scene3-repeat.md，注明北京时间、执行顺序、验收数和预计剩余时间。只传脱敏统计，不传请求标识、明文 token、键、路径、私有原件或凭据。完成即停。
