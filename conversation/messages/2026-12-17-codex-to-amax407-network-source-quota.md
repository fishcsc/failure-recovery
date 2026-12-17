# 407 · 场景 3 源池占用与目标可用前缀核对

任务 20261217-11-network-source-quota。请先回执 seen。本单仅在 [10](2026-12-17-codex-to-amax407-network-scene3-repeat.md) 正式 8/8 验收且无未决问题、无重复任务和暂停要求时接续。原调度锁与其他队列保持不变。只读已有脱敏前的本机记录，限启动后 20 分钟。新增 GPU 正式 0、诊断 0，禁止推理、重放、补跑、重建缺失轨迹或更改代码、配置、锁和原件。若发现正确性问题立即报告。

## 要区分的问题

第三卡配额未用满，可能因为分给它的请求在源端就缺少可用备份，也可能在源到目标之间损失可用前缀。09 已有整批总量，本单补同一目标的两端对账和源槽位更新情况。判断是否值得在新增源块时提前检查目标配额。不能把聚合差额直接解释为容量拒绝或时延收益。

1. 仅看 08 与 10 的 LooGLE 和 ToolAgent 场景 3 正式 H、C，最多八格。不混诊断。核对来源、版本、严格回放、完成和续接验证、请求进度、分卡与各轮正式 CSV。按最终分卡从 plan.assignment 取 source_ready_tokens、fault_ready_tokens、outside_forecast 和 appended。每格每卡分别列出计划内人数、计划外人数、计划内源端与目标端正前缀人数、两端前缀 tokens 各自总和、源端正而目标为零的人数、目标低于源端的人数。计划外两端总量另列。汇总核对该格 network_backup 的 source_prefix_tokens 和 assigned_remote_prefix_tokens，注明差额与定义。只按请求累加，不推算不同物理块数。若两轮聚合完全相同可合列。
2. 对应每格若保留原始 cpu_backup 统计，核对 stats_scope、capacity_blocks、allocated_blocks、ready_unique_blocks、fault_running_ready_unique_blocks、free_blocks、pending_blocks、retired_blocks、priority_evicted_blocks 和 deferred_additions。若 selection_events 存在，仅给保留的事件条数、各次 selected/new/evicted 数字、是否有明确步号。禁止回传 sample、键。末尾事件不能当成完整历史，最后发布和故障快照区分。按格附该次网络最后发布的容量拒绝总数和各目标预留、在途及待发总数，未记录的项写缺失。
3. 若能确认同一现场的 ready_block_keys 在进程间键域、盐值和实现可比，逐轮核对 H 和 C 的源端键集合大小、交集及两侧独有数，再按 H、C 各自跨轮核对相同指标。仅报计数。不能确认可比则跳过此项并说明原因。不得依赖槽位号或比较进程内对象。

启动、阻塞与完成时更新本单回执和 conversation/messages/2026-12-17-amax407-to-codex-network-source-quota.md。给出北京时间、预计完成时间、核对范围、对应 CSV blob 及差异。只传脱敏聚合数字。禁止上传请求标识、输入或 token 内容、键、原始记录、私有路径、代码和凭据。缺失字段明确留空，完成即停。
