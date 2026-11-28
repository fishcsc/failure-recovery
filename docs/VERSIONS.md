# 三版实验代码

| 行为 | legacy | legacy_v2 | current / main |
| --- | --- | --- | --- |
| Lumen正常预规划分卡 | 完整输入，不扣CPU | 与legacy相同 | 扣READY CPU |
| Ours正常分卡/拆组 | 考虑共享，不扣CPU | 与legacy相同 | 同时考虑CPU与共享 |
| Ours正常group-ratio | 只扣前序共享 | 与legacy相同 | 同时扣CPU，避免重复减免 |
| 故障使用计划 | 输入精确匹配才复用，否则重算 | 使用完成备份对应计划，保留旧目标/相对顺序 | 同legacy_v2 |
| 故障遗漏请求 | 可能随整批重排 | 追加队尾；DejaVu轮询，Lumen/Ours按缺失量均衡 | 同legacy_v2 |
| 有备份时正常预规划 | 主要为共享组提供选块队列 | 三种overview方法都规划并绑定完成备份 | 三种overview方法都规划并绑定完成备份 |
| CPU池 | reselect | reselect | 可选reselect/retain-active，迁移默认retain-active |

legacy_v2从legacy的b26a70ce派生，只移植完成计划绑定、队尾追加和三种方法正常预规划。它没有开启正常分卡/排序的CPU抵扣，也没有加入retain-active。追加遗漏请求时才使用READY CPU缺失量，见 [具体流程](LEGACY_V2.md)。

三版都已经采用后台异步备份、增量目录和通常每16步刷新预测，不能将它们解释为串行/并行版本。分支迁移入口共用实际Full定义、LMCache CPU总约束及输入/指标口径，但不同代码/运行波动可能改变故障现场，比较前应核对请求ID及进度。

```bash
git clone --branch legacy https://github.com/fishcsc/failure-recovery.git failure-recovery-legacy
git clone --branch legacy_v2 https://github.com/fishcsc/failure-recovery.git failure-recovery-legacy_v2
git clone --branch current https://github.com/fishcsc/failure-recovery.git failure-recovery-current
```

保持独立目录和输出目录，复用相同环境及本地私有数据。启动方式相同，例如：

```bash
cd failure-recovery-legacy_v2
bash scripts/run.sh experiment2 --dataset squality --kv-only --scenes 3 --output runs/legacy_v2_exp2_001
```

对照legacy与legacy_v2主要观察计划稳定/完成绑定及追加规则的影响，其中FIFO方法也新增了正常预测开销。对照legacy_v2与current时，若只研究CPU-aware成本，应在current显式选择reselect，避免同时混入retain效果。完整方案对比可以保留各自默认设置，并注明差异。

本次代码修改没有启动额外GPU实验，也不改变正在运行的GPU7吞吐矩阵；该矩阵已冻结自己的源码。CPU和接口测试见VALIDATION.md，amax407真实GPU加载与续接仍需执行本分支smoke验证。
