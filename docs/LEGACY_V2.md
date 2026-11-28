# legacy_v2：完成计划绑定与故障队尾追加

本版从legacy分支`b26a70cebd6c9817903bcd559a41afe362ab8ec3`派生，只加入用户指定的三个行为。原legacy/current目录及分支保持独立，正在进行的GPU7吞吐实验仍使用它自己冻结的源码。

## 正常推理

```text
前台正常推理，完成Step N
→ 交接不可变请求/KV快照
→ 后台约每16步模拟一次恢复调度
→ 根据备份策略选择块并提交异步D2H
→ 后台非阻塞检查完成，发布READY目录
→ 本版选择的块全部完成后，发布绑定该完成Step的计划
```

DejaVu=`equal/source/FIFO`，Lumen=`prefill-balanced/source/FIFO`，Ours=`kv-aware/group-ratio/group-prefix-queue`。有CPU备份且配置了幸存目标时，三种方法都生成计划。预测与选块分开，同一次预测供本轮使用，FIFO仍按源请求先后选块，不改成目标队列FIFO。

正常预规划仍调用原legacy算法。Lumen按完整恢复输入均衡；Ours考虑前缀共享及组负载，但不抵扣CPU备份。其group-ratio也只考虑前序共享，不抵扣CPU。因此本版不是current的CPU-aware调度版。

只有选中块全部READY的计划才可成为完成计划。选块过程中为槽位替换发布失效目录时，不能提前发布尚未提交完的预测。等待D2H不会阻塞正常前台Step，故障也不强制补等后台。

## 故障时

```text
源实例停止在真实Step边界
→ 冻结当时已发布的READY目录及其完成计划
→ 按request_id绑定故障时最新进度，不要求旧输入摘要完全相同
→ 移除已经结束、已不在故障running集合中的请求
→ 保留剩余旧请求的目标及相对队列顺序
→ 将遗漏请求追加到已有队尾
→ 按原legacy恢复路径加载当前READY KV、补算缺失部分并续接输出
```

协调进程使用源快照携带的`cpu_recovery_plan`，不使用另一份可能更晚的预测。没有完成计划时，所有故障请求按遗漏请求处理。有备份时不会重新运行完整的分组/分卡/排序；零备份时仍按legacy算法在故障点分配。

完成计划只保存分卡、组和队列元数据，不保存过期CPU槽位。旧请求已生成token继续增长、READY覆盖变化，都不会触发重新排队。恢复仍读取故障时实际有效的KV目录。

## 遗漏请求如何追加

- **DejaVu**：按源顺序延续旧计划的轮询游标。已结束请求被移除，也不倒退游标，不读取负载选择目标。
- **Lumen/Ours**：先计算保留队列的实际缺失量。CPU只计READY连续前缀，与前序共享的覆盖取最大值，避免重复扣减。遗漏请求按扣CPU后的缺失量从大到小放到当前负载最小的目标，并更新负载。
- 分卡完成后，各目标的新请求按源顺序追加，旧队列不重排。新请求不重新组成一批共享组去挤占旧请求位置。

例：某卡旧队列为`A→B`，A已全备，B缺少1000 tokens。即使A的估计成本变化，也保留`A→B`。新请求C分配到该卡后是`A→B→C`，不会因C更短而插入前面。

## 保留的旧行为

- 继续使用reselect，可主动替换活跃请求备份；不加入retain-active。
- 等额前缀、源FIFO、共享组两阶段选块算法保持原样。
- 不移植current的CPU-aware正常分卡、拆组阈值或group-ratio排序。
- 不改变模型、到达、预算、APC、按需prefix加载、恢复续接及TTFO口径。
- 不自动开启Lazy LMCache。GPU7的Lazy吞吐测试是另一套独立实验配置。

由于仍允许reselect，绑定某份完成计划不意味着保留它当时的所有KV。部分备份后来被替换时，故障按最新READY目录补算，分卡和旧队列仍保持完成计划的安排。

## 代码与验证

| 位置 | 作用 |
| --- | --- |
| `cpu_kv.SourceKVBackup.submit` | 三种方法的预测，每16步刷新；保持旧选块 |
| `SourceKVBackup.take_recovery_plan` | 选中块全部完成后发布计划 |
| `BackgroundKVBackup._publish/freeze` | 防止中途失效发布推进计划，冻结完成计划 |
| `engine.FailureRunner.capture_failure` | 将完成计划放入源故障快照 |
| `experiment.FailureCoordinator.dispatch` | 使用冻结计划，零备份走旧算法 |
| `scheduling.restore_completed_recovery_plan` | 保留旧目标/顺序，分配遗漏请求 |

启动方式沿用legacy，切换到独立目录即可：

```bash
git clone --branch legacy_v2 https://github.com/fishcsc/failure-recovery.git failure-recovery-legacy_v2
cd failure-recovery-legacy_v2
cp config.env.example config.env
# 按README填写既有环境和私有数据路径
bash scripts/run.sh experiment2 --dataset squality --kv-only --scenes 3 --output runs/legacy_v2_exp2_001
```

不要复用legacy/current的输出目录或将三版结果混在同一目录。CPU验证见`VALIDATION.md`，真实GPU加载与续接仍需在目标环境执行smoke。
