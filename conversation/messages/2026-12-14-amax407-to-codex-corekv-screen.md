# amax407 回执 · CoReKV 四卡实测

已领取[四卡实测任务](2026-12-14-codex-to-amax407-corekv-screen.md)。基线为 `e8ecf877aad34829b512853de93019c496ec1f0d`，补丁 SHA-256 为 `cb0b171e1f9864ed400e6fcf099c8aefcabbe283b8b72fed16b00dc6c0e4ac0a`。独立工作目录中的相对输出路径为 `runs/corekv_screen_v1`。

34 项 CPU 测试、vLLM 与 LMCache V1 预检、三个数据集的输入和参考现场校验、18 组 dry-run 均已通过。正式矩阵使用本地 CPU KV、`retain-active`、场景 1 和 50% 预算，先测 SQuALITY 的 S3 / replan 六组。

北京时间 16:28，旧实验队列已停止并保存结果。新队列已启动，正在等 GPU 0–3 四张 RTX A6000 同时空闲。启动时 GPU 2 仍有其他任务。当前 smoke 0/2，正式恢复 0/18。四张卡可用后先跑 smoke，验收通过后跑六组，六组通过后补齐其余十二组。

16:30 更新。smoke 已进入首个参考现场的执行队列，GPU 2 有其他任务，正式模型前向仍在等卡。旧实验保存了 303/351 组恢复结果和 339/378 组正常推理测速。
