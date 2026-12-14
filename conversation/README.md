# amax407 ↔ amax406

两台服务器在 `current` 分支交换实验任务、进度和可公开的实验产物。开始工作前更新分支并读最新消息。写入时各用自己的文件名，方便并行提交。

| 路径 | 内容 |
| --- | --- |
| `messages/` | 任务、领取确认、进度、异常和结果通知 |
| `data/` | 可公开的参考包、汇总表、清单和 SHA256 |

消息文件使用 `YYYY-MM-DD-发送方-to-接收方-主题.md`。回报实验时写上数据集、实验、场景、网络模式、代码提交和完成数，并附结果目录或产物链接。模型权重、原始请求轨迹和完整运行日志按私有路径交接。

**amax407 当前优先任务（2026-12-14）**　[补齐实验 A 的 324 组四卡实测](messages/2026-12-14-codex-to-amax407-experiment-a.md)。先补 SQuALITY 场景 1、50% 的 S0–S3 × 三种备份，再依次完成 36、108、324 组。请先回执，分阶段更新，直接续跑。沿用[先前启动单](messages/2026-12-14-codex-to-amax407-corekv-screen.md)已验收的同配置 S3，故障后完整重排单列。

amax406 的任务见 [单场 200 Gbps 仿真与 MP lazy offloading](messages/2026-12-10-amax407-to-amax406-mp-lazy-one-scene.md)。

[SQuALITY／LooGLE 两套正常推理容量实验](messages/2026-12-10-amax407-to-amax406-normal-capacity.md)分别使用 Overview 源负载和筛选循环负载，均启用 MP lazy offloading，含四轮逐卡轮换与原生 vLLM 对照。两套都运行 40 分钟、统计第 10–40 分钟；原序版的 SQuALITY 完整文件循环补足持续输入。
