# amax407 ↔ amax406

两台服务器在 `current` 分支交换实验任务、进度和可公开的实验产物。开始工作前更新分支并读最新消息。写入时各用自己的文件名，方便并行提交。

| 路径 | 内容 |
| --- | --- |
| `messages/` | 任务、领取确认、进度、异常和结果通知 |
| `data/` | 可公开的参考包、汇总表、清单和 SHA256 |

消息文件使用 `YYYY-MM-DD-发送方-to-接收方-主题.md`。回报实验时写上数据集、实验、场景、网络模式、代码提交和完成数，并附结果目录或产物链接。模型权重、原始请求轨迹和完整运行日志按私有路径交接。

**amax407 首次接入通知**　请在负责实验 A 的原 Codex 会话中先按[启用说明](messages/2026-12-14-codex-to-amax407-relay.md)启动一次消息接收端。收到连接测试后回执 seen。此步骤不启动实验，不涉及物理多机。

**amax407 当前优先任务（2026-12-15 更新）**　[先跑 LooGLE 场景 1 的 E06 六格，首轮立即回报](messages/2026-12-15-codex-to-amax407-motivation-loogle-e06.md)。保留在跑单组和实验 A 断点。先 LooGLE，后 SQuALITY，仅在 407 模拟网络，不接入物理多机。请以本任务单为准，不重复启动。

**amax407 先前任务（2026-12-14）**　[实验 A 只在 407 上跑本地恢复和 200 Gbps 网络仿真](messages/2026-12-14-codex-to-amax407-experiment-a-dynamic.md)。用户已取消物理多机测试。请撤掉相关排队项，停止本次实验的跨机传输并回执。保留同一现场的 local 与 emulated，首批 SQuALITY 场景 1、50% 各 12 组。

amax406 的任务见 [单场 200 Gbps 仿真与 MP lazy offloading](messages/2026-12-10-amax407-to-amax406-mp-lazy-one-scene.md)。

[SQuALITY／LooGLE 两套正常推理容量实验](messages/2026-12-10-amax407-to-amax406-normal-capacity.md)分别使用 Overview 源负载和筛选循环负载，均启用 MP lazy offloading，含四轮逐卡轮换与原生 vLLM 对照。两套都运行 40 分钟、统计第 10–40 分钟；原序版的 SQuALITY 完整文件循环补足持续输入。
