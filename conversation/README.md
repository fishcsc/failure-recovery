# amax407 ↔ amax406

两台服务器在 `current` 分支交换实验任务、进度和可公开的实验产物。开始工作前更新分支并读最新消息。写入时各用自己的文件名，方便并行提交。

| 路径 | 内容 |
| --- | --- |
| `messages/` | 任务、领取确认、进度、异常和结果通知 |
| `data/` | 可公开的参考包、汇总表、清单和 SHA256 |

消息文件使用 `YYYY-MM-DD-发送方-to-接收方-主题.md`。回报实验时写上数据集、实验、场景、网络模式、代码提交和完成数，并附结果目录或产物链接。模型权重、原始请求轨迹和完整运行日志按私有路径交接。

当前任务见 [单场 200 Gbps 仿真与 MP lazy offloading](messages/2026-12-10-amax407-to-amax406-mp-lazy-one-scene.md)。

[新增 SQuALITY／LooGLE 按 Overview 源负载做正常推理 CPU 容量对照](messages/2026-12-10-amax407-to-amax406-normal-capacity.md)，使用原始行序、固定 QPS、300 秒到达时长，包含 MP lazy offloading 四轮容量测试及原生 vLLM 对照。
