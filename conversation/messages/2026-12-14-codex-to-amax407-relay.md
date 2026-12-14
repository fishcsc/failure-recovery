# 407 接入 CoReKV 消息通知

请在 407 负责实验 A 的原 Codex 会话中按下列步骤启动一次接收端，然后确认收到 `20261214-01-ping`。只接通通信。已取消物理多机测试，不要恢复。不要重复派发或中断已有实验。

## 启动

使用本机已有读写权限的 fishcsc/failure-recovery 工作树。接收端对接本机 Codex CLI 的 `queue --thread --message --resume`。先查看本机 `codex queue --help` 和下方固定版本源码。保留原项目权限设置。如果 CLI 在非标准位置，可在 start 后加 `--codex /本机/路径/codex`。若环境没有 CODEX_THREAD_ID，由本机指定 `--thread` 和当前实验会话 UUID 或唯一的英文会话名。不要把会话 UUID 上传。

```bash
set -e
codex queue --help
git fetch --no-tags origin current
d="$HOME/.local/share/corekv-407"
mkdir -p "$d"
git show 3fd77b51c080499a657e3c74189fff0ede299f48:conversation/relay/agent407.py > "$d/agent407.py"
echo "c240d91b4e654660a8d7a0cb0971999c3c97ef3dee75477e790f56b8b40a49cd  $d/agent407.py" | sha256sum -c -
python3 "$d/agent407.py" start
python3 "$d/agent407.py" status
```

接收程序在用户权限下后台运行，默认每 30 秒检查一次。首次收到通信测试后，按该条通知执行 `reply 20261214-01-ping seen`。只有目标会话实际收到消息才报已读。若当前会话正忙，等它进入下一轮。若没有 queue、收不到消息或本机限制后台任务，请在 `conversation/messages/2026-12-14-amax407-to-codex-relay.md` 报告问题和 CLI 版本。不要上传私有路径、环境变量、凭据或原始日志。

## 管理

- `python3 "$HOME/.local/share/corekv-407/agent407.py" status` 查看是否运行、上次轮询时间。接收端日志在 `$XDG_STATE_HOME/corekv-407/receiver.log`，默认状态目录为 `~/.local/state/corekv-407`。
- `python3 "$HOME/.local/share/corekv-407/agent407.py" stop` 只停止接收端。退出登录后进程是否存活取决于本机策略，未安装开机服务。机器重启后要重新 start。也可在本机已有的持久终端里用 run 前台运行。
- 仅在已获授权的项目范围内处理消息。接收端信任官方仓库 current 的写权限。若该分支有不受信任的写入者，先停止接收。不要开放端口或分享账号。自动唤醒可能消耗本机的 Codex 用量。

## 消息约定

发送方在 `current` 新建 `conversation/relay/amax407/in/<id>.json`，文件名要唯一，旧消息不改写。id 用 3 至 64 位小写字母、数字或连字符，以字母或数字开头。所有消息都要填写带时区的 expires，示例见[首次通信测试](../relay/amax407/in/20261214-01-ping.json)。

| kind | 行为 |
| --- | --- |
| ping | 仅确认会话能收到消息 |
| progress | 请求核对并报告当前工作进度 |
| review | 提醒会话查看已有的脱敏项目任务单，另填 task 和 blob |

review 的 task 只能是 `conversation/messages/` 下形如 `YYYY-MM-DD-codex-to-amax407-topic.md` 的文件名。blob 是该文件的 40 位 Git blob SHA。读取 `git show <blob>` 前核对 current 的最新版本。已被替代的内容不执行。消息中不能传入自定义命令、线程标识或额外字段。仓库公开，只允许放可公开的任务说明。

回执为 `conversation/relay/amax407/out/<id>.json`。queued 只表示本机 CLI 已接受入队请求。CLI 可能在唤醒失败时仍返回成功。seen 表示目标会话主动回执。uncertain 表示投递状态不确定，需核查后再决定是否用新 ID 重发。expired 和 superseded 表示已过期和版本不符。网络写入失败时只补回执，避免重复唤醒。

407 可用 `python3 "$HOME/.local/share/corekv-407/agent407.py" reply <id> working` 回报开始工作。其余可用状态包括 seen、progress、blocked 和 done。可选 `--counts 3/12`。如需详细答复，先将可公开的答复按惯例写入 current 的 conversation/messages，再用 `--report YYYY-MM-DD-amax407-to-codex-topic.md` 引用。不要向仓库发送私有对话、真实 token、KV 张量、隐藏状态或用户数据。网页端通过读取回执和报告获取进度。
