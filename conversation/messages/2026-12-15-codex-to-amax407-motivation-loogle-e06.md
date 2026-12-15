# amax407 · Motivation 优先执行 LooGLE E06

请先回执已读并核对 GPU 与旧队列。下一个可用的四卡时段，**先做 LooGLE 场景 1 的 E06，跑完首轮六格立即报告**。之后依次为 LooGLE 的 Fig. 2(a)–(d)、SQuALITY 的 E06 及 Fig. 2(a)–(d)。E06 的现场采集与校验属于准备工作。不要先跑 SQuALITY、ToolAgent、完整消融或容量扫描。已在跑的单组让它完成，保留实验 A 已有结果和续跑位置，优先在安全的组间边界调度，不抢卡、不强杀、不并发占用同一组 GPU。若旧队列无法安全让出，先报正在运行的单组和可接续时间。

只在 407 上运行，四个 TP=1 实例，单机模拟 200 Gbps 共享源出口。不要发起物理跨机测试。故障前暂存及网络可达性用于控制恢复实验。目标实例要真实 H2D、重算、续接推理。CPU 回放、模拟时延和旧实验 A 的格子不能充作 E06 实测。

## 第一步，固定 LooGLE 现场

- 使用固定版本 e8ecf877aad34829b512853de93019c496ec1f0d 的独立干净实验副本。保留已验收的 Qwen3-8B、vLLM 和 V1 环境及输入哈希。不要在运行中的 screen 或 branch-a 工作树覆盖代码。任务与两个脚本从通信仓库 current 的同一版取出，脚本仅通过 CPU 检查，请本机先审阅。
- LooGLE 用原文档文件顺序，不洗牌，固定 1.0 QPS，生成至 EOS 或上下文上限。三个幸存实例各接收原背景流 0.5 QPS。源 LMCache V1 用 1/lmcache_on/0.5 的参考容量 43210506240 字节，后者是选择现场的索引。四卡各 11780 块，每块 16 tokens，批次 8192 tokens，max sequences 256，上下文 40960。SQuALITY 后做，源 1.5 QPS，原序、参考输出长度，源 LMCache V1 容量 42075684864 字节。
- 优先使用相同配置且有逐步签名、故障状态和幸存 GPU 缓存签名的本地完整 journal。公开压缩包只有精简现场。若无完整匹配日志，使用下面的 capture 新录一次，标为新现场，同批 (a)(b) 和 E06 共用它。不要从不同预算或多次独立故障中拼六格。采集时保留足够的完整输入与状态供后续复核。

## 首轮操作

在固定版独立工作树根目录，用已核对的可用卡号，第一张为源。下面是新录示例。若已有匹配的完整日志，将 --capture 替换为 --journal 和对应本机目录。先核对 origin/current 中此任务的版本和两份脚本哈希。按本机实际目录选择新的输出路径，保留原有的结果。

```bash
set -euo pipefail
umask 077
set -a
source ./config.env
set +a
export VLLM_BATCH_INVARIANT=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
PY="${BENCH_PYTHON:-python}"
git fetch --no-tags origin current
rev="$(git rev-parse FETCH_HEAD)"
dir="$PWD/runs/motivation-loogle-s1-e06-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$dir/tools"
for f in prepare_scene.py ReKV_E06_407_v3.py; do
    git show "$rev:conversation/data/amax407-motivation/$f" > "$dir/tools/$f"
done
(
    cd "$dir/tools"
    echo '3000b6c5915acaefeac80cff3bc11e8c6223d9364796ea0d58bf499a952451f7  ReKV_E06_407_v3.py' | sha256sum -c -
    echo 'd6dbbc1caa1a89200f684013351f482fdb0633fc37d75a5ad2569bff236fbb0b  prepare_scene.py' | sha256sum -c -
)
"$PY" "$dir/tools/prepare_scene.py" --dataset loogle --model "$MODEL" --gpus 0 1 2 3 --out "$dir/scene" --capture
"$PY" "$dir/tools/ReKV_E06_407_v3.py" --repo "$PWD" --dataset loogle --args-json "$dir/scene/args.json" --lmcache-cpu-bytes 43210506240 --gbps 200 --blocks 1024 --repeats 1 --out "$dir/e06-r1"
```

若通信仓库与实验副本分开，可在通信仓库按相同的 rev 取脚本后复制到独立实验目录。代码和产物只在本地私有盘运行。记录启动参数、源码及差异、输入指纹、设备、参考版本和网络模式。

## E06 的六格与验收

固定按共享前缀整组轮询分卡 kv-aware-no-balanced，阈值 16 tokens。两个顺序均在看不到备份时产生。Source 在每张卡上按 source_arrival_s 排队，Shortest 按先前请求可复用的前缀逐步更新增量成本。执行时两者均可读实际可用备份。

| 恢复顺序 | empty | B1 共享前缀优先 | B2 源序队首优先 |
|---|---|---|---|
| Source | 测 | 测 | 测 |
| Shortest | 测 | 测 | 测 |

B1 按相同目标实例上的前缀共享人数选块。B2 始终按 Source 队列逐请求扩展连续前缀，含必要祖先，切换 Shortest 时不重选。每台各 1024 个可用块，共 6.75 GiB。empty 只屏蔽检查点，不清正常 APC。每列两行的块集合、目标和有效字节必须相同。只承认故障前送达目标的连续前缀。运行器从更大的暂存候选池做受控掩码，暂存容量和可用预算需分列，不能当成在线系统只占 6.75 GiB。不要把共享块的重算收益按请求数重复累加。

逐格检查中断请求、源进度、幸存实例初始缓存、背景流、分卡、同一行的队列、同一列备份指纹与输出哈希。若可达块不足，先报每卡可达数，再按两种策略均可用的公共容量统一降档重做整组。若分组退化、掩码相同、回放或预算不匹配，保留原始失败记录并报告，不修改到达顺序或故障点来追求反转。可在独立副本修正工程问题，保留差异和版本。不得跳过一致性检查。

主指标 L 是中断请求的 mean(first_s − enqueued_s)，不要直接用从源停止计时的 ttfo_ms。每行的 Δ 是同一行 empty 的 L 减去对应备份的 L。同时报告平均等候、首次调度至首输出时间、重算 tokens、实际恢复字节、各卡 H2D 与请求数。报告 S1−S2 在各列的差值。若两种备份的相对排序未变，照实记录。六格表示条件依赖，不能单独当作迭代算法收益。

## 完成首轮后

1. 首轮 LooGLE 六格通过，立即回传表格、误差或异常、配置和时间成本。复用相同现场再补两轮，三轮分别保留，先回报第一轮，不等全套。首轮若有问题及时回执。不要重复调度已验收的轮次。
2. (a)(b) 用同一个 journal、初始缓存、背景、流量、空掩码，Equal、Prefill-balanced、KV-aware (prefix only) 各配 Source 和 Shortest。复用符合条件的两格 E06 空基线，只补余下四格。每种分卡在 Source 下统计总重算和三卡 CV。排序比较固定分卡。重算只统计故障前已计算的丢失部分。
3. (c) 用相同正常负载记录在飞唯一完整块随时间的容量及 GPU 池，单位统一 GiB。(d) 无故障，优先核验已有 overview-source 长测是否可复用。需要补测时沿用原序、恒定 QPS，记录容量、回读量、吞吐和 TTFT、时间窗口与重复。单列长测循环和缓存后端，不能混入 selected-cycle。此项排在恢复实验之后。
4. LooGLE 完成后才轮到 SQuALITY。使用独立场景和新目录，两个命令均改 --dataset squality，V1 参数改 --lmcache-cpu-bytes 42075684864。仍先 E06，后 (a)–(d)。保留两套结果，不按效果选择。
5. 回执 ID 为 20261215-01-loogle-e06。收到先报 seen，开跑报 working，首轮按通过的格数报 progress 6/6，异常报 blocked。若通知程序未安装，直接在 current 的 conversation/messages/2026-12-15-amax407-to-codex-motivation-loogle-e06.md 回报即可。仅发布脱敏统计。原始请求、KV、逐请求文件、完整日志、私有路径与环境信息留在本机。
