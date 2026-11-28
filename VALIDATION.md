# legacy_v2 验证

验证于2026-11-28，基于legacy提交`b26a70cebd6c9817903bcd559a41afe362ab8ec3`。

- **27项CPU测试通过**。覆盖完成计划保留旧目标/相对顺序、输入进度增长、移除已结束请求、DejaVu延续轮询、Lumen/Ours按READY缺失量追加，以及CPU和共享前缀避免重复扣减。
- 使用可控复制事件运行真实后台备份类，检查三种方法的16步预测刷新、D2H未完成不发布计划、故障冻结保留上一份完成计划，以及选块中途发布失效目录时不会提前推进完成状态。CUDA事件和物理块使用CPU替身，这不是实际GPU恢复测试。
- 旧版24个调度函数的源码SHA256逐项保持一致；原有随机测试包含600组策略/排序子场景，确保初始调度仍不抵扣CPU备份。保留reselect替换逻辑，CLI不增加retain选项。
- SQuALITY和ToolAgent的overview、实验1、实验2共六套真实输入dry-run通过，均准备3个现场，验证矩阵、私有输入准备和源码冻结，不启动GPU。
- Python和Shell语法检查通过，发布文件清单及SHA256由`MANIFEST.json`记录。

本次CPU验证环境为amax406的Python3、PyTorch`2.13.0+cu132`。目标amax407仍使用原部署的`/data2/scchen/envs/fault_vllm/bin/python`和PyTorch`2.13.0+cu129`，环境配置未改动。

**本版尚未完成真实GPU KV加载、续接及吞吐验证**。GPU7正在运行的Lazy吞吐实验使用另一份冻结的current代码，不作为本版验证结果。目标机请先运行preflight和smoke，再开始正式实验。

```bash
"$BENCH_PYTHON" -m unittest discover -s tests -v
bash scripts/run.sh preflight --lmcache on
bash scripts/run.sh smoke --output runs/legacy_v2_smoke_001
```
