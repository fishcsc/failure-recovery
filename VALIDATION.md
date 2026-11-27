# legacy版本验证

- 13项CPU测试通过，其中旧调度测试含600组随机子场景。检查CPU覆盖不会改变旧版的分卡/卡内估计、变更生成输入后旧预测计划失效、旧CLI无retain选项，以及参考/Full/矩阵/在线统计/私有数据准备接口。
- 调度、协调、报告、workload、metrics与 `squality_overview_fault_only_20261122_113339_runtime` 逐字节一致；cpu_kv原模块AST保留，仅追加Full统计；engine仅增故障统计返回；main仅改模型默认路径。
- Python与Shell语法检查通过。
- SQuALITY/ToolAgent的overview、实验1、实验2六套真实输入dry-run检查，不启动GPU。
- 目标amax407的CUDA12.9编译、真实KV加载/续接及正式三现场效果待目标机运行preflight/smoke验证。CPU通过不能替代GPU通过。

运行：

```bash
"$BENCH_PYTHON" -m unittest discover -s tests -v
bash scripts/run.sh preflight --lmcache on
bash scripts/run.sh smoke --output runs/legacy_smoke_001
```
