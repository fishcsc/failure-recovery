# legacy分支迁移边界

先读本分支README及 [两版说明](VERSIONS.md)。amax407的Python与模型路径已写入config.env.example。环境、数据准备和三个实验的启动命令与新版同形，但此分支不支持retain-active。

vLLM关键源码哈希与旧迁移包相同，preflight核对Scheduler和GPU ModelRunner；哈希不匹配时先检查 `import vllm; print(vllm.__file__)`，不要安装最新vLLM替代。

LMCache源码编译脚本与新版相同，使用官方v0.5.6提交 `3e11e10812b448142c6cdb177a3058652bd826fa`。amax407的Torch为2.13.0+cu129，脚本使用 `LMCACHE_CUDA_MAJOR=12`、A6000的sm_86、既有Torch ABI和 `--no-build-isolation`。CUDA12.9的nvcc必须可用；Torch运行库不能代替开发工具链。Python/Torch完整版本被约束，避免变更原环境。[官方构建配置](https://github.com/LMCache/LMCache/blob/v0.5.6/setup_extensions/build_profiles/cuda.py)、[官方兼容说明](https://docs.lmcache.ai/getting_started/compatibility.html)。

旧包NumPy2.3.5与LMCache要求不符时，安装脚本按约束降为2.2.6。HF/Transformers保留固定版本，不单独升级。目标源码编译、真实CUDA加载和恢复效果未在源机CPU验证中得到证明，必须在目标服务器完成preflight与smoke。

`LEGACY_PROVENANCE.json`记录八个历史文件SHA256。调度、协调、报告、输入、指标五个文件逐字节保留，KV模块只新增实际Full统计函数，engine只新增故障屏障返回该统计，main只改模型默认路径。这些不包含新版CPU-aware分卡/排序、完成计划绑定、retain或其他性能优化。新增Full读块表统计有故障屏障记账开销，两版迁移入口一致开启。

与原始历史实验的边界：统一入口重新测目标机GPU池和实际Full，并重新录制参考，不依赖本地历史实验数据；这与早期overview的最大GPU池预算不同。需要精确复现历史绝对数值时，还需当时参考轨迹、完整环境、原始预算和同硬件，不能仅凭同seed保证一致。

旧版按原算法先分卡再排序，故障时精确匹配预测才复用，否则重新规划。共享组两阶段选块仍按该版的模拟队列运行。旧FIFO等路径与共享组的控制开销差异保持原样，不能把这些路径替换成新实现后仍称作历史代码。全部恢复请求仍进入原生vLLM队列，无应用层组内放行等待。

所有输入正文、压缩数据、模型及历史测量记录都留在机器本地，不进入公开GitHub。SQuALITY用已准备token序列，ToolAgent/traceB用确定性token恢复长度与Hash前缀结构；后者不是原始自然语言正文。
