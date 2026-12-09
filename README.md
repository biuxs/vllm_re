# vllm_re

以 Qwen3 为基准，从零实现自回归推理。项目从逐 token 生成逐步加入分页 KV、连续批处理、单卡执行优化和多卡并行。最新版本 v5 在 v4 的运行时上加入权重量化和 FP8 KV Cache。

## 版本文档

| 版本 | 主要内容 |
| --- | --- |
| [v0 · 自回归推理](docs/v0.md) | Qwen3 模型、权重加载、采样与逐 token 生成 |
| [v1 · 分页 KV 与前缀缓存](docs/v1.md) | Prefill / Decode 分离、物理页池和 Hash 前缀复用 |
| [v2 · Continuous Batching](docs/v2.md) | 多请求调度、Chunked Prefill 和 KV 不足时的抢占 |
| [v3 · 单卡执行优化](docs/v3.md) | Paged FlashAttention、融合算子、Decode CUDA Graph、Prefill 编译和 ZOS |
| [v4 · 多卡并行](docs/v4.md) | EngineCore、Executor、Worker，以及 TP / PP / DP 的通信与实测 |
| [v5 · 量化](docs/v5.md) | FP8、NVFP4、GPTQ/Marlin、FP8 KV Cache 和 [RTX 5090 复测](docs/v5.md#fp8-修复与-rtx-5090-复测2026-12-09) |

## 快速开始

在 Linux 上用 Python 3.12 创建环境。复现 v5 的 RTX 5090 实测时，FlashAttention 2.8.3.post2 需单独安装与 PyTorch 2.13 和 CUDA 13.0 匹配的构建。环境依赖和工具链设置见 [requirements-cuda.txt](requirements-cuda.txt) 与 [activate_cuda.sh](scripts/activate_cuda.sh)。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-cuda.txt
# 如已有 CUDA 13.0 工具链，可指定其实际路径
# export VLLM_RE_CUDA_HOME=/path/to/cuda-13.0
source scripts/activate_cuda.sh

python run.py --list
python run.py --download
python run.py --model Qwen3-0.6B --prompt "Hello, my name is"
python run.py --model Qwen3-0.6B --batch
```

激活脚本默认查找 `.install/build-deps/nvidia/cu13` 下的 CUDA 工具链，并使用 GCC/G++ 13。通过 `VLLM_RE_CUDA_HOME` 可指定已有的工具链。

`run.py` 默认从 [config.yaml](config.yaml) 读取设置。模型可用注册名或本地 checkpoint 路径。单卡性能模式见 [v3](docs/v3.md#执行路径)，多卡启动见 [v4](docs/v4.md#运行示例)，量化启动和导出见 [v5](docs/v5.md#运行与导出)。

## 代码入口

| 入口 | 职责 |
| --- | --- |
| [run.py](run.py)、[run_torchrun.py](run_torchrun.py) | 本地推理和多机多卡启动 |
| [src/control/](src/control/) | 请求调度、EngineCore 与进程执行 |
| [src/data/](src/data/)、[src/compute/](src/compute/) | 页表、前缀索引、Worker、模型前向和采样 |
| [export.py](export.py)、[src/quantization/](src/quantization/) | 量化 checkpoint 导出和低精度 Linear |
| [bench/README.md](bench/README.md) | 算子、完整请求、纯 Decode、官方对照和 profiling |
