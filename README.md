# vllm_re

vllm_re 是一个用 Qwen3 跑实验的推理引擎。最早的 [v0](docs/v0.md) 一次只生成一条回复。现在可以把长 Prompt 拆开，和正在生成的请求放到同一个 batch 里跑。

[调度器](src/control/scheduler.py)负责分配每轮的 token 预算，[KVManager](src/data/kv.py) 管理页表和前缀复用，[Worker](src/compute/worker.py) 执行模型。分页 Attention 用 FlashAttention，部分融合算子用 FlashInfer，GPTQ 推理调用 vLLM 的 Marlin 扩展。

## 几个实验

- [长请求到来时，谁等得更久？](docs/v2.md#chunked-prefill-的延迟权衡) 把 448 个输入 token 分块后，已有请求的最大输出间隔从 183 ms 降到 122 ms，新请求却等了 867 ms 才拿到首个 token。
- [Decode 提速主要靠什么？](docs/v3.md#v3-纯-decode-模式拆解) RTX 3090 上单请求每步从 16.60 ms 降到 2.31 ms，主要收益来自 CUDA Graph。再开启 ZOS 后是 2.26 ms。
- [两张卡各跑 8 条请求，为什么轮询多算了 4,096 个 token？](docs/prefix_routing.md) 同一前缀的请求连续到达时，轮询把它们拆到了两张卡上。按前缀选副本后，第二轮输入的 KV 命中率从 64.65% 提高到 96.97%。
- [FP8 KV 能省多少显存？](docs/v5.md#同条件-fp8-kv-性能) RTX 5090 上 KV 和 scale 少占 1085 MiB。8 路并发时，短输入吞吐提高了 7.6%，长输入反而下降了 10.5%。这组实验也换了 Attention 后端。

## 版本文档

| 版本 | 主要内容 |
| --- | --- |
| [v0 · 自回归推理](docs/v0.md) | Qwen3 模型、权重加载、采样与逐 token 生成 |
| [v1 · 分页 KV 与前缀缓存](docs/v1.md) | Prefill / Decode 分离、物理页池和 Hash 前缀复用 |
| [v2 · Continuous Batching](docs/v2.md) | 多请求调度、Chunked Prefill 和 KV 不足时的抢占 |
| [v3 · 单卡执行优化](docs/v3.md) | Paged FlashAttention、融合算子、Decode CUDA Graph、Prefill 编译和 ZOS |
| [v4 · 多卡并行](docs/v4.md) | EngineCore、Executor、Worker，以及 TP / PP / DP 的通信与实测 |
| [v5 · 量化](docs/v5.md) | FP8、NVFP4、GPTQ/Marlin、FP8 KV Cache 和 [RTX 5090 复测](docs/v5.md#fp8-修复与-rtx-5090-复测2026-12-09) |
| [前缀感知路由](docs/prefix_routing.md) | DP 副本如何上报缓存变化，什么时候值得排队等已有的 KV |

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

## 不用 GPU 跑调度测试

安装 `pytest`、`msgspec` 和 `numpy` 后，在仓库根目录运行下面的测试，检查混合批次的 token 分配、[满页 KV 的复用条件](docs/v1.md#最后一个-token-能不能复用)和[请求顺序对缓存命中的影响](docs/prefix_routing.md)。

```bash
python -m pytest -q tests/test_scheduler.py tests/test_prefix_routing.py
```

## 代码入口

| 入口 | 职责 |
| --- | --- |
| [run.py](run.py)、[run_torchrun.py](run_torchrun.py) | 本地推理和多机多卡启动 |
| [src/control/](src/control/) | 请求调度、EngineCore 与进程执行 |
| [src/data/](src/data/)、[src/compute/](src/compute/) | 页表、前缀索引、Worker、模型前向和采样 |
| [export.py](export.py)、[src/quantization/](src/quantization/) | 量化 checkpoint 导出和低精度 Linear |
| [bench/README.md](bench/README.md) | 算子、完整请求、纯 Decode、官方对照和 profiling |
