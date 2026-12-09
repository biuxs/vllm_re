# vllm_re

当前代码已接入 v4 的 `Engine → Client → EngineCore → Executor → Worker`、TP/PP/DP 和单卡 ZOS，前缀缓存保留 `none/hash`。执行链路见 [EngineCore](src/control/core.py)， 实测见下方性能对比。

> 以 Qwen3 为基准，从零实现自回归推理。v3 在分页 KV、哈希前缀复用、Continuous Batching 和 Chunked Prefill 之上，加入 Paged FlashAttention、融合算子、Decode CUDA Graph、Prefill `torch.compile` 与 ZOS 异步调度。
>
> v4 将推理引擎拆为 Engine、Core、Executor 和 Worker，加入张量并行（TP）、流水线并行（PP）和独立副本数据并行（DP）。前缀缓存支持 Hash，ZOS 适用于单卡。

## 性能对比

### v4： RTX 3090 离线引擎对照

测试于 2026-12-06 进行，自研 v4 固定在提交 `6696f0c`。本节选列实测中有明确改善的指标。官方单卡对照使用  同一张共享 RTX 3090（`CUDA_VISIBLE_DEVICES=6`）和同一份 Qwen3-0.6B 权重。双方以 FP16 运行，TP/PP/DP 均为 1，使用相同的输入 token IDs、greedy 和 `ignore_eos`。关闭前缀缓存，上下文上限 4096，最多 32 条序列、每轮 512 token、96 个 256-token KV 页。

计时复用 [`bench/compare.py` 的请求循环](bench/compare.py)。引擎侧 TTFT 从本地提交请求前计至引擎首次返回该请求的 token。先取每轮的请求中位数，再取各轮中位数。测量排除引擎初始化、预热、分词和 HTTP。

#### v4 与官方 vLLM 单卡对照

v4 使用 PyTorch 2.9.1+cu128 和 FlashAttention 2.8.3，开启 Decode CUDA Graph、Prefill `torch.compile` 和 ZOS。官方 vLLM 0.32.0（PyTorch 2.13.0+cu130）和 0.34.0（PyTorch 2.14.0+cu130）分别运行在独立环境，保留引擎进程、编译、CUDA Graph 与异步调度，使用 FlashAttention 后端。为绕过  的 FlashInfer JIT 预热兼容问题，两版官方均设置 `VLLM_USE_FLASHINFER_SAMPLER=0`。每个配置启动两个独立进程，每个进程每种负载预热 3 轮、实测 5 轮，按 10 轮汇总。

| 并发 × 输入 × 输出 | 官方 vLLM 0.32.0 TTFT | 官方 vLLM 0.34.0 TTFT | 自研 v4 TTFT | 较 0.32.0 下降 | 较 0.34.0 下降 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 128 × 128 | 19.06 ms | 16.88 ms | **4.68 ms** | **75.5%** | **72.3%** |
| 8 × 128 × 128 | 48.64 ms | 42.93 ms | **19.90 ms** | **59.1%** | **53.6%** |

以上改善范围为共享单卡上的短输入、固定长度 greedy 离线请求。每轮检查了生成 token 数，单请求输出哈希一致，多请求的生成序列存在差异。

#### v4 并行专项：TP / PP / DP

另用  的 RTX 3090 GPU 0、2 做并行对照。两卡经 CPU/NUMA 互联（`nvidia-smi topo -m` 为 `SYS`），拓扑表未提供可用的 P2P 读访问。沿用 v4 的 256-token 输入、128-token 输出口径，使用 Qwen3-0.6B BF16、greedy、`ignore_eos`，关闭前缀缓存，开启 Decode CUDA Graph。单卡分别在 GPU 0 和 GPU 2 测量，双卡配置固定用这两张卡。每种负载预热 2 轮、实测 3 轮取中位数，覆盖 1、8、32 路请求。

- **TP=2 与 PP=2 的每卡 KV 占用**：相同 96 个 256-token 页下，单卡 KV 池为 **2.62 GiB**，按 KV heads 切分的 TP=2 或按层切分的 PP=2 都降到 **1.31 GiB/卡（约 −50%）**。这是 KV 张量占用，模型权重及其他缓冲区另计。
- **PP=2 的单请求 TTFT**：相对两张卡中 TTFT 更低的 GPU 2 单卡基线，首 token 延迟由 **22.96 降至 16.59 ms（−27.7%）**。两组单请求输出 token 哈希一致。
- **DP=2 的 32 路聚合吞吐**：两张卡各运行一个完整模型副本并轮询分发请求。相对吞吐较高的 GPU 2 单卡基线，输出吞吐由 **3,585.21 提至 4,917.04 tok/s（+37.1%）**，引擎侧 TTFT 从 **210.55 降至 124.86 ms（−40.7%）**。该结果衡量两卡总吞吐。

TP=2 测试通过临时适配将 PyTorch 2.9.1 缺少的 `all_gather_single` 和 `reduce_scatter_single` 映射到既有张量集合通信接口。仅测试入口做了适配。32 路测试检查了每条请求的生成 token 数，单卡和并行配置的生成序列存在差异。

### v0 → v1：分页 KV 缓存

基线是 `v0` 标签（`6929e41`），每步重新计算全部历史 token。分页 KV 缓存实现`v1` 标签（`9e33be5`）在 Prefill 后每步只对一个新 token 做前向，注意力层从页池读取历史 K/V。

测试使用 NVIDIA GeForce RTX 3050 Ti Laptop GPU（4 GiB）、同一份 Qwen3-0.6B 权重、BF16、eager 模式和贪心解码。预热后每项测 3 次，表中为中位数。计时从调用生成接口开始，排除模型加载和终端打印。冷请求在空前缀缓存下运行。

| 冷请求场景 | 指标 | v0 | KV 缓存版 | 变化 |
| --- | --- | ---: | ---: | ---: |
| 输入 5 token，输出 200 token | 生成吞吐 | 19.45 tok/s | 19.06 tok/s | 基本持平 |
| 输入 512 token，输出 32 token | 生成吞吐 | 8.15 tok/s | **20.88 tok/s** | **2.56 倍（+156%）** |
| 输入 512 token，输出 32 token | 首 token 后平均单 token 耗时 | 123.04 ms | **45.76 ms** | **下降 62.8%** |
| 输入 512 token，输出 32 token | 首 token 延迟（TTFT） | 109.34 ms | 115.18 ms | 增加 5.3% |
| 输入 5 token，输出 200 token | PyTorch 峰值显存分配量 | 1,464 MiB | 1,912 MiB | 增加约 448 MiB |

在同一个 KV 缓存版引擎中，两次请求同一段 513-token 输入并各生成 1 个 token。第二次请求复用前 512 个 token 的 KV，首 token 延迟从 **121.31 ms 降至 49.52 ms（下降 59.2%）**。这是 KV 缓存版内部的冷、热缓存对比。默认块大小为 16 token，5-token 的短 prompt 本身凑不满一个可复用块，每次重新运行 `python run.py` 也会创建新的页池。

### v1 → v2：Continuous Batching

`v1` 标签（`9e33be5`）一次只能执行一个请求。从 v2 开始，Scheduler 每轮动态组成 Decode batch，并利用剩余 token budget 调度 Prefill chunk。

测试使用同一块 RTX 3050 Ti Laptop GPU、Qwen3-0.6B、PyTorch 2.14.1+cu126、BF16、eager 模式和贪心解码。关闭 EOS 提前结束和前缀复用，固定 `block_size=16`、`context_len=512`、`num_kv_blocks=96`。预热后每项重复 3 次取中位数，排除模型加载时间。4 个请求视为同时到达；v1 按接口能力串行执行，v2 同时加入调度器。

| 场景 | v1 吞吐 | v2 吞吐 | 吞吐变化 | v1 P95 完成时间 | v2 P95 完成时间 | 完成时间变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单请求：输入 5 token，输出 64 token | 19.60 tok/s | 19.58 tok/s | 基本持平 | 3.265 s | 3.268 s | 基本持平 |
| 4 请求：每条输入 5 token，输出 64 token | 13.69 tok/s | **39.25 tok/s** | **2.87 倍（+186.7%）** | 18.700 s | **6.523 s** | **下降 65.1%** |
| 4 请求：每条输入 256 token，输出 32 token | 15.46 tok/s | **38.41 tok/s** | **2.48 倍（+148.5%）** | 8.280 s | **3.333 s** | **下降 59.8%** |
| 4 请求：输入分别为 16/64/128/256 token，各输出 32 token | 19.25 tok/s | **35.90 tok/s** | **1.86 倍（+86.4%）** | 6.648 s | **3.566 s** | **下降 46.4%** |

共同到达时，v2 也显著降低了排在后面的请求等待首 token 的时间：

| 4 请求场景 | v1 P95 TTFT | v2 P95 TTFT | 变化 |
| --- | ---: | ---: | ---: |
| 每条输入 5 token，输出 64 token | 14.274 s | **0.227 s** | **下降 98.4%** |
| 每条输入 256 token，输出 32 token | 6.271 s | **0.381 s** | **下降 93.9%** |
| 混合输入 16/64/128/256 token | 5.128 s | **0.225 s** | **下降 95.6%** |

单请求吞吐没有改善，因为 v2 没有减少单条请求的模型计算；收益来自将多个请求的 Decode token 合并成真实张量 batch。固定 KV 页池下，4 请求测试的 PyTorch 峰值 allocated 显存仅增加约 0.4～2 MiB。

### Chunked Prefill 的延迟权衡

在线干扰测试先让一个请求进入 Decode，再加入 448-token 长请求。v2 使用 `max_num_batched_tokens=64` 和 Decode-first 混合调度：

| 指标 | v1 | v2 | 变化 |
| --- | ---: | ---: | ---: |
| 已有 Decode 请求的最大输出间隔 | 183.47 ms | **121.96 ms** | **下降 33.5%** |
| 新长请求 TTFT | **112.67 ms** | 866.64 ms | 增至 7.69 倍 |

Chunked Prefill 的目标是避免长 Prompt 一次占满整个调度步，从而降低在途 Decode 请求的卡顿；较小的 token budget 会让长请求分成更多 chunk，因此它自己的 TTFT 会升高。这是延迟隔离策略，不是所有请求延迟同时下降。

### v2 → v3：Paged FlashAttention、CUDA Graph 与异步调度

本节 3090 完整请求对照实际使用 v2 提交 `541a5c5` 和 v3 提交 `6ac35a7`。两者的 Python 源码分别与 v2 基线 `cbb97d2` 和 v3 基线 `fdb9118` 一致。

测试于 2026-12-02 在同一张 NVIDIA GeForce RTX 3090 24 GiB（物理 GPU 4）上顺序执行。环境为 Python 3.12.15、PyTorch 2.9.1+cu128、FP16、Transformers 5.22.2、FlashAttention 2.8.3 和 FlashInfer 0.7.3。模型统一为 Qwen3-0.6B，关闭前缀复用，使用 greedy、`ignore_eos=True`、`context_len=4096`、`block_size=256`、384 个 KV blocks、`max_num_seqs=32` 和 512-token budget。v2 使用 eager，v3 开启 Decode CUDA Graph、Prefill compile 和 ZOS。每个完整负载预热 2 次、实测 3 次取中位数，排除模型加载、tokenization 和预热。

下表中的场景名沿用 `bench/compare.py`；它们都是包含 Prefill、Decode 和结果提交的完整请求，并非只测 Decode kernel。


| 完整请求场景（并发 × 输入 × 输出） | v2 吞吐 | v3 吞吐 | v3 / v2 | 吞吐提升 |
| --- | ---: | ---: | ---: | ---: |
| 1 × 128 × 128 | 22.73 tok/s | **190.98 tok/s** | **8.40×** | **+740.1%** |
| 8 × 128 × 128 | 48.92 tok/s | **1,472.16 tok/s** | **30.09×** | **+2,909.5%** |
| 32 × 128 × 128 | 103.42 tok/s | **4,141.06 tok/s** | **40.04×** | **+3,904.1%** |
| 8 × 2048 × 128 | 28.62 tok/s | **508.73 tok/s** | **17.78×** | **+1,677.5%** |

| 完整请求场景 | v2 TTFT P50 | v3 TTFT P50 | TTFT 下降 | v2 TPOT P50 | v3 TPOT P50 | TPOT 下降 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 128 × 128 | 32.60 ms | **6.27 ms** | **80.8%** | 44.08 ms | **5.22 ms** | **88.2%** |
| 8 × 128 × 128 | 266.68 ms | **31.25 ms** | **88.3%** | 161.48 ms | **5.28 ms** | **96.7%** |
| 32 × 128 × 128 | 2,005.93 ms | **89.45 ms** | **95.5%** | 283.54 ms | **7.01 ms** | **97.5%** |
| 8 × 2048 × 128 | 3,733.05 ms | **520.40 ms** | **86.1%** | 242.31 ms | **11.20 ms** | **95.4%** |



表中倍率衡量整条执行路径的变化。被测 v2 使用逐请求 gather、手写 FP32 注意力计算和 eager 执行，v3 使用 Paged FlashAttention、融合算子、Decode Graph、Prefill compile 和 ZOS。

#### Attention / KV 读取路径正式消融（RTX 3090）

在同一张 RTX 3090（物理 GPU 7）上按 ABBA 顺序比较单层 Decode 的不同 KV 读取路径。测试使用 Qwen3-0.6B 的 FP16 张量形状（`num_qo_heads=16`、`num_kv_heads=8`、`head_dim=128`、`block_size=256`），固定同一份 Q/K/V 和非连续物理页表。预热 20 次，每个路径交替采样 60 次，取 CUDA event 耗时的中位数。运行环境为 PyTorch 2.9.1+cu128 和 FlashAttention 2.8.3。微基准中的 v2 路径复现逐请求 gather、FP32 Attention 和 batch 拼接，v3 路径使用分页 FlashAttention 直读。

| 批大小 × 历史 KV 长度 | v2 路径 | v3 分页直读 | 加速比（v2 耗时 / v3 耗时） | 仅 gather 耗时 | 加速比（gather + FlashAttention 耗时 / 分页直读耗时） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 256 | 477.09 μs | **62.46 μs** | **7.64×** | 224.26 μs | 4.26× |
| 8 × 2048 | 3,380.16 μs | **136.14 μs** | **24.83×** | 418.19 μs | 3.84× |
| 32 × 4096 | 15,535.10 μs | **789.50 μs** | **19.68×** | 2,441.22 μs | 4.65× |

12 组测试覆盖批大小 1/8/32、历史长度 256/1024/2048/4096 token。分页直读相对微基准的 v2 路径加速 **7.47–149.48×**，差异包含逐请求循环、kernel 提交与 FP32 Attention 计算。在同一 FlashAttention 库内，分页直读相对「先 gather 成连续 KV 再做 FlashAttention」加速 **3.81–4.76×**，仅 gather 的耗时中位数为 **224–2,441 μs**。两条路径使用的 FlashAttention kernel 不同，倍率合计了 KV 重组与 kernel 执行的差异。计时范围为单层读取与 Attention 计算，排除 KV 写入、模型层间调度和采样。

#### v3 纯 Decode 模式拆解

使用 RTX 3090、Qwen3-0.6B FP16、单请求 greedy，输入输出各 128 token。按 [`decode` 基准口径](bench/README.md#比较执行模式)，先完成 Prefill 并生成首 token，再计后续 127 步。每种模式独立创建引擎，预热 2 次、实测 3 次取中位数。

| 模式 | Decode 吞吐 | 平均 Decode 步时 | 相对 eager |
| --- | ---: | ---: | ---: |
| eager | 60.24 tok/s | 16.601 ms | 1.00× |
| graph | **433.15 tok/s** | **2.309 ms** | **7.19×** |
| compile | 433.43 tok/s | 2.307 ms | 7.20× |
| zos | **443.44 tok/s** | **2.255 ms** | **7.36×** |

CUDA Graph 是单请求纯 Decode 的主要增益来源。`torch.compile` 面向 Prefill，因此纯 Decode 与 graph 基本持平；ZOS 在 compile 基础上再将步时降低约 2.3%。一次将 batch 1/8/32 和四种模式全部串行建毁的长流程曾在 batch=8 compile 阶段出现 CUDA illegal memory access，但独立进程复测成功，未将失败样本计入表格；这说明当前结果适合作为性能基线，长时间、多配置连续切换的稳定性仍需单独做 soak test。

3090 测试在共享 GPU 环境中完成，其他任务可能影响绝对吞吐。v2/v3 完整请求对照对齐了物理 GPU、模型及输入输出长度。两边输入 token IDs 是否逐项相同未核实。

### v3 对照官方 vLLM 0.32.0：RTX 5090 D v2 实测

本节记录离线引擎对照，v3 使用当次测试的代码快照。双端运行方式见 [官方对照基准](bench/README.md#模型加载与官方对照)。

测试条件：单张 RTX 5090 D v2 24GB、Qwen3-0.6B、FP16 权重/KV、TP=1，8 并发，输入和输出各 128 token；4096 上下文上限、256 请求上限、512 token/轮、256 token/页、384 物理页。双方开启 Graph、编译与异步调度，关闭前缀复用，使用相同 token IDs、到达规则、固定有效输出长度和 `ignore_eos`。计时包含 Prefill、Decode 和结果提交，排除初始化、预热、tokenizer 和 HTTP。

双方用同一计时循环测量引擎侧首 token 延迟（TTFT）。对每条请求，从调用 `adapter.add()` 前开始计时，到 `adapter.step()` 返回后首次观察到该请求的输出 token 为止，使用墙钟时间，包含引擎内排队、调度、Prefill 和首 token 输出。

贪心负载按 v3 → 官方 → 官方 → v3 的进程顺序测量，每个进程预热 5 轮、实测 5 轮，每个实现得到 10 轮样本。表中吞吐取 10 轮的中位数。对 TTFT 和 TPOT，先取每轮 8 条请求的中位数，再取这 10 个逐轮中位数的中位数。

| 贪心完整请求指标 | 官方 vLLM 0.32.0 | 本项目 v3 | 相对变化 |
| --- | ---: | ---: | ---: |
| 输出吞吐 | 3,519.20 tok/s | 4,101.41 tok/s | +16.5% |
| 引擎侧首 token 延迟（逐轮 p50 的中位数） | 24.06 ms | 7.43 ms | −69.1% |
| TPOT | 2.069 ms | 1.885 ms | −8.9% |

在上述 8 并发贪心完整请求条件下，v3 相比官方 vLLM 0.32.0 的输出吞吐提高 **16.5%**，TTFT 下降 **69.1%**，TPOT 下降 **8.9%**。

相同形状改用 `temperature=0.6, top_k=20, top_p=0.95`，每实现 5 个样本时，官方与本项目 v3 的吞吐分别为 **3,115.45** 和 **3,049.05 tok/s**，v3 低约 **2.1%**。贪心负载的领先不能推广为所有采样策略的领先。



## 项目结构

```
vllm_re/
├── run.py                         # CLI 入口
├── run_torchrun.py                # torchrun 多机多卡入口
├── config.yaml                    # 默认推理参数
├── bench/                         # 算子、E2E、Decode、Mixed、对照与 profiling
├── docs/                          # v2/v3 设计与实测文档
├── src/
│   ├── config.py                  # 调度、KV、Graph、compile 与 ZOS 配置
│   ├── control/
│   │   ├── engine.py              # 请求入口、step 与生命周期
│   │   ├── core.py                # 批调度与执行编排
│   │   ├── executor.py            # 单进程 / 多进程执行
│   │   ├── mp_client.py           # DP 副本与请求分发
│   │   ├── scheduler.py           # Continuous Batching / Chunked Prefill
│   │   └── async_decode.py        # ZOS：Decode 提交与 CPU 后处理重叠
│   ├── data/
│   │   ├── batch.py               # 统一 Prefill / Decode batch 与持久化输入
│   │   ├── block_manager.py       # 物理 KV 页分配、回收
│   │   ├── kv.py                  # KV 生命周期与前缀命中
│   │   └── prefix/                # hash / noop 前缀索引
│   ├── distributed/              # TP / PP 进程组与通信
│   └── compute/
│       ├── worker.py              # 各 rank 的设备、模型与 KV 初始化
│       ├── kv_pool.py             # GPU 上的本地 KV 张量
│       ├── model_runner.py        # Prefill、Decode Graph 与采样
│       ├── cuda_graph.py          # Decode CUDA Graph 捕获/重放
│       ├── batch.py               # 固定地址 Decode 输入缓冲区
│       ├── sampler.py             # 融合采样与异步回读
│       ├── models/                # Qwen3 模型与权重装载
│       └── layers/                # Paged Attention、RMSNorm、RoPE、SwiGLU 等
└── utils/
    └── run_utils.py               # 配置加载与 CLI 参数合并
```

### 自回归执行流

```
Engine.add_request()
  └─ Sequence 进入 Scheduler.waiting

Engine.step()
  ├─ Scheduler.schedule()
  │   ├─ Decode-first 动态选择请求
  │   └─ 在剩余 token budget 中调度 Prefill chunk
  ├─ Batch 构建统一的 token、position、slot 和 block table
  ├─ Executor → Worker → ModelRunner
  │   ├─ Prefill：FlashAttention varlen + 可选 torch.compile
  │   └─ Decode：Paged FlashAttention + 可选 CUDA Graph
  ├─ 融合 Sampler 生成 token；ZOS 可与 CPU 后处理重叠
  └─ Scheduler.update()
      ├─ 更新已计算的有效 KV 进度 num_cached_tokens
      ├─ 仅在最后一个 Prefill chunk 采样
      └─ 请求结束后只发布已完成计算的整块
```

v4 的 `Sequence.num_cached_tokens` 表示当前已计算且 KV 有效的进度，包含前缀命中的部分。即使整个 Prompt 命中缓存，引擎也会重算最后一个位置以获取首个输出 token 的 logits。

### 模型层

```
Qwen3ForCausalLM          # 表征与词表投影分离
└── Qwen3Model
    ├── embed_tokens      # nn.Embedding(vocab, hidden)
    ├── layers            # num_hidden_layers × Qwen3DecoderLayer
    │   └── Qwen3DecoderLayer
    │       ├── input_layernorm       # 融合 RMSNorm
    │       ├── self_attn
    │       │   ├── qkv_proj          # 融合 QKV
    │       │   ├── q_norm / k_norm → RoPE
    │       │   ├── Prefill           # FlashAttention varlen
    │       │   ├── Decode            # Paged FlashAttention
    │       │   └── o_proj
    │       ├── post_attention_layernorm
    │       └── mlp
    │           ├── gate_proj / up_proj / down_proj
    │           └── act_fn            # 融合 SiLU-and-Mul（SwiGLU）
    └── norm             # 最终 RMSNorm
```

## 快速开始

在 Linux 上复现下文的 RTX 5090 环境时，用 Python 3.12 创建虚拟环境并安装 [CUDA 依赖](requirements-cuda.txt)。FlashAttention 2.8.3.post2 需单独安装与 PyTorch 2.13 和 CUDA 13.0 匹配的构建。

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-cuda.txt
# 使用已有 CUDA 13.0 工具链时，填入其实际路径
export VLLM_RE_CUDA_HOME=/path/to/cuda-13.0
source scripts/activate_cuda.sh
```

激活脚本默认使用 `.install/build-deps/nvidia/cu13` 和 GCC/G++ 13，并让 TileLang 和 FlashInfer 从同一工具链读取 `nvcc` 和 CUDA 头文件。使用项目内模型时，传入 `--model models/Qwen3-0.6B`。

```bash
# 下载模型（默认缓存到 ~/huggingface）
python run.py --download

# 推理（默认从 config.yaml 读取参数）
python run.py --model Qwen3-0.6B --prompt "Hello, my name is"

# 单卡性能模式
python run.py --model Qwen3-0.6B --prompt "Hello, my name is" --cg --compile --zos --temperature 0

# Continuous Batching 批量推理演示
python run.py --batch

# 两卡并行示例（按可用 GPU 调整 CUDA_VISIBLE_DEVICES）
CUDA_VISIBLE_DEVICES=0,1 python run.py --model Qwen3-0.6B --tp 2 --cg --temperature 0
CUDA_VISIBLE_DEVICES=0,1 python run.py --model Qwen3-0.6B --pp 2 --cg --temperature 0
CUDA_VISIBLE_DEVICES=0,1 python run.py --model Qwen3-0.6B --dp 2 --cg --batch

# 列出可用模型
python run.py --list

# 端到端与纯 Decode 基准
python bench/run.py e2e --model "$MODEL" --batches 1 8 32 --prompt-lengths 128 1024
python bench/run.py decode --model "$MODEL" --batches 1 8 32 --prompt-lengths 128 --output-tokens 128
```

## 量化功能验证（2026-12-08）

本地 CPU 环境使用 PyTorch 2.8.0+cpu、Transformers 4.55.0。Python 静态编译和四个 CLI 的 `--help` 检查通过，两个分页 KV 测试函数直接调用通过。合成两层 Qwen3 模型的回归脚本通过 FP8 在线编码、原生 checkpoint 往返、LM Head、FP8 KV 页字节数、GPTQ CPU 打包与加载、FP8 TP/PP 分片以及 NVFP4 scale 分片检查。

5090 单卡验证环境为 Python 3.12.13、PyTorch 2.13.0+cu130、FlashAttention 2.8.3.post2、FlashInfer 0.7.0.post1、TileLang 0.1.12、vLLM 0.32.0。Qwen3-0.6B 官方权重及 tokenizer 文件通过校验。远端虚拟环境通过依赖一致性与算子导入检查，分页 KV 测试在该环境中由 pytest 执行，2 项通过。

### 权重量化算子验证（RTX 5090）

使用 Qwen3-0.6B 的 O 投影形状（N=1024、K=2048）、合成 BF16 权重和输入，CUDA Graph 计时，六次交替测量取中位数。数值检查以各方案解码后的权重执行 BF16 Linear 为参照，要求相对 L2 误差小于 0.015。INT4 微基准使用 RTN 构造的权重，经 Marlin 执行。

| 输入 token 数 M | BF16（μs） | FP8 W8A16（μs） | FP8 相对 L2 | GPTQ/Marlin INT4（μs） | INT4 相对 L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.88 | 2.34 | 0.002508 | 7.18 | 0.000000 |
| 3 | 7.95 | 3.84 | 0.002330 | 7.18 | 0.000030 |
| 8 | 8.19 | 3.62 | 0.002296 | 7.18 | 0.000053 |

FP8 与 Marlin 的三个形状均通过数值验证。重复访问同一权重可能命中 L2 缓存，计时范围为单个投影。NVFP4 使用 FlashInfer 0.7.0.post1 的 `cute-dsl` 后端，加载时将权重重排为该后端的布局。相同 O 投影在 M=1、3、8、32、33、64 时均通过，最大相对 L2 误差为 0.003156。

### FP8 KV Cache 验证（RTX 5090）

每个 token 的每个 KV head 独立保存 FP8 数据及 FP32 scale。测试使用 16 个 query heads、8 个 KV heads、head dim=128、256 token/页以及非连续物理页映射，两次 CUDA Graph 采样取中位数。编码数据及 scale 通过精确比较，Attention 与独立 SDPA 对照满足 `rtol=0.04`、`atol=0.015`。

| 场景 | BF16 KV 字节 | FP8 KV 字节 | 存储减少 | 最大绝对误差 | 编码写入（μs） | Attention（μs） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 路，256 token，单 query | 1,048,576 | 540,672 | 48.44% | 0.001010 | 1.29 | 6.41 |
| 8 路，2048 token，混合 query 长度 1×7、505×1 | 67,108,864 | 34,603,008 | 48.44% | 0.001109 | 3.85 | 166.75 |

### Qwen3-0.6B 端到端验证（RTX 5090）

`decode8` 使用 8 并发、128 个输入 token、128 个输出 token、12 个 KV 页和每轮 256 token 的调度预算。各配置预热 1 轮、测量 2 轮，表中取中位数。BF16 eager 的上下文上限为 512，其余为 4096。每轮都生成了预期的 1024 个 token，同一配置两轮输出摘要一致。

| 权重 / KV | 执行模式 | 输出 tok/s | TTFT P50（ms） | TPOT P50（ms） |
| --- | --- | ---: | ---: | ---: |
| BF16 / BF16 | eager | 382.00 | 111.89 | 19.913 |
| FP8 / BF16 | eager | 323.29 | 98.82 | 23.815 |
| NVFP4 / BF16 | eager | 281.93 | 149.81 | 27.203 |
| GPTQ / BF16 | eager | 448.64 | 68.20 | 17.169 |
| BF16 / FP8 | eager | 624.41 | 55.25 | 12.275 |
| BF16 / BF16 | CUDA Graph | 2,912.73 | 36.88 | 2.448 |
| NVFP4 / BF16 | CUDA Graph | 3,151.63 | 80.96 | 1.896 |
| GPTQ / BF16 | CUDA Graph | 3,477.77 | 45.22 | 1.935 |
| FP8 / FP8 | ZOS | 3,307.93 | 97.93 | 1.719 |

FP8 和 NVFP4 原生 checkpoint 导出、回载后，`decode8` 的输出摘要分别与在线量化一致。FlashInfer 0.7.0.post1 在显存中保留 NVFP4 重排副本，因此运行时同时计入原始压缩权重和重排缓冲区。GPTQ 用 8 条文本（235 token）校准，导出的 checkpoint 在 eager 和 CUDA Graph 下产生相同的输出摘要。FP8 权重与 FP8 KV 组合也通过 `long8`（8 并发，2048 输入和 128 输出）。本轮覆盖功能验证与短跑计时，量化后的任务质量和多卡运行仍待验证。

FP8、Marlin 和 FP8 KV 微基准的源码 SHA-256 为 `7318a17ab4ec6d3c5176e210d9334c8fcbb9bf6b0197b385d8690dbec3d81656`，NVFP4 复测和端到端测试的源码 SHA-256 为 `1ace6ed11776e6638ad431db4f2919ceef0fb57145366bc10487470750e09e3a`。两批基准源码 SHA-256 均为 `a36eae24ddd14cb8a117022c7649bfc7354705561c050d386e278c687989cd0f`。原始结果保存在测试机项目内 `.install/test-out/`。
