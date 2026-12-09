# 从算子到单卡吞吐

按算子、执行路径、系统三个层次观察 V3。先在仓库根目录激活 `.venv`，并设置 `MODEL` 为本地 Qwen3 权重目录。

```bash
python run.py --model "$MODEL" --cg --compile --zos --temperature 0
```

## 选择实验

| 实验 | 回答的问题 | 首先查看 |
|---|---|---|
| `kernels` | 融合、分页 Attention 和输入准备各花多少时间 | `v3_us`、`reference_us`、`speedup` |
| `e2e` | 完整请求的吞吐与延迟 | output token/s、TTFT、TPOT |
| `decode` | 排除 prefill 后，每步 decode 多快 | `decode_step_ms`、`decode_output_token_s` |
| `mixed` | 长 prefill 加入后，已有请求如何推进 | initial / late 两组 TTFT、TPOT |
| `loading` | 构造模型和装载权重要多久 | 加载 ms、CPU RSS、GPU 峰值 |
| `compare` | 相同负载下与官方 vLLM 的差异 | 两边吞吐和延迟分布 |
| `profile` | 时间花在哪些 kernel、拷贝和 CPU 间隙上 | trace 与算子表 |
| `reference` | 相同历史下 logits 的数值差异 | RMSE、cosine、候选分差 |

## 测量算子

```bash
python bench/run.py kernels --model "$MODEL" --tokens 1 8 32
python bench/run.py kernels --model "$MODEL" --operations sampler sampling --tokens 1 8 32
python bench/run.py kernels --model "$MODEL" \
  --operations rmsnorm add_rmsnorm silu rope qk_norm_rope kv_write --tokens 1 32 512
python bench/run.py kernels --model "$MODEL" \
  --operations attention --tokens 1 8 32 --context-tokens 2048
```

`sampler` 测 greedy，`sampling` 固定 temperature=0.6、top-k=20、top-p=0.95。reference 使用相同张量和权重的 PyTorch 表达式。kernel 计时采用 CUDA Graph 内的设备时间；sampler 包含回读，inputs 包含主机组装和传输，二者使用 wall time。Add+RMSNorm 在两侧都重置输入，计时包含复制。微基准的权重可以驻留设备缓存。

## 比较执行模式

```bash
python bench/run.py e2e --model "$MODEL" --batches 1 8 32 --prompt-lengths 128 1024
python bench/run.py decode --model "$MODEL" \
  --batches 1 8 17 32 --prompt-lengths 128 2048 --output-tokens 128
python bench/run.py mixed --model "$MODEL" \
  --batches 8 --budget 128 --long-prompt 2048 --modes compile zos
```

| mode | decode Graph | prefill compile | ZOS |
|---|---|---|---|
| eager | 关闭 | 关闭 | 关闭 |
| graph | 开启 | 关闭 | 关闭 |
| compile | 开启 | 开启 | 关闭 |
| zos | 开启 | 开启 | 开启 |

默认依次运行四种模式。eager → graph 观察提交开销，graph → compile 观察 prefill 编译，compile → zos 观察调度重叠。每种模式单独创建引擎并预热，固定输入和输出长度。

`decode` 先完成所有 prefill，让每条请求各生成一个 token，再计剩余生成时间。`decode_step_ms` 是整批后续生成的平均步时；原始样本同时保留完整请求的端到端指标。

系统实验关闭前缀复用，默认 FP16、greedy、固定生成 32 token、预热 2 轮、测量 5 轮。配置、源码哈希、逐请求指标、显存峰值和 ZOS 计数保存在 `bench/out/<实验>.json`。TTFT 在 CPU 提交首 token 时记录；TPOT 是请求内后续 token 的平均间隔。

## 模型加载与官方对照

```bash
python bench/run.py loading --model "$MODEL" --repeats 5
python bench/run.py compare --engine v3 --model "$MODEL" \
  --cases decode1 decode8 mixed8 --out bench/out/v3.json
uv venv ../.venv-vllm --python 3.12
uv pip install --python ../.venv-vllm/bin/python vllm==0.32.0
../.venv-vllm/bin/python bench/run.py compare --engine vllm --model "$MODEL" \
  --cases decode1 decode8 mixed8 --out bench/out/vllm.json
```

官方对照固定 FP16 权重与 KV、256-token block、512-token 预算、4096 上下文、Graph 与异步调度。两边回放相同 token IDs 和到达规则。`--cases` 选择完整生成负载；该实验的 decode1 / decode8 名称表示短 prompt 生成场景，统计包含 prefill。前缀专题用 `--cases prefix128 --prefix hash`。

[v3 文档中的 RTX 5090 D v2 对照](../docs/v3.md#rtx-5090-d-v2-实测)使用 `--cases decode8 --max-seqs 256 --warmup 5 --repeats 5 --prefix none --temperature 0`。按 v3 → vLLM → vLLM → v3 分别启动四个进程，每次使用不同的 `--out` 路径。对每个实现合并 10 轮结果，从 `samples` 提取每轮的 `output_token_s` 后取中位数。TTFT 和 TPOT 先对每轮的请求数组取中位数，再对 10 轮取中位数。`compare` 输出的 `ttft_p50_ms` 和 `tpot_p50_ms` 是单次进程合并该次运行的所有请求后计算的 p50。

加载计时覆盖模型构造、checkpoint 读取、权重映射和设备迁移。tokenizer、KV 池和 Graph 捕获单独留在引擎初始化阶段。重复加载时，文件可由 OS 页缓存提供。

## 观察时间线

```bash
python bench/run.py profile --model "$MODEL" --workload decode --mode zos --batch 8
python bench/run.py reference --model "$MODEL" \
  --dtypes float16 bfloat16 --out bench/out/reference.json
```

`profile.json` 保存算子统计，`profile.trace.json` 可在 Perfetto 中打开。先用普通实验获取时间，再用 trace 观察 GEMM、Attention、回读和 GPU 空隙。ZOS 的实现见 [异步解码模块](../src/control/async_decode.py)。

入口由 `run.py` 统一分发。`workloads.py` 负责请求负载，`common.py` 负责计时与结果，各专题文件对应表中的实验。`out/` 保存本地运行结果。
