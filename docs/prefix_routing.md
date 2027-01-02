# 前缀感知路由（Prefix-aware Routing）

DP 副本各有一套调度器和 KV 页池，前缀缓存只在副本内部生效。原来的 [MPClient](../src/control/mp_client.py) 轮询派发请求，共享同一前缀的请求会被拆到不同副本，每个副本都要把这段前缀重算一遍。前缀感知路由让请求去找已经缓存了它前缀的副本，Attention kernel 和副本内部的调度逻辑都不用改。

## 数据流

```mermaid
flowchart LR
    E["Engine.add_request"] --> R["PrefixAwareRouter.route"]
    R -->|"选中副本 r"| C["EngineCore r"]
    C -->|"CoreOutput: outputs + kv_events"| D["MPClient._drain"]
    D -->|"apply_events(r)"| R
    D -->|"on_outputs"| R
```

1. **缓存状态上报**：副本打开 [HashPrefixIndex](../src/data/prefix/hash_index.py) 的事件记录。`hash_to_block_id` 新增一个键记为 `STORED`，删除一个键记为 `REMOVED`，两种事件都由 [KVEventRecorder](../src/data/prefix/events.py) 按顺序保存。每步结束后，副本把事件连同累计命中统计放进 `CoreOutput` 发回。同一哈希改指向另一物理页时键集合不变，不产生事件，路由器看到的集合因此与副本 `match` 能命中的范围一致。
2. **路由器视图**：[PrefixAwareRouter](../src/control/router.py) 给每个副本维护两份哈希：
   - `cached`：副本通过事件确认、能命中的块；
   - `inflight`：已派发且仍在 prefill 的请求预计会写入的块。共享前缀的请求在副本上报之前就可以派到一起。收到首个采样 token 或请求结束时，路由器撤掉该请求的登记，后续只依据已上报的块和其他请求的登记判断命中。
3. **选副本**：先用与副本相同的链式哈希算出 Prompt 各满块的哈希，再数出每个副本从头连续命中多少块。之后比较 token 代价，取最小者：

   ```
   cost = (n - hit) + load_weight × pending_prefill_tokens
   ```

   `hit` 不超过 `n - 1`，因为引擎至少要重算最后一个 token。`pending_prefill_tokens` 是尚未返回首个 token 的请求在派发时预计需要计算的 prefill 总量。进入 decode 后只计在途请求数。若副本比最空闲副本多出的在途请求数已达到上限，就暂停向它派发。上限为 0 时只选当前最空闲的副本。代价相同时依次比较在途请求数、命中长度和轮询顺序。

| 场景 | 行为 |
| --- | --- |
| 所有请求共享系统提示 | 优先集中到一个副本，排队代价过高或在途请求达到上限后分流 |
| 多轮对话、RAG 文档等互不相同的长前缀 | 同一前缀的请求留在缓存它的副本上，直到那边积压超过重算代价 |
| 无共享前缀 | 按待算 prefill 量和在途请求数均衡，均匀负载时等同轮询 |
| `prefix_backend=none` | 副本不上报事件，路由器只做负载均衡 |

## 配置

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `dp_routing` / `--dp-routing` | `prefix` | `prefix` 或 `round_robin` |
| `dp_routing_load_weight` / `--dp-routing-load-weight` | `0.5` | 排队 prefill 相对重算 prefill 的权重，小于 1 偏向复用缓存，等于 1 偏向首 token 延迟 |
| `dp_routing_max_imbalance` / `--dp-routing-max-imbalance` | `16` | 副本在途请求最多比最空闲副本多出多少 |

```bash
CUDA_VISIBLE_DEVICES=0,1 python run.py --model Qwen3-0.6B --dp 2 --dp-routing prefix --batch
```

`run.py --batch` 的演示短句不足一个缓存块，命中数为 0 属于预期行为。要观察长前缀复用，请运行下面的分组基准。

`Engine.prefix_cache_stats()` 返回累计统计。实际命中率为 `actual_hit_tokens / actual_query_tokens`，以首次成功分配时可跳过的 prompt token 为准，抢占后的重算不重复计入。DP 模式还会给出每个副本的统计和路由预测。以下计数可用于分析策略。

- `prefix_routed` 记录所选副本预计能命中至少一个 token 的请求数，包含尚在 prefill 的前缀。
- `load_overrides` 记录因为负载而放弃更长匹配的请求数。
- `round_robin` 保留实际命中统计，关闭前缀预测和缓存事件上报。

## 验证

- CPU 用例 [test_prefix_routing.py](../tests/test_prefix_routing.py) 用真实的 `Scheduler` 和 `KVManager` 模拟两个副本。用例检查三件事：事件在淘汰过程中始终与索引键集合一致；路由器算出的哈希与引擎索引相同；在两波分组前缀负载下，`prefix` 路由的第二波命中全部 192 个前缀 token，`round_robin` 只命中 128 个。
- [多进程 CPU 测试](../tests/test_mp_prefix_routing.py) 使用两个独立的 EngineCore 和真实 ZeroMQ IPC，替换 GPU 执行器，验证分块 prefill、事件归属、缓存淘汰和输出回传。运行它需要 PyTorch、Transformers 和支持 IPC 的 pyzmq。
- GPU 对照用 [bench/prefix_routing.py](../bench/prefix_routing.py)，在 `dp ≥ 2` 时比较两种策略的第二波耗时、命中率和两波合计的未命中 prompt token 数。每组第一条请求填充缓存，其余请求在第二波按组发送。所有计数均扣除预热。

  ```bash
  CUDA_VISIBLE_DEVICES=0,1 python bench/prefix_routing.py --model "$MODEL" --dp 2 \
      --groups 4 --per-group 4 --prefix-len 1024 --suffix-len 32 --max-tokens 4 \
      --num-kvcache-blocks 48
  ```

### 双卡实测

2027-01-02 使用两张共享 RTX 3090 和 Qwen3-0.6B 运行上述命令。第一波用 4 条请求填充缓存，第二波 12 条请求各有 1,024 个可复用的前缀 token 和 32 个独有的后缀 token。命中率的分母是第二波全部 12,672 个输入 token，理论最高值为 96.97%。

| 策略 | 第二波实际复用 token | 第二波命中率 | 两波合计未命中 token | 各副本请求数 | 第二波耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | 8,192 | 64.65% | 8,704 | 8 / 8 | 455 ms |
| `prefix` | 12,288 | 96.97% | 4,608 | 8 / 8 | 159 ms |

在这组请求中，前缀路由复用了全部可复用的前缀，两个副本各处理 8 条请求。GPU 上有其他任务并发运行，单次耗时仅供参考。

## 已知局限

- 副本在 chunk 算完后才发布前缀块。同一步内一起 prefill 的两个同前缀请求仍会各算一次，后续步骤的请求才能命中。
- 视图是近似的。事件在副本每步结束后才随输出送达，中间发生的淘汰会让路由器短暂高估命中；这只影响派发质量，不影响正确性，因为副本仍以自己的 `match` 结果为准。
