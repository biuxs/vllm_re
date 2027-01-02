# DP 前缀感知路由

[返回 README](../README.md#版本文档) · [多卡并行](v4.md) · [前缀缓存](v1.md)

两个 DP 副本各有一个 KV 页池。假设先发 4 条请求，前缀分别是 A、B、C、D。轮询一遍后，副本 0 缓存了 A、C，副本 1 缓存了 B、D。

接下来每个前缀再发 3 条请求，只换后缀。发请求的顺序会影响轮询的命中率。

```text
发送顺序          副本 0 收到       副本 1 收到
ABCD ABCD ABCD    A C A C A C       B D B D B D
AAA BBB CCC DDD   A A B C C D       A B B C D D
```

第一行的请求都回到了有缓存的副本。第二行里，副本 0 要重算 B、D，副本 1 要重算 A、C。换成前缀路由，两种顺序下 A、C 都回到副本 0，B、D 都回到副本 1。

[CPU 测试](../tests/test_prefix_routing.py)把每个前缀设成 16 个 token。按第一行发送，两种策略都复用 192 个 token。按第二行发送，轮询复用 128 个，前缀路由仍复用 192 个。

## 双卡上多算了多少

2027-01-02，在两张 RTX 3090 上用 Qwen3-0.6B 测了第二种顺序。每条请求有 1,024 个共享前缀 token 和 32 个独有的后缀 token，生成 4 个 token。首轮 4 条请求填充缓存，第二轮 12 条请求按组连续发送。下表扣除了预热请求。

| 路由 | 两个副本各自的请求数 | 第二轮复用 token | 第二轮命中率 | 两轮合计未命中 token | 第二轮耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `round_robin` | 8 / 8 | 8,192 | 64.65% | 8,704 | 455 ms |
| `prefix` | 8 / 8 | 12,288 | 96.97% | 4,608 | 159 ms |

轮询多算了 4 段前缀，共 4,096 个 token。前缀路由把第二轮的 12 段前缀全部复用了，剩下要算的是每条请求末尾的 32 个 token，所以命中率是 `1024 / 1056 = 96.97%`。两张卡当时都有其他任务，表中耗时是单次测量值。

将 `MODEL` 设为本地 Qwen3-0.6B 权重目录，运行[对照脚本](../bench/prefix_routing.py)。

```bash
CUDA_VISIBLE_DEVICES=0,1 python bench/prefix_routing.py --model "$MODEL" --dp 2 \
    --groups 4 --per-group 4 --prefix-len 1024 --suffix-len 32 --max-tokens 4 \
    --num-kvcache-blocks 48
```

## 什么时候值得等缓存

[路由器](../src/control/router.py)按完整页计算连续命中的前缀长度。遇到缺页就停，即使后面的页还在。整个输入都命中时，最后一个 token 仍要重算才能拿到 logits。

```text
代价 = 本次需要计算的 token 数 + 排队权重 × 等待 prefill 的 token 数
```

路由器选代价最低的副本。以上面的 1,056 个输入 token 为例，副本 0 有缓存，只要算 32 个。副本 1 空闲但没有缓存，要算 1,056 个。按默认权重 0.5，副本 0 还排着 1,000 个 token 时，代价是 532，仍选副本 0。排着 3,000 个时，代价升到 1,532，这条请求就发给副本 1。

排队量按请求派发时的估计值累加，收到首个采样 token 后扣除。进入 decode 的请求仍计入在途请求数。副本间代价相同时，先选在途请求少的，再选命中更长的，最后按轮询顺序选。

| [配置](../config.yaml) | 默认值 | 作用 |
| --- | --- | --- |
| `dp_routing` | `prefix` | 用 `--dp-routing round_robin` 切回轮询。关闭前缀缓存后，`prefix` 只按负载分发 |
| `dp_routing_load_weight` | `0.5` | 用 `--dp-routing-load-weight` 调整排队权重。值越小，越愿意等有缓存的副本 |
| `dp_routing_max_imbalance` | `16` | 在途请求数比最空闲的副本多 16 条时，默认暂停向该副本分发。设 `--dp-routing-max-imbalance 0` 只选在途请求最少的副本 |

`run.py --batch` 自带的几条短句都填不满一个 256 token 的缓存页。要看命中率的变化，可以用上面的双卡脚本。

## 为什么预测命中和实际命中会不同

[MPClient](../src/control/mp_client.py) 发出请求时就记下它的满页哈希。这样第二条请求紧跟着到达时，即使第一条还没算完，路由器也知道哪个副本正在算这段前缀。如果两条请求在同一步做 prefill，它们仍会各算一次。只有已经写入 KV 并发布到[前缀索引](../src/data/prefix/hash_index.py)的页才能复用。

每步结束后，副本随输出发回新增和淘汰的块哈希。客户端先更新缓存记录，再清掉已完成 prefill 的临时记录。收到淘汰事件前，路由器可能高估命中长度。实际跳过多少 token 由副本的 [KVManager](../src/data/kv.py) 在分配页时决定。

`Engine.prefix_cache_stats()` 的 `actual_hit_rate` 按首次分配时跳过的 token 数除以全部输入 token 数计算，抢占后重新分配不重复计数。`prefix_routed` 统计预计能复用前缀的请求数，`load_overrides` 统计因负载而放弃更长匹配的次数。轮询模式只统计实际命中和派发情况。

[多进程测试](../tests/test_mp_prefix_routing.py)用两个 EngineCore 和 ZeroMQ IPC 验证缓存上报与淘汰。安装 PyTorch、Transformers 和支持 IPC 的 pyzmq 后，可在 CPU 上运行 `python -m pytest -q tests/test_mp_prefix_routing.py`。
