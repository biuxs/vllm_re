"""Measure V3 kernels against tensor references with matching inputs and weights."""

import argparse
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import AutoConfig

from common import ROOT, Report, positive, setup

OPERATIONS = [
    "rmsnorm",
    "add_rmsnorm",
    "silu",
    "rope",
    "kv_write",
    "attention",
    "mlp",
    "lm_head",
    "sampler",
    "sampling",
    "inputs",
]


def measure(fn, args, wall=False):
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    if not wall:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.iterations):
                fn()
        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for _ in range(args.repeats):
        if wall:
            start = time.perf_counter()
            for _ in range(args.iterations):
                fn()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1e6
        else:
            begin.record()
            graph.replay()
            end.record()
            end.synchronize()
            elapsed = begin.elapsed_time(end) * 1000
        samples.append(elapsed / args.iterations)
    return samples


def norm(x, weight, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def compare(report, args, name, shape, reference, actual, wall=False, check=True):
    left, right = reference(), actual()
    pairs = zip(left, right) if isinstance(left, tuple) else [(left, right)]
    errors = []
    for a, b in pairs if check else []:
        if not isinstance(a, torch.Tensor):
            assert a == b
            continue
        torch.testing.assert_close(a, b, atol=0.06, rtol=0.03, check_dtype=False)
        errors.append((a.float() - b.float()).abs().max().item())
    values = {"reference": [], "v3": []}
    # Alternate the measurement order to distribute clock/thermal drift.
    for names in [("reference", "v3"), ("v3", "reference")]:
        for key in names:
            values[key].extend(measure(reference if key == "reference" else actual, args, wall))
    row = dict(
        operation=name,
        shape=shape,
        timing="wall" if wall else "cuda_graph",
        max_abs=max(errors, default=0) if check else None,
        samples_us=values,
        reference_us=statistics.median(values["reference"]),
        v3_us=statistics.median(values["v3"]),
    )
    row["speedup"] = row["reference_us"] / row["v3_us"]
    report.data["cases"].append(row)
    report.save()
    print(name, shape, f"{row['v3_us']:.2f} us", flush=True)


@torch.inference_mode()
def _run(args):
    from src.compute.layers.attention import AttnInputs, AttnMetadata, Attention, attention_context
    from src.compute.layers.layernorm import RMSNorm
    from src.compute.layers.ops import rotary_embedding, silu_and_mul
    from src.compute.models.loader import init_context
    from src.compute.models.qwen3 import Qwen3MLP
    from src.compute.sampler import Sampler
    from src.compute.batch import Batch
    from src.data import ScheduledBatch, Sequence
    from src.compute.kv_ops import store_kvcache

    setup()
    report = Report(args)
    report.data["method"] = (
        "Matching tensors and weights; numerical comparison before timing; "
        "ABBA order. CUDA Graph device time for kernels; wall time for sampler readback and "
        "input preparation. Add+RMSNorm resets both mutable inputs in both implementations; "
        "its timing includes those copies. Weights can remain in device cache."
    )
    hf = AutoConfig.from_pretrained(args.model, local_files_only=True)
    dtype = getattr(torch, args.dtype)
    h, inter, d = hf.hidden_size, hf.intermediate_size, hf.head_dim
    qh, kh = hf.num_attention_heads, hf.num_key_value_heads
    for n in args.tokens:
        x = torch.randn(n, h, device="cuda", dtype=dtype)
        weight = torch.ones(h, device="cuda", dtype=dtype)
        shape = dict(tokens=n, hidden=h)
        for name in args.operations:
            if name == "rmsnorm":
                layer = RMSNorm(h).cuda().to(dtype)
                compare(report, args, name, shape, lambda: norm(x, weight), lambda: layer(x)[0])
            elif name == "add_rmsnorm":
                residual = torch.randn_like(x)
                layer = RMSNorm(h).cuda().to(dtype)
                a, b = x.clone(), residual.clone()

                def reference_add():
                    a.copy_(x)
                    b.copy_(residual)
                    return norm((a.float() + b.float()).to(dtype), weight)

                def fused_add():
                    a.copy_(x)
                    b.copy_(residual)
                    return layer(a, b)[0]

                compare(report, args, name, shape, reference_add, fused_add)
            elif name == "silu":
                gu = torch.randn(n, inter * 2, device="cuda", dtype=dtype)
                compare(
                    report,
                    args,
                    name,
                    shape,
                    lambda: F.silu(gu[:, :inter]) * gu[:, inter:],
                    lambda: silu_and_mul(gu),
                )
            elif name == "rope":
                q = torch.randn(n, qh, d, device="cuda", dtype=dtype)
                k = torch.randn(n, kh, d, device="cuda", dtype=dtype)
                w = torch.ones(d, device="cuda", dtype=dtype)
                pos = torch.arange(n, device="cuda")
                freq = 1 / (1_000_000 ** (torch.arange(0, d, 2, device="cuda").float() / d))
                angles = pos[:, None] * freq[None, :]
                cache = torch.cat([angles.cos(), angles.sin()], -1)

                def rotate(t):
                    a, b = t.float().chunk(2, -1)
                    c, s = angles.cos()[:, None], angles.sin()[:, None]
                    return torch.cat([a * c - b * s, b * c + a * s], -1).to(dtype)

                reference = lambda: (rotate(q), rotate(k))
                actual = lambda: rotary_embedding(q, k, pos, cache, d)
                compare(report, args, name, shape, reference, actual)
            elif name == "kv_write":
                k = torch.randn(n, kh, d, device="cuda", dtype=dtype)
                v = torch.randn_like(k)
                cache = torch.zeros(2, ((n + 255) // 256) * 256, kh, d, device="cuda", dtype=dtype)
                slots = torch.arange(n, device="cuda", dtype=torch.int32)

                def reference_write():
                    cache[0, slots.long()] = k
                    cache[1, slots.long()] = v
                    return cache.clone()

                def actual_write():
                    store_kvcache(k, v, cache[0], cache[1], slots)
                    return cache.clone()

                # Clones only inspect the result; timing calls the writes themselves.
                torch.testing.assert_close(reference_write(), actual_write(), atol=0, rtol=0)

                def scatter():
                    cache[0, slots.long()] = k
                    cache[1, slots.long()] = v

                def store():
                    store_kvcache(k, v, cache[0], cache[1], slots)

                compare(report, args, name, shape, scatter, store)
            elif name == "attention":
                length = args.context_tokens
                pages = (length + 255) // 256
                pool = torch.randn(2, 1, n * pages, 256, kh, d, device="cuda", dtype=dtype)
                q = torch.randn(n, qh, d, device="cuda", dtype=dtype)
                k = torch.randn(n, kh, d, device="cuda", dtype=dtype)
                v = torch.randn_like(k)
                tables = torch.arange(n * pages, device="cuda", dtype=torch.int32).view(n, pages)
                slots = tables[:, -1] * 256 + (length - 1) % 256
                pool[0, 0].flatten(0, 1)[slots.long()] = k
                pool[1, 0].flatten(0, 1)[slots.long()] = v
                keys = pool[0, 0].reshape(n, pages * 256, kh, d)[:, :length].transpose(1, 2)
                vals = pool[1, 0].reshape(n, pages * 256, kh, d)[:, :length].transpose(1, 2)
                inputs = AttnInputs(
                    slots,
                    False,
                    None,
                    None,
                    0,
                    0,
                    tables,
                    torch.full((n,), length, device="cuda", dtype=torch.int32),
                )
                layer = Attention(qh, d, kh)

                def paged():
                    with attention_context(AttnMetadata(pool)):
                        return layer(q, k, v, inputs).reshape(n, qh, d)

                compare(
                    report,
                    args,
                    name,
                    dict(batch=n, context=length),
                    lambda: F.scaled_dot_product_attention(
                        q[:, :, None], keys, vals, enable_gqa=True
                    ).squeeze(2),
                    paged,
                )
            elif name in ("mlp", "lm_head"):
                with init_context(dtype):
                    layer = (
                        (
                            Qwen3MLP(hf)
                            if name == "mlp"
                            else torch.nn.Linear(h, hf.vocab_size, bias=False)
                        )
                        .cuda()
                        .to(dtype)
                    )
                for p in layer.parameters():
                    p.normal_(std=0.02)
                if name == "mlp":
                    gate, up = layer.gate_up_proj.weight.chunk(2, 0)
                    ref = lambda: F.linear(
                        F.silu(F.linear(x, gate)) * F.linear(x, up), layer.down_proj.weight
                    )
                else:
                    ref = lambda: F.linear(x, layer.weight)
                compare(report, args, name, shape, ref, lambda: layer(x))
                del layer
            elif name in ("sampler", "sampling"):
                logits = torch.randn(n, hf.vocab_size, device="cuda", dtype=dtype)
                sampler = Sampler()
                stochastic = name == "sampling"
                temps = torch.full((n,), 0.6 if stochastic else 0.0, device="cuda")
                if stochastic:
                    topk = torch.full((n,), 20, device="cuda", dtype=torch.int32)
                    topp = torch.full((n,), 0.95, device="cuda")
                    candidates, indices = (logits.float() / 0.6).topk(20, dim=-1)
                    probabilities = candidates.softmax(-1)
                    keep = probabilities.cumsum(-1) - probabilities < 0.95
                    weights = probabilities * keep

                    def reference_sampling():
                        # Include filtering and CPU readback in both implementations.
                        values, ids = (logits.float() / 0.6).topk(20, dim=-1)
                        probs = values.softmax(-1)
                        mask = probs.cumsum(-1) - probs < 0.95
                        selected = torch.multinomial(probs * mask, 1)
                        return ids.gather(1, selected).flatten().cpu().tolist()

                    def actual_sampling():
                        return (
                            sampler(
                                logits,
                                temps,
                                top_ps=topp,
                                top_ks=topk,
                                all_greedy=False,
                                use_top_k=True,
                                use_top_p=True,
                                max_top_k=20,
                            )
                            .cpu()
                            .tolist()
                        )

                    for fn in (reference_sampling, actual_sampling):
                        chosen = torch.tensor(fn(), device="cuda")
                        supported = (indices == chosen[:, None]) & (weights > 0)
                        assert supported.any(-1).all()
                    compare(
                        report,
                        args,
                        name,
                        dict(batch=n, temperature=0.6, top_k=20, top_p=0.95),
                        reference_sampling,
                        actual_sampling,
                        wall=True,
                        check=False,
                    )
                    continue
                compare(
                    report,
                    args,
                    name,
                    dict(batch=n),
                    lambda: logits.argmax(-1).cpu().tolist(),
                    lambda: sampler(logits, temps, all_greedy=True).cpu().tolist(),
                    wall=True,
                )
            elif name == "inputs":
                seqs = [Sequence.from_prompt(list(range(129)), block_size=256) for _ in range(n)]
                for row, seq in enumerate(seqs):
                    seq.block_table = [row]
                    seq.num_cached_tokens = 128
                    seq.num_scheduled_tokens = 1
                batch = Batch(
                    max_bs=n,
                    max_tokens=max(n, 512),
                    max_blocks=16,
                    vocab_size=hf.vocab_size,
                    device=torch.device("cuda"),
                    block_size=256,
                )

                def reference_inputs():
                    return tuple(
                        torch.tensor(v, device="cuda")
                        for v in (
                            [s.last_token for s in seqs],
                            [len(s) - 1 for s in seqs],
                            [s.block_table[0] * 256 + 128 for s in seqs],
                        )
                    )

                def actual_inputs():
                    batch.build_decode(ScheduledBatch(decodes=seqs).to_wire().decodes)
                    return (
                        batch.input_ids[:n],
                        batch.positions[:n],
                        batch.slot_mapping[:n],
                    )

                compare(
                    report, args, name, dict(batch=n), reference_inputs, actual_inputs, wall=True
                )
    return report


def run(args):
    from src.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        init_distributed_environment,
        initialize_model_parallel,
    )

    setup()
    # Parallel MLP weights query the TP group even when benchmarking one GPU.
    with TemporaryDirectory(prefix="vllm_re_kernels_") as temporary:
        try:
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0, backend="gloo",
                init_method=(Path(temporary) / "rendezvous").as_uri(),
            )
            initialize_model_parallel(1, 1, 0, 0)
            return _run(args)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--operations", nargs="+", choices=OPERATIONS, default=OPERATIONS)
    parser.add_argument("--tokens", nargs="+", type=positive, default=[1, 8, 32])
    parser.add_argument("--context-tokens", type=positive, default=256)
    parser.add_argument("--warmup", type=positive, default=3)
    parser.add_argument("--repeats", type=positive, default=5)
    parser.add_argument("--iterations", type=positive, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "bench/out/kernels.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
