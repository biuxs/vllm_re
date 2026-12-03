"""Measure v2/v3 Attention and KV page-read paths on one CUDA device.

This file is intentionally standalone.  It does not import either engine's
production Attention module, so a benchmark run cannot mutate the frozen v2 or
v3 implementation.  The v2 callable mirrors tag v2's manual FP32 Attention.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def make_block_table(batch: int, pages: int, device: str):
    import torch

    table = torch.arange(batch * pages, device=device, dtype=torch.int32).view(batch, pages)
    if pages > 1:
        table[1::2] = table[1::2].flip(-1)
    return table


def _page_indices(block_table, length: int, block_size: int):
    import torch

    positions = torch.arange(length, device=block_table.device, dtype=torch.long)
    page_ids = positions // block_size
    physical = (
        block_table[page_ids].long()
        if block_table.dim() == 1
        else block_table[:, page_ids].long()
    )
    offsets = positions.remainder(block_size)
    return physical, offsets


def gather_paged(cache, block_table, lengths, block_size: int):
    """Gather [blocks, block, H, D] into [B, L, H, D].

    The benchmark uses equal lengths per case; rejecting ragged lengths here
    prevents accidentally timing padded tokens as valid work.
    """

    length_values = [int(x) for x in lengths.detach().cpu().tolist()]
    if not length_values or len(set(length_values)) != 1:
        raise ValueError("attention_ablation requires equal context lengths per case")
    length = length_values[0]
    physical, offsets = _page_indices(block_table, length, block_size)
    return cache[physical, offsets]


def gather_paged_into(cache, block_table, length: int, block_size: int, out):
    physical, offsets = _page_indices(block_table, length, block_size)
    out.copy_(cache[physical, offsets])
    return out


def gather_paged_allocating(cache, block_table, length: int, block_size: int):
    """Match tag-v2 gather: return the indexed result without an extra copy."""

    physical, offsets = _page_indices(block_table, length, block_size)
    return cache[physical, offsets]


def v2_manual_attention(q, k, v, scaling: float):
    """tag-v2's FP32 score/softmax/value path, with GQA reshape."""

    import torch

    batch, query_len, qo_heads, head_dim = q.shape
    kv_heads = k.shape[2]
    groups = qo_heads // kv_heads
    if qo_heads % kv_heads:
        raise ValueError("num_qo_heads must be divisible by num_kv_heads")
    compute_dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    query = q.to(compute_dtype).transpose(1, 2).reshape(
        batch, kv_heads, groups, query_len, head_dim
    )
    key = k.to(compute_dtype).transpose(1, 2).unsqueeze(2)
    value = v.to(compute_dtype).transpose(1, 2).unsqueeze(2)
    scores = torch.matmul(query, key.transpose(-2, -1)) * scaling
    weights = torch.softmax(scores, dim=-1)
    weights = torch.nan_to_num(weights, nan=0.0)
    output = torch.matmul(weights, value)
    return output.reshape(batch, qo_heads, query_len, head_dim).transpose(1, 2).to(q.dtype)


def v2_original_attention(q, k_cache, v_cache, block_table, length: int, block_size: int, scaling: float):
    """Faithful tag-v2 decode shape: gather and run Attention one request at a time."""

    import torch

    outputs = []
    for row in range(q.shape[0]):
        k = gather_paged_allocating(k_cache, block_table[row], length, block_size)
        v = gather_paged_allocating(v_cache, block_table[row], length, block_size)
        outputs.append(
            v2_manual_attention(
                q[row : row + 1], k.unsqueeze(0), v.unsqueeze(0), scaling
            )
        )
    return torch.cat(outputs, dim=0)


def _percentile(values, quantile: float) -> float:
    values = sorted(float(value) for value in values)
    return values[min(len(values) - 1, round((len(values) - 1) * quantile))]


def _stats(values):
    return {
        "samples_us": [round(float(value), 4) for value in values],
        "p50_us": round(float(statistics.median(values)), 4),
        "p10_us": round(_percentile(values, 0.10), 4),
        "p90_us": round(_percentile(values, 0.90), 4),
    }


def _cuda_samples(fn: Callable[[], object], warmup: int, repeats: int):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000.0)
    return values


def _wall_samples(fn: Callable[[], object], warmup: int, repeats: int):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1_000_000.0)
    return values


def _measure_many(functions, warmup: int, repeats: int):
    """Measure all functions in alternating ABBA order.

    Each variant receives 2 * repeats samples. The same order is used for GPU
    events and synchronized wall time, so a busy shared GPU affects all paths
    in the same alternating pattern.
    """

    import torch

    names = list(functions)
    for fn in functions.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()

    gpu_values = {name: [] for name in names}
    wall_values = {name: [] for name in names}

    def order_for(index):
        forward = names if index % 2 == 0 else list(reversed(names))
        return forward + list(reversed(forward))

    for index in range(repeats):
        for name in order_for(index):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            functions[name]()
            end.record()
            end.synchronize()
            gpu_values[name].append(start.elapsed_time(end) * 1000.0)

    for fn in functions.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    for index in range(repeats):
        for name in order_for(index):
            torch.cuda.synchronize()
            start = time.perf_counter()
            functions[name]()
            torch.cuda.synchronize()
            wall_values[name].append((time.perf_counter() - start) * 1_000_000.0)

    return {
        name: {"gpu": _stats(gpu_values[name]), "wall": _stats(wall_values[name])}
        for name in names
    }


def _graph_samples(fn, warmup: int, repeats: int):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    values = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000.0)
    return {"gpu": _stats(values), "wall": None}


def _read_model_config(model: Path | None, args):
    config = {}
    if model is not None:
        config_path = model / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
    qo_heads = int(config.get("num_attention_heads", args.q_heads))
    kv_heads = int(config.get("num_key_value_heads", args.kv_heads or qo_heads))
    head_dim = int(config.get("head_dim", config.get("hidden_size", qo_heads * args.head_dim) // qo_heads))
    return qo_heads, kv_heads, head_dim, config.get("_name_or_path")


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def _build_case(batch, length, qo_heads, kv_heads, head_dim, block_size, dtype, device, seed):
    import torch

    pages = (length + block_size - 1) // block_size
    generator = torch.Generator(device=device).manual_seed(seed)
    pool = torch.randn(
        2, batch * pages, block_size, kv_heads, head_dim,
        device=device, dtype=dtype, generator=generator,
    )
    query = torch.randn(batch, 1, qo_heads, head_dim, device=device, dtype=dtype, generator=generator)
    table = make_block_table(batch, pages, device)
    lengths = torch.full((batch,), length, device=device, dtype=torch.int32)
    gathered_k = torch.empty(batch, length, kv_heads, head_dim, device=device, dtype=dtype)
    gathered_v = torch.empty_like(gathered_k)
    gather_paged_into(pool[0], table, length, block_size, gathered_k)
    gather_paged_into(pool[1], table, length, block_size, gathered_v)
    return {
        "pool": pool,
        "query": query,
        "table": table,
        "lengths": lengths,
        "gathered_k": gathered_k,
        "gathered_v": gathered_v,
        "block_size": block_size,
        "scaling": head_dim ** -0.5,
    }


def _make_functions(case):
    from flash_attn import flash_attn_with_kvcache

    pool = case["pool"]
    query = case["query"]
    table = case["table"]
    lengths = case["lengths"]
    block_size = case["block_size"]
    length = int(lengths[0].item())

    def gather_only():
        return (
            gather_paged_allocating(pool[0], table, length, block_size),
            gather_paged_allocating(pool[1], table, length, block_size),
        )

    def v2_original():
        return v2_original_attention(
            query, pool[0], pool[1], table, length, block_size, case["scaling"]
        )

    def v3_paged():
        return flash_attn_with_kvcache(
            query, pool[0], pool[1], cache_seqlens=lengths,
            block_table=table, causal=True,
        )

    def v3_gather_contiguous():
        k_contig, v_contig = gather_only()
        return flash_attn_with_kvcache(
            query, k_contig, v_contig, cache_seqlens=lengths, causal=True,
        )

    return {
        "gather_only": gather_only,
        "v2_original": v2_original,
        "v3_paged": v3_paged,
        "v3_gather_contiguous": v3_gather_contiguous,
    }


def _correctness(functions, case):
    import torch
    import torch.nn.functional as F

    reference = F.scaled_dot_product_attention(
        case["query"].transpose(1, 2),
        case["gathered_k"].transpose(1, 2),
        case["gathered_v"].transpose(1, 2),
        is_causal=False,
        scale=case["scaling"],
        enable_gqa=True,
    ).transpose(1, 2)
    result = {}
    for name in ("v2_original", "v3_paged", "v3_gather_contiguous"):
        output = functions[name]()
        torch.cuda.synchronize()
        error = (output.float() - reference.float()).abs()
        result[name] = {
            "max_abs": float(error.max().item()),
            "mean_abs": float(error.mean().item()),
            "ok": bool(torch.allclose(output, reference, atol=6e-2, rtol=3e-2)),
        }
        if not result[name]["ok"]:
            raise RuntimeError(f"correctness check failed for {name}: {result[name]}")
    return result


def _run_case(args, batch, length, qo_heads, kv_heads, head_dim, dtype, device, seed):
    import torch

    case = _build_case(batch, length, qo_heads, kv_heads, head_dim, args.block_size, dtype, device, seed)
    functions = _make_functions(case)
    record = {
        "batch": batch,
        "context_len": length,
        "num_qo_heads": qo_heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "correctness": _correctness(functions, case),
        "measurements": {},
    }
    if args.mode in ("raw", "kv", "all"):
        measured = _measure_many(
            {name: functions[name] for name in ("gather_only", "v2_original", "v3_paged", "v3_gather_contiguous")},
            args.warmup,
            args.repeats,
        )
        record["measurements"].update(measured)
    if args.mode in ("graph", "all"):
        try:
            record["measurements"]["v3_graph"] = _graph_samples(
                functions["v3_paged"], args.warmup, args.repeats
            )
        except Exception as exc:
            record["measurements"]["v3_graph"] = {"skipped": f"{type(exc).__name__}: {exc}"}
    del case
    torch.cuda.empty_cache()
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("raw", "kv", "graph", "all"), default="all")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--lengths", nargs="+", type=int, default=[256, 1024, 2048, 4096])
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--q-heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path(".tmp/attention-ablation.json"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.dry_run:
        print(json.dumps({"mode": args.mode, "batches": args.batches, "lengths": args.lengths}, ensure_ascii=False))
        return

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; use --dry-run for local CLI validation")
    device = args.device
    dtype = getattr(torch, args.dtype)
    qo_heads, kv_heads, head_dim, model_name = _read_model_config(args.model, args)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    metadata = {
        "record_kind": "attention_kv_ablation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "commit": _git_commit(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(torch.cuda.current_device()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "mode": args.mode,
        "dtype": args.dtype,
        "model": str(args.model) if args.model else None,
        "model_name": model_name,
        "num_qo_heads": qo_heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "block_size": args.block_size,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "seed": args.seed,
        "kv_write_scope": "excluded equally from all attention-path timings",
        "attribution_note": "paged vs contiguous includes the FlashAttention path difference; gather_only isolates page reordering",
    }
    records = []
    for batch in args.batches:
        for length in args.lengths:
            print(f"running batch={batch} context={length}", flush=True)
            records.append(_run_case(args, batch, length, qo_heads, kv_heads, head_dim, dtype, device, args.seed + batch + length))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"metadata": metadata, "cases": records}, indent=2), encoding="utf-8")
    print(f"Results: {args.out}")


if __name__ == "__main__":
    main()
