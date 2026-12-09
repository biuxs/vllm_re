"""Compare quantization on V6 and vLLM with fixed requests and resource budgets."""

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch._inductor.config as inductor_config

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.quantization.backends import Local, Official
from bench.quantization.common import (
    CASES,
    OUT,
    benchmark_hash,
    checkpoint_identity,
    environment,
    ids,
    source_hash,
)


def p95(values):
    return (
        statistics.quantiles(values, n=100, method="inclusive")[94]
        if len(values) > 1
        else values[0]
    )


def trial(adapter, name):
    batch, prompt, count = CASES[name]
    prompts = [ids(prompt, row) for row in range(batch)]
    arrivals = [ids(2048, row + 92) for row in range(batch, 2 * batch)] if name == "mixed8" else []
    adapter.reset()
    first, last, seen = {}, {}, {}
    max_gap = 0.0
    injected_at = None
    torch.cuda.synchronize()
    start = time.perf_counter()
    for row, tokens in enumerate(prompts):
        adapter.add(row, tokens, count)
    while adapter.pending():
        outputs = adapter.step()
        now = time.perf_counter() - start
        for row, tokens in outputs.items():
            if len(tokens) > seen.get(row, 0):
                first.setdefault(row, now)
                if row < batch and row in last:
                    max_gap = max(max_gap, now - last[row])
                last[row], seen[row] = now, len(tokens)
        if arrivals and injected_at is None and all(seen.get(i, 0) >= 4 for i in range(batch)):
            injected_at = time.perf_counter() - start
            for row, tokens in enumerate(arrivals, batch):
                adapter.add(row, tokens, 64)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    expected = {row: count for row in range(batch)}
    if arrivals:
        expected.update({row: 64 for row in range(batch, 2 * batch)})
    if seen != expected:
        raise RuntimeError(f"Output token counts differ: expected {expected}, got {seen}")
    first_ms = [first[i] * 1000 for i in range(batch)]
    tpot_ms = [(last[i] - first[i]) * 1000 / (count - 1) for i in range(batch)]
    ordered = [outputs[row] for row in range(len(outputs))]
    return {
        "seconds": seconds,
        "output_tokens": sum(seen.values()),
        "tokens_per_second": sum(seen.values()) / seconds,
        "first_ms": statistics.median(first_ms),
        "first_p95_ms": p95(first_ms),
        "tpot_ms": statistics.median(tpot_ms),
        "tpot_p95_ms": p95(tpot_ms),
        "output_digest": hashlib.sha256(json.dumps(ordered).encode()).hexdigest(),
        "decode_update_max_ms": max_gap * 1000,
        "injected_first_ms": statistics.median(
            (first[i] - injected_at) * 1000 for i in range(batch, 2 * batch)
        )
        if injected_at is not None
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("v6", "vllm"), default="v6")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scheme", choices=("none", "fp8", "nvfp4", "gptq"))
    parser.add_argument("--fp8-backend", choices=("auto", "reference"), default="auto")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8"), default="auto")
    parser.add_argument("--mode", choices=("eager", "graph", "compile", "zos"), default="zos")
    parser.add_argument("--attention-backend", choices=("auto", "TRITON_ATTN"), default="auto")
    parser.add_argument("--context-len", type=int, default=4096)
    parser.add_argument("--max-seqs", type=int, default=32)
    parser.add_argument("--token-budget", type=int, default=512)
    parser.add_argument("--pages", type=int, default=128, help="Usable KV pages of 256 tokens")
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=tuple(CASES),
        default=[name for name in CASES if name != "prompt2048"],
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--out", type=Path, default=OUT / "compare.json")
    args = parser.parse_args()
    args.model = args.model.expanduser().resolve()
    if (
        min(args.context_len, args.max_seqs, args.token_budget, args.pages, args.trials) < 1
        or args.warmup < 0
    ):
        parser.error("budgets and trial count must be positive; warmup must be nonnegative")
    needed = max(CASES[name][1] + CASES[name][2] for name in args.cases)
    if "mixed8" in args.cases:
        needed = max(needed, 2048 + 64)
    if needed > args.context_len:
        parser.error(f"selected requests need --context-len at least {needed}")
    torch.set_num_threads(2)
    torch.manual_seed(17)
    inductor_config.compile_threads = 2
    started = time.perf_counter()
    adapter = (Local if args.engine == "v6" else Official)(args)
    report = {
        "engine": args.engine,
        "model": str(args.model),
        "scheme": adapter.scheme,
        "mode": args.mode,
        "kv_cache_dtype": args.kv_cache_dtype,
        "pages": args.pages,
        "max_seqs": args.max_seqs,
        "token_budget": args.token_budget,
        "context_len": args.context_len,
        "warmup": args.warmup,
        "trials": args.trials,
        "init_seconds": time.perf_counter() - started,
        "options": adapter.options,
        "source_sha256": source_hash(),
        "benchmark_sha256": benchmark_hash(),
        "environment": environment(),
        "timing": "Enqueue and generation included; initialization, token construction, detokenization and memory RPC excluded",
        "cases": {},
    }
    try:
        report["initial_memory"] = adapter.stats()
        for name in args.cases:
            for _ in range(args.warmup):
                trial(adapter, name)
            adapter.reset_peak()
            samples = [trial(adapter, name) for _ in range(args.trials)]
            report["cases"][name] = {"trials": samples, "memory": adapter.stats()}
            print(
                name,
                round(statistics.median(s["tokens_per_second"] for s in samples), 2),
                flush=True,
            )
    finally:
        adapter.close()
    report["checkpoint"] = checkpoint_identity(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
