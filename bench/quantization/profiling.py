"""Profile steady prefill and decode using the actual V6 execution path."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch._inductor.config as inductor_config

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.quantization.backends import Local, Official
from bench.quantization.common import (
    OUT,
    benchmark_hash,
    checkpoint_identity,
    environment,
    ids,
    source_hash,
)


def submit(adapter, batch, prompt, output):
    adapter.reset()
    for row in range(batch):
        adapter.add(row, ids(prompt, row), output)


def first_tokens(adapter):
    while not all(adapter.step().values()):
        pass


def finish(adapter):
    while adapter.pending():
        adapter.step()


def summarize(profile):
    kernels = defaultdict(lambda: {"calls": 0, "gpu_ms": 0.0})
    for event in profile.events():
        if event.device_type == torch.autograd.DeviceType.CUDA and not event.is_user_annotation:
            row = kernels[event.name]
            row["calls"] += 1
            row["gpu_ms"] += event.self_device_time_total / 1000
    total = sum(row["gpu_ms"] for row in kernels.values())
    return {
        "gpu_kernel_ms": total,
        "kernels": [
            {"name": name, **row, "percent": row["gpu_ms"] / total * 100}
            for name, row in sorted(kernels.items(), key=lambda item: -item[1]["gpu_ms"])
        ],
    }


def start_worker_profile(worker):
    worker._vllm_re_worker_profile = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    )
    worker._vllm_re_worker_profile.__enter__()


def stop_worker_profile(worker, trace):
    torch.cuda.synchronize()
    profile = worker._vllm_re_worker_profile
    profile.__exit__(None, None, None)
    result = summarize(profile)
    if trace:
        profile.export_chrome_trace(trace)
    del worker._vllm_re_worker_profile
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("v6", "vllm"), default="v6")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scheme", choices=("none", "fp8", "nvfp4", "gptq"))
    parser.add_argument("--fp8-backend", choices=("auto", "reference"), default="auto")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8"), default="auto")
    parser.add_argument(
        "--phases", nargs="+", choices=("prefill", "decode"), default=["prefill", "decode"]
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--prompt-tokens", type=int, default=2048)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--context-len", type=int, default=4096)
    parser.add_argument("--max-seqs", type=int, default=32)
    parser.add_argument("--token-budget", type=int, default=512)
    parser.add_argument("--pages", type=int, default=128)
    parser.add_argument("--mode", choices=("eager", "graph", "compile", "zos"), default="zos")
    parser.add_argument("--attention-backend", choices=("auto", "TRITON_ATTN"), default="auto")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT / "profile.json")
    args = parser.parse_args()
    args.model = args.model.expanduser().resolve()
    if (
        min(
            args.batch,
            args.prompt_tokens,
            args.decode_steps,
            args.context_len,
            args.max_seqs,
            args.token_budget,
            args.pages,
        )
        < 1
    ):
        parser.error("workload and resource budgets must be positive")
    if args.prompt_tokens + args.decode_steps + 1 > args.context_len:
        parser.error("prompt and output must fit context-len")
    torch.set_num_threads(2)
    torch.manual_seed(17)
    inductor_config.compile_threads = 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    adapter = Local(args) if args.engine == "v6" else Official(args)
    result = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "source_sha256": source_hash(),
        "benchmark_sha256": benchmark_hash(),
        "environment": environment(),
        "scheme": adapter.scheme,
        "options": adapter.options,
        "scope": "warm model; prefill until all first tokens; decode after all first tokens; GPU kernel sums exclude idle time",
        "phases": {},
    }
    try:
        for _ in range(2):
            submit(adapter, args.batch, args.prompt_tokens, args.decode_steps + 1)
            finish(adapter)
        for phase in args.phases:
            submit(adapter, args.batch, args.prompt_tokens, args.decode_steps + 1)
            if phase == "decode":
                first_tokens(adapter)
            adapter.reset_peak()
            trace = str(args.out.with_suffix(f".{phase}.trace.json")) if args.trace else None
            if args.engine == "v6":
                profile = torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=True,
                )
                profile.__enter__()
            else:
                adapter.llm.collective_rpc(start_worker_profile)
            try:
                if phase == "prefill":
                    first_tokens(adapter)
                else:
                    finish(adapter)
                torch.cuda.synchronize()
            finally:
                if args.engine == "v6":
                    profile.__exit__(None, None, None)
            if args.engine == "v6":
                result["phases"][phase] = summarize(profile)
                if trace:
                    profile.export_chrome_trace(trace)
            else:
                result["phases"][phase] = adapter.llm.collective_rpc(
                    stop_worker_profile, args=(trace,)
                )[0]
            result["phases"][phase]["memory"] = adapter.stats()
            finish(adapter)
        for phase, row in result["phases"].items():
            print(phase, round(row["gpu_kernel_ms"], 2), row["kernels"][:3], flush=True)
    finally:
        adapter.close()
    result["checkpoint"] = checkpoint_identity(args.model)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
