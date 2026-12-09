"""Measure checkpoint loading and one-time quantization before engine startup."""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from bench.quantization.common import (
    OUT,
    benchmark_hash,
    checkpoint_identity,
    model_bytes,
    peak_rss_bytes,
    source_hash,
)
from src.config import EngineConfig
from src.distributed.parallel_state import single_rank
from src.loading import load_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--scheme", choices=("none", "fp8", "nvfp4", "gptq"))
    parser.add_argument("--context-len", type=int, default=4096)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fp8-backend", choices=("auto", "reference"), default="auto")
    parser.add_argument("--out", type=Path, default=OUT / "loading.json")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("trials must be positive")
    torch.set_num_threads(2)
    config = EngineConfig(
        model=args.model,
        quantization=args.scheme,
        dtype="bfloat16",
        context_len=args.context_len,
        device=args.device,
        fp8_backend=args.fp8_backend,
    )
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
    # Initialize CUDA before measuring disk reads, layout preparation and encoding.
    torch.empty(1, device=device)
    rows = []
    for _ in range(args.trials):
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with single_rank():
            model, conversion = load_model(config, device, torch.bfloat16)
        if cuda:
            torch.cuda.synchronize(device)
        row = {
            "seconds": time.perf_counter() - start,
            "model_bytes": model_bytes(model),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
            "process_peak_rss_bytes": peak_rss_bytes(),
        }
        rows.append(row)
        print(config.quantization, row, flush=True)
        del model
    report = {
        "scope": "Model loading only. OS page cache and JIT cache retained between trials. RSS is the process lifetime high-water mark.",
        "config": vars(args) | {"resolved_scheme": config.quantization},
        "loading": conversion["loading"],
        "execution": conversion["execution"],
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "source_sha256": source_hash(),
        "benchmark_sha256": benchmark_hash(),
        "checkpoint": checkpoint_identity(args.model),
        "trials": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
