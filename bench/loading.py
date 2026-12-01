"""Time model construction, checkpoint loading and transfer to the GPU."""

import argparse
import gc
import resource
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig

from common import ROOT, Report, positive, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--repeats", type=positive, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "bench/out/loading.json")
    args = parser.parse_args()
    from src.compute.executor import ModelExecutor

    setup()
    hf = AutoConfig.from_pretrained(args.model, local_files_only=True)
    report = Report(args)
    report.data["method"] = (
        "Model construction, checkpoint mapping and device transfer; "
        "tokenizer, KV, compile and Graph capture excluded. Repeats reuse the process and "
        "may read files from the OS page cache. RSS is the process lifetime high-water mark."
    )
    for _ in range(args.repeats):
        torch.cuda.reset_peak_memory_stats()
        executor = ModelExecutor.__new__(ModelExecutor)
        executor.config = SimpleNamespace(model=str(args.model), hf_config=hf)
        executor.device = torch.device("cuda")
        executor.dtype = getattr(torch, args.dtype)
        torch.cuda.synchronize()
        start = time.perf_counter()
        model = executor._load_model()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        report.data["cases"].append(
            dict(
                elapsed_ms=elapsed,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
            )
        )
        report.data["median_ms"] = statistics.median(c["elapsed_ms"] for c in report.data["cases"])
        report.save()
        print(f"Load: {elapsed:.2f} ms", flush=True)
        del model, executor
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
