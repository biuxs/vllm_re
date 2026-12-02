"""Time model construction, checkpoint loading and transfer to the GPU."""

import argparse
import gc
import resource
import statistics
import time
from pathlib import Path

import torch

from common import ROOT, Report, positive, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--repeats", type=positive, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "bench/out/loading.json")
    args = parser.parse_args()
    from src import EngineConfig
    from src.compute.worker import Worker

    setup()
    config = EngineConfig(model=str(args.model), dtype=args.dtype)
    worker = Worker(config, rank=0, tp_rank=0, pp_rank=0)
    report = Report(args)
    report.data["method"] = (
        "Model construction, checkpoint mapping and device transfer; "
        "tokenizer, process-group setup, KV, compile and Graph capture excluded. Repeats reuse the process and "
        "may read files from the OS page cache. RSS is the process lifetime high-water mark."
    )
    try:
        worker.init_environment()
        for _ in range(args.repeats):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            model = worker._load_model()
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
            del model
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        worker.destroy_environment()


if __name__ == "__main__":
    main()
