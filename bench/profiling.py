"""Capture a separate CPU/CUDA trace for one V3 workload."""

import argparse
from pathlib import Path

import torch

from common import ROOT, Report, positive, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--workload", choices=["e2e", "decode", "mixed"], default="decode")
    parser.add_argument("--mode", choices=["eager", "graph", "compile", "zos"], default="zos")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--batch", type=positive, default=8)
    parser.add_argument("--prompt-length", type=positive, default=128)
    parser.add_argument("--output-tokens", type=positive, default=32)
    parser.add_argument("--budget", type=positive, default=512)
    parser.add_argument("--long-prompt", type=positive, default=2048)
    parser.add_argument("--arrival-after", type=positive, default=4)
    parser.add_argument("--warmup", type=positive, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "bench/out/profile.json")
    args = parser.parse_args()
    if args.workload == "decode" and args.output_tokens < 2:
        parser.error("decode requires at least two output tokens")
    if args.workload == "mixed" and args.arrival_after >= args.output_tokens:
        parser.error("--arrival-after must be less than --output-tokens")
    args.suite = args.workload
    args.no_mix = args.workload == "decode"
    from workloads import create, run_sample

    setup()
    report = Report(args)
    engine = create(args, args.batch, args.prompt_length, args.mode)
    try:
        for _ in range(args.warmup):
            run_sample(engine, args, args.batch, args.prompt_length)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            with torch.profiler.record_function("bench." + args.workload):
                run_sample(engine, args, args.batch, args.prompt_length)
        trace = args.out.with_suffix(".trace.json")
        trace.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace))
        report.data.update(
            trace=str(trace),
            timing="profiler diagnostic pass",
            operators=[
                dict(
                    name=e.key,
                    calls=e.count,
                    cpu_self_us=e.self_cpu_time_total,
                    cuda_self_us=e.self_device_time_total,
                )
                for e in prof.key_averages()
            ],
        )
        report.save()
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=20))
        print(f"Trace: {trace}")
    finally:
        engine.destroy()


if __name__ == "__main__":
    main()
