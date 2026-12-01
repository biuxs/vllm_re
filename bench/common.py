"""Timing, deterministic inputs and JSON reports for this version's benchmarks."""

import hashlib
import importlib.metadata
import json
import math
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def positive(value):
    import argparse

    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def token_ids(length, row, vocab):
    return [100 + (i * 7919 + row * 97 + 10007) % (vocab - 200) for i in range(length)]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    return dict(p50=statistics.median(values), p95=values[math.ceil(0.95 * len(values)) - 1])


def summarize(samples):
    return dict(
        wall_ms=distribution([s["wall_ms"] for s in samples]),
        output_token_s=distribution([s["output_token_s"] for s in samples]),
        request_s=distribution([s["request_s"] for s in samples]),
        ttft_ms=distribution([r["ttft_ms"] for s in samples for r in s["requests"]]),
        tpot_ms=distribution(
            [r["tpot_ms"] for s in samples for r in s["requests"] if r["tpot_ms"] is not None]
        ),
        e2e_ms=distribution([r["e2e_ms"] for s in samples for r in s["requests"]]),
        decode_step_ms=distribution(
            [s["decode_step_ms"] for s in samples if "decode_step_ms" in s]
        ),
        decode_output_token_s=distribution(
            [s["decode_output_token_s"] for s in samples if "decode_output_token_s" in s]
        ),
        output_stable=len({s["output_sha256"] for s in samples}) == 1,
    )


class Report:
    def __init__(self, args):
        import torch

        self.path = args.out
        self.data = dict(
            schema_version=1,
            version=ROOT.name,
            created_at=datetime.now(UTC).isoformat(),
            command=sys.argv,
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            environment=dict(
                python=sys.version.split()[0],
                torch=torch.__version__,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),
            ),
            packages={},
            source_sha256={
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for folder in ("src", "bench")
                for p in sorted((ROOT / folder).rglob("*.py"))
            },
            cases=[],
        )
        for name in ("transformers", "flash-attn", "flashinfer-python", "triton"):
            try:
                self.data["packages"][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n")

    def add(self, case, samples):
        row = dict(case=case, summary=summarize(samples), samples=samples)
        groups = {r.get("group") for s in samples for r in s["requests"]} - {None}
        if groups:
            row["groups"] = {
                group: {
                    metric: distribution(
                        [
                            r[metric]
                            for s in samples
                            for r in s["requests"]
                            if r.get("group") == group and r[metric] is not None
                        ]
                    )
                    for metric in ("ttft_ms", "tpot_ms", "e2e_ms")
                }
                for group in sorted(groups)
            }
        self.data["cases"].append(row)
        self.save()
        print(json.dumps(dict(case=case, **row["summary"]), ensure_ascii=False), flush=True)


def setup():
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.cuda.set_device(0)


def finish_sample(start, requests, output, *, end=None, **extra):
    import torch

    if end is None:
        torch.cuda.synchronize()
        end = time.perf_counter()
    wall = end - start
    count = sum(r["output_tokens"] for r in requests)
    return dict(
        wall_ms=wall * 1000,
        output_tokens=count,
        output_token_s=count / wall,
        request_s=len(requests) / wall,
        requests=requests,
        output_sha256=digest(output),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        **extra,
    )


def request_metrics(first, last, start, count, first_count=1, **extra):
    return dict(
        ttft_ms=(first - start) * 1000,
        e2e_ms=(last - start) * 1000,
        tpot_ms=(last - first) * 1000 / (count - first_count) if count > first_count else None,
        output_tokens=count,
        **extra,
    )
