"""Run one focused benchmark suite and save its measurements."""

import argparse
from pathlib import Path

from common import ROOT, positive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=["e2e", "decode", "mixed", "kernels", "loading", "reference", "compare", "profile", "quantization"],
    )
    # Specialist tools keep their own focused argument sets.
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in [
        "kernels",
        "loading",
        "reference",
        "compare",
        "profile",
        "quantization",
    ]:
        import importlib

        suite = sys.argv.pop(1)
        entry = {"profile": "profiling", "quantization": "bench.quantization.run"}.get(suite, suite)
        module = importlib.import_module(entry)
        module.main()
        return
    parser.add_argument("--model", type=Path, required=True, help="local Qwen3 checkpoint")
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--prompt-lengths", type=positive, nargs="+", default=[128, 512])
    parser.add_argument("--output-tokens", type=positive, default=32)
    parser.add_argument("--warmup", type=positive, default=2)
    parser.add_argument("--repeats", type=positive, default=5)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batches", type=positive, nargs="+", default=[1, 8])
    parser.add_argument("--budget", type=positive, default=512)
    parser.add_argument("--long-prompt", type=positive, default=2048)
    parser.add_argument("--arrival-after", type=positive, default=4)
    parser.add_argument("--no-mix", action="store_true")
    parser.add_argument(
        "--modes",
        choices=["eager", "graph", "compile", "zos"],
        nargs="+",
        default=["eager", "graph", "compile", "zos"],
    )
    args = parser.parse_args()
    args.model = args.model.expanduser().resolve()
    args.out = args.out or ROOT / "bench/out" / (args.suite + ".json")
    if args.suite == "mixed" and args.arrival_after >= args.output_tokens:
        parser.error("--arrival-after must be less than --output-tokens")
    if args.suite == "decode" and args.output_tokens < 2:
        parser.error("decode requires at least two output tokens")

    if args.suite == "decode" and args.budget < max(args.batches):
        parser.error("decode requires --budget >= the largest batch")

    from workloads import run

    run(args)
    print(f"Results: {args.out}")


if __name__ == "__main__":
    main()
