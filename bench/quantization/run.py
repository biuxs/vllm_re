"""Benchmark and evaluate quantized Qwen3 models."""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

COMMANDS = {
    "eval": "evaluation",
    "profile": "profiling",
    "kernels": "kernels",
    "cache": "cache",
    "compare": "compare",
    "loading": "loading",
    "report-quality": "report_quality",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=COMMANDS)
    args = parser.parse_args(sys.argv[1:2])
    remaining = sys.argv[2:]
    sys.argv = [f"{parser.prog} {args.experiment}", *remaining]
    importlib.import_module(f"bench.quantization.{COMMANDS[args.experiment]}").main()


if __name__ == "__main__":
    main()
