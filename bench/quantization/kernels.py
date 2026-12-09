"""Time actual Qwen3 projection shapes with synthetic, prepacked weights."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.quantization.common import OUT, benchmark_hash, source_hash, timed_graph
from src.quantization import FP8Linear, NVFP4Linear
from src.quantization.gptq import GPTQLinear


def int4_layer(weight):
    n, k = weight.shape
    groups = weight.reshape(n, k // 128, 128).float()
    scales = (groups.abs().amax(-1) / 7).clamp_min(1e-8).bfloat16()
    codes = ((groups / scales.float()[:, :, None]).round().clamp(-8, 7) + 8).reshape(n, k).int()
    shift = torch.arange(8, device=weight.device, dtype=torch.int32) * 4
    packed = (codes.t().reshape(k // 8, 8, n) << shift[None, :, None]).sum(1).int()
    return GPTQLinear(packed, scales.t().contiguous())


def reference_weight(scheme, layer, weight):
    if scheme == "fp8":
        return (layer.weight_fp8.float() * layer.weight_scale.t()).bfloat16()
    if scheme == "nvfp4":
        n, half_k = layer.weight_packed.shape
        codes = torch.stack((layer.weight_packed & 15, layer.weight_packed >> 4), dim=-1)
        values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=weight.device)
        decoded = values[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
        scales = layer.weight_scales.view(torch.float8_e4m3fn).float()
        scales = scales.reshape(-1, half_k // 32, 32, 4, 4).permute(0, 3, 2, 1, 4)
        scales = scales.reshape(-1, half_k // 8)[:n].repeat_interleave(16, dim=1)
        return (decoded.reshape(n, half_k * 2) * scales * layer.alpha).to(weight.dtype)
    groups = weight.reshape(weight.shape[0], -1, 128).float()
    scale = (groups.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-8).bfloat16().float()
    return ((groups / scale).round().clamp(-8, 7) * scale).reshape_as(weight).bfloat16()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "kernels.json")
    parser.add_argument("--models", nargs="+", choices=("0.6B", "1.7B", "4B"), default=["0.6B"])
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 8, 32, 512])
    parser.add_argument(
        "--schemes", nargs="+", choices=("fp8", "nvfp4", "gptq"), default=["fp8", "nvfp4", "gptq"]
    )
    parser.add_argument(
        "--projections", nargs="+", choices=("QKV", "O", "Gate+Up", "Down", "LM Head")
    )
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if min(args.tokens) < 1:
        parser.error("tokens must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(17)
    results = []
    shapes = {"0.6B": (1024, 3072, 16), "1.7B": (2048, 6144, 16), "4B": (2560, 9728, 32)}
    for label in args.models:
        hidden, intermediate, heads = shapes[label]
        for projection, n, k in (
            ("QKV", (heads + 16) * 128, hidden),
            ("O", hidden, heads * 128),
            ("Gate+Up", 2 * intermediate, hidden),
            ("Down", hidden, intermediate),
            ("LM Head", 151936, hidden),
        ):
            if args.projections and projection not in args.projections:
                continue
            weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
            builders = {"fp8": FP8Linear, "nvfp4": NVFP4Linear, "gptq": int4_layer}
            layers = {name: builders[name](weight) for name in args.schemes}
            checks = {}
            if args.validate:
                for scheme, layer in layers.items():
                    decoded = reference_weight(scheme, layer, weight)
                    for m in sorted(set(args.tokens) | {3}):
                        x = torch.randn(m, k, device="cuda", dtype=weight.dtype)
                        actual = layer(x).float()
                        expected = torch.nn.functional.linear(x, decoded).float()
                        relative = ((actual - expected).norm() / expected.norm()).item()
                        assert torch.isfinite(actual).all() and relative < 0.015
                        checks[f"{scheme}:{m}"] = {
                            "relative_l2": relative,
                            "max_abs": (actual - expected).abs().max().item(),
                        }
                    del decoded, actual, expected, x
            for m in args.tokens:
                x = torch.randn(m, k, device="cuda", dtype=weight.dtype)
                functions = {
                    "bf16": lambda x=x, weight=weight: torch.nn.functional.linear(x, weight),
                    **{name: lambda x=x, layer=layer: layer(x) for name, layer in layers.items()},
                }
                samples = {name: [] for name in functions}
                for turn in range(6):
                    order = list(functions) if turn % 2 == 0 else list(functions)[::-1]
                    for name in order:
                        samples[name].append(timed_graph(functions[name], repeats=20, unroll=8))
                results.append(
                    {
                        "model": label,
                        "projection": projection,
                        "m": m,
                        "n": n,
                        "k": k,
                        "milliseconds": samples,
                        "numerical_checks": checks,
                    }
                )
                print(label, projection, m, flush=True)
            del layers, weight, functions
            torch.cuda.empty_cache()
    report = {
        "scope": "Synthetic actual projection shapes; graph intervals; repeated weights may reside in L2. INT4 kernel uses RTN weights, not a GPTQ quality evaluation.",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "source_sha256": source_hash(Path(__file__).resolve().parents[2]),
        "benchmark_sha256": benchmark_hash(),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
