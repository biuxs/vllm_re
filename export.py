import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import EngineConfig
from src.model_hub import resolve_model_path


def main():
    parser = argparse.ArgumentParser(description="Export a quantized Qwen3 checkpoint")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--quantization", choices=("fp8", "nvfp4", "gptq"), default="fp8")
    parser.add_argument("--context-len", type=int, default=1024)
    parser.add_argument("--device", default="cuda:0", help="CPU is available for FP8 export")
    parser.add_argument(
        "--lm-head",
        action="store_true",
        help="Also pack the output projection; keep BF16 embedding",
    )
    parser.add_argument("--calibration", type=Path, help="JSONL text records for GPTQ")
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument(
        "--mse",
        action="store_true",
        help="Search GPTQ clipping scales using calibration input energy",
    )
    parser.add_argument(
        "--exclude",
        nargs="+",
        default=[],
        choices=("qkv_proj", "o_proj", "gate_up_proj", "down_proj", "lm_head"),
        help="FP8/NVFP4 projection names kept in BF16, e.g. down_proj",
    )
    args = parser.parse_args()
    if min(args.context_len, args.samples, args.max_seq_length) <= 0:
        parser.error("Context length, sample count and sample length must be positive")
    import torch
    from src.distributed.parallel_state import single_rank

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("--out must be new or empty")
    if args.quantization == "gptq" and (args.calibration is None or args.lm_head or args.exclude):
        parser.error("GPTQ requires --calibration and quantizes the four transformer projections")
    model = resolve_model_path(args.model)
    config = EngineConfig(
        model=str(model),
        quantization="none",
        context_len=args.context_len,
        device=args.device,
    )
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    elif device.type != "cpu" or args.quantization != "fp8":
        parser.error("This scheme requires a CUDA device")
    config.quantization = args.quantization
    destination = args.out.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".quantization-", dir=destination.parent) as staging:
        args.out = Path(staging) / "checkpoint"
        with single_rank():
            report = export_checkpoint(args, config, device)
        if destination.is_dir():
            destination.rmdir()  # Refuse to replace a directory filled during export.
        args.out.rename(destination)
    print(json.dumps(report, indent=2))


def export_checkpoint(args, config, device):
    import torch

    from src.loading import load_model
    from src.offline.save import save_checkpoint

    if args.quantization == "gptq":
        from src.offline.calibration import calibrate
        from src.offline.checkpoint import GPTQWriter
        from src.quantization.gptq import GPTQLinear
        from src.quantization.storage import conversion_report, storage_bytes

        config.quantization = "none"
        model, _ = load_model(config, device, torch.bfloat16)
        before = storage_bytes(model)
        writer = GPTQWriter(args.out)
        calibration = calibrate(
            model,
            config,
            args.calibration,
            samples=args.samples,
            length=args.max_seq_length,
            writer=writer,
            mse=args.mse,
        )
        writer.complete(model, config)
        config.quantization = "gptq"
        replaced = [
            name.removesuffix(".quantized")
            for name, module in model.named_modules()
            if isinstance(module, GPTQLinear)
        ]
        report = conversion_report("gptq", before, model, replaced, [])
        report["calibration"] = calibration
        (args.out / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
    else:
        model, report = load_model(
            config,
            device,
            torch.bfloat16,
            quantize_lm_head=args.lm_head,
            excluded_modules=args.exclude,
        )
        save_checkpoint(model, config, args.out)
    return report


if __name__ == "__main__":
    main()
