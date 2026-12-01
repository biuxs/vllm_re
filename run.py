import argparse
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src import Engine

HERE = Path(__file__).resolve().parent

from src.cli import handle_hub_cli, load_config, merge_cli

from src import EngineConfig, SamplingParams
from src.model_hub import resolve_model_path

DEFAULTS = {
    "model": "Qwen3-0.6B",
    "prompt": "Hello, my name is",
    "max_new_tokens": 200,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 20,
    "enforce_eager": True,
    "torch_compile": False,
    "enable_zos": False,
    "compile_mode": "reduce-overhead",
    "compile_dynamic": True,
    "dtype": "auto",
    "context_len": 4096,
    "max_num_seqs": 256,
    "max_num_batched_tokens": 8192,
    "mix_prefill_decode": True,
    "kvcache_block_size": 256,
    "prefix_backend": "hash",
    "gpu_memory_utilization": 0.9,
    "num_kvcache_blocks": 0,
}


def _make_engine(cfg: dict) -> "Engine":
    from src import Engine

    options = cfg.copy()
    for key in ("prompt", "max_new_tokens", "temperature", "top_p", "top_k"):
        options.pop(key)
    options["model"] = str(resolve_model_path(options["model"]))
    print(f"Loading {options['model']} ...")
    return Engine(EngineConfig(**options))

def generate(cfg: dict, batch: bool) -> None:
    engine = _make_engine(cfg)
    try:
        if batch:
            prompts = [
                "Hello, my name is",
                "Once upon a time",
                "The capital of France is",
                "In machine learning,",
            ]
            sampling = SamplingParams(
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                top_k=cfg["top_k"],
                max_tokens=cfg["max_new_tokens"],
            )
            for prompt, text in zip(prompts, engine.generate_batch(prompts, sampling)):
                print(f"\n>>> {prompt}\n{text}")
        else:
            print(cfg["prompt"], end="", flush=True)
            for text in engine.generate(
                cfg["prompt"],
                max_new_tokens=cfg["max_new_tokens"],
                temperature=cfg["temperature"],
                top_p=cfg["top_p"],
                top_k=cfg["top_k"],
            ):
                print(text, end="", flush=True)
            print()
    finally:
        engine.destroy()


def main() -> None:
    p = argparse.ArgumentParser(
        description="vllm-v3 FlashAttention + CUDA Graph + Continuous Batching"
    )
    p.add_argument("--config", default=None, help="YAML 配置文件路径")
    p.add_argument("--model", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    cg_group = p.add_mutually_exclusive_group()
    cg_group.add_argument("--cg", action="store_true", help="启用 Decode CUDA Graph")
    cg_group.add_argument(
        "--eager", action="store_true", help="强制 eager 模式（关闭 Decode CUDA Graph）"
    )
    compile_group = p.add_mutually_exclusive_group()
    compile_group.add_argument("--compile", action="store_true", help="启用 prefill torch.compile")
    compile_group.add_argument(
        "--no-compile", action="store_true", help="关闭 prefill torch.compile"
    )
    p.add_argument(
        "--compile-mode", choices=("default", "reduce-overhead", "max-autotune"), default=None
    )
    p.add_argument("--compile-dynamic", action="store_true", help="使用动态形状编译 prefill")
    p.add_argument(
        "--no-compile-dynamic",
        action="store_true",
        help="固定形状重放（仅离线固定长度；新长度会重编译）",
    )
    p.add_argument("--prefix-backend", choices=("none", "hash"), default=None)
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--batch", action="store_true", help="运行批量推理演示")
    p.add_argument("--zos", action="store_true", help="提前一步提交 decode，重叠 CPU 后处理")
    p.add_argument(
        "--download", action="store_true", help="下载 --model 指定模型，默认下载列表中全部模型"
    )
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    if handle_hub_cli(args):
        return

    config_path = Path(args.config) if args.config else HERE / "config.yaml"
    cfg = load_config(config_path, DEFAULTS)
    merge_cli(
        cfg,
        args,
        (
            "model",
            "prompt",
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "prefix_backend",
            "max_num_seqs",
        ),
    )
    if args.cg:
        cfg["enforce_eager"] = False
    if args.zos:
        cfg["enable_zos"] = True
    if args.eager:
        cfg["enforce_eager"] = True
    if args.compile:
        cfg["torch_compile"] = True
    if args.no_compile:
        cfg["torch_compile"] = False
    if args.compile_mode:
        cfg["compile_mode"] = args.compile_mode
    if args.compile_dynamic:
        cfg["compile_dynamic"] = True
    if args.no_compile_dynamic:
        cfg["compile_dynamic"] = False

    generate(cfg, args.batch)


if __name__ == "__main__":
    main()
