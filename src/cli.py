import time
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

_WARMUP_ITERS = 3


def add_quantization_args(parser) -> None:
    parser.add_argument("--quantization", choices=("none", "fp8", "nvfp4", "gptq"))
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8"))
    parser.add_argument("--fp8-backend", choices=("auto", "reference"))


def load_config(path: Path, defaults: dict) -> dict:
    if path.is_file():
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}
    return {k: cfg.get(k, v) for k, v in defaults.items()}


def merge_cli(cfg: dict, args: Namespace, keys: tuple[str, ...]) -> None:
    for key in keys:
        if (v := getattr(args, key, None)) is not None:
            cfg[key] = v


def handle_hub_cli(args: Namespace) -> bool:
    if not args.list and not args.download:
        return False

    from .model_hub import DEFAULT_CACHE_DIR, MODELS, download_model

    if args.list:
        print(f"Cache  {DEFAULT_CACHE_DIR}")
        for name, repo in MODELS.items():
            print(f"{name}  {repo}")
    else:
        names = [args.model] if args.model else MODELS
        for name in names:
            print(download_model(name))
    return True


def cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def dummy_token_ids(n: int, salt: int = 0, *, vocab_size: int = 100100) -> list[int]:
    n = max(1, n)
    return [(i * 7919 + 10007 + salt * 97) % vocab_size for i in range(n)]


def drain_engine(has_unfinished: Callable[[], bool], step: Callable[[], Any]) -> None:
    while has_unfinished():
        step()


def warmup_engine(
    prompt_lens: list[int],
    *,
    add_request: Callable[[list[int], Any], Any],
    drain: Callable[[], None],
    sync: Callable[[], None],
    sampling_params: Any,
    iters: int = _WARMUP_ITERS,
    vocab_size: int = 100100,
) -> float:
    sync()
    t0 = time.perf_counter()
    for it in range(iters):
        for n in prompt_lens:
            add_request(dummy_token_ids(n, salt=it * 31 + n, vocab_size=vocab_size), sampling_params)
        drain()
    sync()
    return time.perf_counter() - t0


def print_bench_report(
    ttft_s: float | None,
    n: int,
    e2e_s: float,
    *,
    decode_s: float | None = None,
    warmup_s: float | None = None,
    first_step_tokens: int = 1,
) -> None:
    print()
    if warmup_s is not None:
        print(f"Warmup: {warmup_s:.2f}s  (request warmup, excluded)")
    if ttft_s is not None:
        print(f"TTFT:   {ttft_s * 1000:.1f} ms  (first generated token)")
    n_dec = max(0, n - first_step_tokens)
    if decode_s is not None and decode_s > 0 and n_dec > 0:
        print(f"Decode: {n_dec} tokens in {decode_s:.3f}s ({n_dec / decode_s:.1f} tok/s)")
    elif n_dec == 0:
        print("Decode: (no tokens after the first; raise max_new_tokens)")
    if e2e_s > 0:
        print(f"E2E:    {n} tokens in {e2e_s:.3f}s ({n / e2e_s:.1f} tok/s)")
