from argparse import Namespace
from pathlib import Path

import yaml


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
