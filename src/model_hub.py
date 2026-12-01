from pathlib import Path

DEFAULT_CACHE_DIR = Path.home() / "huggingface"
MODELS = {
    "Qwen3-0.6B": "Qwen/Qwen3-0.6B",
    "Qwen3-1.7B": "Qwen/Qwen3-1.7B",
    "Qwen3-4B": "Qwen/Qwen3-4B",
}


def resolve_model_path(model: str | Path) -> Path:
    model = str(model)
    path = Path(model).expanduser()
    if path.is_dir() or model not in MODELS:
        return path
    return DEFAULT_CACHE_DIR / model


def download_model(model: str) -> Path:
    from huggingface_hub import snapshot_download

    target = resolve_model_path(model)
    snapshot_download(MODELS[model], local_dir=target)
    return target
