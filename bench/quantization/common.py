"""Workloads and environment metadata for quantization benchmarks."""

import hashlib
import importlib.metadata
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "bench/out/quantization"
CASES = {
    "decode1": (1, 128, 128),
    "decode8": (8, 128, 128),
    "decode32": (32, 128, 128),
    "prefill8": (8, 2048, 16),
    "long8": (8, 2048, 128),
    "mixed8": (8, 128, 128),
    "prompt2048": (1, 2048, 16),
}


def add_engine_argument(parser):
    parser.add_argument(
        "--engine",
        type=lambda name: "local" if name == "v6" else name,
        choices=("local", "vllm"),
        default="local",
        help="Run vllm_re (local) or the official vLLM engine",
    )


def ids(length, row):
    return [100 + (i * 7919 + row * 97 + 10007) % 150000 for i in range(length)]


def model_bytes(model):
    tensors = {id(t): t for t in (*model.parameters(), *model.buffers())}
    return sum(t.numel() * t.element_size() for t in tensors.values())


def source_hash(source=HERE):
    digest = hashlib.sha256()
    for path in sorted((source / "src").rglob("*.py")):
        digest.update(str(path.relative_to(source)).encode() + path.read_bytes())
    return digest.hexdigest()


def benchmark_hash():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(str(path.relative_to(HERE)).encode() + path.read_bytes())
    return digest.hexdigest()


def peak_rss_bytes():
    if sys.platform == "win32":
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def checkpoint_identity(model):
    """Hash every weight and config/tokenizer file after measured work finishes."""
    model = Path(model)
    weights = hashlib.sha256()
    metadata = hashlib.sha256()
    count, size = 0, 0
    for path in sorted(model.rglob("*")):
        if not path.is_file():
            continue
        is_weight = path.suffix in (".safetensors", ".bin", ".pt", ".pth", ".gguf")
        is_config = path.suffix in (".json", ".model", ".txt", ".tiktoken", ".jinja")
        if not (is_weight or is_config):
            continue
        digest = weights if is_weight else metadata
        digest.update(str(path.relative_to(model)).encode() + b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if is_weight:
            count += 1
            size += path.stat().st_size
    return {
        "weights_sha256": weights.hexdigest(),
        "config_tokenizer_sha256": metadata.hexdigest(),
        "weight_files": count,
        "weight_bytes": size,
    }


def environment():
    packages = {}
    for name in ("torch", "transformers", "vllm", "flashinfer-python", "tilelang", "triton"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {
        "python": sys.version,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "packages": packages,
    }


def timed_graph(fn, repeats=30, unroll=16):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(unroll):
            output = fn()
    graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    del output
    return start.elapsed_time(end) / (repeats * unroll)
