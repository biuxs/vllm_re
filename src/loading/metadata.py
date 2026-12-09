import json
from pathlib import Path

MANIFEST = "quantization.json"
FORMAT = "vllm_re"


def read_manifest(directory):
    path = Path(directory) / MANIFEST
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("version") not in (1, 2, 3):
        raise ValueError("Unsupported native v6 checkpoint format/version")
    if manifest.get("scheme") not in ("fp8", "nvfp4", "gptq"):
        raise ValueError("Unsupported native checkpoint quantization")
    if manifest["version"] >= 2 and manifest.get("activation_dtype") != "bfloat16":
        raise ValueError("Native checkpoints require BF16 activations")
    modules = manifest.get("modules")
    if not isinstance(modules, list) or not all(isinstance(name, str) for name in modules):
        raise ValueError("Checkpoint modules must be a list of names")
    if len(modules) != len(set(modules)):
        raise ValueError("Checkpoint module names must be unique")
    return manifest


def resolve_quantization(directory, hf_config, requested):
    manifest = read_manifest(directory)
    external = getattr(hf_config, "quantization_config", None) or {}
    scheme = manifest["scheme"] if manifest else external.get("quant_method")
    if manifest is None and external and scheme != "gptq":
        raise ValueError(f"Unsupported external quantized checkpoint: {scheme!r}")
    if scheme and requested is not None and requested != scheme:
        raise ValueError(f"Checkpoint uses {scheme}; requested {requested}")
    result = requested if requested is not None else scheme or "none"
    if result not in ("none", "fp8", "nvfp4", "gptq"):
        raise ValueError("quantization must be none, fp8, nvfp4 or gptq")
    return result
