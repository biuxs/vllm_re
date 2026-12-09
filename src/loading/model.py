import copy

import torch
from torch import nn

from ..compute.layers.linear import LocalLinear
from ..compute.layers.vocab_parallel import ParallelLMHead, VocabParallelEmbedding
from ..compute.models.loader import init_context
from ..compute.models.qwen3 import Qwen3ForCausalLM
from ..distributed import get_pp_group, get_tp_group
from ..quantization.schemes import get_scheme
from ..quantization.storage import conversion_report
from .gptq import load_gptq, validate_options
from .metadata import read_manifest
from .native import load_native_projection
from .partition import ProjectionPartition
from .source import TensorSource


def _checkpoint_name(name, start_layer):
    if name.startswith("model.layers."):
        parts = name.split(".")
        parts[2] = str(int(parts[2]) + start_layer)
        return ".".join(parts)
    return name


def _dense_parameter(module, field, value, device, dtype):
    expected = getattr(module, field)
    if expected.shape != value.shape:
        raise ValueError(
            f"Wrong shape for {type(module).__name__}.{field}: {value.shape} != {expected.shape}"
        )
    setattr(module, field, nn.Parameter(value.to(device=device, dtype=dtype), requires_grad=False))


def _load_projection(
    module,
    name,
    source,
    config,
    device,
    dtype,
    manifest,
    zero_code,
    quantize_lm_head,
    excluded_modules,
):
    partition = ProjectionPartition(module)
    recipe = get_scheme(config.quantization) if config.quantization != "none" else None
    leaf = name.rsplit(".", 1)[-1]
    weight_name = name + ".weight"
    is_head = isinstance(module, ParallelLMHead)
    if (
        is_head
        and getattr(config.hf_config, "tie_word_embeddings", False)
        and weight_name not in source.files
    ):
        weight_name = "model.embed_tokens.weight"

    linear = None
    if manifest is not None and name in manifest["modules"]:
        linear = load_native_projection(
            source, name, manifest, partition, device, config.fp8_backend
        )
    elif zero_code is not None and any(
        key in source.files for key in source.names(name + ".qweight")
    ):
        linear = load_gptq(source, name, partition, zero_code, device)
    else:
        weight = partition.dense(source.parameter(weight_name))
        can_quantize = (
            recipe is not None
            and manifest is None
            and zero_code is None
            and leaf not in excluded_modules
            and (not is_head or quantize_lm_head)
            and recipe.accepts(leaf, weight)
            and all(dim % recipe.alignment == 0 for dim in partition.global_shape)
        )
        if can_quantize:
            if config.quantization == "fp8" and (
                device.type == "cpu" or config.fp8_backend == "reference"
            ):
                # Encode on CPU with PyTorch when using the reference implementation.
                linear = recipe.build(weight.to(dtype), backend="reference").to(device=device)
            else:
                linear = recipe.build(
                    weight.to(device=device, dtype=dtype), backend=config.fp8_backend
                )
        else:
            _dense_parameter(module, "weight", weight, device, dtype)
    if module.bias is not None:
        bias = source.parameter(name + ".bias")
        if bias.shape != (partition.global_shape[0],):
            raise ValueError(f"Invalid bias for {name}")
        _dense_parameter(module, "bias", partition.select_rows(bias), device, dtype)
    if linear is None:
        return False
    module.set_quantized(linear)
    return True


@torch.no_grad()
def load_model(config, device, dtype, *, quantize_lm_head=False, excluded_modules=()):
    """Materialize only this worker's PP layers and TP shards from the checkpoint."""
    with TensorSource(config.model) as source:
        return _load_model(
            config, torch.device(device), dtype, source, quantize_lm_head, excluded_modules
        )


def _load_model(config, device, dtype, source, quantize_lm_head, excluded_modules):
    manifest = read_manifest(config.model)
    options = getattr(config.hf_config, "quantization_config", None) or {}
    zero_code = validate_options(options) if manifest is None and options else None
    if config.quantization == "gptq" and manifest is None and zero_code is None:
        raise ValueError("GPTQ needs a calibrated checkpoint. Run export.py --calibration first.")
    hf = copy.copy(config.hf_config)
    hf.max_position_embeddings = config.context_len
    with init_context(dtype, "meta"):
        model = Qwen3ForCausalLM(hf)
    before = sum(p.numel() * p.element_size() for p in model.parameters())
    replaced, skipped = [], []
    for local_name, module in list(model.named_modules()):
        name = _checkpoint_name(local_name, model.model.start_layer)
        if isinstance(module, LocalLinear):
            if _load_projection(
                module,
                name,
                source,
                config,
                device,
                dtype,
                manifest,
                zero_code,
                quantize_lm_head,
                excluded_modules,
            ):
                replaced.append(name)
            else:
                skipped.append(name)
            continue
        for field, parameter in list(module.named_parameters(recurse=False)):
            tensor = source.read(f"{name}.{field}")
            if isinstance(module, VocabParallelEmbedding):
                if tensor.shape != (module.num_embeddings, module.embedding_dim):
                    raise ValueError("Wrong shape for model.embed_tokens.weight")
                local = torch.zeros(parameter.shape, dtype=dtype, device="cpu")
                module.weight_loader(local, tensor)
                tensor = local
            _dense_parameter(module, field, tensor, device, dtype)
    if manifest is not None:
        known = set(replaced)
        for name in manifest["modules"]:
            if name.startswith("model.layers."):
                index = int(name.split(".")[2])
                if (
                    0 <= index < hf.num_hidden_layers
                    and not model.model.start_layer <= index < model.model.end_layer
                ):
                    continue
            if name == "lm_head" and not get_pp_group().is_last_rank:
                continue
            if name not in known:
                raise ValueError(f"Unknown quantized projection: {name}")
    if config.quantization != "none" and not replaced and get_pp_group().size == 1:
        raise ValueError(f"No eligible {config.quantization} projections found")
    with torch.device("cpu"):
        rope = type(model.model.rotary_emb).from_config(hf)
    model.model.rotary_emb.cos_sin_cache = rope.cos_sin_cache.to(device)
    report = conversion_report(config.quantization, before, model, replaced, skipped)
    if config.quantization == "fp8" and (device.type == "cpu" or config.fp8_backend == "reference"):
        report["execution"] = "W8A16 PyTorch reference"
    report.update(
        loading=(
            "native_quantized"
            if manifest
            else "gptq_checkpoint"
            if zero_code is not None
            else "dense"
            if config.quantization == "none"
            else "load_time_quantized"
        ),
        tp_rank=get_tp_group().group_rank,
        pp_rank=get_pp_group().group_rank,
    )
    return model.eval(), report
