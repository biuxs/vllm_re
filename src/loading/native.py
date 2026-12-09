import torch

from ..distributed import get_tp_group
from ..quantization.schemes import get_scheme
from .gptq import restore_gptq
from .metadata import FORMAT, MANIFEST, read_manifest

__all__ = ["FORMAT", "MANIFEST", "read_manifest", "load_native_projection"]


def _nvfp4_scale_indices(rows, groups, width):
    rows = rows[:, None]
    groups = groups[None, :]
    return (
        rows // 128 * (width // 16) * 128
        + groups // 4 * 512
        + rows % 32 * 16
        + rows % 128 // 32 * 4
        + groups % 4
    )


def shard_nvfp4_scales(scales, partition):
    n, k = partition.global_shape
    if scales.dtype != torch.uint8 or scales.numel() != ((n + 127) // 128) * 128 * (k // 16):
        raise ValueError("Invalid canonical NVFP4 scale layout")
    src_groups = torch.arange(partition.k_start, partition.k_start + partition.k, 16) // 16
    source = _nvfp4_scale_indices(partition.rows, src_groups, k)
    dest = _nvfp4_scale_indices(
        torch.arange(partition.rows.numel()),
        torch.arange(partition.k // 16),
        partition.k,
    )
    result = scales.new_zeros(((partition.n + 127) // 128) * 128 * (partition.k // 16))
    result[dest] = scales.flatten()[source]
    return result


def load_native_projection(source, name, manifest, partition, device, backend):
    scheme = manifest["scheme"]
    recipe = get_scheme(scheme)
    n, k = partition.global_shape
    prefix = name + "."
    if scheme == "gptq":
        weight = source.read(prefix + "weight_packed")
        scales = source.read(prefix + "weight_scales")
        if manifest["version"] == 3:
            return restore_gptq(weight.t().contiguous(), scales, partition, device)
        if get_tp_group().size != 1 or partition.n != n:
            raise ValueError(
                "Prepacked Marlin checkpoints require matching TP=1 shapes; use standard GPTQ"
            )
        linear = recipe.restore(
            {"weight_packed": weight.to(device), "weight_scales": scales.to(device)},
            layout="marlin",
        )
        if (linear.out_features, linear.in_features) != (n, k):
            raise ValueError(f"Wrong Marlin shape for {name}")
        return linear
    if n % recipe.alignment or k % recipe.alignment:
        raise ValueError(f"Invalid checkpoint shape for {scheme}: {name} {(n, k)}")
    if partition.n % recipe.alignment or partition.k % recipe.alignment:
        raise ValueError(
            f"Invalid rank-local shape for {scheme}: {name} {(partition.n, partition.k)}"
        )
    if scheme == "fp8":
        weight = source.read(prefix + "weight_fp8")
        scale = source.read(prefix + "weight_scale")
        if (
            weight.shape != (n, k)
            or weight.dtype != torch.float8_e4m3fn
            or scale.shape != (1, n)
            or scale.dtype != torch.float32
        ):
            raise ValueError(f"Invalid FP8 weight or scales for {name}")
        local = partition.dense(weight.view(torch.uint8)).view(weight.dtype)
        return recipe.restore(
            {
                "weight_fp8": local.to(device),
                "weight_scale": partition.select_rows(scale, dim=1, fill=1).to(device),
            },
            backend="reference" if device.type == "cpu" else backend,
        )
    weight = source.read(prefix + "weight_packed")
    if weight.dtype != torch.uint8 or weight.shape != (n, k // 2):
        raise ValueError(f"Invalid NVFP4 weight for {name}")
    weight = partition.select_rows(weight.narrow(1, partition.k_start // 2, partition.k // 2))
    scales = shard_nvfp4_scales(source.read(prefix + "weight_scales"), partition)
    return recipe.restore(
        {
            "weight_packed": weight.to(device),
            "weight_scales": scales.to(device),
            "weight_multiplier": source.read(prefix + "weight_multiplier").to(device),
        }
    )
