import torch

from ..quantization.gptq import GPTQLinear

GROUP = 128
ZERO_CODES = {"gptq": 0x77777777, "gptq_v2": -2004318072}


def validate_options(options):
    if (
        options.get("bits"),
        options.get("group_size"),
        options.get("sym"),
        options.get("desc_act", False),
    ) != (4, GROUP, True, False):
        raise ValueError("GPTQ requires INT4, group_size=128, sym=True, desc_act=False")
    encoding = options.get("checkpoint_format", "gptq")
    if encoding not in ZERO_CODES:
        raise ValueError("GPTQ checkpoint_format must be gptq or gptq_v2")
    return ZERO_CODES[encoding]


def restore_gptq(weight, scales, partition, device):
    n, k = partition.global_shape
    if (
        k % GROUP
        or weight.dtype != torch.int32
        or weight.shape != (k // 8, n)
        or scales.shape != (k // GROUP, n)
        or not scales.is_floating_point()
    ):
        raise ValueError(f"Invalid GPTQ weight or scales for projection {(n, k)}")
    if partition.k_start % GROUP or partition.k % GROUP or partition.n % GROUP:
        raise ValueError("GPTQ requires rank-local N and K divisible by 128")
    packed = partition.select_rows(
        weight.narrow(0, partition.k_start // 8, partition.k // 8),
        dim=1,
        fill=ZERO_CODES["gptq_v2"],
    )
    local_scales = partition.select_rows(
        scales.narrow(0, partition.k_start // GROUP, partition.k // GROUP),
        dim=1,
        fill=1,
    )
    return GPTQLinear(packed.to(device), local_scales.to(device))


def load_gptq(source, name, partition, zero_code, device):
    pieces, scales = [], []
    for key in source.names(name + ".qweight"):
        prefix = key.removesuffix("qweight")
        packed = source.read(key)
        if packed.ndim != 2 or packed.dtype != torch.int32:
            raise ValueError(f"Invalid GPTQ qweight: {key}")
        k, n = packed.shape[0] * 8, packed.shape[1]
        scale = source.read(prefix + "scales")
        zeros = source.read(prefix + "qzeros")
        groups = source.read(prefix + "g_idx")
        if (
            k != partition.global_shape[1]
            or k % GROUP
            or n % 8
            or scale.shape != (k // GROUP, n)
            or zeros.shape != (k // GROUP, n // 8)
            or zeros.dtype != torch.int32
            or not torch.all(zeros == zero_code)
            or not torch.equal(groups, torch.arange(k, dtype=torch.int32) // GROUP)
        ):
            raise ValueError(f"GPTQ layout disagrees with symmetric group-128: {key}")
        pieces.append(packed)
        scales.append(scale)
    if len(pieces) > 1:
        # The packed input dimension is first. Q/K/V and gate/up fuse along output columns.
        return restore_gptq(torch.cat(pieces, dim=1), torch.cat(scales, dim=1), partition, device)
    return restore_gptq(pieces[0], scales[0], partition, device)
