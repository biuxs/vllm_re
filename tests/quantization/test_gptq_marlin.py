from importlib.metadata import PackageNotFoundError, version
import sys

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.cuda
@pytest.mark.parametrize("in_features", [128, 256], ids=["one-group", "two-groups"])
def test_marlin_group_scales_match_dequantized_linear(in_features):
    if sys.platform != "linux" or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("Marlin regression requires Linux CUDA with BF16 support")
    try:
        backend_version = version("vllm")
    except PackageNotFoundError:
        pytest.skip("Marlin regression requires vllm 0.32.0")
    if backend_version != "0.32.0":
        pytest.skip("Marlin backend is pinned to vllm 0.32.0")

    from src.quantization.gptq import GPTQLinear

    generator = torch.Generator(device="cuda").manual_seed(37)
    out_features = 256
    codes = torch.randint(
        16, (in_features, out_features), device="cuda", generator=generator, dtype=torch.int32
    )
    shifts = 4 * torch.arange(8, device="cuda", dtype=torch.int32)
    packed = (codes.reshape(-1, 8, out_features) << shifts[None, :, None]).sum(1).int()
    scales = torch.rand((in_features // 128, out_features), device="cuda", generator=generator)
    scales = (scales * 0.1 + 0.01).bfloat16()
    layer = GPTQLinear(packed, scales)
    x = torch.randn((5, in_features), device="cuda", dtype=torch.bfloat16, generator=generator)
    weight = (codes.float() - 8) * scales.repeat_interleave(128, dim=0)
    expected = F.linear(x, weight.t().bfloat16()).float()
    actual = layer(x).float()

    assert torch.isfinite(actual).all()
    assert (actual - expected).norm() / expected.norm() < 0.015
