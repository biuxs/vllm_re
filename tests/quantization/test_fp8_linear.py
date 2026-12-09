import pytest
import torch
import torch.nn.functional as F

from src.quantization import FP8Linear
from src.quantization.fp8_math import encode_rows


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("tokens", "out_features", "in_features"),
    [
        pytest.param(129, 4096, 1024, id="64-row-tile-tail"),
        pytest.param(513, 1024, 1024, id="32-row-tile-tail"),
        pytest.param(128, 4096, 1040, id="input-feature-tile-tail"),
    ],
)
@torch.inference_mode()
def test_fp8_linear_large_tiles_match_bf16(tokens, out_features, in_features):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("requires a CUDA GPU with BF16 support")
    pytest.importorskip("tilelang")

    generator = torch.Generator(device="cuda").manual_seed(17)
    weight = torch.randn(
        (out_features, in_features), device="cuda", dtype=torch.bfloat16, generator=generator
    ) * 0.02
    packed_weight, scales = encode_rows(weight)
    layer = FP8Linear(packed_weight, weight_scale=scales.t().contiguous())
    inputs = torch.randn(
        (tokens, in_features), device="cuda", dtype=torch.bfloat16, generator=generator
    )

    actual = layer(inputs).float()
    decoded = (layer.weight_fp8.float() * layer.weight_scale.t()).bfloat16()
    expected = F.linear(inputs, decoded).float()

    assert torch.isfinite(actual).all()
    relative_l2 = (actual - expected).norm() / expected.norm()
    assert relative_l2.item() < 0.015
