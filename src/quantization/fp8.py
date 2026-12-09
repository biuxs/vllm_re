import torch
import torch.nn.functional as F
from torch import nn

from .fp8_math import encode_rows


def encode_weight(weight):
    if weight.is_cuda:
        from .kernels.encoding import encode_fp8

        quantized, scale = encode_fp8(weight.detach().contiguous())
    else:
        quantized, scale = encode_rows(weight.detach())
    return quantized, scale.t().contiguous()


class FP8Linear(nn.Module):
    def __init__(self, weight, bias=None, *, backend="auto", weight_scale=None):
        super().__init__()
        if weight.ndim != 2 or any(n % 16 for n in weight.shape):
            raise ValueError("FP8 requires weight dimensions divisible by 16")
        if backend not in ("auto", "reference"):
            raise ValueError("FP8 backend must be auto or reference")
        self.backend = backend
        self.in_features, self.out_features = weight.shape[1], weight.shape[0]
        if weight_scale is None:
            weight, weight_scale = encode_weight(weight)
        if weight.dtype != torch.float8_e4m3fn or weight_scale.shape != (1, self.out_features):
            raise ValueError("Expected E4M3 weights and per-output-channel scales")
        if weight_scale.dtype != torch.float32 or weight_scale.device != weight.device:
            raise ValueError("FP8 scales must be FP32 on the weight device")
        self.register_buffer("weight_fp8", weight.contiguous())
        self.register_buffer("weight_scale", weight_scale.contiguous())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    def forward(self, x, out=None):
        flat = x.reshape(-1, self.in_features).contiguous()
        if self.backend == "reference":
            weight = (self.weight_fp8.float() * self.weight_scale.t()).to(x.dtype)
            result = F.linear(flat, weight, self.bias)
            if out is not None:
                out.copy_(result)
            out = result if out is None else out
        else:
            from .kernels.fp8 import linear

            out = linear(flat, self.weight_fp8, self.weight_scale, out=out)
            if self.bias is not None:
                out.add_(self.bias)
        return out.reshape(*x.shape[:-1], self.out_features)
