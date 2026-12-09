import torch
from torch import nn


def global_multiplier(tensor):
    from .kernels.encoding import multiplier

    return multiplier(tensor)


class NVFP4Linear(nn.Module):
    def __init__(self, weight, bias=None, *, scales=None, multiplier=None):
        super().__init__()
        if not weight.is_cuda or torch.cuda.get_device_capability(weight.device) != (12, 0):
            raise ValueError("V6 NVFP4 W4A16 targets SM120")
        packed_input = scales is not None
        width = weight.shape[1] * (2 if packed_input else 1) if weight.ndim == 2 else 0
        if weight.ndim != 2 or weight.shape[0] % 64 or width % 64:
            raise ValueError("NVFP4 requires N and K divisible by 64")
        if not packed_input:
            from .kernels.encoding import encode_nvfp4

            multiplier = global_multiplier(weight)
            weight, scales = encode_nvfp4(weight.contiguous(), multiplier)
        if weight.dtype != torch.uint8 or multiplier is None:
            raise ValueError("Packed NVFP4 needs uint8 weights, scales and multiplier")
        expected = ((weight.shape[0] + 127) // 128) * 128 * ((width // 16 + 3) // 4) * 4
        if scales.dtype != torch.uint8 or scales.numel() != expected:
            raise ValueError("NVFP4 scales must use the canonical 128x4 layout")
        if multiplier.dtype != torch.float32 or multiplier.numel() != 1:
            raise ValueError("NVFP4 multiplier must be one FP32 value")
        self.in_features, self.out_features = width, weight.shape[0]
        self.register_buffer("weight_packed", weight.contiguous())
        self.register_buffer("weight_scales", scales.contiguous())
        self.register_buffer("weight_multiplier", multiplier)
        self.register_buffer("alpha", multiplier.reciprocal(), persistent=False)
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        from .kernels.nvfp4 import prepare

        self.backend, prepared_weight, prepared_scales, prepared_alpha = prepare(
            self.weight_packed, self.weight_scales, self.alpha
        )
        self.register_buffer("prepared_weight", prepared_weight, persistent=False)
        self.register_buffer("prepared_scales", prepared_scales, persistent=False)
        self.register_buffer("prepared_alpha", prepared_alpha, persistent=False)

    def forward(self, x, out=None):
        from .kernels.nvfp4 import linear

        flat = x.reshape(-1, self.in_features).contiguous()
        if out is None:
            out = torch.empty((flat.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        weight = self.weight_packed if self.prepared_weight is None else self.prepared_weight
        scales = self.weight_scales if self.prepared_scales is None else self.prepared_scales
        alpha = self.alpha if self.prepared_alpha is None else self.prepared_alpha
        linear(flat, weight, scales, alpha, out, self.backend)
        if self.bias is not None:
            out.add_(self.bias)
        return out.reshape(*x.shape[:-1], self.out_features)
