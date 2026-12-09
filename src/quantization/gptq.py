import torch
from torch import nn


class GPTQLinear(nn.Module):
    def __init__(self, weight, scales, bias=None, *, layout="gptq"):
        super().__init__()
        from .kernels.marlin import load_backend, repack

        if not weight.is_cuda:
            raise ValueError("GPTQ Marlin requires a CUDA device")
        load_backend()
        scales = scales.to(torch.bfloat16).contiguous()
        if layout == "rows":
            weight = weight.t().contiguous()
        elif layout not in ("gptq", "marlin"):
            raise ValueError("GPTQ layout must be gptq, rows or marlin")
        if layout != "marlin":
            weight, scales = repack(weight, scales)
        self.in_features, self.out_features = weight.shape[0] * 16, scales.shape[1]
        self.register_buffer("weight_packed", weight)
        self.register_buffer("weight_scales", scales)
        self.register_buffer("bias", bias)
        self.register_buffer(
            "workspace",
            torch.zeros(
                torch.cuda.get_device_properties(weight.device).multi_processor_count * 4,
                device=weight.device,
                dtype=torch.int32,
            ),
            persistent=False,
        )

    def forward(self, x, out=None):
        from .kernels.marlin import linear

        flat = x.reshape(-1, self.in_features).contiguous()
        if out is None:
            out = torch.empty((flat.shape[0], self.out_features), device=x.device, dtype=x.dtype)
        linear(flat, self.weight_packed, self.weight_scales, self.workspace, out)
        if self.bias is not None:
            out.add_(self.bias)
        return out.reshape(*x.shape[:-1], self.out_features)
