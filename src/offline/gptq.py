"""Block GPTQ with a calibration Hessian; this module is never used in forward."""

import torch


def group_scale(block, diagonal, dtype, mse):
    base = (block.abs().amax(-1) / 7).clamp_min(1e-8)
    scale = base.to(dtype).float()
    if mse:
        best = torch.full_like(base, float("inf"))
        for step in range(9):
            candidate = (base * (1 - step * 0.025)).to(dtype).float()
            restored = (block / candidate[:, None]).round().clamp(-8, 7) * candidate[:, None]
            error = ((restored - block).square() * diagonal).sum(-1)
            improved = error < best
            scale = torch.where(improved, candidate, scale)
            best = torch.minimum(best, error)
    return scale


@torch.no_grad()
def quantize(weight, hessian, count, group_size=128, damping=0.01, mse=False):
    if count <= 0 or group_size <= 0 or group_size % 8 or weight.shape[1] % group_size:
        raise ValueError("GPTQ requires observed tokens and complete groups of 8-aligned columns")
    working = weight.float().clone()
    hessian = hessian / count
    dead = hessian.diag() == 0
    hessian[dead, dead] = 1
    working[:, dead] = 0
    hessian.diagonal().add_(damping * hessian.diag().mean())
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(hessian))
    factor = torch.linalg.cholesky(inverse, upper=True)
    n, k = working.shape
    codes = torch.empty((n, k), device=weight.device, dtype=torch.uint8)
    scales = []
    for start in range(0, k, group_size):
        end = min(start + group_size, k)
        block = working[:, start:end].clone()
        errors = torch.empty_like(block)
        local = factor[start:end, start:end]
        scale = group_scale(block, hessian.diag()[start:end], weight.dtype, mse)
        scales.append(scale)
        for column in range(end - start):
            value = block[:, column]
            quantized = (value / scale).round().clamp(-8, 7)
            codes[:, start + column] = (quantized + 8).to(torch.uint8)
            error = (value - quantized * scale) / local[column, column]
            errors[:, column] = error
            block[:, column:] -= error[:, None] * local[column, column:][None, :]
        working[:, end:] -= errors @ factor[start:end, end:]
    shift = torch.arange(8, device=weight.device, dtype=torch.int32) * 4
    packed = (codes.t().reshape(k // 8, 8, n).int() << shift[None, :, None]).sum(1).int()
    return packed, torch.stack(scales).to(weight.dtype)
