import torch

FP8 = torch.float8_e4m3fn
MAX = torch.finfo(FP8).max


def encode_rows(x):
    scale = (x.abs().amax(-1, keepdim=True).float() / MAX).clamp_min(1e-12)
    return (x / scale).clamp(-MAX, MAX).to(FP8), scale
