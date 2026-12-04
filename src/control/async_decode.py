"""
上一轮 GPU 采样得到的 Token，不必先传输到 CPU、转换成 Python 整数、再上传到 GPU，
才能作为下一轮 Decode 的输入
让GPU提前开始"""
from dataclasses import dataclass

import torch


@dataclass
class DecodeTicket:
    sequences: list
    sampled_gpu: torch.Tensor
    sampled_cpu: torch.Tensor
    ready: torch.cuda.Event

__all__ = ["DecodeTicket"]
