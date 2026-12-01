import torch
from torch import nn


class SiluAndMul(nn.Module):

    def forward(self,x:torch.Tensor):
        return torch.ops.vllm.silu_and_mul(x)  # 将拼接张量对半切分，计算 SiLU(gate) 乘 up
