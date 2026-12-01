import torch
from torch import nn

class RotaryEmbedding(nn.Module):
    def __init__(self, head_size: int, rotary_dim: int, max_position_embedding: int, base: float = 1000):
        super().__init__()

        if not 0 < rotary_dim <= head_size or rotary_dim % 2:
            raise ValueError("rotary_dim must be positive, even and no larger than head_size")
        if rotary_dim != head_size:
            raise ValueError("Fused RoPE requires full head rotation")

        self.head_size = head_size
        self.rotary_dim = rotary_dim
        inv_freq = 1.0/(base ** (torch.arange(0,rotary_dim, step = 2, dtype=torch.float)/rotary_dim))
        t = torch.arange(max_position_embedding, dtype=torch.float)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer(
            'cos_sin_cache',
            torch.cat((freqs.cos(),freqs.sin()),dim=-1),
        persistent=False,
        )


    def _apply(self, fn, recurse=True):
        cache = self.cos_sin_cache
        super()._apply(fn, recurse)
        self.cos_sin_cache = cache.to(device=self.cos_sin_cache.device)
        return self

    @classmethod
    def from_config(cls, config): # 定义 from_config 的参数与执行入口
        parameters = (
            getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
        )
        if parameters.get("rope_type", parameters.get("type", "default")) != "default":
            raise ValueError("This tutorial implements default RoPE only")
        head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        theta = parameters.get("rope_theta", getattr(config, "rope_theta", 1_000_000))
        return cls(head_dim, head_dim, config.max_position_embeddings, theta)

    def forward(self, positions, query, key):# 定义当前层的前向调用契约
        return torch.ops.vllm.rotary_embedding(
            query, key, positions, self.cos_sin_cache, self.head_size
        )
