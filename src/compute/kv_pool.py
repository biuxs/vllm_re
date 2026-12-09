from __future__ import annotations

import torch
from transformers import PretrainedConfig

from ..distributed import all_gather, get_pp_group, get_pp_indices, get_tp_group


def get_kv_dims(hf: PretrainedConfig) -> tuple[int, int, int]:
    tp = get_tp_group()
    pp = get_pp_group()
    num_kv_heads = max(1, hf.num_key_value_heads // tp.size)
    start, end = get_pp_indices(hf.num_hidden_layers, pp.group_rank, pp.size)
    head_dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
    return end - start, num_kv_heads, head_dim


class KVPool:
    def __init__(
        self,
        hf_config: PretrainedConfig,
        *,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
        cache_dtype: str = "auto",
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be > 0, got {num_blocks}")
        self.hf_config = hf_config
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = device
        self.dtype = dtype
        self.cache_dtype = cache_dtype
        self.storage = None
        self.kv_cache = self._alloc_pool(hf_config, num_blocks, block_size, device, dtype)

    def _alloc_pool(
        self,
        hf: PretrainedConfig,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        layers, nkv, hd = get_kv_dims(hf)
        block_bytes = self.block_bytes(hf, block_size, dtype, self.cache_dtype)
        if self.cache_dtype == "fp8":
            from ..cache.storage import FP8KVStorage

            self.storage = FP8KVStorage(layers, num_blocks, block_size, nkv, hd, device)
            kv = self.storage.pool
        else:
            kv = torch.empty(2, layers, num_blocks, block_size, nkv, hd, dtype=dtype, device=device)
        print(
            f"KV pool: {num_blocks} blocks × {block_size} tok "
            f"({num_blocks * block_bytes / (1024**3):.2f} GiB)"
        )
        return kv

    @property
    def num_blocks_total(self) -> int:
        return self.num_blocks

    @staticmethod
    def block_bytes(hf, block_size, dtype, cache_dtype):
        layers, heads, dim = get_kv_dims(hf)
        head_bytes = dim + 4 if cache_dtype == "fp8" else dim * dtype.itemsize
        return 2 * layers * block_size * heads * head_bytes

    @classmethod
    def auto_num_blocks(
        cls,
        hf: PretrainedConfig,
        *,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
        gpu_memory_utilization: float,
        reserve_bytes: int = 0,
        cache_dtype: str = "auto",
    ) -> int:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        block_bytes = cls.block_bytes(hf, block_size, dtype, cache_dtype)
        free, total = torch.cuda.mem_get_info(device)
        available = int(total * gpu_memory_utilization) - (total - free)
        available -= reserve_bytes
        num_blocks = max(4, available // block_bytes)
        return int(all_gather(torch.tensor([num_blocks], device=device), dim=0).min().item())
