""""将当前模型前向计算得到的 Key、Value，
按照 slot_mapping 指定的物理槽位，
写入 Paged KV Cache"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

@triton.jit
def _store_kvcache_kernel(
    key_ptr, # Key Tensor 的起始地址
    key_stride, # 相邻两个 Token 的 Key 地址间隔（元素数）
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr, #每个token的K或V元素数量
    BLOCK_SIZE: tl.constexpr, #Triton向量处理长度
):
    
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < D
    key_offsets = idx * key_stride + offsets
    value_offsets = idx * value_stride + offsets
    key = tl.load(
    key_ptr + key_offsets,
    mask=mask,
    other=0.0
)
    value = tl.load(
    value_ptr + value_offsets,
    mask=mask,
    other=0.0
)   
    cache_offsets = slot * D + offsets
    tl.store(
    k_cache_ptr + cache_offsets,
    key,
    mask=mask
)
    tl.store(
    v_cache_ptr + cache_offsets, 
    value, 
    mask=mask
)

def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    n, num_heads, head_dim = key.shape
    d = num_heads * head_dim
    assert slot_mapping.numel() == n
    # 大于等于输入值的最小 2 的整数次幂
    block = triton.next_power_of_2(d)

    _store_kvcache_kernel[(n,)](
        key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, d, block
    )
