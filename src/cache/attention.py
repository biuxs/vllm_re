from dataclasses import dataclass

import torch
from torch import nn

from ..compute.layers.attention import AttnMetadata, get_attention_metadata
from .kernels import decode_splits, paged_attention, quantize_store
from .storage import FP8KVStorage


@dataclass
class FP8KVMetadata(AttnMetadata):
    storage: FP8KVStorage


@torch.library.custom_op(
    "vllm_re::fp8_kv_attention", mutates_args=("pool", "scales", "workspace")
)
def fp8_kv_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    pool: torch.Tensor,
    scales: torch.Tensor,
    slots: torch.Tensor,
    tables: torch.Tensor,
    lengths: torch.Tensor,
    offsets: torch.Tensor,
    workspace: torch.Tensor,
    max_query: int,
    prefill: bool,
    layer_id: int,
) -> torch.Tensor:
    pool, scales = pool[:, layer_id], scales[:, layer_id]
    _, blocks, block_size, kv_heads, dim = pool.shape
    heads = query.shape[1]
    q = query.view(-1, heads, dim)
    k, v = key.view(-1, kv_heads, dim), value.view(-1, kv_heads, dim)
    kc, vc = pool.reshape(2, blocks * block_size, kv_heads, dim).unbind(0)
    ks, vs = scales.reshape(2, blocks * block_size, kv_heads).unbind(0)
    dtype = str(q.dtype).removeprefix("torch.")
    quantize_store(kv_heads, dim, k.stride(0), v.stride(0), dtype)(k, v, slots, kc, vc, ks, vs)
    output = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    splits = 1 if prefill else decode_splits(tables.shape[0], kv_heads)
    paged_attention(heads, kv_heads, dim, block_size, q.stride(0), dtype, prefill, splits)(
        q, kc, vc, ks, vs, tables, lengths, offsets, slots, output, workspace, max_query
    )
    return output.view(query.shape[0], -1)


@fp8_kv_attention.register_fake
def _fake(
    query,
    key,
    value,
    pool,
    scales,
    slots,
    tables,
    lengths,
    offsets,
    workspace,
    max_query,
    prefill,
    layer_id,
):
    return query.new_empty((query.shape[0], query.shape[1] * query.shape[2]))


class FP8KVAttention(nn.Module):
    def __init__(self, layer_id):
        super().__init__()
        self.layer_id = layer_id

    def forward(self, query, key, value, attn):
        storage = get_attention_metadata().storage
        workspace = storage.prefill_workspace
        if not attn.is_prefill:
            workspace = storage.decode_workspace(
                query.shape[0],
                query.shape[1],
                decode_splits(query.shape[0], key.shape[1]),
                query.shape[2],
            )
        return fp8_kv_attention(
            query,
            key,
            value,
            storage.pool,
            storage.scales,
            attn.slot_mapping,
            attn.block_tables,
            attn.cu_seqlens_k if attn.is_prefill else attn.cache_seqlens,
            attn.cu_seqlens_q if attn.is_prefill else attn.cache_seqlens,
            workspace,
            attn.max_seqlen_q if attn.is_prefill else 1,
            attn.is_prefill,
            self.layer_id,
        )


def install_fp8_kv_attention(model):
    for layer in model.model.layers:
        layer.self_attn.attn = FP8KVAttention(layer.self_attn.attn.layer_id)
