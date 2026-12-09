import torch

FP8 = torch.float8_e4m3fn


def decode_splits(batch, kv_heads):
    """Return the decode Attention split count used to size FP8 KV scratch."""
    grid = batch * kv_heads
    return 64 if grid < 16 else 16 if grid <= 128 else 4


def decode_workspace_elements(max_batch, heads, kv_heads, dim):
    """Return the maximum split-attention workspace over active batch sizes."""
    if max_batch < 1:
        raise ValueError("max_num_seqs must be positive")
    return max(
        batch * heads * decode_splits(batch, kv_heads) * (dim + 2)
        for batch in range(1, max_batch + 1)
    )


class FP8KVStorage:
    def __init__(
        self,
        layers,
        blocks,
        block_size,
        kv_heads,
        head_dim,
        device,
        *,
        query_heads,
        max_num_seqs,
    ):
        workspace_elements = decode_workspace_elements(
            max_num_seqs, query_heads, kv_heads, head_dim
        )
        self.pool = torch.empty(
            2, layers, blocks, block_size, kv_heads, head_dim, dtype=FP8, device=device
        )
        self.scales = torch.ones(
            2, layers, blocks * block_size, kv_heads, 1, dtype=torch.float32, device=device
        )
        self.prefill_workspace = torch.empty(1, dtype=torch.float32, device=device)
        # A fixed address also lets every captured decode batch reuse this buffer.
        self.decode_workspace = torch.empty(
            workspace_elements, dtype=torch.float32, device=device
        )
