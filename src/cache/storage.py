import torch

FP8 = torch.float8_e4m3fn


class FP8KVStorage:
    def __init__(self, layers, blocks, block_size, heads, head_dim, device):
        self.pool = torch.empty(
            2, layers, blocks, block_size, heads, head_dim, dtype=FP8, device=device
        )
        self.scales = torch.ones(
            2, layers, blocks * block_size, heads, 1, dtype=torch.float32, device=device
        )
        self.prefill_workspace = torch.empty(1, dtype=torch.float32, device=device)
        self._decode_workspaces = {}

    def decode_workspace(self, batch, heads, splits, dim):
        key = batch, heads, splits, dim
        if key not in self._decode_workspaces:
            self._decode_workspaces[key] = torch.empty(
                batch * heads * splits * (dim + 2), dtype=torch.float32, device=self.pool.device
            )
        return self._decode_workspaces[key]
