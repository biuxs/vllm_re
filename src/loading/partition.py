import torch

from ..compute.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from ..compute.layers.vocab_parallel import ParallelLMHead
from ..distributed import get_tp_group


class ProjectionPartition:
    """Translate a checkpoint's full projection into this rank's output rows and input columns."""

    def __init__(self, module):
        tp = get_tp_group()
        n, k = module.weight.shape
        self.n, self.k = n, k
        self.k_start = 0
        if isinstance(module, QKVParallelLinear):
            q = module.num_heads_total * module.head_size
            kv = module.num_kv_heads_total * module.head_size
            segments = torch.arange(q + 2 * kv, device="cpu").split((q, kv, kv))
            self.rows = torch.cat(
                [module._shard_qkv(segment, part)[1] for segment, part in zip(segments, "qkv")]
            )
            self.global_shape = q + 2 * kv, k
        elif isinstance(module, MergedColumnParallelLinear):
            segments = torch.arange(sum(module.output_sizes), device="cpu").split(
                module.output_sizes
            )
            self.rows = torch.cat(
                [
                    segment[tp.group_rank * size : (tp.group_rank + 1) * size]
                    for segment, size in zip(segments, module.output_sizes_per_partition)
                ]
            )
            self.global_shape = sum(module.output_sizes), k
        elif isinstance(module, RowParallelLinear):
            self.k_start = tp.group_rank * k
            self.rows = torch.arange(n, device="cpu")
            self.global_shape = n, module.in_size
        elif isinstance(module, ParallelLMHead):
            self.rows = torch.arange(
                min(module.vocab_start_index, module.vocab_size),
                min(module.vocab_end_index, module.vocab_size),
                device="cpu",
            )
            self.global_shape = module.vocab_size, k
        else:
            raise TypeError(f"Unsupported checkpoint projection: {type(module).__name__}")

    def select_rows(self, tensor, *, dim=0, fill=0):
        rows = self.rows.to(tensor.device)
        result = tensor.index_select(dim, rows)
        padded = self.n - rows.numel()
        if padded:
            shape = list(result.shape)
            shape[dim] = padded
            result = torch.cat((result, result.new_full(shape, fill)), dim=dim)
        return result.contiguous()

    def dense(self, weight):
        if tuple(weight.shape) != self.global_shape:
            raise ValueError(f"Expected projection {self.global_shape}, got {tuple(weight.shape)}")
        return self.select_rows(weight.narrow(1, self.k_start, self.k))
