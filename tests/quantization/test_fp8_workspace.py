from __future__ import annotations

import pytest
import torch

from src.cache.storage import (
    FP8KVStorage,
    decode_splits,
    decode_workspace_elements,
)


@pytest.mark.parametrize("max_batch, peak_batch", [(1, 1), (2, 1), (16, 16), (17, 16), (256, 256)])
def test_workspace_capacity_covers_nonmonotonic_split_thresholds(max_batch, peak_batch):
    heads, kv_heads, dim = 16, 8, 128
    expected = max(
        batch * heads * decode_splits(batch, kv_heads) * (dim + 2)
        for batch in range(1, max_batch + 1)
    )

    assert decode_workspace_elements(max_batch, heads, kv_heads, dim) == expected
    assert expected == peak_batch * heads * decode_splits(peak_batch, kv_heads) * (dim + 2)


def _storage(device):
    layers, blocks, block_size, kv_heads, heads, dim = 2, 3, 256, 8, 16, 128
    return FP8KVStorage(
        layers,
        blocks,
        block_size,
        kv_heads,
        dim,
        device,
        query_heads=heads,
        max_num_seqs=256,
    )


@pytest.mark.cuda
def test_workspace_stays_allocated_and_replays_across_batch_sizes():
    if not torch.cuda.is_available():
        pytest.skip("FP8 KV workspace replay requires a CUDA device")

    storage = _storage(torch.device("cuda"))
    workspace = storage.decode_workspace
    pointer = workspace.data_ptr()
    heads, kv_heads, dim = 16, 8, 128
    assert workspace.nbytes == 8_519_680

    def batch_slice(batch):
        size = batch * heads * decode_splits(batch, kv_heads) * (dim + 2)
        return workspace[:size]

    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated(workspace.device)
    for batch in [*range(1, 257), *range(256, 0, -1)]:
        active = batch_slice(batch)
        assert active.data_ptr() == pointer
        assert active.numel() == batch * heads * decode_splits(batch, kv_heads) * (dim + 2)
        active[-1].fill_(batch)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(workspace.device) == baseline

    captures = {}
    for batch in (1, 2, 16, 17, 256):
        end = batch_slice(batch)[-1]
        end.zero_()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            end.fill_(batch)
        captures[batch] = graph, end

    for batch in (256, 16, 2, 17, 1, 256, 17):
        graph, end = captures[batch]
        end.zero_()
        graph.replay()
        assert end.item() == batch
        assert storage.decode_workspace.data_ptr() == pointer
