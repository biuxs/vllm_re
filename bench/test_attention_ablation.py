import torch

from attention_ablation import gather_paged, make_block_table


def test_gather_paged_preserves_logical_order_for_permuted_pages():
    block_size = 4
    batch, length, heads, dim = 2, 7, 1, 2
    pages = 2
    cache = torch.zeros(2, batch * pages, block_size, heads, dim)
    logical = torch.arange(batch * length * heads * dim, dtype=torch.float32).view(
        batch, length, heads, dim
    )
    table = make_block_table(batch, pages, device="cpu")
    for row in range(batch):
        for pos in range(length):
            cache[0, table[row, pos // block_size], pos % block_size] = logical[row, pos]

    gathered = gather_paged(cache[0], table, torch.tensor([length, length]), block_size)

    assert torch.equal(gathered, logical)


def test_gather_paged_respects_partial_last_page():
    block_size = 4
    table = make_block_table(1, 2, device="cpu")
    cache = torch.arange(2 * block_size * 1 * 1, dtype=torch.float32).view(
        2, block_size, 1, 1
    )

    result = gather_paged(cache, table, torch.tensor([5]), block_size)

    assert result.shape == (1, 5, 1, 1)
