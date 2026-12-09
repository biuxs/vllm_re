from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F


pytestmark = pytest.mark.cuda


def require_fp8_kv_runtime() -> None:
    if not torch.cuda.is_available():
        pytest.skip("FP8 paged KV tests require a CUDA device")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("FP8 paged KV tests require BF16 support")
    pytest.importorskip("tilelang")


def _fresh_storage(batch: int, pages: int, kv_heads: int, head_dim: int):
    device = torch.device("cuda")
    blocks = batch * pages
    pool = torch.zeros(
        (2, 1, blocks, 256, kv_heads, head_dim),
        dtype=torch.uint8,
        device=device,
    ).view(torch.float8_e4m3fn)
    scales = torch.ones(
        (2, 1, blocks * 256, kv_heads, 1), dtype=torch.float32, device=device
    )
    tables = torch.empty((batch, pages), dtype=torch.int32, device=device)
    for row in range(batch):
        page_ids = torch.arange(row * pages, (row + 1) * pages, device=device)
        tables[row] = page_ids.flip(0) if row % 2 else page_ids
    return pool, scales, tables


def _physical_slots(tables: torch.Tensor, row: int, start: int, end: int):
    positions = torch.arange(start, end, device=tables.device)
    return tables[row, positions // 256] * 256 + positions.remainder(256)


def _dequantized_row(pool, scales, tables, row: int, length: int):
    slots = _physical_slots(tables, row, 0, length).long()
    payload = pool[:, 0].flatten(1, 2).view(torch.uint8)[:, slots].view(pool.dtype)
    return (payload.float() * scales[:, 0, slots]).unbind(0)


def _assert_written_kv(pool, scales, slots, key, value):
    original = torch.stack((key, value)).float()
    expected_scales = (original.abs().amax(-1, keepdim=True) * (1.0 / 448.0)).clamp_min(1e-12)
    expected_payload = (original / expected_scales).clamp(-448, 448).to(pool.dtype)
    torch.testing.assert_close(scales[:, 0, slots.long()], expected_scales, rtol=0, atol=0)
    actual_payload = pool[:, 0].flatten(1, 2).view(torch.uint8)[:, slots.long()]
    assert torch.equal(actual_payload, expected_payload.view(torch.uint8))


def _scaled_dot_product_output(query, key, value, *, causal: bool):
    query_heads, kv_heads = query.shape[1], key.shape[1]
    mask = None
    if causal:
        query_length = query.shape[0]
        key_length = key.shape[0]
        query_positions = torch.arange(query_length, device=query.device)[:, None]
        key_positions = torch.arange(key_length, device=query.device)[None, :]
        mask = key_positions <= key_length - query_length + query_positions
    return F.scaled_dot_product_attention(
        query.transpose(0, 1).float().unsqueeze(0),
        key.transpose(0, 1).float().unsqueeze(0),
        value.transpose(0, 1).float().unsqueeze(0),
        attn_mask=mask,
        enable_gqa=query_heads != kv_heads,
    ).squeeze(0).transpose(0, 1)


def _assert_close_to_sdpa(actual, expected):
    torch.testing.assert_close(actual.view_as(expected).float(), expected, rtol=0.04, atol=0.015)


def test_fp8_kv_prefill_handles_uneven_query_lengths_and_permuted_pages():
    require_fp8_kv_runtime()
    from src.cache.attention import fp8_kv_attention

    torch.manual_seed(17)
    q_lengths = [1, 505]
    batch, heads, kv_heads, head_dim = 2, 16, 8, 128
    pages = 3
    query_tokens = sum(q_lengths)
    pool, scales, tables = _fresh_storage(batch, pages, kv_heads, head_dim)

    # Split one projection buffer so the value rows have a non-contiguous stride.
    qkv = torch.randn(
        query_tokens, 2 * kv_heads, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    key, value = qkv.split(kv_heads, dim=1)
    query = torch.randn(query_tokens, heads, head_dim, dtype=torch.bfloat16, device="cuda")
    lengths = torch.tensor([0, *q_lengths], device="cuda").cumsum(0, dtype=torch.int32)
    slots = torch.cat(
        [_physical_slots(tables, row, 0, length) for row, length in enumerate(q_lengths)]
    ).to(torch.int32)
    workspace = torch.empty(1, dtype=torch.float32, device="cuda")

    actual = fp8_kv_attention(
        query,
        key,
        value,
        pool,
        scales,
        slots,
        tables,
        lengths,
        lengths,
        workspace,
        max(q_lengths),
        True,
        0,
    )
    _assert_written_kv(pool, scales, slots, key, value)

    references = []
    offset = 0
    for row, length in enumerate(q_lengths):
        cached_key, cached_value = _dequantized_row(pool, scales, tables, row, length)
        references.append(
            _scaled_dot_product_output(
                query[offset : offset + length], cached_key, cached_value, causal=True
            )
        )
        offset += length
    _assert_close_to_sdpa(actual, torch.cat(references))


@pytest.mark.parametrize("batch,expected_splits", [(1, 64), (2, 16), (16, 16), (17, 4)])
def test_fp8_kv_decode_split_boundaries_use_noncontiguous_pages(batch, expected_splits):
    require_fp8_kv_runtime()
    from src.cache.attention import fp8_kv_attention
    from src.cache.kernels import quantize_store
    from src.cache.storage import decode_splits

    torch.manual_seed(23 + batch)
    heads, kv_heads, head_dim = 16, 8, 128
    length = 513
    pages = (length + 255) // 256
    pool, scales, tables = _fresh_storage(batch, pages, kv_heads, head_dim)
    assert decode_splits(batch, kv_heads) == expected_splits

    history_length = length - 1
    history = torch.randn(
        batch * history_length,
        2 * kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device="cuda",
    )
    history_key, history_value = history.split(kv_heads, dim=1)
    history_slots = torch.cat(
        [_physical_slots(tables, row, 0, history_length) for row in range(batch)]
    ).to(torch.int32)
    quantize_store(
        kv_heads,
        head_dim,
        history_key.stride(0),
        history_value.stride(0),
        "bfloat16",
    )(
        history_key,
        history_value,
        history_slots,
        pool[0, 0].reshape(-1, kv_heads, head_dim),
        pool[1, 0].reshape(-1, kv_heads, head_dim),
        scales[0, 0].reshape(-1, kv_heads),
        scales[1, 0].reshape(-1, kv_heads),
    )

    current = torch.randn(batch, 2 * kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    key, value = current.split(kv_heads, dim=1)
    query = torch.randn(batch, heads, head_dim, dtype=torch.bfloat16, device="cuda")
    slots = torch.cat(
        [_physical_slots(tables, row, history_length, length) for row in range(batch)]
    ).to(torch.int32)
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")
    offsets = lengths
    workspace = torch.empty(
        batch * heads * expected_splits * (head_dim + 2),
        dtype=torch.float32,
        device="cuda",
    )

    actual = fp8_kv_attention(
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
        1,
        False,
        0,
    )

    references = []
    for row in range(batch):
        cached_key, cached_value = _dequantized_row(pool, scales, tables, row, length)
        references.append(
            _scaled_dot_product_output(
                query[row : row + 1], cached_key, cached_value, causal=False
            )
        )
    _assert_close_to_sdpa(actual, torch.cat(references))


def test_fp8_kv_decode_rewrites_reused_slots_and_ignores_padding():
    require_fp8_kv_runtime()
    from src.cache.attention import fp8_kv_attention
    from src.cache.storage import decode_splits

    torch.manual_seed(31)
    batch, heads, kv_heads, head_dim = 2, 16, 8, 128
    length, pages = 1, 1
    pool, scales, tables = _fresh_storage(batch, pages, kv_heads, head_dim)
    query = torch.randn(batch, heads, head_dim, dtype=torch.bfloat16, device="cuda")
    qkv = torch.randn(batch, 2 * kv_heads, head_dim, dtype=torch.bfloat16, device="cuda")
    slots = tables[:, 0].contiguous() * 256
    lengths = torch.full((batch,), length, dtype=torch.int32, device="cuda")
    splits = decode_splits(batch, kv_heads)
    workspace = torch.empty(
        batch * heads * splits * (head_dim + 2), dtype=torch.float32, device="cuda"
    )

    def attend():
        key, value = qkv.split(kv_heads, dim=1)
        return fp8_kv_attention(
            query, key, value, pool, scales, slots, tables, lengths, lengths,
            workspace, 1, False, 0,
        )

    attend()
    first_slot = int(slots[0].item())
    padding_slot = int(slots[1].item())
    first_scale = scales[:, 0, first_slot].clone()
    padding_scale = scales[:, 0, padding_slot].clone()
    padding_payload = pool[:, 0, 1, 0].view(torch.uint8).clone()

    qkv.mul_(4)
    slots[1] = -1
    lengths[1] = 0
    tables[1].fill_(-1)
    actual = attend()

    cached_key, cached_value = _dequantized_row(pool, scales, tables, 0, length)
    reference = _scaled_dot_product_output(
        query[:1], cached_key, cached_value, causal=False
    )
    _assert_close_to_sdpa(actual[:1], reference)
    assert torch.count_nonzero(actual[1]).item() == 0
    key, value = qkv.split(kv_heads, dim=1)
    _assert_written_kv(pool, scales, slots[:1], key[:1], value[:1])
    torch.testing.assert_close(scales[:, 0, first_slot], first_scale * 4)
    torch.testing.assert_close(scales[:, 0, padding_slot], padding_scale, rtol=0, atol=0)
    assert torch.equal(pool[:, 0, 1, 0].view(torch.uint8), padding_payload)
