import pytest

from src.config import validate_tensor_parallel_heads


@pytest.mark.parametrize("tp_size", [1, 2, 4, 8, 16, 32])
def test_tensor_parallel_accepts_divisible_or_replicated_qwen_heads(tp_size):
    validate_tensor_parallel_heads(
        num_attention_heads=32,
        num_key_value_heads=8,
        tp_size=tp_size,
    )


@pytest.mark.parametrize(
    ("attention_heads", "kv_heads", "tp_size", "message"),
    [
        (32, 8, 3, "num_attention_heads"),
        (48, 8, 6, "num_key_value_heads"),
        (48, 8, 12, "replicated"),
        (32, 0, 1, "positive"),
    ],
)
def test_tensor_parallel_rejects_incompatible_head_layout(
    attention_heads, kv_heads, tp_size, message
):
    with pytest.raises(ValueError, match=message):
        validate_tensor_parallel_heads(attention_heads, kv_heads, tp_size)
