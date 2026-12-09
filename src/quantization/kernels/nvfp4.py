import torch
import torch.nn.functional as F


def prepare(weight, scales, alpha):
    from flashinfer import mm_bf16_fp4, prepare_bf16_fp4_weights

    if mm_bf16_fp4.has_backend("cute-dsl-native"):
        return "cute-dsl-native", None, None, None
    prepared = prepare_bf16_fp4_weights(weight, scales, alpha, backend="cute-dsl")
    return "cute-dsl", *prepared


@torch.library.custom_op("vllm_re::nvfp4_linear", mutates_args=("output",))
def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    alpha: torch.Tensor,
    output: torch.Tensor,
    backend: str,
) -> None:
    from flashinfer import mm_bf16_fp4

    m = x.shape[0]
    rows = (m + 63) // 64 * 64 if m > 32 else m
    padded = F.pad(x, (0, 0, 0, rows - m)) if rows != m else x
    result = output if rows == m else output.new_empty((rows, output.shape[1]))
    mm_bf16_fp4(
        padded, weight, scales, alpha, backend=backend, enable_pdl=False, out=result
    )
    if rows != m:
        output.copy_(result[:m])


@linear.register_fake
def _linear_fake(x, weight, scales, alpha, output, backend):
    return None
