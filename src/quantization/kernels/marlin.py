from functools import cache
from importlib.metadata import distribution

import torch

UINT4_BIAS8 = 1125899907892224
BACKEND_VERSION = "0.32.0"


@cache
def load_backend():
    package = distribution("vllm")
    if package.version != BACKEND_VERSION:
        raise RuntimeError(f"V6 Marlin adapter requires vllm=={BACKEND_VERSION}")
    root = package.locate_file("vllm")
    extension = next(root.glob("_C_stable_libtorch*.so"), None)
    if extension is None:
        raise RuntimeError("Marlin requires the Linux CUDA extension from the vLLM wheel")
    torch.ops.load_library(str(extension))


def repack(weight, scales):
    load_backend()
    k, n = weight.shape[0] * 8, weight.shape[1]
    packed = torch.ops._C.gptq_marlin_repack(weight.contiguous(), k, n, 4, False)
    if scales.shape[0] == 1:
        # Marlin uses the channelwise layout when a rank owns just one K group.
        permutation = [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)]
    else:
        permutation = [i + 8 * j for i in range(8) for j in range(8)]
    return packed, scales.reshape(-1, len(permutation))[:, permutation].reshape(-1, n).contiguous()


@torch.library.custom_op("vllm_re::gptq_marlin", mutates_args=("workspace", "out"))
def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    workspace: torch.Tensor,
    out: torch.Tensor,
) -> None:
    torch.ops._C.marlin_gemm(
        x,
        out,
        weight,
        None,
        scales,
        None,
        None,
        None,
        workspace,
        UINT4_BIAS8,
        x.shape[0],
        scales.shape[1],
        x.shape[1],
        False,
        True,
        False,
    )


@linear.register_fake
def _linear_fake(x, weight, scales, workspace, out):
    return None
