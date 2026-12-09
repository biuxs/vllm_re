from dataclasses import dataclass

from .fp8 import FP8Linear
from .gptq import GPTQLinear
from .nvfp4 import NVFP4Linear

TARGETS = frozenset(
    {
        "lm_head",
        "qkv_proj",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "gate_up_proj",
        "down_proj",
    }
)


@dataclass(frozen=True)
class Scheme:
    linear: type
    alignment: int

    def accepts(self, name, weight):
        return (
            name in TARGETS
            and weight.ndim == 2
            and all(n % self.alignment == 0 for n in weight.shape)
        )

    def build(self, weight, bias=None, *, backend="auto"):
        if self.linear is GPTQLinear:
            raise ValueError("GPTQ needs offline calibration; use export.py --calibration")
        options = {"backend": backend} if self.linear is FP8Linear else {}
        return self.linear(weight, bias, **options)

    def restore(self, tensors, *, backend="auto", layout="marlin"):
        if self.linear is GPTQLinear:
            return GPTQLinear(
                tensors["weight_packed"],
                tensors["weight_scales"],
                tensors.get("bias"),
                layout=layout,
            )
        required = (
            {"weight_fp8", "weight_scale"}
            if self.linear is FP8Linear
            else {"weight_packed", "weight_scales", "weight_multiplier"}
        )
        if required - tensors.keys() or tensors.keys() - required - {"bias"}:
            raise ValueError("Quantized tensor fields do not match the checkpoint scheme")
        bias = tensors.get("bias")
        if self.linear is FP8Linear:
            return self.linear(
                tensors["weight_fp8"], bias, backend=backend, weight_scale=tensors["weight_scale"]
            )
        return self.linear(
            tensors["weight_packed"],
            bias,
            scales=tensors["weight_scales"],
            multiplier=tensors["weight_multiplier"],
        )


SCHEMES = {
    "fp8": Scheme(FP8Linear, 16),
    "nvfp4": Scheme(NVFP4Linear, 64),
    "gptq": Scheme(GPTQLinear, 128),
}


def get_scheme(name):
    try:
        return SCHEMES[name]
    except KeyError:
        raise ValueError(f"Unsupported quantization: {name}") from None
