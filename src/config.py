from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import isfinite

from transformers import AutoConfig, PretrainedConfig


def validate_tensor_parallel_heads(
    num_attention_heads: int, num_key_value_heads: int, tp_size: int
) -> None:
    if num_attention_heads <= 0 or num_key_value_heads <= 0 or tp_size <= 0:
        raise ValueError("attention heads, key/value heads, and tp_size must be positive")
    if num_attention_heads % tp_size:
        raise ValueError(
            f"num_attention_heads ({num_attention_heads}) must be divisible by "
            f"tp_size ({tp_size})"
        )
    if max(tp_size, num_key_value_heads) % min(tp_size, num_key_value_heads):
        raise ValueError(
            f"tp_size ({tp_size}) must divide num_key_value_heads "
            f"({num_key_value_heads}), or be divisible by it when KV heads are replicated"
        )


@dataclass
class EngineConfig:
    """引擎配置：调度器 / 内存 / 算子 / 采样参数。"""

    #  模型 
    model: str  # 本地模型路径

    #  调度器 
    context_len: int = 4096
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    mix_prefill_decode: bool = True  # True=decode优先混合调度，False=全prefill优先

    #  内存 
    kvcache_block_size: int = 256  # 必须是256的倍数（FA2 paged 约束）
    gpu_memory_utilization: float = 0.9
    num_kvcache_blocks: int = 0  # 0=自动按显存计算，>0=固定块数(基准测试用)
    prefix_backend: str = "hash"  # 前缀缓存后端: none / hash

    #  算子 
    enforce_eager: bool = True  # False=启用 Decode CUDA Graph
    torch_compile: bool = False  # True=prefill 首 chunk 走 torch.compile（全图编译，无 piecewise/静态 buffer copy）
    compile_mode: str = "reduce-overhead"  # torch.compile mode: default / reduce-overhead / max-autotune
    compile_dynamic: bool = True  # True=符号形状（一次编译覆盖任意长度，避免按长度重编译）；False=固定形状重放（仅离线固定长度，新长度会重编译 ~2-12s）
    dtype: str = "auto"

    #  运行时 
    device: str = "cuda:0"
    enable_zos: bool = False

    tp_size: int = 1
    pp_size: int = 1
    dp_size: int = 1
    nccl_port: int = 29500
    master_addr: str = "127.0.0.1"
    master_port: int = 29500
    device_ids: list[int] | None = None
    nccl_ifname: str = ""
    pp_layer_counts: list[int] | None = None
    quantization: str | None = None
    kv_cache_dtype: str = "auto"
    fp8_backend: str = "auto"
    dp_routing: str = "prefix"  # prefix / round_robin
    dp_routing_load_weight: float = 0.5  # 排队 prefill 相对重算 prefill 的权重
    dp_routing_max_imbalance: int = 16  # 在途请求数相对最空闲副本的差值上限
    hf_config: PretrainedConfig = field(init=False)

    def __post_init__(self) -> None:
        if min(self.tp_size, self.pp_size, self.dp_size) < 1:
            raise ValueError("tp_size / pp_size / dp_size must be >= 1")
        if self.enable_zos and self.num_gpus != 1:
            raise ValueError("ZOS currently supports one GPU")
        if self.device_ids is not None and (
            len(self.device_ids) != self.num_gpus
            or len(set(self.device_ids)) != self.num_gpus
            or any(device_id < 0 for device_id in self.device_ids)
        ):
            raise ValueError("device_ids must contain dp × tp × pp distinct non-negative GPU IDs")
        self.model = os.path.expanduser(self.model)
        if not os.path.isdir(self.model):
            raise FileNotFoundError(
                f"Model path not found: {self.model}. "
                "Use a local directory (e.g. ~/huggingface/Qwen3-0.6B)."
            )
        if self.kvcache_block_size <= 0 or self.kvcache_block_size % 256 != 0:
            raise ValueError("kvcache_block_size must be a positive multiple of 256 (FA2 paged)")
        if self.prefix_backend not in ("none", "hash"):
            raise ValueError(
                f"prefix_backend must be none|hash, got {self.prefix_backend!r}"
            )
        if self.dp_routing not in ("prefix", "round_robin"):
            raise ValueError(f"dp_routing must be prefix|round_robin, got {self.dp_routing!r}")
        if not isfinite(self.dp_routing_load_weight) or self.dp_routing_load_weight < 0:
            raise ValueError("dp_routing_load_weight must be finite and >= 0")
        if self.dp_routing_max_imbalance < 0:
            raise ValueError("dp_routing_max_imbalance must be >= 0")
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=True)
        validate_tensor_parallel_heads(
            self.hf_config.num_attention_heads,
            self.hf_config.num_key_value_heads,
            self.tp_size,
        )
        from .loading.metadata import resolve_quantization

        self.quantization = resolve_quantization(self.model, self.hf_config, self.quantization)
        if self.quantization != "none":
            if self.dtype not in ("auto", "bfloat16"):
                raise ValueError("Quantized weights require BF16 activations")
            self.dtype = "bfloat16"
        if self.kv_cache_dtype not in ("auto", "fp8"):
            raise ValueError("kv_cache_dtype must be auto or fp8")
        if self.fp8_backend not in ("auto", "reference"):
            raise ValueError("fp8_backend must be auto or reference")
        if self.pp_layer_counts is not None and (
            len(self.pp_layer_counts) != self.pp_size
            or any(count <= 0 for count in self.pp_layer_counts)
            or sum(self.pp_layer_counts) != self.hf_config.num_hidden_layers
        ):
            raise ValueError("pp_layer_counts must assign every model layer to a non-empty stage")
        if self.pp_size > self.hf_config.num_hidden_layers:
            raise ValueError("pp_size cannot exceed the number of model layers")
        self.context_len = min(
            self.context_len,
            getattr(self.hf_config, "max_position_embeddings", self.context_len),
        )

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pp_size

    @property
    def num_gpus(self) -> int:
        return self.dp_size * self.world_size

    @property
    def block_size(self) -> int:
        return self.kvcache_block_size
