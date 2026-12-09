from __future__ import annotations

import copy
import gc
import io
import tempfile
import uuid
from pathlib import Path
from contextlib import redirect_stdout

import torch

from ..config import EngineConfig
from ..data import SchedulerOutput
from ..distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_pp_group,
    init_distributed_environment,
    initialize_model_parallel,
    set_nccl_env,
    set_pp_layer_ranges,
)
from .kv_pool import KVPool
from .model_runner import ModelRunner
from .models.loader import init_context, load_model
from .models.qwen3 import Qwen3ForCausalLM
from .sampler import Sampler


class Worker:
    def __init__(
        self,
        config: EngineConfig,
        rank: int,
        tp_rank: int,
        pp_rank: int,
        local_rank: int | None = None,
    ):
        self.config = config
        self.rank = rank
        self.tp_rank = tp_rank
        self.pp_rank = pp_rank
        self.tp_size = config.tp_size
        self.pp_size = config.pp_size
        self.world_size = config.world_size

        self.local_rank = rank if local_rank is None else local_rank
        self.device = torch.device(f"cuda:{self._device_id()}")
        self.dtype = self._resolve_dtype()
        self.sampler: Sampler | None = None
        self.kv: KVPool | None = None
        self.model: torch.nn.Module | None = None
        self.is_last_pp = False
        self.model_runner: ModelRunner | None = None
        self.quantization_report: dict | None = None
        self._mem_baseline = 0

    def init_environment(self, init_method: str | None = None) -> None:
        # Leave interface selection to NCCL unless an interface was configured.
        set_nccl_env(self.config.nccl_ifname, disable_ib=not bool(self.config.nccl_ifname))

        if init_method is None:
            init_method = self.local_init_method(self.config, uuid.uuid4().hex)
        init_distributed_environment(
            world_size=self.world_size,
            rank=self.rank,
            local_rank=self._device_id(),
            backend="nccl" if self.world_size > 1 else "gloo",
            init_method=init_method,
        )
        torch.cuda.set_device(self.device)
        initialize_model_parallel(self.tp_size, self.pp_size, self.tp_rank, self.pp_rank)
        self.is_last_pp = get_pp_group().is_last_rank

        if self.config.pp_layer_counts is not None:
            counts = self.config.pp_layer_counts
            assert len(counts) == self.pp_size, "pp_layer_counts 长度须等于 pp_size"
            assert sum(counts) == self.config.hf_config.num_hidden_layers, (
                "pp_layer_counts 之和须等于模型层数"
            )
            set_pp_layer_ranges(counts)

    @staticmethod
    def local_init_method(config: EngineConfig, suffix: str) -> str:
        if config.world_size > 1 and config.master_addr not in ("", "127.0.0.1", "localhost"):
            return f"tcp://{config.master_addr}:{config.nccl_port}"
        return (Path(tempfile.gettempdir()) / f"vllm_re_rdv_{suffix}").as_uri()

    def _device_id(self) -> int:
        if self.config.device_ids is not None:
            return self.config.device_ids[self.rank]
        if self.world_size == 1 and self.local_rank == 0:
            return torch.device(self.config.device).index or 0
        return self.local_rank

    def initialize(self) -> None:
        model = self._load_model()
        if self.config.kv_cache_dtype == "fp8":
            from ..cache.attention import install_fp8_kv_attention

            install_fp8_kv_attention(model)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.model = model
        self.sampler = Sampler()
        self._mem_baseline = torch.cuda.memory_reserved()
        self.kv = self._make_kv()
        self.model_runner = ModelRunner(
            model, self.kv, self.sampler, config=self.config, device=self.device
        )

    def _resolve_dtype(self) -> torch.dtype:
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)
        dt = getattr(self.config.hf_config, "torch_dtype", None)
        return dt if isinstance(dt, torch.dtype) else torch.float16

    def _load_model(self) -> torch.nn.Module:
        if self.config.quantization != "none":
            from ..loading import load_model as load_quantized_model

            model, self.quantization_report = load_quantized_model(self.config, self.device, self.dtype)
            return model
        with init_context(self.dtype):
            model = Qwen3ForCausalLM(self.config.hf_config)
        load_model(model, self.config.model)
        return model.to(dtype=self.dtype, device=self.device).eval()

    def _allocate_kv(self, num_blocks: int) -> KVPool:
        return KVPool(
            self.config.hf_config,
            num_blocks=num_blocks,
            block_size=self.config.block_size,
            device=self.device,
            dtype=self.dtype,
            cache_dtype=self.config.kv_cache_dtype,
            max_num_seqs=self.config.max_num_seqs,
        )

    def _probe_cg_footprint(self) -> int:
        probe_config = copy.copy(self.config)
        probe_config.torch_compile = False
        kv = self._allocate_kv(8)
        with redirect_stdout(io.StringIO()):
            runner = ModelRunner(
                self.model, kv, self.sampler, config=probe_config, device=self.device
            )
        torch.cuda.synchronize()
        footprint = torch.cuda.memory_reserved() - self._mem_baseline
        runner.destroy()
        del runner, kv
        gc.collect()
        torch.cuda.empty_cache()
        return int(footprint)

    def _make_kv(self) -> KVPool:
        use_cg = not self.config.enforce_eager
        if self.config.num_kvcache_blocks > 0:
            num_blocks = self.config.num_kvcache_blocks
        else:
            if use_cg:
                reserve = self._probe_cg_footprint()
            elif self.config.kv_cache_dtype == "fp8":
                reserve = KVPool.decode_workspace_bytes(
                    self.config.hf_config, self.config.max_num_seqs
                )
            else:
                reserve = 0
            num_blocks = KVPool.auto_num_blocks(
                self.config.hf_config,
                block_size=self.config.block_size,
                dtype=self.dtype,
                device=self.device,
                gpu_memory_utilization=self.config.gpu_memory_utilization,
                reserve_bytes=reserve,
                cache_dtype=self.config.kv_cache_dtype,
            )
            self.config.num_kvcache_blocks = num_blocks
            if use_cg:
                print(
                    f"CG footprint measured: {reserve / 2**30:.3f} GiB; "
                    f"KV pool sized to remainder ({num_blocks} blocks)"
                )
        return self._allocate_kv(num_blocks)

    def get_kv_cache_size(self) -> int:
        assert self.kv is not None, "initialize() must be called first"
        return self.kv.num_blocks_total

    def reset_kv(self, prefix_backend: str | None = None) -> None:
        if self.model_runner is not None:
            self.model_runner.destroy()
            self.model_runner = None
        if prefix_backend is not None:
            self.config.prefix_backend = prefix_backend
        assert self.model is not None and self.sampler is not None
        self.kv = None
        gc.collect()
        torch.cuda.empty_cache()
        self.kv = self._make_kv()
        self.model_runner = ModelRunner(
            self.model, self.kv, self.sampler, config=self.config, device=self.device
        )

    def execute_model(self, sched: SchedulerOutput) -> tuple[int, int] | None:
        assert self.model_runner is not None
        result = self.model_runner.run_forward(sched)
        if not self.is_last_pp:
            return None
        return result if self.model_runner.is_driver else None

    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]:
        assert self.model_runner is not None
        return self.model_runner.read_samples(n_p, n_d)

    def destroy_environment(self) -> None:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                pass
        if self.model_runner is not None:
            self.model_runner.destroy()
        self.model_runner = None
        self.kv = None
        self.model = None
        set_pp_layer_ranges(None)
        destroy_model_parallel()
        destroy_distributed_environment()
