"""Request and memory adapters for V6 and official vLLM."""

import os
import sys
from pathlib import Path

import torch

from bench.quantization.common import model_bytes, peak_rss_bytes


def reset_peak(worker=None):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def memory_stats(worker=None):
    torch.cuda.synchronize()
    result = {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "cpu_peak_rss_bytes": peak_rss_bytes(),
    }
    if worker is not None:
        runner = worker.model_runner
        result["model_bytes"] = model_bytes(runner.model)
        result["attention_backends"] = sorted(
            {g.backend.get_name() for groups in runner.attn_groups for g in groups}
        )
        result["linear_methods"] = sorted(
            {
                type(m.quant_method).__name__
                for m in runner.model.modules()
                if hasattr(m, "quant_method")
            }
        )
        pools = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in runner.kv_caches
        }
        result["kv_bytes"] = sum(pools.values())
    return result


class Local:
    def __init__(self, args):
        from src import Engine, EngineConfig, SamplingParams

        self.params = SamplingParams
        config = EngineConfig(
            model=str(args.model),
            quantization=args.scheme,
            kv_cache_dtype=args.kv_cache_dtype,
            fp8_backend=args.fp8_backend,
            dtype="bfloat16",
            context_len=args.context_len,
            max_num_seqs=args.max_seqs,
            max_num_batched_tokens=args.token_budget,
            num_kvcache_blocks=args.pages,
            prefix_backend="none",
            enforce_eager=args.mode == "eager",
            torch_compile=args.mode in ("compile", "zos"),
            enable_zos=args.mode == "zos",
        )
        self.scheme = config.quantization
        self.options = {
            "enforce_eager": config.enforce_eager,
            "torch_compile": config.torch_compile,
            "enable_zos": config.enable_zos,
            "context_len": config.context_len,
            "fp8_format": "W8A16" if self.scheme == "fp8" else None,
        }
        self.engine = Engine(config)
        self.worker = self.engine._client.engine_core.executor.worker
        report = self.worker.quantization_report or {"execution": "dense", "loading": "dense"}
        self.options.update(
            execution=report["execution"],
            loading=report["loading"],
        )
        self.reset()

    def reset(self):
        self.seqs = {}

    def add(self, row, prompt, count, ignore_eos=True):
        self.seqs[row] = self.engine.add_request(
            prompt, self.params(max_tokens=count, temperature=0, ignore_eos=ignore_eos)
        )

    def step(self):
        self.engine.step()
        return {row: s.token_ids[s.num_prompt_tokens :] for row, s in self.seqs.items()}

    def pending(self):
        return self.engine.has_unfinished()

    def reset_peak(self):
        reset_peak()

    def stats(self):
        result = memory_stats()
        kv = self.worker.kv
        storage = kv.storage
        result.update(
            model_bytes=model_bytes(self.worker.model),
            kv_bytes=kv.kv_cache.nbytes + (storage.scales.nbytes if storage else 0),
            attention_backends=["TileLang" if storage else "FlashAttention2"],
        )
        return result

    def close(self):
        self.engine.destroy()


def official_quantization(args):
    from transformers import AutoConfig

    from src.loading.metadata import read_manifest

    if read_manifest(args.model) is not None:
        raise ValueError(
            "Official vLLM requires dense weights or a standard HF quantized checkpoint"
        )
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    checkpoint = (getattr(config, "quantization_config", None) or {}).get("quant_method")
    scheme = args.scheme or checkpoint or "none"
    if scheme not in ("none", "fp8", "gptq"):
        raise ValueError("Official comparison supports --scheme none, fp8 or gptq")
    if checkpoint and checkpoint != scheme:
        raise ValueError(f"Checkpoint uses {checkpoint}; requested {scheme}")
    if scheme == "gptq" and checkpoint != "gptq":
        raise ValueError("GPTQ requires a calibrated Hugging Face GPTQ checkpoint")
    method = {"none": None, "gptq": "gptq", "fp8": "fp8_per_channel"}[scheme]
    return scheme, ("fp8" if checkpoint == "fp8" else method), config


class Official:
    def __init__(self, args):
        self.scheme, quantization, config = official_quantization(args)

        os.environ["PATH"] = (
            str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
        )
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        from vllm import LLM, SamplingParams
        from vllm._version import __commit_id__

        self.params = SamplingParams
        compiled = args.mode in ("compile", "zos")
        options = dict(
            model=str(args.model),
            tokenizer=str(args.model),
            dtype="bfloat16",
            quantization=quantization,
            kv_cache_dtype="fp8_per_token_head" if args.kv_cache_dtype == "fp8" else "auto",
            tensor_parallel_size=1,
            max_model_len=min(
                args.context_len, getattr(config, "max_position_embeddings", args.context_len)
            ),
            max_num_seqs=args.max_seqs,
            max_num_batched_tokens=args.token_budget,
            block_size=256,
            num_gpu_blocks_override=args.pages + 1,
            gpu_memory_utilization=0.7,
            enable_prefix_caching=False,
            enable_chunked_prefill=True,
            enforce_eager=args.mode == "eager",
            async_scheduling=args.mode == "zos",
            compilation_config={
                "mode": 3 if compiled else 0,
                "cudagraph_mode": "NONE" if args.mode == "eager" else "FULL_DECODE_ONLY",
            },
            max_cudagraph_capture_size=args.max_seqs,
            skip_tokenizer_init=True,
            disable_log_stats=True,
            seed=17,
        )
        attention = args.attention_backend
        if attention == "auto" and args.kv_cache_dtype == "fp8":
            attention = "TRITON_ATTN"
        if attention != "auto":
            options["attention_config"] = {"backend": attention}
        self.llm = LLM(**options)
        self.engine = self.llm.llm_engine
        actual = self.engine.vllm_config
        self.options = {
            **options,
            "actual_compilation_mode": actual.compilation_config.mode.name,
            "actual_cudagraph_mode": actual.compilation_config.cudagraph_mode.name,
            "actual_async_scheduling": actual.scheduler_config.async_scheduling,
            "fp8_format": "W8A8"
            if quantization == "fp8_per_channel"
            else "checkpoint-defined"
            if self.scheme == "fp8"
            else None,
            "vllm_commit": __commit_id__,
            "scheduler": "vLLM async" if args.mode == "zos" else "vLLM synchronous",
        }
        self.serial = 0
        self.reset()

    def reset(self):
        self.outputs, self.keys = {}, {}

    def add(self, row, prompt, count, ignore_eos=True):
        key = str(self.serial)
        self.serial += 1
        self.keys[key], self.outputs[row] = row, []
        self.engine.add_request(
            key,
            {"prompt_token_ids": prompt},
            self.params(max_tokens=count, temperature=0, ignore_eos=ignore_eos, detokenize=False),
        )

    def step(self):
        for output in self.engine.step():
            self.outputs[self.keys[output.request_id]] = list(output.outputs[0].token_ids)
        return self.outputs

    def pending(self):
        return self.engine.has_unfinished_requests()

    def reset_peak(self):
        self.llm.collective_rpc(reset_peak)

    def stats(self):
        return self.llm.collective_rpc(memory_stats)[0]

    def close(self):
        self.engine.engine_core.shutdown()
