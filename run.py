from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src import Engine

HERE = Path(__file__).resolve().parent

from src.cli import (
    add_quantization_args,
    cuda_sync,
    drain_engine,
    handle_hub_cli,
    load_config,
    merge_cli,
    print_bench_report,
    warmup_engine,
)

from src import EngineConfig, SamplingParams
from src.model_hub import resolve_model_path

DEFAULTS = {
    "model": "Qwen3-0.6B",
    "prompt": "Hello, my name is",
    "max_new_tokens": 200,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 20,
    "enforce_eager": True,
    "torch_compile": False,
    "enable_zos": False,
    "compile_mode": "reduce-overhead",
    "compile_dynamic": True,
    "dtype": "auto",
    "quantization": None,
    "kv_cache_dtype": "auto",
    "fp8_backend": "auto",
    "context_len": 4096,
    "max_num_seqs": 256,
    "max_num_batched_tokens": 8192,
    "mix_prefill_decode": True,
    "kvcache_block_size": 256,
    "prefix_backend": "hash",
    "gpu_memory_utilization": 0.9,
    "num_kvcache_blocks": 0,
    "tp_size": 1,
    "pp_size": 1,
    "dp_size": 1,
    "dp_routing": "prefix",
    "dp_routing_load_weight": 0.5,
    "dp_routing_max_imbalance": 16,
    "pp_layer_counts": None,
    "device_ids": None,
    "nccl_port": 29500,
    "master_addr": "127.0.0.1",
    "master_port": 29500,
    "nccl_ifname": "",
}


def _make_engine(cfg: dict) -> Engine:
    from src import Engine

    model_path = resolve_model_path(cfg["model"])
    print(f"Loading {model_path} ...")
    return Engine(
        EngineConfig(
            model=str(model_path),
            enforce_eager=cfg["enforce_eager"],
            torch_compile=cfg["torch_compile"],
            enable_zos=cfg["enable_zos"],
            compile_mode=cfg["compile_mode"],
            compile_dynamic=cfg["compile_dynamic"],
            dtype=cfg["dtype"],
            quantization=cfg["quantization"],
            kv_cache_dtype=cfg["kv_cache_dtype"],
            fp8_backend=cfg["fp8_backend"],
            context_len=cfg["context_len"],
            max_num_seqs=cfg["max_num_seqs"],
            max_num_batched_tokens=cfg["max_num_batched_tokens"],
            mix_prefill_decode=cfg["mix_prefill_decode"],
            kvcache_block_size=cfg["kvcache_block_size"],
            prefix_backend=cfg["prefix_backend"],
            gpu_memory_utilization=cfg["gpu_memory_utilization"],
            num_kvcache_blocks=cfg["num_kvcache_blocks"],
            tp_size=cfg["tp_size"],
            pp_size=cfg["pp_size"],
            dp_size=cfg["dp_size"],
            dp_routing=cfg["dp_routing"],
            dp_routing_load_weight=cfg["dp_routing_load_weight"],
            dp_routing_max_imbalance=cfg["dp_routing_max_imbalance"],
            pp_layer_counts=cfg["pp_layer_counts"],
            device_ids=cfg["device_ids"],
            nccl_port=cfg["nccl_port"],
            master_addr=cfg["master_addr"],
            master_port=cfg["master_port"],
            nccl_ifname=cfg["nccl_ifname"],
        )
    )


def _warmup(engine: Engine, prompt_lens: list[int]) -> float:
    warm_sp = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    return warmup_engine(
        prompt_lens,
        add_request=engine.add_request,
        drain=lambda: drain_engine(engine.has_unfinished, engine.step),
        sync=cuda_sync,
        sampling_params=warm_sp,
        vocab_size=engine.config.hf_config.vocab_size,
    )


def run_single(cfg: dict) -> None:
    engine = _make_engine(cfg)
    try:
        prompt = cfg["prompt"]
        token_ids = list(prompt) if isinstance(prompt, list) else engine.tokenizer.encode(prompt)
        warmup_s = _warmup(engine, [len(token_ids)])

        sp = SamplingParams(
            temperature=cfg["temperature"],
            top_p=cfg["top_p"],
            top_k=cfg["top_k"],
            max_tokens=cfg["max_new_tokens"],
        )
        seq = engine.add_request(token_ids, sp)

        cuda_sync()
        t0 = time.perf_counter()
        t_first = None
        while not seq.is_finished:
            engine.step()
            if t_first is None and seq.num_completion_tokens > 0:
                cuda_sync()
                t_first = time.perf_counter()
        cuda_sync()
        t_end = time.perf_counter()

        completion = seq.token_ids[seq.num_prompt_tokens :]
        text = engine.tokenizer.decode(completion)
        print(f"Prompt: {prompt}")
        print(f"{prompt}{text}")
        print_bench_report(
            (t_first - t0) if t_first is not None else None,
            len(completion),
            t_end - t0,
            decode_s=(t_end - t_first) if t_first is not None else None,
            warmup_s=warmup_s,
        )
    finally:
        engine.destroy()


def run_batch(cfg: dict) -> None:
    engine = _make_engine(cfg)
    try:
        prompts = [
            "Hello, my name is",
            "Once upon a time",
            "The capital of France is",
            "In machine learning,",
        ]
        encoded = [engine.tokenizer.encode(p) for p in prompts]
        warmup_s = _warmup(engine, [len(ids) for ids in encoded])
        baseline = engine.prefix_cache_stats() if engine.config.dp_size > 1 else None

        sp = SamplingParams(temperature=0.0, max_tokens=cfg["max_new_tokens"])
        seqs = [engine.add_request(ids, sp) for ids in encoded]

        cuda_sync()
        t0 = time.perf_counter()
        t_first = None
        while engine.has_unfinished():
            engine.step()
            if t_first is None and any(s.num_completion_tokens > 0 for s in seqs):
                cuda_sync()
                t_first = time.perf_counter()
        cuda_sync()
        t_end = time.perf_counter()

        n = 0
        for p, seq in zip(prompts, seqs):
            ids = seq.token_ids[seq.num_prompt_tokens :]
            n += len(ids)
            print(f"\n>>> {p}\n{engine.tokenizer.decode(ids)}")
        print_bench_report(
            (t_first - t0) if t_first is not None else None,
            n,
            t_end - t0,
            decode_s=(t_end - t_first) if t_first is not None else None,
            warmup_s=warmup_s,
        )
        print(f"Batch:  {len(prompts)} reqs, {n} completion tokens")
        if baseline is not None:
            s = engine.prefix_cache_stats()
            routed = s["routed"] - baseline["routed"]
            prefix_routed = s["prefix_routed"] - baseline["prefix_routed"]
            hit = s["actual_hit_tokens"] - baseline["actual_hit_tokens"]
            query = s["actual_query_tokens"] - baseline["actual_query_tokens"]
            print(
                f"Route:  {s['policy']}  prefix_routed={prefix_routed}/{routed}  "
                f"hit={hit}/{query} tokens"
            )
    finally:
        engine.destroy()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run Qwen3 inference with vllm_re"
    )
    p.add_argument("--config", default=None, help="YAML 配置文件路径")
    p.add_argument("--model", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    cg_group = p.add_mutually_exclusive_group()
    cg_group.add_argument("--cg", action="store_true", help="启用 Decode CUDA Graph")
    cg_group.add_argument(
        "--eager", action="store_true", help="强制 eager 模式（关闭 Decode CUDA Graph）"
    )
    compile_group = p.add_mutually_exclusive_group()
    compile_group.add_argument("--compile", action="store_true", help="启用 prefill torch.compile")
    compile_group.add_argument(
        "--no-compile", action="store_true", help="关闭 prefill torch.compile"
    )
    p.add_argument(
        "--compile-mode", choices=("default", "reduce-overhead", "max-autotune"), default=None
    )
    p.add_argument(
        "--compile-dynamic",
        action="store_true",
        help="符号形状（一次编译覆盖任意长度，避免按长度重编译）",
    )
    p.add_argument(
        "--no-compile-dynamic",
        action="store_true",
        help="固定形状重放（仅离线固定长度；新长度会重编译）",
    )
    p.add_argument("--prefix-backend", choices=("none", "hash"), default=None)
    add_quantization_args(p)
    p.add_argument("--max-num-seqs", type=int, default=None)
    p.add_argument("--tp", type=int, default=None, help="张量并行度（机内多卡）")
    p.add_argument("--pp", type=int, default=None, help="流水线并行度（跨机/多卡）")
    p.add_argument("--dp", type=int, default=None, help="数据并行副本数（多卡吞吐）")
    p.add_argument(
        "--dp-routing",
        choices=("prefix", "round_robin"),
        default=None,
        help="按前缀和负载选副本（prefix），或轮询分发（round_robin）",
    )
    p.add_argument(
        "--dp-routing-load-weight",
        type=float,
        default=None,
        help="排队的 prefill token 权重，越小越倾向复用 KV（默认 0.5）",
    )
    p.add_argument(
        "--dp-routing-max-imbalance",
        type=int,
        default=None,
        help="与最空闲副本的在途请求数差值上限（默认 16，0 表示只选最空闲的副本）",
    )
    p.add_argument(
        "--pp-layer-counts",
        type=str,
        default=None,
        help="不均分 PP 每 stage 层数（逗号分隔，如 12,28）",
    )
    p.add_argument(
        "--device-ids",
        type=str,
        default=None,
        help="逗号分隔 GPU 映射（如 1,0）；长度应为 dp×tp×pp",
    )
    p.add_argument("--zos", action="store_true", help="启用单卡 ZOS")
    p.add_argument("--batch", action="store_true", help="运行批量推理演示")
    p.add_argument("--download", action="store_true")
    p.add_argument("--list", action="store_true")
    args = p.parse_args()

    if handle_hub_cli(args):
        return

    config_path = Path(args.config) if args.config else HERE / "config.yaml"
    cfg = load_config(config_path, DEFAULTS)
    merge_cli(
        cfg,
        args,
        (
            "model",
            "prompt",
            "max_new_tokens",
            "temperature",
            "top_p",
            "top_k",
            "prefix_backend",
            "quantization",
            "kv_cache_dtype",
            "fp8_backend",
            "max_num_seqs",
            "dp_routing",
            "dp_routing_load_weight",
            "dp_routing_max_imbalance",
        ),
    )
    if args.tp is not None:
        cfg["tp_size"] = args.tp
    if args.pp is not None:
        cfg["pp_size"] = args.pp
    if args.dp is not None:
        cfg["dp_size"] = args.dp
    if args.pp_layer_counts is not None:
        cfg["pp_layer_counts"] = [int(x) for x in args.pp_layer_counts.split(",")]
    if args.device_ids is not None:
        cfg["device_ids"] = [int(x) for x in args.device_ids.split(",")]
    if args.zos:
        cfg["enable_zos"] = True
    if args.cg:
        cfg["enforce_eager"] = False
    if args.eager:
        cfg["enforce_eager"] = True
    if args.compile:
        cfg["torch_compile"] = True
    if args.no_compile:
        cfg["torch_compile"] = False
    if args.compile_mode:
        cfg["compile_mode"] = args.compile_mode
    if args.compile_dynamic:
        cfg["compile_dynamic"] = True
    if args.no_compile_dynamic:
        cfg["compile_dynamic"] = False

    if args.batch:
        run_batch(cfg)
    else:
        run_single(cfg)


if __name__ == "__main__":
    main()
