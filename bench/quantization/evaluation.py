"""Run standard lm-evaluation-harness tasks through vllm_re or vLLM."""

import argparse
import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.quantization.common import (
    OUT,
    add_engine_argument,
    benchmark_hash,
    checkpoint_identity,
    source_hash,
)
from bench.quantization.backends import official_quantization


def pending_code_score(doc, results):
    return {"pass@1": 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_engine_argument(parser)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--scheme", choices=("none", "fp8", "nvfp4", "gptq"))
    parser.add_argument("--fp8-backend", choices=("auto", "reference"), default="auto")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "fp8"), default="auto")
    parser.add_argument("--tasks", nargs="+", default=["arc_challenge", "gsm8k_cot_zeroshot"])
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--sample-ids", type=Path, help="JSON mapping task names to held-out document IDs"
    )
    parser.add_argument("--fewshot", type=int)
    parser.add_argument("--context-len", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--pages", type=int, default=128)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--compile", action="store_true", help="Compile prefill on the local engine")
    parser.add_argument("--allow-code", action="store_true")
    parser.add_argument("--lengths", nargs="+", type=int, default=[4096])
    parser.add_argument("--out", type=Path, default=OUT / "eval.json")
    args = parser.parse_args()
    if not 0 < args.max_tokens < args.context_len:
        parser.error("max-tokens must be positive and smaller than context-len")
    from lm_eval import evaluator, utils

    torch.set_num_threads(2)
    if args.allow_code:
        os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    tasks = []
    for name in args.tasks:
        if name == "humaneval_plus_instruct":
            from lm_eval.tasks._yaml_loader import load_yaml

            config = load_yaml(
                Path(evaluator.__file__).parent / "tasks/humaneval/humaneval_instruct.yaml"
            )
            config.update(
                task=name,
                dataset_path="evalplus/humanevalplus",
                doc_to_target="{{task_id}}",
                process_results=pending_code_score,
                metric_list=[{"metric": "pass@1", "aggregation": "mean", "higher_is_better": True}],
            )
            tasks.append(config)
        else:
            tasks.append(name)
    if args.engine == "local":
        from bench.quantization.eval_model import LocalLM

        model = LocalLM(args)
    else:
        os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
        from lm_eval.models.vllm_causallms import VLLM

        _, quantization, _ = official_quantization(args)
        model = VLLM(
            pretrained=str(args.model),
            dtype="bfloat16",
            batch_size=args.batch,
            max_model_len=args.context_len,
            max_gen_toks=args.max_tokens,
            quantization=quantization,
            kv_cache_dtype="fp8_per_token_head" if args.kv_cache_dtype == "fp8" else "auto",
            attention_config={"backend": "TRITON_ATTN"} if args.kv_cache_dtype == "fp8" else None,
            gpu_memory_utilization=0.6,
            enable_prefix_caching=False,
            max_num_seqs=args.batch,
            max_num_batched_tokens=512,
            num_gpu_blocks_override=args.pages + 1,
            block_size=256,
            max_cudagraph_capture_size=args.batch,
            disable_log_stats=True,
            enable_thinking=False,
            seed=17,
        )
    try:
        result = evaluator.simple_evaluate(
            model=model,
            model_args={"tokenizer": str(args.model)},
            tasks=tasks,
            limit=args.limit,
            samples=json.loads(args.sample_ids.read_text()) if args.sample_ids else None,
            num_fewshot=args.fewshot,
            apply_chat_template=not args.plain,
            gen_kwargs={"max_gen_toks": args.max_tokens, "do_sample": False},
            bootstrap_iters=1000,
            log_samples=True,
            confirm_run_unsafe_code=args.allow_code,
            random_seed=17,
            numpy_random_seed=17,
            torch_random_seed=17,
            fewshot_random_seed=17,
            metadata={"max_seq_lengths": args.lengths},
        )
        result["vllm_re"] = {
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "source_sha256": source_hash(Path(__file__).resolve().parents[2]),
            "benchmark_sha256": benchmark_hash(),
            "checkpoint": checkpoint_identity(args.model),
            "lm_eval": version("lm_eval"),
            "torch": torch.__version__,
            "observations": getattr(model, "observations", {}),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        generation = (
            args.out.with_suffix(".generation.json")
            if "humaneval_plus_instruct" in args.tasks
            else args.out
        )
        generation.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=utils.handle_non_serializable)
            + "\n"
        )
        if generation != args.out:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("score_code.py")),
                    "--reports",
                    str(generation),
                    "--out",
                    str(args.out),
                ],
                check=True,
            )
            result = json.loads(args.out.read_text())
        print(json.dumps(result["results"], indent=2))
    finally:
        if args.engine == "local":
            model.engine.destroy()


if __name__ == "__main__":
    main()
