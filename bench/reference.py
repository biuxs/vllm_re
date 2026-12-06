"""Compare this engine and Transformers on identical teacher-forced histories."""

import argparse
import gc
import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


PROMPTS = [
    "请用中文简短介绍一下北京。",
    "The capital of France is",
    "请计算 23 + 19，并只给出结果。",
]


@torch.inference_mode()
def compare(model, dtype, count):
    from src import Engine, EngineConfig, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    engine = Engine(
        EngineConfig(
            model=str(model),
            dtype=dtype,
            context_len=1024,
            max_num_seqs=4,
            max_num_batched_tokens=512,
            num_kvcache_blocks=24,
            prefix_backend="none",
            enforce_eager=True,
        )
    )
    reference = (
        AutoModelForCausalLM.from_pretrained(
            model, dtype=getattr(torch, dtype), attn_implementation="eager", local_files_only=True
        )
        .to("cuda")
        .eval()
    )
    runner = engine._client.engine_core.executor.worker.model_runner
    sample = runner._sample_logits
    state = {}

    def capture(hidden, bs):
        # Greedy v4 bypasses _sample(); intercept before the LM-head decision.
        logits = runner.model.compute_logits(hidden)
        state["logits"] = logits[0].float().cpu()
        return torch.tensor([state["token"]], dtype=torch.int64, device=logits.device)

    rows = []
    try:
        for prompt in PROMPTS:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            seq = engine.add_request(
                ids, SamplingParams(temperature=0, max_tokens=count, ignore_eos=True)
            )
            runner._sample_logits = capture
            cache = None
            inputs = torch.tensor([ids], device="cuda")
            tokens, steps = [], []
            for index in range(count):
                out = reference(inputs, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                expected = out.logits[0, -1].float().cpu()
                chosen = int(expected.argmax())
                state["token"] = chosen
                engine.step()
                actual = state["logits"]
                assert actual.isfinite().all() and expected.isfinite().all()
                expected_cached = 0 if seq.is_finished else len(seq) - 1
                assert seq.num_cached_tokens == expected_cached
                selected = int(actual.argmax())
                gap = (expected[chosen] - expected[selected]).item()
                other_gap = (actual[selected] - actual[chosen]).item()
                scale = max(abs(expected[chosen].item()), abs(actual[selected].item()))
                precision = 8 if dtype == "bfloat16" else 11
                ulp = 2.0 ** (math.frexp(scale)[1] - precision)
                steps.append(
                    dict(
                        step=index,
                        hf_token=chosen,
                        v3_token=selected,
                        max_abs=(actual - expected).abs().max().item(),
                        rmse=(actual - expected).square().mean().sqrt().item(),
                        cosine=torch.nn.functional.cosine_similarity(
                            actual[None], expected[None]
                        ).item(),
                        hf_candidate_gap=gap,
                        v3_candidate_gap=other_gap,
                        rounding_compatible_candidate_gaps=max(gap, other_gap) <= 2 * ulp,
                    )
                )
                tokens.append(chosen)
                inputs = torch.tensor([[chosen]], device="cuda")
            runner._sample_logits = sample
            free = engine.add_request(
                ids, SamplingParams(temperature=0, max_tokens=count, ignore_eos=True)
            )
            while not free.is_finished:
                engine.step()
            output = free.token_ids[free.num_prompt_tokens :]
            row = dict(
                dtype=dtype,
                prompt=prompt,
                prompt_tokens=len(ids),
                teacher_forced_steps=steps,
                hf_tokens=tokens,
                v3_free_tokens=output,
                hf_text=tokenizer.decode(tokens, skip_special_tokens=True),
                v3_text=tokenizer.decode(output, skip_special_tokens=True),
            )
            rows.append(row)
            print(
                dtype,
                prompt,
                "argmax differences",
                sum(s["hf_token"] != s["v3_token"] for s in steps),
                flush=True,
            )
    finally:
        runner._sample_logits = sample
        engine.destroy()
        del reference
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dtypes", nargs="+", default=["float16", "bfloat16"])
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = dict(model=str(args.model), cases=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for dtype in args.dtypes:
        report["cases"].extend(compare(args.model, dtype, args.tokens))
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
