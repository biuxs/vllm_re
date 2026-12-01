"""Replay identical token workloads across V3 snapshots and official vLLM."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch


def ids(length, row):
    return [100 + (i * 7919 + row * 97 + 10007) % 150000 for i in range(length)]


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, round((len(values) - 1) * q))]


CASES = {
    "decode1": (1, 128, 128, False, 384),
    "decode8": (8, 128, 128, False, 384),
    "decode17": (17, 128, 128, False, 384),
    "decode32": (32, 128, 128, False, 384),
    "decode64": (64, 128, 128, False, 384),
    "decode128": (128, 128, 128, False, 384),
    "decode256": (256, 128, 128, False, 384),
    "decode8long": (8, 2048, 128, False, 384),
    "prefix128": (1, 1152, 16, False, 384),
    "prompt32": (1, 32, 16, False, 384),
    "prompt512": (1, 512, 16, False, 384),
    "prompt1024": (1, 1024, 16, False, 384),
    "prompt2048": (1, 2048, 16, False, 384),
    "prefill8": (8, 2048, 16, False, 384),
    "mixed8": (8, 128, 128, True, 384),
    "pressure": (8, 1024, 320, False, 40),
}


class V3:
    def __init__(self, args, pages):
        sys.path.insert(0, str(args.source))
        from src import Engine, EngineConfig, SamplingParams

        self.params = SamplingParams
        self.sampling = dict(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
        self.engine = Engine(
            EngineConfig(
                model=str(args.model),
                dtype="float16",
                context_len=4096,
                max_num_seqs=args.max_seqs,
                max_num_batched_tokens=512,
                num_kvcache_blocks=pages,
                kvcache_block_size=256,
                gpu_memory_utilization=0.85,
                prefix_backend=args.prefix,
                enforce_eager=False,
                torch_compile=True,
                enable_zos=True,
            )
        )
        self.seqs = {}
        self.preemptions = 0
        self.cached_tokens = 0
        original = self.engine.scheduler.preempt

        def preempt(seq):
            self.preemptions += 1
            return original(seq)

        self.engine.scheduler.preempt = preempt

    def add(self, key, prompt, count):
        self.seqs[key] = self.engine.add_request(
            prompt, self.params(**self.sampling, max_tokens=count, ignore_eos=True)
        )

    def step(self):
        self.engine.step()
        self.cached_tokens = max(self.cached_tokens, self.engine.last_num_cached_tokens)
        return {key: seq.token_ids[seq.num_prompt_tokens :] for key, seq in self.seqs.items()}

    def pending(self):
        return not self.engine.scheduler.is_finished()

    def reset(self):
        self.seqs.clear()
        self.preemptions = 0
        self.cached_tokens = 0

    def close(self):
        self.engine.destroy()


class Official:
    def __init__(self, args, pages):
        from vllm import LLM, SamplingParams

        self.params = SamplingParams
        self.sampling = {
            k: v
            for k, v in dict(
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p
            ).items()
            if v is not None
        }
        self.llm = LLM(
            model=str(args.model),
            dtype="float16",
            kv_cache_dtype="auto",
            quantization=None,
            tensor_parallel_size=1,
            max_model_len=4096,
            max_num_seqs=args.max_seqs,
            max_num_batched_tokens=512,
            gpu_memory_utilization=0.85,
            block_size=256,
            num_gpu_blocks_override=pages,
            enable_prefix_caching=args.prefix == "hash",
            enable_chunked_prefill=True,
            enforce_eager=False,
            async_scheduling=True,
            max_cudagraph_capture_size=args.max_seqs,
            skip_tokenizer_init=True,
            disable_log_stats=True,
            seed=17,
        )
        self.engine = self.llm.llm_engine
        self.outputs = {}
        self.keys = {}
        self.preemptions = None
        self.cached_tokens = 0

    def add(self, key, prompt, count):
        self.engine.add_request(
            str(key),
            {"prompt_token_ids": prompt},
            self.params(**self.sampling, max_tokens=count, ignore_eos=True, detokenize=False),
        )
        self.keys[str(key)] = key
        self.outputs[key] = []

    def step(self):
        for output in self.engine.step():
            self.outputs[self.keys[output.request_id]] = list(output.outputs[0].token_ids)
            self.cached_tokens = max(self.cached_tokens, output.num_cached_tokens or 0)
        return self.outputs

    def pending(self):
        return self.engine.has_unfinished_requests()

    def reset(self):
        self.outputs.clear()
        self.keys.clear()
        self.cached_tokens = 0

    def close(self):
        self.engine.engine_core.shutdown()


def run(adapter, case):
    batch, prompt_len, count, mixed, _ = CASES[case]
    adapter.reset()
    if case == "prefix128":
        adapter.add(-1, ids(1024, 0), 2)
        while adapter.pending():
            adapter.step()
        adapter.reset()
    first = {}
    last = {}
    seen = {}
    starts = {}
    wanted = {}
    torch.cuda.synchronize()
    start = time.perf_counter()

    def add(row, length, output):
        starts[row] = time.perf_counter()
        wanted[row] = output
        adapter.add(row, ids(length, row), output)

    for row in range(batch):
        add(row, prompt_len, count)
    arrived = False
    outputs = {}
    while adapter.pending():
        outputs = adapter.step()
        now = time.perf_counter()
        for key, tokens in outputs.items():
            n = len(tokens)
            if n > seen.get(key, 0):
                first.setdefault(key, now)
                last[key] = now
                seen[key] = n
        if mixed and not arrived and all(seen.get(row, 0) >= 4 for row in range(batch)):
            for row in range(batch, batch * 2):
                add(row, 2048, 64)
            arrived = True
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    assert {key: len(tokens) for key, tokens in outputs.items()} == wanted
    ordered = [list(outputs[key]) for key in sorted(wanted)]
    return dict(
        wall_ms=wall * 1000,
        output_tokens=sum(wanted.values()),
        output_token_s=sum(wanted.values()) / wall,
        ttft_ms=[(first[key] - starts[key]) * 1000 for key in wanted],
        tpot_ms=[(last[key] - first[key]) * 1000 / (wanted[key] - 1) for key in wanted],
        preemptions=adapter.preemptions,
        max_cached_tokens_observed=adapter.cached_tokens,
        output_sha256=hashlib.sha256(json.dumps(ordered).encode()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["v3", "vllm"], required=True)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--cases", nargs="+", choices=CASES, default=[c for c in CASES if c != "prefix128"]
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--max-seqs", type=int, default=32)
    parser.add_argument("--prefix", choices=["none", "hash"], default="none")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if "prefix128" in args.cases and args.prefix != "hash":
        parser.error("prefix128 requires --prefix hash")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    torch.set_num_threads(1)
    torch.manual_seed(17)
    report = dict(
        args={
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        config=dict(
            dtype="float16",
            kv_dtype="float16",
            max_model_len=4096,
            max_num_seqs=args.max_seqs,
            max_num_batched_tokens=512,
            block_size=256,
            prefix_cache=args.prefix == "hash",
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            ignore_eos=True,
            tp=1,
            cuda_graph=True,
            compile=True,
            async_decode=True,
        ),
        packages={
            p: importlib.metadata.version(p)
            for p in (
                ["torch", "transformers", "vllm"]
                if args.engine == "vllm"
                else ["torch", "transformers", "flash-attn", "flashinfer-python"]
            )
        },
        gpu=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,clocks.sm,clocks.mem",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        method="Token IDs and arrival rule identical. Full workload warmups specified by args.warmup, then steady-state wall-clock. Mixed arrivals follow four outputs from every initial request. Tokenization, initialization and warmup excluded. Counts checked, cross-engine token hashes recorded without requiring bitwise equality.",
        cases=[],
    )
    if args.engine == "v3":
        report["source_sha256"] = {
            str(p.relative_to(args.source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((args.source / "src").rglob("*.py"))
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    adapter = None
    pages_active = None
    try:
        for case in args.cases:
            pages = CASES[case][-1]
            if pages != pages_active:
                if adapter is not None:
                    adapter.close()
                adapter = V3(args, pages) if args.engine == "v3" else Official(args, pages)
                pages_active = pages
            for _ in range(args.warmup):
                run(adapter, case)
            samples = [run(adapter, case) for _ in range(args.repeats)]
            row = dict(
                name=case,
                workload=CASES[case],
                samples=samples,
                median_ms=statistics.median(s["wall_ms"] for s in samples),
                output_token_s=statistics.median(s["output_token_s"] for s in samples),
                ttft_p50_ms=percentile([v for s in samples for v in s["ttft_ms"]], 0.5),
                tpot_p50_ms=percentile([v for s in samples for v in s["tpot_ms"]], 0.5),
            )
            report["cases"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(row), flush=True)
    finally:
        if adapter is not None:
            adapter.close()


if __name__ == "__main__":
    main()
