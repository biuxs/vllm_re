"""Offline request timing for batching, mixed arrivals and GPU execution."""

import gc
import time

import torch

from common import Report, ROOT, finish_sample, request_metrics, setup, token_ids
from src import Engine, EngineConfig, SamplingParams


def create(args, batch, length, mode):
    context = max(length, args.long_prompt if args.suite == "mixed" else length)
    context += args.output_tokens + 16
    capacity = batch * (2 if args.suite == "mixed" else 1)
    block = 256
    pages = capacity * ((context + block - 1) // block) + 8
    config = dict(
        model=str(args.model),
        dtype=args.dtype,
        context_len=context,
        max_num_seqs=capacity,
        max_num_batched_tokens=args.budget,
        mix_prefill_decode=args.suite != "decode" and not args.no_mix,
        prefix_backend="none",
    )
    config.update(
        kvcache_block_size=block,
        num_kvcache_blocks=pages,
        enforce_eager=mode == "eager",
        torch_compile=mode in ("compile", "zos"),
        enable_zos=mode == "zos",
    )
    return Engine(EngineConfig(**config))


def run_sample(engine, args, batch, length):
    vocab = engine.config.hf_config.vocab_size
    prompts = [token_ids(length, row, vocab) for row in range(batch)]
    long_prompts = [token_ids(args.long_prompt, row + batch, vocab) for row in range(batch)]
    params = SamplingParams(temperature=0, max_tokens=args.output_tokens, ignore_eos=True)
    seqs, starts, first, last, seen = [], {}, {}, {}, {}
    client = engine._client
    core = getattr(client, "engine_core", None)
    controller = getattr(core, "async_decode", None)
    before = dict(controller.stats) if controller is not None else {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    def add(prompt):
        submitted = time.perf_counter()
        seq = engine.add_request(prompt, params)
        seqs.append(seq)
        starts[seq.seq_id] = submitted

    for prompt in prompts:
        add(prompt)
    arrived = False
    decode_start = None
    decode_start_counts = None
    while not engine.scheduler.is_finished():
        engine.step()
        now = time.perf_counter()
        for seq in seqs:
            key, count = seq.seq_id, seq.num_completion_tokens
            if count > seen.get(key, 0):
                first.setdefault(key, now)
                last[key] = now
                seen[key] = count
        if (
            args.suite == "decode"
            and decode_start is None
            and all(s.num_completion_tokens > 0 for s in seqs)
        ):
            # All prefills finish before decode (set by the caller).
            torch.cuda.synchronize()
            decode_start = time.perf_counter()
            decode_start_counts = sum(s.num_completion_tokens for s in seqs)
        if (
            args.suite == "mixed"
            and not arrived
            and all(s.num_completion_tokens >= args.arrival_after for s in seqs)
        ):
            for prompt in long_prompts:
                add(prompt)
            arrived = True
    torch.cuda.synchronize()
    end = time.perf_counter()
    requests, outputs = [], []
    for row, seq in enumerate(seqs):
        key, count = seq.seq_id, seq.num_completion_tokens
        assert count == args.output_tokens, (count, args.output_tokens)
        requests.append(
            request_metrics(
                first[key],
                last[key],
                starts[key],
                count,
                group="late" if row >= batch else "initial",
            )
        )
        outputs.append(seq.token_ids[seq.num_prompt_tokens :])
    extra = {}
    if args.suite == "decode":
        remaining = sum(s.num_completion_tokens for s in seqs) - decode_start_counts
        extra.update(
            decode_ms=(end - decode_start) * 1000,
            decode_output_token_s=remaining / (end - decode_start),
            decode_step_ms=(end - decode_start) * 1000 / (args.output_tokens - 1),
        )
    if controller is not None:
        extra["zos_counters"] = {k: value - before[k] for k, value in controller.stats.items()}
    return finish_sample(start, requests, outputs, end=end, **extra)


def run(args):
    setup()
    report = Report(args)
    report.data["method"] = (
        "Offline token-ID workloads; greedy, ignore_eos; initialization, "
        "warmup and tokenization excluded. CPU-visible tokens timestamped after each Engine.step. "
        "Each request starts before add_request. Mixed requests arrive after initial requests "
        "each produce arrival_after tokens. Pure decode starts after every prefill completes."
    )
    modes = args.modes
    for batch in args.batches:
        for length in args.prompt_lengths:
            expected = None
            for mode in modes:
                engine = create(args, batch, length, mode)
                report.data.setdefault("resolved_configs", []).append(
                    {k: v for k, v in vars(engine.config).items() if k != "hf_config"}
                )
                try:
                    for _ in range(args.warmup):
                        run_sample(engine, args, batch, length)
                    samples = [run_sample(engine, args, batch, length) for _ in range(args.repeats)]
                    hashes = {s["output_sha256"] for s in samples}
                    assert len(hashes) == 1, "greedy outputs changed between repeats"
                    if expected is None:
                        expected = samples[0]["output_sha256"]
                    assert expected == samples[0]["output_sha256"], "execution modes disagree"
                    report.add(
                        dict(suite=args.suite, batch=batch, prompt_tokens=length, mode=mode),
                        samples,
                    )
                finally:
                    engine.destroy()
                    del engine
                    gc.collect()
                    torch.cuda.empty_cache()
    return report
