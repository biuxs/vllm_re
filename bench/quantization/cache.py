"""Measure FP8 paged KV encoding and attention at a fixed shape."""

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.quantization.common import OUT, benchmark_hash, source_hash, timed_graph


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--query-tokens", type=int, default=1)
    parser.add_argument("--query-lengths", type=int, nargs="+")
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--splits", type=int)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT / "cache.json")
    args = parser.parse_args()
    from src.cache.kernels import paged_attention, quantize_store
    from src.cache.storage import decode_splits

    if (
        min(
            vars(args)[n]
            for n in (
                "batch",
                "context",
                "query_tokens",
                "heads",
                "kv_heads",
                "head_dim",
                "iterations",
            )
        )
        < 1
    ):
        parser.error("shape and iteration counts must be positive")
    if args.query_tokens > args.context or args.heads % args.kv_heads or args.head_dim % 16:
        parser.error(
            "query tokens must fit context; heads must divide into KV groups; head dim must be a multiple of 16"
        )
    qlens = args.query_lengths or [args.query_tokens] * args.batch
    if len(qlens) != args.batch or min(qlens) < 1 or max(qlens) > args.context:
        parser.error("query lengths must provide one positive length per request within context")
    if (args.splits is not None and args.splits < 1) or args.trials < 1:
        parser.error("splits and trials must be positive")
    torch.manual_seed(17)
    b, length, nq, h, kh, d = (
        args.batch,
        args.context,
        max(qlens),
        args.heads,
        args.kv_heads,
        args.head_dim,
    )
    pages = (length + 255) // 256
    capacity = b * pages * 256
    tables = torch.randperm(b * pages, device="cuda").int().view(b, pages)
    q = torch.randn(sum(qlens), h, d, dtype=torch.bfloat16, device="cuda")
    # The packed source reproduces the noncontiguous V view of a QKV projection.
    source = torch.randn(capacity, 2 * kh, d, dtype=q.dtype, device=q.device)
    k, v = source.split(kh, dim=1)
    kc, vc = (
        torch.empty((capacity, kh, d), dtype=torch.float8_e4m3fn, device=q.device) for _ in range(2)
    )
    ks, vs = (torch.empty((capacity, kh), device=q.device) for _ in range(2))
    all_slots = torch.arange(capacity, dtype=torch.int32, device=q.device)
    encode = quantize_store(kh, d, k.stride(0), v.stride(0), "bfloat16")
    encode(k, v, all_slots, kc, vc, ks, vs)
    pos = torch.arange(length, device=q.device)
    physical = tables[:, pos // 256].long() * 256 + pos % 256
    slots = torch.cat([physical[row, -count:] for row, count in enumerate(qlens)]).int()
    offsets = torch.tensor([0, *qlens], dtype=torch.int32, device=q.device).cumsum(0).int()
    lengths = (
        torch.arange(b + 1, dtype=torch.int32, device=q.device) * length
        if nq > 1
        else torch.full((b,), length, dtype=torch.int32, device=q.device)
    )
    output = torch.empty_like(q)
    splits = 1 if nq > 1 else args.splits or decode_splits(b, kh)
    attention = paged_attention(h, kh, d, 256, q.stride(0), "bfloat16", nq > 1, splits)
    workspace = torch.empty(b * h * splits * (d + 2), dtype=torch.float32, device=q.device)

    def attend():
        attention(
            q,
            kc,
            vc,
            ks,
            vs,
            tables,
            lengths,
            offsets if nq > 1 else lengths,
            slots,
            output,
            workspace,
            nq,
        )

    current_k = k[: sum(qlens)]
    current_v = v[: sum(qlens)]
    report = {
        "gpu": torch.cuda.get_device_name(),
        "source_sha256": source_hash(),
        "benchmark_sha256": benchmark_hash(),
        "shape": {
            "batch": b,
            "context": length,
            "query_tokens": nq,
            "query_lengths": qlens,
            "heads": h,
            "kv_heads": kh,
            "head_dim": d,
        },
        "kv_bytes": capacity * 2 * kh * (d + 4),
        "bf16_kv_bytes": capacity * 2 * kh * d * 2,
        "splits": splits,
    }
    if args.validate:
        scale = (k.abs().amax(-1).float() * (1 / 448)).clamp_min(1e-12)
        torch.testing.assert_close(ks, scale, rtol=0, atol=0)
        packed = (k.float() / scale[..., None]).clamp(-448, 448).to(kc.dtype)
        assert torch.equal(kc.view(torch.uint8), packed.view(torch.uint8))
        attend()
        key = (
            kc.view(torch.uint8)[physical].view(kc.dtype).float() * ks[physical, :, None]
        ).transpose(1, 2)
        value = (
            vc.view(torch.uint8)[physical].view(vc.dtype).float() * vs[physical, :, None]
        ).transpose(1, 2)
        reference, start = [], 0
        for row, count in enumerate(qlens):
            mask = pos[None, :] <= torch.arange(count, device=q.device)[:, None] + length - count
            reference.append(
                F.scaled_dot_product_attention(
                    q[start : start + count].transpose(0, 1).float(),
                    key[row],
                    value[row],
                    attn_mask=mask,
                    enable_gqa=True,
                ).transpose(0, 1)
            )
            start += count
        reference = torch.cat(reference)
        torch.testing.assert_close(output.float(), reference, rtol=0.04, atol=0.015)
        report["max_abs_error"] = (output.float() - reference).abs().max().item()

    def measure(fn):
        return [timed_graph(fn, repeats=args.iterations) for _ in range(args.trials)]

    report["attention_samples_ms"] = measure(attend)
    report["attention_ms"] = statistics.median(report["attention_samples_ms"])
    report["encode_store_samples_ms"] = measure(
        lambda: encode(current_k, current_v, slots, kc, vc, ks, vs)
    )
    report["encode_store_ms"] = statistics.median(report["encode_store_samples_ms"])
    if args.official:
        from importlib.metadata import version

        from vllm.v1.attention.ops.triton_unified_attention import unified_attention
        from vllm.v1.kv_cache_interface import KVQuantMode

        cache_shape = (b * pages, 256, kh, d)
        seq_lengths = torch.full((b,), length, device=q.device, dtype=torch.int32)
        segments = 16 if nq == 1 and b * kh <= 128 else None
        sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
        if (
            segments
            and torch.cuda.get_device_capability(q.device) == (12, 0)
            and b * kh * segments < sm_count
        ):
            segments = 64
        partial = torch.empty((b, h, segments or 1, d), device=q.device)
        maxima = torch.empty((b, h, segments or 1), device=q.device)
        sums = torch.empty_like(maxima)
        unit = torch.ones(1, device=q.device)

        def official():
            unified_attention(
                q,
                kc.view(cache_shape),
                vc.view(cache_shape),
                output,
                cu_seqlens_q=offsets,
                max_seqlen_q=nq,
                seqused_k=seq_lengths,
                max_seqlen_k=length,
                softmax_scale=d**-0.5,
                causal=True,
                window_size=(-1, -1),
                block_table=tables,
                softcap=0,
                q_descale=None,
                k_descale=unit,
                v_descale=unit,
                seq_threshold_3D=128 // kh,
                num_par_softmax_segments=segments,
                softmax_segm_output=partial if segments else None,
                softmax_segm_max=maxima if segments else None,
                softmax_segm_expsum=sums if segments else None,
                kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD,
                k_scale_cache=ks.view(b * pages, 256, kh),
                v_scale_cache=vs.view(b * pages, 256, kh),
            )

        # Restore the payload modified by the separate encoding measurement.
        encode(k, v, all_slots, kc, vc, ks, vs)
        if args.validate:
            official()
            torch.testing.assert_close(output.float(), reference, rtol=0.04, atol=0.015)
        samples = measure(official)
        report["official"] = {
            "version": version("vllm"),
            "segments": segments or 1,
            "attention_ms": statistics.median(samples),
            "attention_samples_ms": samples,
            "scope": "same payload, scales and page layout; attention only",
        }
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
