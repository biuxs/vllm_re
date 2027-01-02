"""DP 前缀感知路由对照：同一分组前缀负载下比较 round_robin 与 prefix。

负载分两波：第一波每组一条请求，把各组前缀写进某个副本；第二波是同组的后续请求，
按组连续到达。只有被派到持有该组前缀的副本时，第二波请求才能复用 KV。

    python bench/prefix_routing.py --dp 2 --groups 8 --per-group 8 --prefix-len 2048
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
for path in (ROOT, BENCH):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from common_v4 import DEFAULT_MODEL, dummy_ids, parse_int_list  # noqa: E402


def _workload(groups: int, per_group: int, prefix_len: int, suffix_len: int):
    prefixes = [dummy_ids(prefix_len, salt=g + 1) for g in range(groups)]
    wave1 = [prefixes[g] + dummy_ids(suffix_len, salt=10_000 + g * 1000) for g in range(groups)]
    wave2 = [
        prefixes[g] + dummy_ids(suffix_len, salt=10_000 + g * 1000 + i)
        for g in range(groups)
        for i in range(1, per_group)
    ]
    return wave1, wave2


def _run_wave(engine, prompts, sp) -> float:
    t0 = time.perf_counter()
    for p in prompts:
        engine.add_request(p, sp)
    while engine.has_unfinished():
        engine.step()
    return time.perf_counter() - t0


def run_policy(policy: str, args) -> dict:
    from src import Engine, EngineConfig, SamplingParams

    engine = Engine(
        EngineConfig(
            model=args.model,
            dp_size=args.dp,
            dp_routing=policy,
            dp_routing_load_weight=args.load_weight,
            dp_routing_max_imbalance=args.max_imbalance,
            prefix_backend="hash",
            device_ids=parse_int_list(args.device_ids),
            num_kvcache_blocks=args.num_kvcache_blocks,
            context_len=max(4096, args.prefix_len + args.suffix_len + args.max_tokens),
            enforce_eager=not args.cg,
        )
    )
    try:
        sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
        # 预热用与负载无关的 token，避免污染前缀缓存。
        _run_wave(engine, [dummy_ids(64, salt=900_000 + i) for i in range(2 * args.dp)], sp)
        base = engine.prefix_cache_stats()

        wave1, wave2 = _workload(args.groups, args.per_group, args.prefix_len, args.suffix_len)
        t1 = _run_wave(engine, wave1, sp)
        mid = engine.prefix_cache_stats()
        t2 = _run_wave(engine, wave2, sp)
        end = engine.prefix_cache_stats()
    finally:
        engine.destroy()

    q2 = end["actual_query_tokens"] - mid["actual_query_tokens"]
    h2 = end["actual_hit_tokens"] - mid["actual_hit_tokens"]
    q_all = end["actual_query_tokens"] - base["actual_query_tokens"]
    h_all = end["actual_hit_tokens"] - base["actual_hit_tokens"]
    n2 = len(wave2)
    return dict(
        policy=policy,
        dp=args.dp,
        wave1_s=round(t1, 3),
        wave2_s=round(t2, 3),
        wave2_req_per_s=round(n2 / t2, 2) if t2 > 0 else None,
        wave2_hit_rate=round(h2 / q2, 4) if q2 else 0.0,
        total_hit_rate=round(h_all / q_all, 4) if q_all else 0.0,
        uncached_prompt_tokens=q_all - h_all,
        prefix_routed=end["prefix_routed"] - base["prefix_routed"],
        load_overrides=end["load_overrides"] - base["load_overrides"],
        routed_per_replica=[
            v["routed"] - b["routed"] for v, b in zip(end["replicas"], base["replicas"])
        ],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dp", type=int, default=2)
    p.add_argument("--device-ids", default=None)
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--per-group", type=int, default=8)
    p.add_argument("--prefix-len", type=int, default=2048)
    p.add_argument("--suffix-len", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--num-kvcache-blocks", type=int, default=0)
    p.add_argument("--load-weight", type=float, default=0.5)
    p.add_argument("--max-imbalance", type=int, default=16)
    p.add_argument("--policies", default="round_robin,prefix")
    p.add_argument("--cg", action="store_true", help="启用 Decode CUDA Graph")
    p.add_argument("--json", default=None, help="把结果追加写入该 JSONL 文件")
    args = p.parse_args()
    if args.dp < 2:
        raise SystemExit("prefix routing only matters with --dp >= 2")
    if args.groups < 1 or args.per_group < 2:
        p.error("use at least one group and two requests per group")
    if min(args.prefix_len, args.suffix_len, args.max_tokens) < 1:
        p.error("prefix, suffix and generation lengths must be positive")

    rows = [run_policy(policy, args) for policy in args.policies.split(",")]
    cols = (
        "policy",
        "wave2_s",
        "wave2_req_per_s",
        "wave2_hit_rate",
        "total_hit_rate",
        "uncached_prompt_tokens",
        "prefix_routed",
        "load_overrides",
        "routed_per_replica",
    )
    print("\n" + " | ".join(cols))
    for row in rows:
        print(" | ".join(str(row[c]) for c in cols))
    if args.json:
        with open(args.json, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
