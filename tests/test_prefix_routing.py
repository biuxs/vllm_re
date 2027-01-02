import msgspec
import pytest

from src.control.router import PrefixAwareRouter, prompt_block_hashes
from src.control.scheduler import Scheduler
from src.data import EngineCoreOutput, KVManager, Sequence
from src.data.prefix import KVCacheEvent, KVEventKind
from src.sampling_params import SamplingParams

BS = 4
PREFIX = 16  # 4 个满块


def _seq(tokens, max_tokens=2):
    return Sequence.from_prompt(
        list(tokens), block_size=BS, sampling=SamplingParams(max_tokens=max_tokens)
    )


def _prefix(group):
    return [group * 1000 + i for i in range(PREFIX)]


def _replica(num_blocks=32, max_num_batched_tokens=64):
    kv = KVManager(num_blocks=num_blocks, block_size=BS, prefix_backend="hash")
    kv.enable_events()
    return Scheduler(
        kv, max_num_seqs=8, max_num_batched_tokens=max_num_batched_tokens, eos_token_id=-1
    )


def _step(sched):
    batch = sched.schedule()
    return sched.update(batch, [7] * len(batch.prefills), [7] * len(batch.decodes))


def _drive(router, replicas):
    while any(not s.is_finished() for s in replicas):
        for rank, sched in enumerate(replicas):
            if sched.is_finished():
                continue
            outputs = _step(sched)
            router.apply_events(rank, sched.kv.drain_events())
            router.on_outputs(outputs)


def _submit(router, replicas, seqs):
    for seq in seqs:
        replicas[router.route(seq)].add(seq)


def _apply(keys, events):
    for ev in events:
        if ev.kind == KVEventKind.STORED:
            keys.update(ev.block_hashes)
        else:
            keys.difference_update(ev.block_hashes)


def test_index_events_mirror_keyset_through_eviction():
    sched = _replica(num_blocks=6, max_num_batched_tokens=32)
    keys: set[int] = set()
    removed = 0
    for i in range(6):
        sched.add(_seq([i * 100 + t for t in range(10)], max_tokens=3))
        while not sched.is_finished():
            _step(sched)
            events = sched.kv.drain_events()
            removed += sum(len(e.block_hashes) for e in events if e.kind == KVEventKind.REMOVED)
            _apply(keys, events)
            assert keys == set(sched.kv.index.hash_to_block_id)
    assert removed > 0


def test_events_disabled_by_default():
    kv = KVManager(num_blocks=8, block_size=BS, prefix_backend="hash")
    sched = Scheduler(kv, max_num_seqs=4, max_num_batched_tokens=32, eos_token_id=-1)
    sched.add(_seq(range(9)))
    while not sched.is_finished():
        _step(sched)
    assert kv.drain_events() == []
    assert kv.index.hash_to_block_id


def test_router_hashes_match_engine_index():
    sched = _replica()
    seq = _seq(_prefix(3) + [1, 2])
    sched.add(seq)
    while not sched.is_finished():
        _step(sched)
    assert set(prompt_block_hashes(seq.token_ids[:18], BS)) <= set(sched.kv.index.hash_to_block_id)


def test_kv_event_wire_roundtrip_keeps_uint64():
    class Msg(msgspec.Struct):
        kv_events: list[KVCacheEvent]

    big = 2**64 - 1
    wire = msgspec.msgpack.encode(Msg([KVCacheEvent(int(KVEventKind.STORED), [big, 5])]))
    assert msgspec.msgpack.decode(wire, type=Msg).kv_events[0].block_hashes == [big, 5]


def test_shared_prefix_colocates_before_any_report():
    router = PrefixAwareRouter(2, BS)
    a = router.route(_seq(_prefix(0) + [1, 2]))
    b = router.route(_seq(_prefix(0) + [3, 4]))
    c = router.route(_seq(_prefix(1) + [5, 6]))
    assert a == b
    assert c != a
    assert router.stats()["prefix_routed"] == 1


def test_reported_cache_attracts_requests_until_removed():
    router = PrefixAwareRouter(2, BS)
    hashes = prompt_block_hashes(_prefix(0), BS)
    router.apply_events(1, [KVCacheEvent(int(KVEventKind.STORED), hashes)])
    seq = _seq(_prefix(0) + [9])
    assert router.route(seq) == 1
    router.forget(seq.seq_id)

    router.apply_events(1, [KVCacheEvent(int(KVEventKind.REMOVED), hashes[2:])])
    partial = _seq(_prefix(0) + [8])
    assert router.route(partial) == 1
    assert router.stats()["predicted_hit_tokens"] == PREFIX + 2 * BS
    router.forget(partial.seq_id)

    router.apply_events(1, [KVCacheEvent(int(KVEventKind.REMOVED), hashes[:2])])
    assert router.route(_seq(_prefix(0) + [7])) == 0


def test_imbalance_guard_spills_hot_prefix():
    router = PrefixAwareRouter(2, BS, load_weight=0.0, max_imbalance=2)
    placed = [router.route(_seq(_prefix(0) + [i])) for i in range(4)]
    assert placed == [0, 0, 1, 1]
    assert router.stats()["load_overrides"] == 1


def test_round_robin_policy_ignores_cache():
    router = PrefixAwareRouter(2, BS, policy="round_robin")
    assert [router.route(_seq(_prefix(0) + [i])) for i in range(4)] == [0, 1, 0, 1]
    assert router.stats()["predicted_hit_tokens"] == 0


def test_outputs_release_load_and_inflight_hashes():
    router = PrefixAwareRouter(2, BS)
    seq = _seq(_prefix(0) + [1, 2])
    r = router.route(seq)
    view = router.replicas[r]
    assert view.pending_prefill_tokens == 18 and view.num_inflight == 1
    router.on_outputs([EngineCoreOutput(seq_id=seq.seq_id)])  # 中间 chunk 不带 token
    assert view.pending_prefill_tokens == 18
    router.on_outputs([EngineCoreOutput(seq_id=seq.seq_id, new_token_ids=[7])])
    assert view.pending_prefill_tokens == 0 and view.num_inflight == 1
    assert not view.inflight
    router.on_outputs([EngineCoreOutput(seq_id=seq.seq_id, new_token_ids=[7], is_finished=True)])
    assert view.num_inflight == 0 and not view.inflight
    assert router.replica_of(seq.seq_id) is None


def test_duplicate_route_rejected():
    router = PrefixAwareRouter(2, BS)
    seq = _seq(range(5))
    router.route(seq)
    with pytest.raises(ValueError):
        router.route(seq)


def test_preemption_removes_published_prefix_without_recounting_prompt():
    sched = _replica()
    router = PrefixAwareRouter(2, BS)
    seq = _seq(_prefix(0) + [1])
    rank = router.route(seq)
    sched.add(seq)
    outputs = _step(sched)
    router.apply_events(rank, sched.kv.drain_events())
    router.on_outputs(outputs)
    assert router.replicas[rank].cached

    sched.preempt(sched.running.pop())
    router.apply_events(rank, sched.kv.drain_events())
    assert not router.replicas[rank].cached
    assert router.route(_seq(_prefix(0) + [2])) != rank
    _step(sched)
    assert sched.kv.num_query_tokens == PREFIX + 1


def test_full_prompt_hit_leaves_one_token_for_logits():
    replicas = [_replica(), _replica()]
    router = PrefixAwareRouter(2, BS)
    for _ in range(2):
        _submit(router, replicas, [_seq(_prefix(1), max_tokens=1)])
        _drive(router, replicas)
    assert router.stats()["predicted_hit_tokens"] == PREFIX - 1
    assert sum(s.kv.num_hit_tokens for s in replicas) == PREFIX - 1


def test_disabled_prefix_cache_and_zero_imbalance():
    for router in (
        PrefixAwareRouter(2, BS, prefix_caching=False),
        PrefixAwareRouter(2, BS, max_imbalance=0),
    ):
        assert [router.route(_seq(_prefix(0))) for _ in range(2)] == [0, 1]
        assert router.stats()["predicted_hit_tokens"] == 0


def test_prefill_load_can_outweigh_a_cache_hit():
    router = PrefixAwareRouter(2, BS)
    assert router.route(_seq(_prefix(0) + [1] * 32)) == 0
    assert router.route(_seq(_prefix(0))) == 1
    assert router.stats()["load_overrides"] == 1


def _two_wave_hits(policy, *, interleaved=False):
    replicas = [_replica(), _replica()]
    router = PrefixAwareRouter(2, BS, policy=policy)
    groups = range(4)
    # 首轮 A、C 在副本 0，B、D 在副本 1。
    _submit(router, replicas, [_seq(_prefix(g) + [g, 0]) for g in groups])
    _drive(router, replicas)
    before = sum(s.kv.num_hit_tokens for s in replicas)
    requests = [(g, i) for g in groups for i in range(1, 4)]
    if interleaved:
        requests.sort(key=lambda pair: pair[1])  # ABCD ABCD ABCD
    _submit(router, replicas, [_seq(_prefix(g) + [g, i]) for g, i in requests])
    _drive(router, replicas)
    after = sum(s.kv.num_hit_tokens for s in replicas)
    return after - before, router.stats()


def test_prefix_routing_finds_cache_across_replicas():
    prefix_hits, stats = _two_wave_hits("prefix")
    rr_hits, _ = _two_wave_hits("round_robin")
    assert prefix_hits == 12 * PREFIX
    assert rr_hits == 8 * PREFIX
    assert stats["prefix_routed"] == 12
    assert [v["routed"] for v in stats["replicas"]] == [8, 8]
    assert all(v["inflight"] == 0 and v["pending_prefill_tokens"] == 0 for v in stats["replicas"])


def test_round_robin_also_hits_when_request_order_repeats():
    for policy in ("round_robin", "prefix"):
        hits, _ = _two_wave_hits(policy, interleaved=True)
        assert hits == 12 * PREFIX
