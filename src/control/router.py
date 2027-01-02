"""DP 请求路由：把请求派发到最可能已缓存其前缀的副本。

每个副本在路由器里有一份近似的缓存视图：

* ``cached``：副本通过 KV 事件上报、``match`` 可以命中的块哈希；
* ``inflight``：已派发但还没完成 prefill 的请求将要写入的块哈希（乐观登记）。
  先后到达、共享前缀的请求因此在副本上报之前就会被派到一起；
  prefill 结束时撤掉登记，此时副本已经通过事件报回了真正发布的块。

选副本时比较 token 代价::

    cost = 需要新算的 prefill token + load_weight × 副本排队中的 prefill token

省下的 prefill 与要排队等待的 prefill 放在同一把尺子上。``load_weight < 1`` 偏向缓存
（省总算力），``= 1`` 偏向首 token 延迟。Decode 批量执行、单 token 代价低，不计入排队量，
改用在途请求数做限制：副本负载差达到 ``max_imbalance`` 后只向负载更低的副本派发，
避免热门前缀把一个副本压垮。代价相同时依次比在途请求数、命中长度和轮询顺序。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Iterable, Literal

from ..data import EngineCoreOutput, Sequence
from ..data.prefix import KVCacheEvent, KVEventKind
from ..data.prefix.hash_util import compute_block_hash

RoutingPolicy = Literal["round_robin", "prefix"]
ROUTING_POLICIES: tuple[str, ...] = ("round_robin", "prefix")


def prompt_block_hashes(token_ids: list[int], block_size: int) -> list[int]:
    """与 ``HashPrefixIndex`` 相同的满块链式哈希，跨进程结果一致。"""
    h = -1
    hashes: list[int] = []
    for i in range(len(token_ids) // block_size):
        h = compute_block_hash(token_ids[i * block_size : (i + 1) * block_size], h)
        hashes.append(h)
    return hashes


@dataclass
class ReplicaView:
    cached: set[int] = field(default_factory=set)
    inflight: dict[int, int] = field(default_factory=dict)
    pending_prefill_tokens: int = 0
    num_inflight: int = 0
    num_routed: int = 0

    def match_blocks(self, hashes: list[int]) -> int:
        # 链式哈希：第 i 块命中意味着前 i 块内容都相同，遇到第一个缺失即可停止。
        n = 0
        for h in hashes:
            if h not in self.cached and h not in self.inflight:
                break
            n += 1
        return n


@dataclass
class _Routed:
    replica: int
    hashes: list[int]
    prefill_tokens: int  # 第一个采样 token 返回前视为仍在排队


class PrefixAwareRouter:
    def __init__(
        self,
        num_replicas: int,
        block_size: int,
        *,
        policy: RoutingPolicy = "prefix",
        prefix_caching: bool = True,
        load_weight: float = 0.5,
        max_imbalance: int | None = 16,
    ) -> None:
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if policy not in ROUTING_POLICIES:
            raise ValueError(f"routing policy must be one of {ROUTING_POLICIES}, got {policy!r}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if not isfinite(load_weight) or load_weight < 0:
            raise ValueError(f"load_weight must be finite and >= 0, got {load_weight}")
        if max_imbalance is not None and max_imbalance < 0:
            raise ValueError(f"max_imbalance must be >= 0, got {max_imbalance}")
        self.num_replicas = num_replicas
        self.block_size = block_size
        self.policy = policy
        # 副本关闭前缀缓存时没有缓存可追，只按负载均衡。
        self.track_prefix = policy == "prefix" and prefix_caching
        self.load_weight = load_weight
        self.max_imbalance = max_imbalance
        self.replicas = [ReplicaView() for _ in range(num_replicas)]
        self._routed: dict[int, _Routed] = {}
        self._rr = 0
        self._stats = dict(
            routed=0,
            prefix_routed=0,
            load_overrides=0,
            query_tokens=0,
            predicted_hit_tokens=0,
        )

    def route(self, seq: Sequence) -> int:
        """选副本并登记请求；请求结束时须经 ``on_outputs`` 或 ``forget`` 释放。"""
        if seq.seq_id in self._routed:
            raise ValueError(f"seq {seq.seq_id} is already routed")
        hashes: list[int] = []
        if self.policy == "round_robin":
            replica, hit = self._rr, 0
        else:
            if self.track_prefix:
                hashes = prompt_block_hashes(seq.token_ids, self.block_size)
            replica, hit = self._pick(hashes, len(seq.token_ids))
        self._rr = (replica + 1) % self.num_replicas
        self._register(seq, replica, hashes, hit)
        return replica

    def _pick(self, hashes: list[int], n: int) -> tuple[int, int]:
        min_inflight = min(v.num_inflight for v in self.replicas)
        best_key: tuple[float, int, int] | None = None
        best = (self._rr, 0)
        max_hit = 0
        # 从轮询指针开始遍历，代价完全相同时退化为轮询。
        for k in range(self.num_replicas):
            r = (self._rr + k) % self.num_replicas
            view = self.replicas[r]
            # 引擎至少重算最后一个 token 来得到 logits，命中上限是 n - 1。
            hit = min(view.match_blocks(hashes) * self.block_size, n - 1) if hashes else 0
            max_hit = max(max_hit, hit)
            # 按派发后的差值检查。上限为 0 时只允许选择当前最空闲的副本。
            gap = view.num_inflight - min_inflight
            if self.max_imbalance is not None and gap > 0 and gap >= self.max_imbalance:
                continue
            cost = (n - hit) + self.load_weight * view.pending_prefill_tokens
            key = (cost, view.num_inflight, -hit)
            if best_key is None or key < best_key:
                best_key, best = key, (r, hit)
        if best[1] < max_hit:
            self._stats["load_overrides"] += 1
        return best

    def _register(self, seq: Sequence, replica: int, hashes: list[int], hit: int) -> None:
        n = len(seq.token_ids)
        rec = _Routed(replica=replica, hashes=hashes, prefill_tokens=n - hit)
        view = self.replicas[replica]
        view.pending_prefill_tokens += rec.prefill_tokens
        view.num_inflight += 1
        view.num_routed += 1
        for h in hashes:
            view.inflight[h] = view.inflight.get(h, 0) + 1
        self._routed[seq.seq_id] = rec

        self._stats["routed"] += 1
        self._stats["query_tokens"] += n
        self._stats["predicted_hit_tokens"] += hit
        if hit > 0:
            self._stats["prefix_routed"] += 1

    def apply_events(self, replica: int, events: Iterable[KVCacheEvent]) -> None:
        """按顺序应用副本上报的缓存变化，须先于同一消息里的完成输出处理。"""
        cached = self.replicas[replica].cached
        for ev in events:
            if ev.kind == KVEventKind.STORED:
                cached.update(ev.block_hashes)
            elif ev.kind == KVEventKind.REMOVED:
                cached.difference_update(ev.block_hashes)

    def on_outputs(self, outputs: Iterable[EngineCoreOutput]) -> None:
        for out in outputs:
            rec = self._routed.get(out.seq_id)
            if rec is None:
                continue
            if out.is_finished:
                self.forget(out.seq_id)
            elif out.new_token_ids and rec.prefill_tokens:
                self._finish_prefill(rec)

    def forget(self, seq_id: int) -> None:
        rec = self._routed.pop(seq_id, None)
        if rec is None:
            return
        self.replicas[rec.replica].num_inflight -= 1
        if rec.prefill_tokens:
            self._finish_prefill(rec)

    def _finish_prefill(self, rec: _Routed) -> None:
        # 首个采样结果到达后只信任副本上报的块，避免抢占时旧登记遮蔽淘汰事件。
        view = self.replicas[rec.replica]
        view.pending_prefill_tokens -= rec.prefill_tokens
        rec.prefill_tokens = 0
        for h in rec.hashes:
            left = view.inflight[h] - 1
            if left > 0:
                view.inflight[h] = left
            else:
                del view.inflight[h]
        rec.hashes.clear()

    def has_unfinished(self) -> bool:
        return bool(self._routed)

    def clear(self) -> None:
        """副本退出后释放请求和缓存视图，保留累计统计。"""
        self._routed.clear()
        for view in self.replicas:
            view.cached.clear()
            view.inflight.clear()
            view.pending_prefill_tokens = 0
            view.num_inflight = 0

    def replica_of(self, seq_id: int) -> int | None:
        rec = self._routed.get(seq_id)
        return rec.replica if rec is not None else None

    def stats(self) -> dict:
        s: dict = dict(self._stats)
        s["policy"] = self.policy
        s["predicted_hit_rate"] = (
            s["predicted_hit_tokens"] / s["query_tokens"] if s["query_tokens"] else 0.0
        )
        s["replicas"] = [
            dict(
                routed=v.num_routed,
                inflight=v.num_inflight,
                pending_prefill_tokens=v.pending_prefill_tokens,
                cached_blocks=len(v.cached),
            )
            for v in self.replicas
        ]
        return s


__all__ = [
    "ROUTING_POLICIES",
    "PrefixAwareRouter",
    "ReplicaView",
    "RoutingPolicy",
    "prompt_block_hashes",
]
