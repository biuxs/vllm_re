import weakref

from .block_manager import BlockManager
from .prefix import KVCacheEvent, KVEventRecorder, PrefixBackend, make_prefix_index
from .prefix.hash_index import HashPrefixIndex
from .sequence import Sequence


class KVManager:
    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        prefix_backend: PrefixBackend = "hash",
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be > 0, got {num_blocks}")

        self.block_size = block_size
        self.prefix_backend: PrefixBackend = prefix_backend
        self.num_blocks_total = num_blocks
        self.blocks = BlockManager(num_blocks, block_size)
        self.index = make_prefix_index(prefix_backend)

        owner = weakref.ref(self)

        def invalidate(bid):
            manager = owner()
            if manager is not None:
                manager.index.invalidate(bid, manager.blocks)

        self.blocks.on_evict = invalidate
        self.last_num_cached_tokens = 0
        # 累计命中统计：每次首次分配时计入请求长度和复用的前缀 token 数。
        self.num_query_tokens = 0
        self.num_hit_tokens = 0

    def enable_events(self) -> None:
        """让前缀索引记录增量事件；只有被定期 drain 的 DP 副本才应开启。"""
        if isinstance(self.index, HashPrefixIndex) and self.index.recorder is None:
            self.index.recorder = KVEventRecorder()

    def drain_events(self) -> list[KVCacheEvent]:
        if isinstance(self.index, HashPrefixIndex) and self.index.recorder is not None:
            return self.index.recorder.drain()
        return []

    @property
    def num_free(self) -> int:
        return self.blocks.num_free

    def _allocation(self, seq: Sequence, token_budget: int | None):
        hit = self.index.match(seq, self.blocks)
        cached = min(len(hit) * self.block_size, len(seq) - 1)
        end = len(seq) if token_budget is None else min(len(seq), cached + token_budget)
        pages = (end + self.block_size - 1) // self.block_size
        hit = hit[:pages]
        pinned = sum(bid in self.blocks.cached_ids for bid in hit)
        fits = pages - len(hit) <= self.blocks.available_slots - pinned
        return hit, cached, end, fits

    def allocate(self, seq: Sequence, token_budget: int | None = None) -> bool:
        hit, cached, end, fits = self._allocation(seq, token_budget)
        if not fits:
            return False
        for bid in hit:
            self.blocks.acquire_hit(bid)
        seq.block_table[:] = hit
        seq.num_cached_tokens = cached
        self.reserve([seq], [end])
        self.last_num_cached_tokens = len(hit) * self.block_size
        # 抢占后重新分配的序列已有生成 token，不重复计入原始 prompt。
        if seq.num_completion_tokens == 0:
            self.num_query_tokens += len(seq)
            self.num_hit_tokens += cached
        return True

    def reserve(self, seqs: list[Sequence], ends: list[int]) -> bool:
        required = [
            max(0, (end + self.block_size - 1) // self.block_size - len(seq.block_table))
            for seq, end in zip(seqs, ends)
        ]
        if sum(required) > self.blocks.available_slots:
            return False
        for seq, count in zip(seqs, required):
            seq.block_table.extend(self.blocks.allocate_fresh() for _ in range(count))
        return True

    def sync_prefix(self, seq: Sequence) -> None:
        if self.prefix_backend == "none" or seq.num_scheduled_tokens <= 0:
            return
        prev = seq.num_cached_tokens - seq.num_scheduled_tokens
        start = prev // self.block_size
        end = min(seq.num_full_blocks(), seq.num_cached_tokens // self.block_size)
        if start >= end:
            return
        self.index.publish(seq, end, self.blocks, start=start)

    def deallocate(self, seq: Sequence, *, publish: bool = True) -> None:
        n_full = (
            min(
                seq.num_full_blocks(),
                seq.num_cached_tokens // self.block_size,
                len(seq.block_table),
            )
            if publish
            else 0
        )
        if publish and n_full > 0 and self.prefix_backend != "none":
            self.index.publish(seq, n_full, self.blocks)

        published = set(seq.block_table[:n_full]) if n_full > 0 else set()
        for bid in list(seq.block_table):
            keep = bid in published and self.prefix_backend != "none"

            if (
                not keep
                and self.prefix_backend == "hash"
                and self.blocks.blocks[bid].ref_count == 1
            ):
                self.index.invalidate(bid, self.blocks)
            self.blocks.release_to_cached_or_free(bid, keep_cached=keep)

        seq.block_table.clear()
        seq.num_cached_tokens = 0
