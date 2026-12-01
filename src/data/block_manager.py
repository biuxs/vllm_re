from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Block: # 保存单张物理页的 CPU 侧共享和命中元数据
    ref_count: int = 0
    hash: int = -1
    token_ids: list[int] = field(default_factory=list) # 每个页独立记录 token IDs，用于校验哈希碰撞

    def update(self, h: int, token_ids: list[int]) -> None: # 登记一个已写满物理页所对应的哈希与输入 token
        self.hash = h
        self.token_ids = list(token_ids)

    def clear_meta(self) -> None: 
        self.hash = -1
        self.token_ids = []

    def reset(self) -> None:
        self.ref_count = 1
        self.clear_meta()

class BlockManager:  # 管理物理页在空闲、使用中、可回收缓存三种状态之间转换
    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = [Block() for _ in range(num_blocks)]
        self.free_ids: deque[int] = deque(range(num_blocks))
        self.used_ids: set[int] = set()

        self.cached_ids: OrderedDict[int, None] = OrderedDict()
        self.on_evict: Callable[[int], None] | None = None

        self.reclaim_fn: Callable[[int], list[int]] | None = None

    @property
    def num_free(self) -> int:  # 目前的空闲页数
        return len(self.free_ids)

    @property
    def num_cached(self) -> int: # 仍可命中的缓存页数
        return len(self.cached_ids)

    @property
    def available_slots(self) -> int:  # 提供空闲加可淘汰页的容量，用于分配前检查
        return len(self.free_ids) + len(self.cached_ids)

    def allocate_fresh(self) -> int:  # 取一张可写的物理页并将它标记为 used
        if not self.free_ids:
            self._ensure_free_page()
        bid = self.free_ids.popleft()
        block = self.blocks[bid]
        block.reset()
        self.used_ids.add(bid)
        return bid

    def _ensure_free_page(self) -> None:  # 空闲页耗尽时尝试回收最早缓存的物理页
        if self.free_ids:
            return

        if self.reclaim_fn is not None and self.cached_ids:
            for bid in self.reclaim_fn(1):
                self._take_cached_to_free(bid, notify=False)
            if self.free_ids:
                return

        if not self.cached_ids:
            raise RuntimeError("KV block pool exhausted")

        bid = next(iter(self.cached_ids))
        self._evict_cached(bid)

    def _take_cached_to_free(self, bid: int, *, notify: bool) -> None:
        if bid not in self.cached_ids:
            return
        if notify and self.on_evict is not None:
            self.on_evict(bid)
        self.cached_ids.pop(bid, None)
        self.blocks[bid].ref_count = 0
        self.blocks[bid].clear_meta()
        self.free_ids.append(bid)

    def _evict_cached(self, bid: int) -> None: # 驱逐一张缓存页，同时清理它留下的旧哈希映射
        self._take_cached_to_free(bid, notify=True)

    def reclaim_cached(self, bid: int) -> None: # 将一张缓存命中页重新标记为活跃使用
        self.cached_ids.pop(bid, None)
        try:
            self.free_ids.remove(bid)
        except ValueError:
            pass
        self.used_ids.add(bid)
        self.blocks[bid].ref_count = 1

    def acquire_hit(self, bid: int) -> None: # 获得一次对已有前缀物理页的引用
        if bid in self.used_ids:
            self.blocks[bid].ref_count += 1
        elif bid in self.cached_ids:
            self.reclaim_cached(bid)
        else:
            self.free_ids.remove(bid)
            self.blocks[bid].ref_count = 1
            self.used_ids.add(bid)

    def release_hit(self, bid: int) -> None:  # 释放一份引用，必要时把最后一个引用的页放回缓存或空闲队列
        block = self.blocks[bid]
        block.ref_count -= 1
        if block.ref_count == 0:
            self.used_ids.discard(bid)
            block.clear_meta()
            self.cached_ids.pop(bid, None)
            self.free_ids.append(bid)

    def release_to_cached_or_free(self, bid: int, *, keep_cached: bool) -> None:
        block = self.blocks[bid]
        block.ref_count -= 1
        if block.ref_count > 0:
            return
        self.used_ids.discard(bid)
        if keep_cached and block.hash != -1:
            self.cached_ids[bid] = None
            self.cached_ids.move_to_end(bid)
        else:
            block.clear_meta()
            self.cached_ids.pop(bid, None)
            self.free_ids.append(bid)
