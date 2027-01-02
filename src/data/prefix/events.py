"""前缀索引的增量事件，DP 副本据此向路由器上报缓存状态。

事件只反映 ``hash_to_block_id`` 键集合的变化：键出现记 STORED，键删除记 REMOVED。
同一哈希被另一物理页覆盖时键集合不变，不产生事件，所以路由器看到的集合
与副本 ``match`` 能命中的哈希保持一致。
"""

from __future__ import annotations

from enum import IntEnum

import msgspec


class KVEventKind(IntEnum):
    STORED = 0
    REMOVED = 1


class KVCacheEvent(msgspec.Struct, array_like=True):
    kind: int
    block_hashes: list[int]


class KVEventRecorder:
    """按发生顺序记录事件，相邻同类事件合并成一条以减小消息体积。"""

    def __init__(self) -> None:
        self._events: list[KVCacheEvent] = []

    def record(self, kind: KVEventKind, block_hash: int) -> None:
        if self._events and self._events[-1].kind == kind:
            self._events[-1].block_hashes.append(block_hash)
        else:
            self._events.append(KVCacheEvent(kind=int(kind), block_hashes=[block_hash]))

    def drain(self) -> list[KVCacheEvent]:
        events, self._events = self._events, []
        return events


__all__ = ["KVCacheEvent", "KVEventKind", "KVEventRecorder"]
