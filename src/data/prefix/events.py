"""DP 副本只上报新增和移除的块哈希，同一哈希换页时无需通知路由器。"""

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
    """只合并相邻的同类事件，保留同一块先淘汰再写回的顺序。"""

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
