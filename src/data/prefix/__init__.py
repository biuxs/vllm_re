"""Prefix index backends for v1 KV."""
from typing import Literal
from .events import KVCacheEvent, KVEventKind, KVEventRecorder
from .hash_index import HashPrefixIndex
from .noop import NoopPrefixIndex

PrefixBackend = Literal["none", "hash", ]
def make_prefix_index(backend: PrefixBackend):
    if backend == "hash":
        return HashPrefixIndex()
    return NoopPrefixIndex()


__all__ = [
    "KVCacheEvent",
    "KVEventKind",
    "KVEventRecorder",
    "PrefixBackend",
    "make_prefix_index",
]