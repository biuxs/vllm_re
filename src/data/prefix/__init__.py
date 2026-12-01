"""Prefix index backends for v1 KV."""
from typing import Literal
from .hash_index import HashPrefixIndex
from .noop import NoopPrefixIndex

PrefixBackend = Literal["none", "hash", ]
def make_prefix_index(backend: PrefixBackend):
    if backend == "hash":
        return HashPrefixIndex()
    return NoopPrefixIndex()


__all__ = ["PrefixBackend", "make_prefix_index"]