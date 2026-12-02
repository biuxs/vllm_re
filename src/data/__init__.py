"""Scheduler data, KV page accounting and worker messages."""

from __future__ import annotations

from . import batch as _batch
from .batch import Batch, ScheduledBatch
from .kv import KVManager
from .sequence import Sequence, SequenceStatus

_WIRE_TYPES = ("EngineCoreOutput", "SchedulerOutput", "SeqSchedule")

__all__ = ["Batch", "ScheduledBatch", "KVManager", "Sequence", "SequenceStatus", *_WIRE_TYPES]


def __getattr__(name: str):
    # These classes become available when batch.py is migrated.
    if name in _WIRE_TYPES and hasattr(_batch, name):
        return getattr(_batch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
