from __future__ import annotations

import multiprocessing as mp
from abc import ABC, abstractmethod

import msgspec
import torch
import torch.distributed as dist

from ..compute.worker import Worker
from ..config import EngineConfig
from ..data import KVManager, ScheduledBatch, SchedulerOutput
from ..distributed import ControlChannel, get_world_group

def _sampler_rank(tp_size: int,pp_size: int) -> int:
    return (pp_size - 1) * tp_size

def _terminate_procs(procs: list[mp.Process]) -> None:
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join(timeout=3)
    for p in procs:
        if p.is_alive():
            p.kill()
    for p in procs:
        p.join(timeout=5)
    procs.clear()

class ControlCommand(msgspec.Struct):
    # EngineCore所在进程发送给其他Worker进程的控制命令
    op: str
    sched: SchedulerOutput | None = None
    prefix_backend: str | None = None

class Executor(ABC):
    def __init__(self, config: EngineConfig, device: torch.device, dtype: torch.dtype) -> None:
        self.config = config
        self.device = device
        self.dtype = dtype
        self.sampler_rank = _sampler_rank(config.tp_size, config.pp_size)
        self.kv: KVManager | None = None

    def _kv_manager(self, num_blocks: int) -> KVManager:
        return KVManager(
            num_blocks=num_blocks,
            block_size=self.config.block_size,
            prefix_backend=self.config.prefix_backend,
        )

    @abstractmethod
    def init_kv(self) -> KVManager: ...

    @abstractmethod
    def reset_kv(self, prefix_backend: str | None = None) -> KVManager: ...

    @abstractmethod
    def run(self, sched: ScheduledBatch) -> tuple[int, int]: ...

    @abstractmethod
    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]: ...

    @abstractmethod
    def destroy(self) -> None: ...

    def collective_rpc(self, op:str, **payload) -> object:
        raise ValueError(f"unknown control op: {op}")

    def shutdown(self) -> None:
        return None

def _spawn_worker(config:EngineConfig, rank:int, tp_rank:int, pp_rank: int) -> None:
    worker =Worker(config,rank, tp_rank, pp_rank)
    try:
        worker.init_environment()
        worker.initialize()
        dist.barrier()
        worker_loop(worker)
    finally:
        worker.destroy_environment()

def worker_loop(worker:Worker) -> None:
    channel = ControlChannel(get_world_group().cpu_group)
    