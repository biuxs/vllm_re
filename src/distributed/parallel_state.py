from __future__ import annotations

import datetime
import logging
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)


class Group:
    def __init__(
        self,
        ranks: list[int],
        rank: int,
        device_group: ProcessGroup | None = None,
        cpu_group: ProcessGroup | None = None,
    ):
        self.ranks = ranks
        self.rank = rank
        self.size = len(ranks)
        self.group_rank = ranks.index(rank)
        self._owns_device_group = False
        self._owns_cpu_group = False
        if device_group is not None:
            self.device_group = device_group
        elif self.size > 1:
            self.device_group = dist.new_group(ranks=ranks)
            self._owns_device_group = True
        else:
            self.device_group = None
        if cpu_group is not None:
            self.cpu_group = cpu_group
        elif self.size > 1:
            self.cpu_group = dist.new_group(ranks=ranks, backend="gloo")
            self._owns_cpu_group = True
        else:
            self.cpu_group = None

    @property
    def is_first_rank(self) -> bool:
        return self.group_rank == 0

    @property
    def is_last_rank(self) -> bool:
        return self.group_rank == self.size - 1

    @property
    def prev_group_rank(self) -> int:
        if self.group_rank <= 0:
            raise RuntimeError("first PP stage has no previous peer")
        return self.group_rank - 1

    @property
    def next_group_rank(self) -> int:
        if self.group_rank >= self.size - 1:
            raise RuntimeError("last PP stage has no next peer")
        return self.group_rank + 1

    @property
    def prev_rank(self) -> int:
        return self.ranks[self.prev_group_rank]

    @property
    def next_rank(self) -> int:
        return self.ranks[self.next_group_rank]

    def barrier(self) -> None:
        if self.size > 1 and self.cpu_group is not None:
            dist.barrier(self.cpu_group)

    def destroy(self) -> None:
        if self._owns_device_group and self.device_group is not None:
            dist.destroy_process_group(self.device_group)
        if self._owns_cpu_group and self.cpu_group is not None:
            dist.destroy_process_group(self.cpu_group)
        self.device_group = None
        self.cpu_group = None


WORLD: Group | None = None
TP: Group | None = None
PP: Group | None = None


def get_world_group() -> Group:
    assert WORLD is not None, "Distributed process group is not initialized."
    return WORLD


def get_tp_group() -> Group:
    assert TP is not None, "Tensor parallel process group is not initialized."
    return TP


def get_pp_group() -> Group:
    assert PP is not None, "Pipeline parallel process group is not initialized."
    return PP


def initialize_model_parallel(tp_size: int, pp_size: int, tp_rank: int, pp_rank: int) -> None:
    global TP, PP
    if not (0 <= tp_rank < tp_size and 0 <= pp_rank < pp_size):
        raise ValueError(f"invalid ranks: tp_rank={tp_rank}/{tp_size}, pp_rank={pp_rank}/{pp_size}")
    world = get_world_group()
    my_rank = pp_rank * tp_size + tp_rank
    if world.rank != my_rank or world.size != tp_size * pp_size:
        raise ValueError("TP/PP ranks do not match the world process group")
    tp_groups = [list(range(stage * tp_size, (stage + 1) * tp_size)) for stage in range(pp_size)]
    pp_groups = [list(range(lane, world.size, tp_size)) for lane in range(tp_size)]
    TP = _create_subgroup(tp_groups, world)
    PP = _create_subgroup(pp_groups, world)
    if PP.size > 1 and dist.get_backend(PP.device_group) == "nccl":
        # The first NCCL operation on this group must include every PP rank.
        dist.barrier(group=PP.device_group)


@contextmanager
def single_rank():
    """Resolve rank-local layers for offline work without initializing a transport."""
    global WORLD
    if WORLD is not None or TP is not None or PP is not None or dist.is_initialized():
        raise RuntimeError("Offline single-rank work requires a fresh process group")
    WORLD = Group([0], 0)
    try:
        initialize_model_parallel(1, 1, 0, 0)
        yield
    finally:
        destroy_model_parallel()
        WORLD = None


def _create_subgroup(rank_lists: list[list[int]], world: Group) -> Group:
    selected = None
    for ranks in rank_lists:
        if ranks == world.ranks:
            selected = Group(ranks, world.rank, world.device_group, world.cpu_group)
        elif len(ranks) == 1:
            if world.rank in ranks:
                selected = Group(ranks, world.rank)
        else:
            # All world ranks participate in new_group in the same order.
            device_group = dist.new_group(ranks=ranks)
            cpu_group = dist.new_group(ranks=ranks, backend="gloo")
            if world.rank in ranks:
                selected = Group(ranks, world.rank, device_group, cpu_group)
                selected._owns_device_group = selected._owns_cpu_group = True
    assert selected is not None
    return selected


def destroy_model_parallel() -> None:
    global TP, PP
    if TP is not None:
        TP.destroy()
    if PP is not None:
        PP.destroy()
    TP = None
    PP = None


def init_distributed_environment(
    world_size: int = -1,
    rank: int = -1,
    local_rank: int = -1,
    backend: str = "nccl",
    init_method: str = "env://",
    timeout: int = 600,
) -> None:
    global WORLD
    if dist.is_initialized():
        logger.info("Distributed process group is already initialized.")
        return
    device_id = local_rank if local_rank >= 0 else rank
    if backend == "nccl":
        torch.cuda.set_device(device_id)
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        world_size=world_size,
        rank=rank,
        timeout=datetime.timedelta(seconds=timeout),
        device_id=torch.device("cuda", device_id) if backend == "nccl" else None,
    )
    from torch.distributed.distributed_c10d import _get_default_group

    default_group = _get_default_group()
    WORLD = Group(
        ranks=list(range(dist.get_world_size())),
        rank=dist.get_rank(),
        device_group=default_group,
        cpu_group=default_group if dist.get_backend() == "gloo" else None,
    )


def destroy_distributed_environment() -> None:
    global WORLD
    if WORLD is not None:
        WORLD.destroy()
    WORLD = None
    if dist.is_initialized():
        dist.destroy_process_group()


def is_initialized() -> bool:
    return dist.is_initialized()


@contextmanager
def graph_capture(device: torch.device):
    torch.cuda.synchronize(device)
    get_tp_group().barrier()
    get_pp_group().barrier()
    try:
        yield
    finally:
        torch.cuda.synchronize(device)
        get_tp_group().barrier()
        get_pp_group().barrier()


def set_nccl_env(ifname: str = "", *, disable_ib: bool = False) -> None:
    def _set(name: str, value: str) -> None:
        os.environ.setdefault(name, value)

    if ifname:
        _set("NCCL_SOCKET_IFNAME", ifname)
    if disable_ib:
        _set("NCCL_IB_DISABLE", "1")
    else:
        _set("NCCL_IB_GID_INDEX", "3")
        _set("NCCL_NET_GDR_LEVEL", "5")
    _set("NCCL_DEBUG", "WARN")
    _set("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
