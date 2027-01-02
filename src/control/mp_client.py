from __future__ import annotations

import copy
import multiprocessing as mp
import tempfile
import time

import msgspec
import torch
import zmq

from ..config import EngineConfig
from ..data import EngineCoreOutput, Sequence
from ..data.prefix import KVCacheEvent
from .client import EngineCoreClient
from .core import EngineCore
from .router import PrefixAwareRouter


class RequestWire(msgspec.Struct):
    seq_id: int
    token_ids: list[int]
    block_size: int
    temperature: float
    top_p: float | None
    top_k: int | None
    min_p: float | None
    max_tokens: int
    ignore_eos: bool

    @classmethod
    def from_sequence(cls, seq: Sequence) -> "RequestWire":
        return cls(
            seq_id=seq.seq_id,
            token_ids=list(seq.token_ids),
            block_size=seq.block_size,
            temperature=seq.temperature,
            top_p=seq.top_p,
            top_k=seq.top_k,
            min_p=seq.min_p,
            max_tokens=seq.max_tokens,
            ignore_eos=seq.ignore_eos,
        )

    def to_sequence(self) -> Sequence:
        return Sequence(
            token_ids=list(self.token_ids),
            block_size=self.block_size,
            seq_id=self.seq_id,
            num_prompt_tokens=len(self.token_ids),
            last_token=self.token_ids[-1],
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            min_p=self.min_p,
            max_tokens=self.max_tokens,
            ignore_eos=self.ignore_eos,
        )


class CoreRequest(msgspec.Struct):
    op: str
    req: RequestWire | None = None


class CoreOutput(msgspec.Struct):
    outputs: list[EngineCoreOutput]
    metric: int = 0
    # 本步前缀索引的增量变化，路由器据此维护各副本的缓存视图。
    kv_events: list[KVCacheEvent] = msgspec.field(default_factory=list)
    # 副本累计值，客户端只保留最新一份。
    num_query_tokens: int = 0
    num_hit_tokens: int = 0


def run_engine_core_proc(
    config: EngineConfig,
    *,
    eos_token_id: int,
    device: str,
    dtype: torch.dtype,
    in_addr: str,
    out_addr: str,
    ready,
) -> None:
    assert config.dp_size == 1, "replica config must flatten dp_size to 1"
    core = EngineCore(config, eos_token_id=eos_token_id, device=torch.device(device), dtype=dtype)
    report_kv_events = config.dp_routing == "prefix" and config.prefix_backend == "hash"
    if report_kv_events:
        core.kv.enable_events()
    ctx = zmq.Context()
    in_sock = ctx.socket(zmq.PULL)
    in_sock.bind(in_addr)
    out_sock = ctx.socket(zmq.PUSH)
    out_sock.bind(out_addr)

    poller = zmq.Poller()
    poller.register(in_sock, zmq.POLLIN)
    enc = msgspec.msgpack.Encoder()
    dec = msgspec.msgpack.Decoder(CoreRequest)

    ready.set()
    try:
        while True:
            shutdown = False
            while True:
                socks = dict(poller.poll(0))
                if in_sock not in socks:
                    break
                msg = dec.decode(in_sock.recv())
                if msg.op == "shutdown":
                    shutdown = True
                    break
                if msg.op == "add" and msg.req is not None:
                    core.add_request(msg.req.to_sequence())
            if shutdown:
                break

            if core.has_unfinished():
                outputs, metric = core.step()
                kv = core.kv
                out_sock.send(
                    enc.encode(
                        CoreOutput(
                            outputs=outputs,
                            metric=metric,
                            kv_events=kv.drain_events() if report_kv_events else [],
                            num_query_tokens=kv.num_query_tokens,
                            num_hit_tokens=kv.num_hit_tokens,
                        )
                    )
                )
            else:
                time.sleep(0.0002)
    finally:
        core.destroy()
        in_sock.close(0)
        out_sock.close(0)
        ctx.term()


class MPClient(EngineCoreClient):
    def __init__(
        self, config: EngineConfig, *, eos_token_id: int, device: torch.device, dtype: torch.dtype
    ) -> None:
        self.config = config
        self.dp_size = config.dp_size
        assert self.dp_size > 1

        self._ctx = zmq.Context()
        self._enc = msgspec.msgpack.Encoder()
        self._dec = msgspec.msgpack.Decoder(CoreOutput)
        self._in: list[zmq.Socket] = []
        self._out: list[zmq.Socket] = []
        self._poller = zmq.Poller()
        self._procs: list[mp.Process] = []
        self._sock_rank: dict[zmq.Socket, int] = {}
        self._router = PrefixAwareRouter(
            self.dp_size,
            config.block_size,
            policy=config.dp_routing,
            prefix_caching=config.prefix_backend == "hash",
            load_weight=config.dp_routing_load_weight,
            max_imbalance=config.dp_routing_max_imbalance,
        )
        # 各副本上报的累计 (请求 token, 命中 token)，用来对照路由器的预测。
        self._replica_hits: list[tuple[int, int]] = [(0, 0)] * self.dp_size

        ctx = mp.get_context("spawn")
        self._tmp = tempfile.TemporaryDirectory(prefix="vllm_re_dp_")
        tmp = self._tmp.name
        try:
            for r in range(self.dp_size):
                replica_cfg = self._replica_config(r)
                in_addr = f"ipc://{tmp}/in_{r}.ipc"
                out_addr = f"ipc://{tmp}/out_{r}.ipc"
                ready = ctx.Event()
                p = ctx.Process(
                    target=run_engine_core_proc,
                    args=(),
                    kwargs=dict(
                        config=replica_cfg,
                        eos_token_id=eos_token_id,
                        device=f"cuda:{replica_cfg.device_ids[0]}",
                        dtype=dtype,
                        in_addr=in_addr,
                        out_addr=out_addr,
                        ready=ready,
                    ),
                    daemon=False,
                )
                p.start()
                self._procs.append(p)
                ready.wait(timeout=60)
                if not ready.is_set():
                    raise RuntimeError(f"DP replica {r} failed to initialize")

                in_sock = self._ctx.socket(zmq.PUSH)
                in_sock.connect(in_addr)
                out_sock = self._ctx.socket(zmq.PULL)
                out_sock.connect(out_addr)
                self._in.append(in_sock)
                self._out.append(out_sock)
                self._sock_rank[out_sock] = r
                self._poller.register(out_sock, zmq.POLLIN)
        except BaseException:
            self.destroy()
            raise

    def _replica_config(self, r: int) -> EngineConfig:
        per = self.config.tp_size * self.config.pp_size
        if self.config.device_ids is not None:
            devices = self.config.device_ids[r * per : (r + 1) * per]
            if len(devices) != per:
                raise ValueError(
                    f"device_ids length {len(self.config.device_ids)} "
                    f"incompatible with dp={self.dp_size} × (tp×pp={per})"
                )
        else:
            start = r * per
            devices = list(range(start, start + per))
        replica = copy.copy(self.config)
        replica.dp_size = 1
        replica.device_ids = devices
        replica.nccl_port = self.config.nccl_port + r * 16
        return replica

    def add_request(self, seq: Sequence) -> None:
        self._check_workers()
        req = CoreRequest(op="add", req=RequestWire.from_sequence(seq))
        r = self._router.route(seq)
        try:
            self._in[r].send(self._enc.encode(req))
        except BaseException:
            self._router.forget(seq.seq_id)
            raise

    def step(self) -> tuple[list[EngineCoreOutput], int]:
        if not self.has_unfinished():
            return [], 0
        return self._drain(block=True)

    def _check_workers(self) -> None:
        for rank, proc in enumerate(self._procs):
            if not proc.is_alive():
                raise RuntimeError(f"DP replica {rank} exited (exitcode={proc.exitcode})")

    def has_unfinished(self) -> bool:
        return self._router.has_unfinished()

    def stats(self) -> dict:
        s = self._router.stats()
        query = sum(q for q, _ in self._replica_hits)
        hit = sum(h for _, h in self._replica_hits)
        s["actual_query_tokens"] = query
        s["actual_hit_tokens"] = hit
        s["actual_hit_rate"] = hit / query if query else 0.0
        for view, (q, h) in zip(s["replicas"], self._replica_hits):
            view["actual_query_tokens"] = q
            view["actual_hit_tokens"] = h
        return s

    def _drain(self, *, block: bool) -> tuple[list[EngineCoreOutput], int]:
        outputs: list[EngineCoreOutput] = []
        metric = 0
        first = True
        while True:
            timeout = 100 if (block and first) else 0
            socks = dict(self._poller.poll(timeout))
            if not socks:
                if block and first:
                    self._check_workers()
                    continue
                break
            for sock in socks:
                rank = self._sock_rank[sock]
                msg = self._dec.decode(sock.recv())
                # 先应用缓存事件，撤掉 prefill 登记时已发布的块就在 cached 里。
                self._router.apply_events(rank, msg.kv_events)
                self._replica_hits[rank] = (msg.num_query_tokens, msg.num_hit_tokens)
                self._router.on_outputs(msg.outputs)
                outputs.extend(msg.outputs)
                metric += msg.metric
            first = False
        return outputs, metric

    def destroy(self) -> None:
        for sock in self._in:
            try:
                sock.send(self._enc.encode(CoreRequest(op="shutdown")), flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                pass
        for p in self._procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
        for s in self._in:
            s.close(0)
        for s in self._out:
            s.close(0)
        self._ctx.term()
        self._procs.clear()
        self._router.clear()
        self._sock_rank.clear()
        self._in.clear()
        self._out.clear()
        self._tmp.cleanup()
