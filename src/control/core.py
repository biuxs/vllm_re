from __future__ import annotations

import gc

import torch

from ..config import EngineConfig
from ..data import EngineCoreOutput, KVManager, ScheduledBatch, Sequence
from .executor import create_executor
from .scheduler import Scheduler

class EngineCore:
    _MAX_IDLE_STEPS = 1024

    def __init__(
        self,
        config:EngineConfig,
        *,
        eos_token_id: int,
        device: torch.device,
        dtype: torch.dtype,
        executor=None,
    ) -> None:
        self.config = config
        self.eos_token_id = eos_token_id

        self.executor = executor or create_executor(config,device,dtype)

        self._idle_steps = 0
        self._init_kv()
        self.async_decode = None
        if config.enable_zos:
            from .async_decode import CoreAsyncDecode

            self.async_decode = CoreAsyncDecode(self)

    def _build_scheduler(self) -> Scheduler:
        return Scheduler(
            self.kv,
            max_num_seqs=self.config.max_num_seqs,
            max_num_batched_tokens=self.config.max_num_batched_tokens,
            eos_token_id=self.eos_token_id,
            mix_prefill_decode=self.config.mix_prefill_decode,
        )

    def _init_kv(self) -> None:
        #扩展到TP多卡场景，由多个worker分别初始化各自的KV Cache分片
        self.kv: KVManager = self.executor.init_kv()
        #必须先初始化kv再构建Scheduler，因为Scheduler需要引用KVManager进行Block分配和调度决策
        self.scheduler = self._build_scheduler()
        self.last_num_cached_tokens = 0

    def add_request(self, seq: Sequence) -> None:
        self.scheduler.add(seq)

    def has_unfinished(self) -> bool:
        return not self.scheduler.is_finished()

    def step(self) -> tuple[list[EngineCoreOutput],int]: # 执行或收集一轮推理并返回增量
        if self.async_decode is not None:
            return self.async_decode.step()
        return self._step_sync()

    def _step_sync(self) -> tuple[list[EngineCoreOutput],int]:   # 从调度器取批次并同步消费这一轮
        sched:ScheduledBatch = self.scheduler.schedule()

        if sched.is_empty():
            if not self.scheduler.is_finished():
                self._idle_steps += 1
                if self._idle_steps >= self._MAX_IDLE_STEPS:
                    raise RuntimeError(
                        "scheduler returned empty for too long while requests remain "
                        f"(idle_steps={self._idle_steps}). Likely KV pool exhaustion "
                        f"(free_blocks={self.kv.num_free})."
                    )
            return [], 0
        
        self._idle_steps = 0
        n_p,n_d = self.executor.run(sched)# 提交批次并返回 prefill 和 decode 各自有几行采样结果
        self.last_num_cached_tokens = self.kv.last_num_cached_tokens

        prefill_toks = sum(
            s.num_scheduled_tokens for s in sched.prefills
        )
        metric = prefill_toks + len(sched.decodes)
        p_ids, d_ids = self.executor.read_samples(n_p, n_d)
        outputs = self.scheduler.update(sched, p_ids, d_ids)
        return outputs, metric

    def destroy(self) -> None:
        if self.async_decode is not None:
            self.async_decode.close()
        self.executor.destroy()
        self.kv = None
        self.scheduler = None
        gc.collect()
        torch.cuda.empty_cache()
