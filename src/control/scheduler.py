from __future__ import annotations

from collections import deque

from ..data import EngineCoreOutput, KVManager, ScheduledBatch, Sequence, SequenceStatus


class Scheduler:
    """LLM 推理请求调度器。

    负责管理等待队列与运行队列，并根据最大序列数、最大 token 预算
    以及 KV cache 可用块数，输出每一步可执行的 prefill 与 decode 序列。
    """
    def __init__(
        self,
        kv: KVManager,
        *,
        max_num_seqs: int, # 最大并发序列数
        max_num_batched_tokens: int, # 单 batc h最大 token 数
        eos_token_id: int| frozenset[int],
        mix_prefill_decode: bool = True,
    ) -> None:
        self.kv = kv
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.eos = frozenset([eos_token_id] if isinstance(eos_token_id, int) else eos_token_id)
        self.mix_prefill_decode = mix_prefill_decode
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()

    def is_finished(self) -> bool:
        return not self.waiting and not self.running

    def add(self, seq: Sequence) -> None:
        """ add_request() 调用 新请求加入等待队列 """
        seq.status = SequenceStatus.WAITING
        self.waiting.append(seq)

    def schedule(self) -> ScheduledBatch:
        """ step() 调用，调用入口，返回 prefill 和 decode 列表"""
        if self.mix_prefill_decode:
            prefills, decodes = self._schedule_mixed()
        else:
            prefills, decodes = self._schedule_prefill_first()
        return ScheduledBatch(
        prefills=prefills,
        decodes=decodes,
    )


    def _room(self, prefills: list[Sequence], decodes: list[Sequence]) -> bool:
        # 判断是否还有空余并发位置，不能超过最大并发数
        return len(prefills) + len(decodes) < self.max_num_seqs

    def _try_alloc(self, seq: Sequence, token_budget: int) -> bool:
        if not seq.block_table:
            return self.kv.allocate(seq,token_budget)
        end = min(len(seq),seq.num_cached_tokens + token_budget)
        return self.kv.reserve([seq],[end])

    def preempt(self,seq: Sequence) -> None:
        """抢占驱逐：把 running 中的 seq 踢回 waiting ；释放它的 KV 块，后续重新分配恢复"""
        if seq.status == SequenceStatus.FINISHED:
            return
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.kv.deallocate(seq,publish=False)
        self.waiting.appendleft(seq)


    def _schedule_decode(
            self,
            prefills: list[Sequence], # 本 batch 已经选出来的prefill 序列
            decodes: list[Sequence], # 同上 decodes 序列
            tokens_used: int, # 已经占用的 token 数
    ) -> int:
        """ 挑选 running 队列中的 decode 序列，加入本 batch ；KV 物理块 不足时需 preempt() """
        while self.running and self._room(prefills,decodes):
            if tokens_used + 1 > self.max_num_batched_tokens:
                break
            seq = self.running.popleft()
            reserved = self.kv.reserve([seq], [len(seq)])
            while not reserved and self.running:
                self.preempt(self.running.pop())
                reserved = self.kv.reserve([seq],[len(seq)])
            if not reserved:
                self.preempt(seq)
                break
            seq.num_scheduled_tokens = 1
            seq.need_sample = True  # 本行要消费一个采样 token，适用于 decode 或最后一个 prefill chunk
            decodes.append(seq)
            tokens_used += 1

        # 本步参与 decode 的序列仍处于运行状态，放回运行队列头部。
        if decodes:
            self.running.extendleft(reversed(decodes))

        return tokens_used

    def _pull_prefill_chunk(
        self,
        prefills: list[Sequence],
        decodes: list[Sequence],
        tokens_used: int,
        *,
        allow_trailing_partial: bool = True,
    ) -> int:
        """从等待队列拉取 prefill chunk，直到序列预算或 token 预算耗尽。

        Args:
            prefills: 输出参数，收集本步可调度的 prefill 序列。
            decodes: 当前批次中已有的 decode 序列，用于判断序列预算。
            tokens_used: 当前批次已使用的 token 数。
            allow_trailing_partial: 是否允许在已有 prefill 之后追加部分 chunk。

        Returns:
            int: 拉取 prefill chunk 后本步累计使用的 token 数。
        """
        if not self.waiting or not self._room(prefills,decodes):
            return tokens_used


        for seq in list(self.waiting):
            if not self._room(prefills, decodes):
                break
            remaining = self.max_num_batched_tokens - tokens_used # 本batch剩余token预算
            if remaining <= 0:
                break

            if not self._try_alloc(seq, remaining):
                break

            need = seq.num_tokens - seq.num_cached_tokens

            # 如果不允许在已有 prefill 后追加部分 chunk，且当前预算不足，则停止拉取。
            # 但是如果当前一个 prefill 都没有，即使 False，仍允许第一个超长请求进行 chunked prefill，否则超长请求永远无法运行
            if remaining < need and prefills and not allow_trailing_partial:
                break
            # 计算本步为该序列调度的 chunk 大小。
            chunk = min(need, remaining)
            seq.num_scheduled_tokens = chunk
            prefills.append(seq)
            tokens_used += chunk

            # 本步完成后 prompt 全部进入缓存：转入运行队列，本步需采样。
            if seq.num_cached_tokens + chunk == seq.num_tokens:
                seq.need_sample = True
                seq.status = SequenceStatus.RUNNING
                self.waiting.remove(seq)
                self.running.append(seq)
            else:
                # 该序列本步只完成部分 prefill，仍留在等待队列中。
                seq.need_sample = False
                break

        return tokens_used

    def _schedule_prefill_first(self) -> tuple[list[Sequence], list[Sequence]]:
        """ prefill 优先调度：先把 prefill 批填满，没有 prefill 再跑 decode """
        prefills: list[Sequence] = []
        decodes: list[Sequence] = []

        self._pull_prefill_chunk(prefills, decodes, 0, allow_trailing_partial=False)  # 复用 chunk 循环，已有 prefill 时暂缓新增长度超预算的部分 chunk

        if prefills: # 如果本batch中，prefill没有跑完，直接返回，不允许一个batch同时跑prefill和decode
            return prefills, []
        # 本batch没有prefill要跑，走decode
        self._schedule_decode(prefills, decodes, 0)
        return [], decodes



    
    def _schedule_mixed(self) -> tuple[list[Sequence],list[Sequence]]:
        """ 混合调度模式：优先调度 decode ，再塞最多一个 prefill chunk """
        prefills: list[Sequence] = []
        decodes: list[Sequence] = []
        # 先把能跑的 decode 请求全部选进 batch，用完一部分 token 预算
        used = self._schedule_decode(prefills,decodes,0)
        if decodes:
            # 本轮有decode，剩下的 batch token 额度，从 waiting 队列拿一个请求做 prefill 分片
            self._pull_prefill_chunk(prefills, decodes, used)
            return prefills, decodes
        # decode全部跑完了，进行prefill调度
        return self._schedule_prefill_first()

    def update(
        self, sched: ScheduledBatch, p_ids: list[int], d_ids: list[int]
    ) -> list[EngineCoreOutput]:
        outputs: list[EngineCoreOutput] = []
        if sched.decodes:
            outputs.extend(self._update_batch(sched.decodes, d_ids, is_prefill=False))
        if sched.prefills:
            outputs.extend(self._update_batch(sched.prefills, p_ids, is_prefill=True))
        return outputs

    def _update_batch(
        self, seqs: list[Sequence], token_ids: list[int], *, is_prefill: bool
    ) -> list[EngineCoreOutput]:
        finished: set[int] = set()
        outputs: list[EngineCoreOutput] = []

        for seq, token_id in zip(seqs, token_ids):
            seq.num_cached_tokens += seq.num_scheduled_tokens
            self.kv.sync_prefix(seq)
            seq.num_scheduled_tokens = 0

            if is_prefill and seq.num_cached_tokens < seq.num_prompt_tokens:
                outputs.append(EngineCoreOutput(seq_id=seq.seq_id))
                continue

            if seq.max_tokens <= 0:
                seq.status = SequenceStatus.FINISHED
                self.kv.deallocate(seq, publish=True)
                finished.add(seq.seq_id)
                outputs.append(EngineCoreOutput(seq_id=seq.seq_id, is_finished=True))
                continue

            seq.append_token(token_id)

            hit_eos = (not seq.ignore_eos) and token_id == self.eos
            hit_len = seq.num_completion_tokens >= seq.max_tokens
            if hit_eos or hit_len:
                seq.status = SequenceStatus.FINISHED
                self.kv.deallocate(seq, publish=True)
                finished.add(seq.seq_id)

            outputs.append(
                EngineCoreOutput(
                    seq_id=seq.seq_id, new_token_ids=[token_id], is_finished=seq.seq_id in finished
                )
            )

        if finished:
            self.running = deque(s for s in self.running if s.seq_id not in finished)
        return outputs

