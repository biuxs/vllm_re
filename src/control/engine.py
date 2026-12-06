from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import replace

import torch
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer

from ..config import EngineConfig
from ..data import Sequence, SequenceStatus
from ..sampling_params import SamplingParams
from .client import InprocClient, make_client


class Engine:
    def __init__(self,config:EngineConfig,executor=None) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.dtype = self._resolve_dtype()
         # 禁用 BF16 matmul 的低精度 reduction，保证矩阵乘累加精度。
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False        
        # 1 加载模型分词器 即 tokenizer.json tokenizer_config_json
        # 2 分词器负责将prompt转成token_id给模型，模型输出token_id转回文本
        # 3 trust_remote_code 允许加载模型自定义配置代码
        self.tokenizer = self._load_tokenizer()
        self.eos_token_id = int(self.tokenizer.eos_token_id)
        self.context_len = config.context_len
        self.block_size = config.block_size

        self._client = make_client(
            config,
            eos_token_id=self.eos_token_id,
            device=self.device,
            dtype=self.dtype,
            executor=executor,
        )

        self._seqs:dict[int,Sequence] = {}

    def _load_tokenizer(self):
        """加载 tokenizer，并确保 pad_token 可用。"""
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def _resolve_dtype(self) -> torch.dtype:
        if self.config.dtype != "auto":
            return getattr(torch,self.config.dtype)
        dt = getattr(self.config.hf_config,"torch_dtype",None)
        return dt if isinstance(dt, torch.dtype) else torch.float16

    def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
    ) -> Sequence:
        """添加一条生成请求。

        Args:
            prompt: 文本 prompt 或 token id 列表。
            sampling_params: 采样参数；为 None 时使用默认采样参数。

        Returns:
            已加入调度器的 Sequence 对象。

        Raises:
            ValueError: prompt 为空。
        """
        sp = sampling_params or SamplingParams()
        # 将输入统一转换为 token id 列表。
        token_ids = (
            list(prompt) if isinstance(prompt, list) else self.tokenizer.encode(prompt)
        )
        if not token_ids:
            raise ValueError("empty prompt")

        # prompt 超长时保留末尾 token，以尽量保留最近上下文。
        if len(token_ids) > self.context_len:
            warnings.warn(
                f"prompt length {len(token_ids)} > context_len={self.context_len}; "
                f"truncating to last {self.context_len} tokens",
                stacklevel=2,
            )
            token_ids = token_ids[-self.context_len :]

        # 限制 max_tokens，确保 prompt + completion 不超过 context_len。
        max_ok = max(0, self.context_len - len(token_ids))
        if sp.max_tokens > max_ok:
            warnings.warn(
                f"max_tokens={sp.max_tokens} + prompt={len(token_ids)} exceeds "
                f"context_len={self.context_len}; clamping max_tokens to {max_ok}",
                stacklevel=2,
            )
            sp = replace(sp, max_tokens=max_ok)

        seq = Sequence.from_prompt(token_ids, block_size=self.block_size, sampling=sp)
        self._seqs[seq.seq_id] = seq # 登记调用者持有的 Sequence，DP 的增量按这个编号写回
        try:
            self._client.add_request(seq)  # DP=1 直调 Core，DP>1 发送给一个副本
        except BaseException:
            self._seqs.pop(seq.seq_id, None)
            raise
        return seq

    
    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        outputs, metric = self._client.step()

        if not isinstance(self._client, InprocClient):
            for out in outputs:
                seq = self._seqs.get(out.seq_id)
                if seq is None:
                    continue
                for tid in out.new_token_ids:
                    seq.append_token(tid)
                if out.is_finished:
                    seq.status = SequenceStatus.FINISHED

        finished: list[tuple[int, list[int]]] = []
        for out in outputs:
            if out.is_finished:
                seq = self._seqs.pop(out.seq_id, None)
                if seq is not None:
                    finished.append((out.seq_id, seq.token_ids[seq.num_prompt_tokens :]))
        return finished, metric

    
    def generate_batch(
        self,
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[str]:
        """ 多请求对外API """
        # 处理采样参数，每条prompt对应一套采样配置
        if sampling_params is None:
            # 采用默认参数
            sps = [SamplingParams() for _ in prompts]
        elif isinstance(sampling_params, (list, tuple)):
            # 多prompt，采样配置数量必须和prompt数量对齐
            sps = list(sampling_params)
            if len(sps) != len(prompts):
                raise ValueError("sampling_params length must match prompts")
        else:
            # 单prompt
            sps = [sampling_params for _ in prompts]
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, sps)]
        finished_text: dict[int, str] = {}
        while self.has_unfinished():
            outputs, _ = self.step()
            for seq_id,completion_ids in outputs:
                finished_text[seq_id] = self.tokenizer.decode(
                    completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
        return [finished_text[seq.seq_id] for seq in seqs]       

    def generate(
        self,
        prompt: str | list[int],
        max_new_tokens:int = 128,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k:int | None =None,
        min_p:float | None = None,
    ) -> Iterator[str]:
        """ 单请求对外API """
        sp = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            max_tokens=max_new_tokens,
        )
        seq = self.add_request(prompt, sp)
        emitted = 0 # 输出 token 计数器
        decoded_chars = 0
        decoder = DecodeStream(skip_special_tokens=True)
        while not seq.is_finished:
            self.step() # 模型调度 + GPU 推理 + postprocess
            while emitted < seq.num_completion_tokens:
                #token 生成了，但还没输出
                tid = seq.token_ids[seq.num_prompt_tokens + emitted]
                emitted += 1
                text = decoder.step(self.tokenizer.backend_tokenizer, tid)
                if text:
                    decoded_chars += len(text)
                    yield text
        text = self.tokenizer.decode(
            seq.token_ids[seq.num_prompt_tokens :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        if tail := text[decoded_chars:]:
            yield tail
    
    def destroy(self) -> None:
        self._client.destroy()
        self._seqs.clear()

    @property
    def scheduler(self):
        if not isinstance(self._client, InprocClient):
            raise NotImplementedError(
                "scheduler is only reachable for the in-process (dp=1) engine"
            )
        return self._client.engine_core.scheduler

    @property
    def last_num_cached_tokens(self) -> int:
        if not isinstance(self._client, InprocClient):
            return 0
        return self._client.engine_core.last_num_cached_tokens

    def reset_kv(self, prefix_backend: str | None = None) -> None:
        if not isinstance(self._client, InprocClient):
            raise NotImplementedError("reset_kv is only supported for dp=1")
        if prefix_backend is not None and prefix_backend not in ("none", "hash"):
            raise ValueError(f"invalid prefix_backend: {prefix_backend!r}")
        core = self._client.engine_core
        if core.has_unfinished():
            raise RuntimeError("finish all requests before resetting KV")
        if core.async_decode is not None and core.async_decode.pending is not None:
            raise RuntimeError("drain in-flight decode before resetting KV")
        core.kv = core.executor.reset_kv(prefix_backend)
        core.scheduler = core._build_scheduler()
        core.last_num_cached_tokens = 0
        self._seqs.clear()
        torch.cuda.empty_cache()

    def has_unfinished(self) -> bool:
        return self._client.has_unfinished()
