import gc
import warnings
from collections.abc import Iterator
from dataclasses import replace
import torch
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer, GenerationConfig

from ..compute.executor import ModelExecutor
from ..config import EngineConfig
from ..data import Sequence
from ..sampling_params import SamplingParams
from .scheduler import Scheduler


class Engine:

    _MAX_IDLE_STEPS = 1024



    def __init__(self,config:EngineConfig) -> None:
        self.config = config
        self.device = torch.device(config.device)
        torch.cuda.set_device(self.device)
        self.dtype = self._resolve_dtype()
         # 禁用 BF16 matmul 的低精度 reduction，保证矩阵乘累加精度。
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False        
        # 1 加载模型分词器 即 tokenizer.json tokenizer_config_json
        # 2 分词器负责将prompt转成token_id给模型，模型输出token_id转回文本
        # 3 trust_remote_code 允许加载模型自定义配置代码
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model,trust_remote_code=True
        )

        # 1 pad_token 填充token 做batch批量处理的时候，不同长度输入要补齐到相同长度，就用pad_token补充
        # 2 很多大模型原生没有自定义pad_token 就用eos_token代替
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eos_token_id = int(self.tokenizer.eos_token_id)
        eos = GenerationConfig.from_pretrained(config.model, local_files_only=True).eos_token_id
        self.eos_token_ids = frozenset([eos] if isinstance(eos, int) else eos)
        self.context_len = config.context_len
        self.block_size = config.block_size

        self.executor = ModelExecutor(config, self.device, self.dtype)
        self._idle_steps = 0
        self._init_kv()
        self.async_decode = None
        if config.enable_zos:
            from .async_decode import AsyncDecode

            self.async_decode = AsyncDecode(self)

    def _load_tokenizer(self):
        """加载 tokenizer，并确保 pad_token 可用。"""
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def _build_scheduler(self) -> Scheduler:
        return Scheduler(
            self.kv,
            max_num_seqs=self.config.max_num_seqs,
            max_num_batched_tokens=self.config.max_num_batched_tokens,
            eos_token_id=self.eos_token_ids,
            mix_prefill_decode=self.config.mix_prefill_decode,
        )


    def _init_kv(self) -> None:
        self.kv = self.executor.init_kv()
        # 请求调度器，请求排队，资源判断，状态更新
        self.scheduler = self._build_scheduler()
        self.last_num_cached_tokens = 0


    def reset_kv(
            self,prefix_backend: str| None = None,
    ) -> None:
        # 有在途 ticket 时禁止替换 GPU 正在引用的 KV 池
        if self.async_decode is not None and self.async_decode.pending is not None:
            raise RuntimeError("drain in-flight decode before resetting KV")
        if prefix_backend is not None and prefix_backend not in ("none", "hash"):
            raise ValueError(f"invalid prefix_backend: {prefix_backend!r}")
        self.scheduler = None
        self.kv =None
        self.kv = self.executor.reset_kv(prefix_backend)
        self.scheduler = self._build_scheduler()
        self.last_num_cached_tokens = 0
        torch.cuda.empty_cache()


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
        self.scheduler.add(seq)
        return seq

    
    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        """执行一步调度、前向计算和采样。

        Returns:
            tuple:
                finished: [(seq_id, 本步新生成的 completion token ids)]。
                metric: 本步处理 token 数，用于吞吐统计。
        """
        # 调度可执行的 prefill 与 decode 请求。
        if self.async_decode is not None:
            return self.async_decode.step()
        return self.execute_batch(self.scheduler.schedule())
    
    def execute_batch(self, sched) -> tuple[list[tuple[int, list[int]]], int]:
        if sched.is_empty():
            # 仍有请求但调度为空：累计空转次数；超过阈值报错，通常表示 KV cache 池耗尽。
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

        # 来自 allocate() 的prefill阶段token命中的数量
        self.last_num_cached_tokens = self.kv.last_num_cached_tokens
        #本轮所有prefill跑的token数量
        prefill_tokens = sum(s.num_scheduled_tokens for s in sched.prefills)
        #本轮所有的token数量
        metric = prefill_tokens + len(sched.decodes) 

        n = self.executor.run(sched)
        ids = self.executor.read_samples(n)

        # 正常情况下，prefill的seq是不会结束的，因为还要继续decode生成
        # 但是如果prompt过长超过限制token长度或者遇到eos,会提前结束
        finished = self.scheduler.postprocess(sched.sequences, ids)
        outputs = [
            (seq.seq_id, seq.token_ids[seq.num_prompt_tokens :]) for seq in finished
        ] # 返回单请求的请求id，decode输出token
        return outputs, metric
    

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
        while not self.scheduler.is_finished():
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
        """释放 executor（模型、KV 池、runner）与调度器占用的显存。"""
        if self.async_decode is not None:
            self.async_decode.close()
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.destroy()
        self.kv = None
        self.scheduler = None
        gc.collect()
        torch.cuda.empty_cache()
        
