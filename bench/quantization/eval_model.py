"""lm-evaluation-harness adapter for Qwen3 in vllm_re."""

import torch
from lm_eval import utils
from lm_eval.api.model import TemplateLM
from tqdm import tqdm

from src import Engine, EngineConfig, SamplingParams
from src.compute.layers.attention import AttnInputs, attention_context


class LocalLM(TemplateLM):
    def __init__(self, args):
        super().__init__()
        self.engine = Engine(
            EngineConfig(
                model=str(args.model),
                quantization=args.scheme,
                kv_cache_dtype=args.kv_cache_dtype,
                fp8_backend=args.fp8_backend,
                dtype="bfloat16",
                context_len=args.context_len,
                max_num_seqs=args.batch,
                max_num_batched_tokens=512,
                num_kvcache_blocks=args.pages,
                prefix_backend="none",
                enforce_eager=False,
                enable_zos=True,
                torch_compile=args.compile,
            )
        )
        self.tokenizer = self.engine.tokenizer
        self.runner = self.engine._client.engine_core.executor.worker.model_runner
        self.batch_size, self.max_gen_toks = args.batch, args.max_tokens
        self.max_length = min(
            self.engine.context_len - 1, self.runner.kv.num_blocks * self.engine.block_size
        )
        self.observations = {
            "truncated_prompts": 0,
            "truncated_scoring_inputs": 0,
            "unfinished_at_limit": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def tokenizer_name(self):
        return self.tokenizer.name_or_path.replace("/", "__")

    def tok_encode(self, string, add_special_tokens=False, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens))

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        return self.tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=not add_generation_prompt,
            enable_thinking=False,
        )

    @torch.inference_mode()
    def score(self, context, continuation):
        if not continuation:
            return 0.0, True
        if len(continuation) > self.max_length:
            raise ValueError("Scored continuation exceeds context-len")
        self.observations["truncated_scoring_inputs"] += (
            len(context) + len(continuation) > self.max_length + 1
        )
        full = (context + continuation)[-(self.max_length + 1) :]
        inputs, first = full[:-1], len(full) - len(continuation) - 1
        if first < 0:
            full = [self.eot_token_id, *full]
            inputs, first = full[:-1], 0
        # Evaluation disables prefix sharing and scores with no pending requests.
        if self.engine.has_unfinished():
            raise RuntimeError("Scoring requires an idle engine")
        runner, device = self.runner, self.engine.device
        total = torch.zeros((), device=device)
        greedy = torch.ones((), dtype=torch.bool, device=device)
        block = self.engine.block_size
        token_ids = torch.tensor(inputs, device=device)
        pages = torch.arange((len(inputs) + block - 1) // block, dtype=torch.int32, device=device)[
            None
        ]
        chunk_size = self.engine.config.max_num_batched_tokens
        for start in range(0, len(inputs), chunk_size):
            end = min(start + chunk_size, len(inputs))
            n = end - start
            positions = torch.arange(start, end, device=device)
            slots = positions.int()
            cu_q = torch.tensor([0, n], dtype=torch.int32, device=device)
            tables = pages if start > 0 or runner.paged_prefill else None
            with attention_context(runner._meta):
                if start == 0 and runner.prefill_fn is not None:
                    hidden = runner.prefill_fn(
                        token_ids[:end], positions, slots, cu_q, n, None, tables
                    )
                else:
                    cu_k = torch.tensor([0, end], dtype=torch.int32, device=device)
                    attn = AttnInputs(slots, True, cu_q, cu_k, n, end, tables)
                    hidden = runner.model(token_ids[start:end], positions, attn)
                for offset in range(max(0, first - start), n, 64):
                    stop = min(offset + 64, n)
                    logits = runner.model.compute_logits(hidden[offset:stop]).float()
                    targets = torch.tensor(
                        full[start + offset + 1 : start + stop + 1], device=logits.device
                    )
                    total += logits.log_softmax(-1).gather(1, targets[:, None]).sum()
                    greedy &= (logits.argmax(-1) == targets).all()
        return total.item(), greedy.item()

    def _loglikelihood_tokens(self, requests, disable_tqdm=False, **kwargs):
        results = []
        for key, context, continuation in tqdm(requests, disable=disable_tqdm, desc="Scoring"):
            value = self.score(context, continuation)
            self.cache_hook.add_partial("loglikelihood", key, value)
            results.append(value)
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        results = []
        for request in tqdm(requests, disable=disable_tqdm, desc="Rolling likelihood"):
            windows = utils.get_rolling_token_windows(
                self.tok_encode(request.args[0]), self.eot_token_id, self.max_length, 1
            )
            results.append(sum(self.score(*utils.make_disjoint_window(w))[0] for w in windows))
        return results

    def generate_until(self, requests, disable_tqdm=False):
        results = []
        for start in tqdm(
            range(0, len(requests), self.batch_size), disable=disable_tqdm, desc="Generating"
        ):
            rows = requests[start : start + self.batch_size]
            sequences, stop_lists = [], []
            for request in rows:
                context, options = request.args
                if options.get("do_sample", False):
                    raise ValueError("This benchmark uses greedy generation")
                count = options.get("max_gen_toks", self.max_gen_toks)
                tokens = self.tok_encode(context)
                if not 0 < count < self.engine.context_len:
                    raise ValueError("max_gen_toks must be positive and below context-len")
                room = self.engine.context_len - count
                self.observations["truncated_prompts"] += len(tokens) > room
                self.observations["input_tokens"] += min(len(tokens), room)
                sequences.append(
                    self.engine.add_request(
                        tokens[-room:] or [self.eot_token_id],
                        SamplingParams(max_tokens=count, temperature=0),
                    )
                )
                stops = options.get("until", [])
                stop_lists.append([stops] if isinstance(stops, str) else stops)
            while self.engine.has_unfinished():
                self.engine.step()
            for seq, stops in zip(sequences, stop_lists):
                ids = seq.token_ids[seq.num_prompt_tokens :]
                self.observations["output_tokens"] += len(ids)
                text = self.tokenizer.decode(ids, skip_special_tokens=True)
                boundaries = [text.index(s) for s in stops if s and s in text]
                self.observations["unfinished_at_limit"] += (
                    len(ids) == seq.max_tokens
                    and ids[-1] not in self.engine.scheduler.eos
                    and not boundaries
                )
                results.append(text[: min(boundaries)] if boundaries else text)
        return results
