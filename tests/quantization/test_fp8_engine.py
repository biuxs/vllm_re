from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config

pytestmark = pytest.mark.cuda


@pytest.fixture(scope="module")
def fp8_engine_runtime():
    if not torch.cuda.is_available():
        pytest.skip("FP8 Engine integration tests require a CUDA device")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("FP8 Engine integration tests require BF16 support")
    pytest.importorskip("tilelang")
    pytest.importorskip("flashinfer")


@pytest.fixture(scope="module")
def tiny_qwen3_checkpoint(tmp_path_factory, fp8_engine_runtime):
    from src.compute.models.loader import init_context
    from src.compute.models.qwen3 import Qwen3ForCausalLM
    from src.distributed import parallel_state
    from src.offline.save import checkpoint_tensors

    model_dir = tmp_path_factory.mktemp("tiny-qwen3-fp8-kv")
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        attention_bias=False,
        rope_theta=10_000,
    )
    config.save_pretrained(model_dir)

    tokenizer = Tokenizer(
        models.WordLevel(
            {"<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3}
            | {str(index): index + 4 for index in range(config.vocab_size - 4)},
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
        model_max_length=512,
    )
    fast_tokenizer.save_pretrained(model_dir)
    generator = torch.Generator(device="cpu").manual_seed(41)
    with parallel_state.single_rank(), init_context(torch.bfloat16, "cpu"):
        model = Qwen3ForCausalLM(config)
        for name, parameter in model.named_parameters():
            mean = 1.0 if "norm.weight" in name else 0.0
            parameter.data.normal_(mean=mean, std=0.02, generator=generator)
        tensors = {}
        for name, tensor in checkpoint_tensors(model):
            if name == "lm_head.weight":
                continue
            if name.endswith("qkv_proj.weight"):
                sizes = (config.num_attention_heads * config.head_dim,) + (
                    config.num_key_value_heads * config.head_dim,
                ) * 2
                for projection, part in zip(("q_proj", "k_proj", "v_proj"), tensor.split(sizes)):
                    tensors[name.replace("qkv_proj", projection)] = part.clone()
            elif name.endswith("gate_up_proj.weight"):
                for projection, part in zip(("gate_proj", "up_proj"), tensor.chunk(2)):
                    tensors[name.replace("gate_up_proj", projection)] = part.clone()
            else:
                tensors[name] = tensor.detach().contiguous()
    save_file(tensors, str(model_dir / "model.safetensors"))
    return model_dir


@contextmanager
def fp8_engine(model_dir, *, prefix_backend: str, use_graph: bool):
    from src import Engine, EngineConfig

    config = EngineConfig(
        model=str(model_dir),
        context_len=512,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        num_kvcache_blocks=3,
        prefix_backend=prefix_backend,
        dtype="bfloat16",
        quantization="none",
        kv_cache_dtype="fp8",
        enforce_eager=not use_graph,
    )
    engine = Engine(config)
    try:
        yield engine
    finally:
        engine.destroy()


def _finish(engine, *sequences):
    for _ in range(32):
        if all(sequence.is_finished for sequence in sequences):
            break
        engine.step()
    assert all(sequence.is_finished for sequence in sequences), "FP8 requests did not finish"
    assert not engine.scheduler.kv.blocks.used_ids
    return [sequence.token_ids[sequence.num_prompt_tokens :] for sequence in sequences]


@pytest.mark.parametrize("use_graph", [False, True], ids=["eager", "cuda-graph"])
def test_fp8_engine_runs_chunked_prefill_with_a_late_request(
    tiny_qwen3_checkpoint, use_graph
):
    from src import SamplingParams

    with fp8_engine(tiny_qwen3_checkpoint, prefix_backend="none", use_graph=use_graph) as engine:
        initial_prompt = [5, 9, 14, 18, 22, 25, 29]
        first = engine.add_request(
            initial_prompt,
            SamplingParams(temperature=0, max_tokens=6, ignore_eos=True),
        )
        _, count = engine.step()
        assert count == len(initial_prompt)
        assert first.num_completion_tokens == 1

        late_prompt = [10 + index % 20 for index in range(128)]
        late = engine.add_request(
            late_prompt,
            SamplingParams(temperature=0, max_tokens=4, ignore_eos=True),
        )
        _, count = engine.step()
        assert count == 64
        assert first.num_completion_tokens == 2
        assert late.num_cached_tokens == 63 and late.num_completion_tokens == 0

        third = engine.add_request(
            [31, 32, 33, 34], SamplingParams(max_tokens=3, ignore_eos=True)
        )
        engine.step()
        engine.step()
        assert late.num_completion_tokens == third.num_completion_tokens == 1
        used_pages = set(engine.scheduler.kv.blocks.used_ids)
        assert len(used_pages) == 3
        _, count = engine.step()
        assert count == 3  # Graph mode pads this decode batch to four rows.
        assert late.num_completion_tokens == third.num_completion_tokens == 2

        first_output, late_output, third_output = _finish(engine, first, late, third)
        assert len(first_output) == 6
        assert len(late_output) == 4
        assert len(third_output) == 3
        assert engine.scheduler.kv.num_free == engine.config.num_kvcache_blocks

        repeated = engine.add_request(
            initial_prompt, SamplingParams(max_tokens=6, ignore_eos=True)
        )
        engine.step()
        assert repeated.block_table[0] in used_pages
        [repeated_output] = _finish(engine, repeated)
        assert repeated_output == first_output


@pytest.mark.parametrize("use_graph", [False, True], ids=["eager", "cuda-graph"])
def test_fp8_engine_reuses_published_hash_prefix_and_matches_uncached_output(
    tiny_qwen3_checkpoint, use_graph
):
    from src import SamplingParams

    shared_prefix = [10 + index % 20 for index in range(256)]
    first_prompt = shared_prefix + [20, 21, 22, 23]
    second_prompt = shared_prefix + [24, 25, 26, 27]
    sampling = SamplingParams(temperature=0, max_tokens=3, ignore_eos=True)

    with fp8_engine(tiny_qwen3_checkpoint, prefix_backend="hash", use_graph=use_graph) as engine:
        first = engine.add_request(first_prompt, sampling)
        [first_output] = _finish(engine, first)
        assert len(first_output) == sampling.max_tokens

        second = engine.add_request(second_prompt, sampling)
        _, metric = engine.step()
        assert engine.last_num_cached_tokens == 256
        assert metric == len(second_prompt) - 256
        [cached_output] = _finish(engine, second)

    with fp8_engine(tiny_qwen3_checkpoint, prefix_backend="none", use_graph=use_graph) as engine:
        reference = engine.add_request(second_prompt, sampling)
        [uncached_output] = _finish(engine, reference)
    assert len(uncached_output) == sampling.max_tokens
    assert cached_output == uncached_output
