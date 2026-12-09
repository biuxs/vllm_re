"""Two-GPU regression for FP8 KV through public Engine requests."""

from contextlib import contextmanager

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config


pytestmark = [pytest.mark.cuda, pytest.mark.multi_gpu]


@pytest.fixture(scope="module")
def distributed_checkpoint(tmp_path_factory):
    if torch.cuda.device_count() < 2:
        pytest.skip("distributed FP8 regression requires two visible CUDA GPUs")
    from src.compute.models.loader import init_context
    from src.compute.models.qwen3 import Qwen3ForCausalLM
    from src.distributed import parallel_state
    from src.offline.save import checkpoint_tensors

    pytest.importorskip("tilelang")
    pytest.importorskip("flashinfer")

    directory = tmp_path_factory.mktemp("tiny-qwen3-distributed")
    config = Qwen3Config(
        vocab_size=128, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=64, max_position_embeddings=512, tie_word_embeddings=True,
        attention_bias=False, rope_theta=10_000,
    )
    config.save_pretrained(directory)
    vocabulary = {"<unk>": 0, "<pad>": 1, "<eos>": 2, "<bos>": 3}
    vocabulary.update({str(index): index + 4 for index in range(config.vocab_size - 4)})
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>",
        eos_token="<eos>", bos_token="<bos>", model_max_length=512,
    )
    tokenizer.save_pretrained(directory)
    generator = torch.Generator().manual_seed(41)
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
                for suffix, part in zip(
                    ("q_proj", "k_proj", "v_proj"), tensor.split((256, 128, 128))
                ):
                    tensors[name.replace("qkv_proj", suffix)] = part.clone()
            elif name.endswith("gate_up_proj.weight"):
                for suffix, part in zip(("gate_proj", "up_proj"), tensor.chunk(2)):
                    tensors[name.replace("gate_up_proj", suffix)] = part.clone()
            else:
                tensors[name] = tensor.detach().clone().contiguous()
    save_file(tensors, directory / "model.safetensors")
    return directory


@pytest.fixture(scope="module")
def distributed_fp8_checkpoint(distributed_checkpoint, tmp_path_factory):
    from src import EngineConfig
    from src.distributed import parallel_state
    from src.loading import load_model
    from src.offline.save import save_checkpoint

    config = EngineConfig(model=str(distributed_checkpoint), quantization="fp8")
    export = tmp_path_factory.mktemp("tiny-qwen3-distributed-fp8")
    with parallel_state.single_rank():
        model, _ = load_model(config, "cpu", torch.bfloat16)
        save_checkpoint(model, config, export)
    return export


@pytest.fixture(scope="module")
def distributed_gptq_checkpoint(distributed_checkpoint, tmp_path_factory):
    pytest.importorskip("vllm")
    from src import EngineConfig
    from src.compute.layers.linear import LocalLinear
    from src.compute.layers.vocab_parallel import ParallelLMHead
    from src.distributed import parallel_state
    from src.loading import load_model
    from src.offline.checkpoint import GPTQWriter
    from src.offline.gptq import quantize

    config = EngineConfig(model=str(distributed_checkpoint), quantization="none")
    export = tmp_path_factory.mktemp("tiny-qwen3-distributed-gptq")
    with parallel_state.single_rank():
        model, _ = load_model(config, "cpu", torch.bfloat16)
        writer = GPTQWriter(export)
        for name, projection in model.named_modules():
            if isinstance(projection, LocalLinear) and not isinstance(projection, ParallelLMHead):
                hessian = torch.eye(projection.weight.shape[1])
                packed, scales = quantize(projection.weight, hessian, count=1)
                writer.projection(name, packed, scales, projection.bias, model)
        writer.complete(model, config)
    return export

@contextmanager
def engine_for(directory, *, scheme, topology, use_graph):
    from src import Engine, EngineConfig

    dimensions = {"single": (1, 1, 1), "tp2": (2, 1, 1),
                  "pp2": (1, 2, 1), "dp2": (1, 1, 2)}
    tp, pp, dp = dimensions[topology]
    count = tp * pp * dp
    config = EngineConfig(
        model=str(directory), context_len=512, max_num_seqs=4,
        max_num_batched_tokens=64, num_kvcache_blocks=12,
        prefix_backend="none", dtype="bfloat16", quantization=scheme,
        kv_cache_dtype="fp8", enforce_eager=not use_graph,
        tp_size=tp, pp_size=pp, dp_size=dp, device_ids=list(range(count)),
    )
    engine = Engine(config)
    processes = []
    if dp > 1:
        processes = list(engine._client._procs)
    elif count > 1:
        processes = list(engine._client.engine_core.executor._procs)
    try:
        yield engine
    finally:
        engine.destroy()
        assert all(not process.is_alive() for process in processes)


def complete_round(engine):
    from src import SamplingParams

    prompts = [[5, 9, 14, 18, 22, 25, 29], [10 + index % 20 for index in range(128)],
               [31, 32, 33, 34]]
    lengths = [6, 4, 3]
    sequences = [
        engine.add_request(prompt, SamplingParams(max_tokens=count, ignore_eos=True))
        for prompt, count in zip(prompts, lengths)
    ]
    returned = {}
    for _ in range(128):
        if not engine.has_unfinished():
            break
        finished, _ = engine.step()
        for seq_id, tokens in finished:
            assert seq_id not in returned
            returned[seq_id] = tokens
    assert not engine.has_unfinished()
    assert set(returned) == {sequence.seq_id for sequence in sequences}
    result = [returned[sequence.seq_id] for sequence in sequences]
    assert [len(tokens) for tokens in result] == lengths
    if engine.config.dp_size == 1:
        assert not engine.scheduler.kv.blocks.used_ids
    return result


@pytest.mark.parametrize(
    "scheme", ["none", "fp8", "gptq"], ids=["bf16-weights", "fp8-weights", "gptq-weights"]
)
@pytest.mark.parametrize("topology", ["tp2", "pp2", "dp2"])
@pytest.mark.parametrize("use_graph", [False, True], ids=["eager", "graph"])
def test_fp8_parallel_requests_match_single_and_reuse_pages(
    request, scheme, topology, use_graph
):
    fixture = {
        "none": "distributed_checkpoint",
        "fp8": "distributed_fp8_checkpoint",
        "gptq": "distributed_gptq_checkpoint",
    }[scheme]
    checkpoint = request.getfixturevalue(fixture)
    with engine_for(checkpoint, scheme=scheme, topology="single", use_graph=use_graph) as single:
        reference = complete_round(single)
    with engine_for(checkpoint, scheme=scheme, topology=topology, use_graph=use_graph) as parallel:
        first = complete_round(parallel)
        second = complete_round(parallel)
    assert second == first
    # TP rounds partial projection results in BF16 before reduction. With quantized
    # weights, a near-tie may change the greedy trajectory (covered below with fixed histories).
    if topology == "tp2" and scheme != "none":
        assert [tokens[0] for tokens in first] == [tokens[0] for tokens in reference]
    else:
        assert first == reference


def fixed_history_logits(engine, prompt, reference_tokens, monkeypatch):
    from src import SamplingParams

    runner = engine._client.engine_core.executor.worker.model_runner
    observations = []

    def observe(_batch_size, logits):
        observations.append(logits.float().cpu())
        if reference_tokens is None:
            return logits.argmax(dim=-1)
        return torch.full(
            (1,), reference_tokens[len(observations) - 1], device=logits.device, dtype=torch.int64
        )

    with monkeypatch.context() as patch:
        # Nonzero temperature runs the full vocab collective on both TP ranks. Only the
        # driver's sampler is substituted so subsequent inputs share the reference history.
        patch.setattr(runner, "_sample", observe)
        sequence = engine.add_request(
            prompt, SamplingParams(max_tokens=6, ignore_eos=True, temperature=1.0)
        )
        for _ in range(16):
            if not engine.has_unfinished():
                break
            engine.step()
        assert sequence.is_finished and len(observations) == 6
    return torch.cat(observations), sequence.token_ids[sequence.num_prompt_tokens :]


@pytest.mark.parametrize("scheme", ["fp8", "gptq"])
def test_quantized_tp2_logits_remain_close_on_identical_history(request, scheme, monkeypatch):
    checkpoint = request.getfixturevalue(f"distributed_{scheme}_checkpoint")
    prompt = [5, 9, 14, 18, 22, 25, 29]
    with engine_for(checkpoint, scheme=scheme, topology="single", use_graph=False) as single:
        reference, tokens = fixed_history_logits(single, prompt, None, monkeypatch)
    with engine_for(checkpoint, scheme=scheme, topology="tp2", use_graph=False) as parallel:
        actual, forced = fixed_history_logits(parallel, prompt, tokens, monkeypatch)
    assert forced == tokens and torch.isfinite(actual).all()

    # Bound aggregate drift at roughly two BF16 ULPs in relative L2. Check greedy
    # equivalence independently for positions whose reference margin is large enough.
    error = (actual - reference).abs()
    relative_l2 = error.norm(dim=-1) / reference.norm(dim=-1)
    assert relative_l2.max() < 2 * torch.finfo(torch.bfloat16).eps
    best, next_best = reference.topk(2, dim=-1).values.unbind(dim=-1)
    clear_winner = best - next_best > 2 * error.amax(dim=-1)
    assert clear_winner.any()
    assert torch.equal(actual.argmax(dim=-1)[clear_winner], reference.argmax(dim=-1)[clear_winner])
