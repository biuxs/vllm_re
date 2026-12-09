import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3Config

from src.compute.models.loader import init_context
from src.compute.models.qwen3 import Qwen3ForCausalLM
from src.config import EngineConfig
from src.distributed import parallel_state
from src.loading import load_model
from src.loading.metadata import read_manifest
from src.loading.native import shard_nvfp4_scales
from src.offline.checkpoint import GPTQWriter
from src.offline.gptq import quantize
from src.offline.save import checkpoint_tensors, save_checkpoint


@pytest.fixture
def dense_checkpoint(tmp_path):
    path = tmp_path / "dense"
    path.mkdir()
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        attention_bias=True,
    )
    config.save_pretrained(path)
    generator = torch.Generator().manual_seed(17)
    with parallel_state.single_rank(), init_context(torch.bfloat16), torch.no_grad():
        model = Qwen3ForCausalLM(config)
        for parameter in model.parameters():
            parameter.normal_(std=0.125, generator=generator)
        tensors = {
            name: tensor.clone()
            for name, tensor in checkpoint_tensors(model)
            if name != "lm_head.weight"
        }
    save_file(tensors, path / "model.safetensors")
    return path


@pytest.fixture
def fp8_checkpoint(dense_checkpoint, tmp_path):
    path = tmp_path / "fp8"
    with parallel_state.single_rank():
        config = EngineConfig(str(dense_checkpoint), quantization="fp8")
        model, report = load_model(config, "cpu", torch.bfloat16, quantize_lm_head=True)
        assert report["execution"] == "W8A16 PyTorch reference"
        assert len(report["replaced"]) == 9
        save_checkpoint(model, config, path, shard_bytes=16 * 1024)
    return path, model


@torch.inference_mode()
def test_fp8_checkpoint_round_trip_preserves_projection_and_lm_head(fp8_checkpoint):
    path, original = fp8_checkpoint
    inputs = torch.randn(3, 128, generator=torch.Generator().manual_seed(23)).bfloat16()
    with parallel_state.single_rank():
        config = EngineConfig(str(path))
        restored, report = load_model(config, "cpu", torch.bfloat16)
        assert config.quantization == "fp8"
        assert report["loading"] == "native_quantized"
        logits = original.compute_logits(inputs)
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(restored.compute_logits(inputs), logits, rtol=0, atol=0)
        assert torch.equal(restored.argmax(inputs), logits.argmax(-1))
        for left, right in zip(original.model.layers, restored.model.layers, strict=True):
            torch.testing.assert_close(
                left.self_attn.qkv_proj(inputs), right.self_attn.qkv_proj(inputs), rtol=0, atol=0
            )


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("pp_rank", [0, 1])
def test_fp8_checkpoint_uses_rank_local_projection_weights(fp8_checkpoint, tp_rank, pp_rank):
    path, original = fp8_checkpoint
    config = EngineConfig(str(path), tp_size=2, pp_size=2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(parallel_state, "TP", parallel_state.Group([0, 1], tp_rank, object(), object()))
        patch.setattr(parallel_state, "PP", parallel_state.Group([0, 1], pp_rank, object(), object()))
        local, report = load_model(config, "cpu", torch.bfloat16)

    assert (report["tp_rank"], report["pp_rank"]) == (tp_rank, pp_rank)
    assert local.model.start_layer == pp_rank and len(local.model.layers) == 1
    local_attn = local.model.layers[0].self_attn
    full_attn = original.model.layers[pp_rank].self_attn
    rows = torch.cat([start + width * tp_rank + torch.arange(width)
                      for start, width in ((0, 64), (128, 32), (192, 32))])
    actual, expected = local_attn.qkv_proj.quantized, full_attn.qkv_proj.quantized
    assert torch.equal(actual.weight_fp8.view(torch.uint8), expected.weight_fp8.view(torch.uint8)[rows])
    assert torch.equal(actual.weight_scale, expected.weight_scale[:, rows])
    actual, expected = local_attn.o_proj.quantized, full_attn.o_proj.quantized
    cols = slice(64 * tp_rank, 64 * (tp_rank + 1))
    assert torch.equal(actual.weight_fp8.view(torch.uint8), expected.weight_fp8.view(torch.uint8)[:, cols])
    assert torch.equal(actual.weight_scale, expected.weight_scale)


@pytest.mark.parametrize(
    ("invalid", "match"),
    [
        ({"version": 0}, "format/version"),
        ({"scheme": "invalid"}, "scheme|quantization"),
        ({"activation_dtype": "float16"}, "BF16"),
        ({"modules": ["lm_head", "lm_head"]}, "unique"),
    ],
)
def test_native_manifest_rejects_inconsistent_metadata(tmp_path, invalid, match):
    manifest = {
        "format": "vllm_re", "version": 2, "activation_dtype": "bfloat16",
        "scheme": "fp8", "modules": ["lm_head"],
    }
    manifest.update(invalid)
    (tmp_path / "quantization.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        read_manifest(tmp_path)


def test_gptq_writer_and_loader_preserve_packing_and_scales(dense_checkpoint, tmp_path, monkeypatch):
    recovered = []

    def capture_marlin_inputs(weight, scales):
        recovered.append((weight, scales))
        return torch.nn.Identity()

    monkeypatch.setattr("src.loading.gptq.GPTQLinear", capture_marlin_inputs)
    path = tmp_path / "gptq"
    with parallel_state.single_rank():
        config = EngineConfig(str(dense_checkpoint))
        model, _ = load_model(config, "cpu", torch.bfloat16)
        projection = model.model.layers[0].self_attn.qkv_proj
        packed, scales = quantize(projection.weight, torch.eye(128), 1, mse=True)
        writer = GPTQWriter(path)
        writer.projection("model.layers.0.self_attn.qkv_proj", packed, scales, projection.bias, model)
        writer.complete(model, config)
        _, report = load_model(EngineConfig(str(path)), "cpu", torch.bfloat16)

    assert report["loading"] == "gptq_checkpoint"
    assert len(recovered) == 1
    actual_packed, actual_scales = recovered[0]
    assert torch.equal(actual_packed, packed)
    assert torch.equal(actual_scales, scales)


def test_nvfp4_scales_shard_columns_and_pad_rows():
    partition = SimpleNamespace(
        global_shape=(128, 128), n=64, k=64, k_start=64, rows=torch.arange(64, 124)
    )
    # Canonical storage orders each 128x4 tile by row % 32, row // 32, then group.
    logical = torch.arange(128 * 8).reshape(128, 8).remainder(251).to(torch.uint8)
    encoded = logical.reshape(4, 32, 2, 4).permute(2, 1, 0, 3).flatten()
    result = shard_nvfp4_scales(encoded, partition)
    decoded = result.reshape(32, 4, 4).permute(1, 0, 2).reshape(128, 4)
    assert torch.equal(decoded[:60], logical[64:124, 4:])
    assert torch.count_nonzero(decoded[60:]).item() == 0
