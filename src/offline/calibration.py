import json
from hashlib import sha256
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ..compute.layers.attention import AttnInputs, AttnMetadata, attention_context
from ..compute.kv_pool import KVPool
from ..quantization.gptq import GPTQLinear
from .gptq import quantize


def replay(layer, states, metadata, rope, device):
    for (hidden, residual), (positions, attn) in zip(states, metadata):
        yield layer(
            positions,
            hidden.to(device),
            rope,
            None if residual is None else residual.to(device),
            attn,
        )


def collect_hessian(module, forwards):
    in_features = module.weight.shape[1]
    hessian = torch.zeros(
        (in_features, in_features), device=module.weight.device, dtype=torch.float32
    )
    count = 0

    def collect(_module, args):
        nonlocal count
        x = args[0].reshape(-1, in_features).float()
        hessian.addmm_(x.t(), x)
        count += x.shape[0]

    hook = module.register_forward_pre_hook(collect)
    try:
        for _ in forwards:
            pass
    finally:
        hook.remove()
    return hessian, count


@torch.no_grad()
def calibrate(model, config, dataset, *, samples=32, length=512, writer=None, mse=False):
    tokenizer = AutoTokenizer.from_pretrained(config.model, local_files_only=True)
    device = next(model.parameters()).device
    length = min(length, config.context_len)
    kv = KVPool(
        config.hf_config,
        num_blocks=(length + 255) // 256,
        block_size=256,
        device=device,
        dtype=torch.bfloat16,
    )
    records = [
        json.loads(line)["text"]
        for line in Path(dataset).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][:samples]
    tokens = [tokenizer.encode(text, truncation=True, max_length=length) for text in records]
    tokens = [ids for ids in tokens if ids]
    if not tokens:
        raise ValueError("GPTQ needs nonempty JSONL text calibration samples")
    states, metadata = [], []
    for ids in tokens:
        n = len(ids)
        positions = torch.arange(n, device=device)
        cu = torch.tensor([0, n], device=device, dtype=torch.int32)
        tables = torch.arange((n + 255) // 256, device=device, dtype=torch.int32)[None]
        metadata.append((positions, AttnInputs(positions.int(), True, cu, cu, n, n, tables)))
        states.append((model.model.embed_tokens(torch.tensor(ids, device=device)).cpu(), None))
    rope = model.model.rotary_emb
    with attention_context(AttnMetadata(kv_cache=kv.kv_cache)):
        for index, layer in enumerate(model.model.layers):
            for path in (
                "self_attn.qkv_proj",
                "self_attn.o_proj",
                "mlp.gate_up_proj",
                "mlp.down_proj",
            ):
                module = layer.get_submodule(path)
                hessian, count = collect_hessian(
                    module, replay(layer, states, metadata, rope, device)
                )
                packed, scales = quantize(module.weight, hessian, count, mse=mse)
                del hessian
                name = f"model.layers.{index}.{path}"
                if writer is not None:
                    writer.projection(name, packed, scales, module.bias, model)
                module.set_quantized(GPTQLinear(packed, scales))
                print("GPTQ", name, flush=True)
            states = [
                (hidden.cpu(), residual.cpu())
                for hidden, residual in replay(layer, states, metadata, rope, device)
            ]
    return {
        "dataset_sha256": sha256(Path(dataset).read_bytes()).hexdigest(),
        "samples": len(tokens),
        "tokens": sum(map(len, tokens)),
        "group_size": 128,
        "damping": 0.01,
        "desc_act": False,
        "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        "true_sequential": True,
        "scale_search": "diagonal-weighted MSE, 9 clipping candidates" if mse else "absmax",
    }
