import json
import shutil
from pathlib import Path

from safetensors.torch import save_file

from ..quantization.schemes import get_scheme
from ..loading.metadata import FORMAT, MANIFEST


class CheckpointWriter:
    def __init__(self, destination, shard_bytes=256 * 1024**2):
        self.destination = Path(destination)
        if self.destination.exists() and any(self.destination.iterdir()):
            raise ValueError("Checkpoint destination must be new or empty")
        self.destination.mkdir(parents=True, exist_ok=True)
        self.shard_bytes = shard_bytes
        self.chunk, self.weight_map = {}, {}
        self.size = self.total_size = self.shard = 0

    def add(self, name, tensor):
        nbytes = tensor.numel() * tensor.element_size()
        if self.chunk and self.size + nbytes > self.shard_bytes:
            self.flush()
        self.chunk[name] = tensor.detach().cpu().contiguous().clone()
        self.size += nbytes
        self.total_size += nbytes

    def flush(self):
        if self.chunk:
            filename = f"model-{self.shard:05d}.safetensors"
            save_file(self.chunk, str(self.destination / filename))
            self.weight_map.update({name: filename for name in self.chunk})
            self.chunk, self.size, self.shard = {}, 0, self.shard + 1

    def finish(self):
        self.flush()
        index = {"metadata": {"total_size": self.total_size}, "weight_map": self.weight_map}
        (self.destination / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n"
        )


def write_metadata(config, destination):
    destination = Path(destination)
    config.hf_config.to_json_file(str(destination / "config.json"))
    for pattern in (
        "tokenizer*",
        "generation_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "chat_template*",
    ):
        for path in Path(config.model).glob(pattern):
            if path.is_file():
                shutil.copy2(path, destination / path.name)


def checkpoint_tensors(model):
    """Export canonical tensors without the embedding sentinel, TP padding or wrapper names."""
    vocab_size = model.lm_head.vocab_size
    for name, tensor in model.state_dict().items():
        if name == "model.embed_tokens.weight":
            tensor = tensor[1 : vocab_size + 1]
        elif name.startswith("lm_head."):
            if name == "lm_head.quantized.weight_scale":
                tensor = tensor[:, :vocab_size]
            elif name in ("lm_head.weight", "lm_head.bias", "lm_head.quantized.weight_fp8"):
                tensor = tensor[:vocab_size]
        yield name.replace(".quantized.", "."), tensor


def save_checkpoint(model, config, destination, *, shard_bytes=256 * 1024**2):
    recipe = get_scheme(config.quantization)
    writer = CheckpointWriter(destination, shard_bytes)
    for name, tensor in checkpoint_tensors(model):
        writer.add(name, tensor)
    writer.finish()
    write_metadata(config, writer.destination)
    manifest = {
        "format": FORMAT,
        "version": 2,
        "activation_dtype": "bfloat16",
        "scheme": config.quantization,
        "lm_head_quantized": isinstance(model.lm_head.quantized, recipe.linear),
        "modules": [
            name.removesuffix(".quantized")
            for name, module in model.named_modules()
            if isinstance(module, recipe.linear)
        ],
    }
    (writer.destination / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
