import json

import torch

from .save import CheckpointWriter, checkpoint_tensors, write_metadata

OPTIONS = {
    "quant_method": "gptq",
    "bits": 4,
    "group_size": 128,
    "sym": True,
    "desc_act": False,
    "checkpoint_format": "gptq_v2",
}


class GPTQWriter(CheckpointWriter):
    def __init__(self, destination):
        super().__init__(destination)
        self.quantized_projections = set()

    def projection(self, name, weight, scales, bias, model):
        self.quantized_projections.add(name)
        if name.endswith("qkv_proj"):
            attn = model.get_submodule(name.rsplit(".", 1)[0])
            parts, widths = (
                ("q_proj", "k_proj", "v_proj"),
                (attn.q_size, attn.kv_size, attn.kv_size),
            )
        elif name.endswith("gate_up_proj"):
            parts, widths = ("gate_proj", "up_proj"), (weight.shape[1] // 2,) * 2
        else:
            parts, widths = (name.rsplit(".", 1)[-1],), (weight.shape[1],)
        offset = 0
        for part, width in zip(parts, widths):
            path = name.rsplit(".", 1)[0] + "." + part
            self.add(path + ".qweight", weight[:, offset : offset + width])
            self.add(path + ".scales", scales[:, offset : offset + width])
            self.add(
                path + ".qzeros",
                torch.full((scales.shape[0], width // 8), -2004318072, dtype=torch.int32),
            )
            self.add(path + ".g_idx", torch.arange(weight.shape[0] * 8, dtype=torch.int32) // 128)
            if bias is not None:
                self.add(path + ".bias", bias[offset : offset + width])
            offset += width

    def complete(self, model, config):
        for name, tensor in checkpoint_tensors(model):
            if name.rsplit(".", 1)[0] not in self.quantized_projections:
                self.add(name, tensor)
        self.finish()
        write_metadata(config, self.destination)
        path = self.destination / "config.json"
        contents = json.loads(path.read_text())
        contents["quantization_config"] = OPTIONS
        path.write_text(json.dumps(contents, indent=2) + "\n")
