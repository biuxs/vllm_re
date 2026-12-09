import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


class TensorSource:
    def __init__(self, directory):
        self._stack = ExitStack()
        self._shards = {}
        directory = Path(directory)
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            self.files = {key: directory / path for key, path in weight_map.items()}
            if self.files:
                return
        self.files = {}
        for path in sorted(directory.glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key in self.files:
                        raise ValueError(f"Duplicate checkpoint tensor: {key}")
                    self.files[key] = path
        if not self.files:
            raise FileNotFoundError(f"No safetensors files in {directory}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._shards.clear()
        return self._stack.__exit__(*exc)

    def read(self, name):
        if name not in self.files:
            raise ValueError(f"Missing checkpoint tensor: {name}")
        path = self.files[name]
        if path not in self._shards:
            self._shards[path] = self._stack.enter_context(
                safe_open(path, framework="pt", device="cpu")
            )
        return self._shards[path].get_tensor(name)

    def names(self, name):
        parts = {
            "qkv_proj": ("q_proj", "k_proj", "v_proj"),
            "gate_up_proj": ("gate_proj", "up_proj"),
        }
        for fused, originals in parts.items():
            if f".{fused}." in name and name not in self.files:
                return tuple(name.replace(fused, p) for p in originals)
        return (name,)

    def parameter(self, name, dim=0):
        names = self.names(name)
        tensors = [self.read(key) for key in names]
        return torch.cat(tensors, dim=dim) if len(tensors) > 1 else tensors[0]
