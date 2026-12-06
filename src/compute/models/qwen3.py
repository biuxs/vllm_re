import torch
from torch import nn
from transformers.models.qwen3 import Qwen3Config

from ..layers import (
    Attention,
    MergedColumnParallelLinear,
    ParallelLMHead,
    QKVParallelLinear,
    RMSNorm,
    RotaryEmbedding,
    RowParallelLinear,
    SiluAndMul,
    VocabParallelEmbedding,
)
from ..layers.attention import AttnInputs
from ..layers.linear import get_weight_loader
from ...distributed import IntermediateTensors, PPMissingLayer, get_pp_group, get_pp_indices


def _parse_layer_idx(name: str) -> int | None:
    prefix = "model.layers."
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix) :]
    idx = rest.split(".", 1)[0]
    try:
        return int(idx)
    except ValueError:
        return None

class Qwen3MLP(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size, [config.intermediate_size, config.intermediate_size], bias=False
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size, config.hidden_size, bias=False, input_is_parallel=True
        )
        self.act_fn = SiluAndMul()
    def forward(self,x:torch.Tensor):
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Qwen3Attention(nn.Module):
    def __init__(self,config:Qwen3Config,layer_id:int):
        super().__init__()

        self.head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=getattr(config, "attention_bias", False),
        )
        self.num_heads, self.num_kv_heads = self.qkv_proj.num_heads, self.qkv_proj.num_kv_heads
        self.o_proj = RowParallelLinear(
            self.qkv_proj.num_heads_total * self.head_dim,
            config.hidden_size,
            input_is_parallel=True,
        )
        self.q_size, self.kv_size = (
            self.num_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
        )
        self.attn = Attention(self.num_heads, self.head_dim, self.num_kv_heads, layer_id=layer_id)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        
    def forward(self, positions, hidden_states, rotary_emb, attn):
        q, k, v = self.qkv_proj(hidden_states).split([self.q_size, self.kv_size, self.kv_size], -1)
        q = q.unflatten(-1, (self.num_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
        q = self.q_norm(q)[0]
        k = self.k_norm(k)[0]
        q, k = rotary_emb(positions, q, k)
        return self.o_proj(self.attn(q, k, v, attn))

class Qwen3DecoderLayer(nn.Module):
    def __init__(self,config:Qwen3Config,layer_id:int):
        super().__init__()
        self.self_attn = Qwen3Attention(config,layer_id)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size,eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,eps=config.rms_norm_eps)

    def forward(self,
                positions:torch.Tensor,
                hidden_states:torch.Tensor,
                rotary_emd:RotaryEmbedding,
                residual:torch.Tensor | None,
                attn:AttnInputs
                ) -> tuple[torch.Tensor,torch.Tensor | None]:

        hidden_states,residual = self.input_layernorm(hidden_states,residual)

        hidden_states = self.self_attn(positions,hidden_states,rotary_emd,attn)

        hidden_states,residual = self.post_attention_layernorm(hidden_states,residual)

        return self.mlp(hidden_states),residual

class Qwen3Model(nn.Module):
    def __init__(self, config:Qwen3Config):
        super().__init__()
        pp = get_pp_group()
        self.rotary_emb = RotaryEmbedding.from_config(config)
        self.start_layer, self.end_layer = get_pp_indices(
             config.num_hidden_layers, pp.group_rank, pp.size
        )
        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size)
            if pp.is_first_rank
            else PPMissingLayer()
        )

        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config,layer_id= local_i) for local_i in range(self.end_layer - self.start_layer)]
        )

        self.norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if pp.is_last_rank
            else PPMissingLayer()
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn: AttnInputs,
        intermediate_tensors: IntermediateTensors | None = None,
    ):
        if intermediate_tensors is None:
            h, residual = self.embed_tokens(input_ids), None
        else:
            h = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        for layer in self.layers:
            h, residual = layer(positions, h, self.rotary_emb, residual, attn)

        if get_pp_group().is_last_rank:
            return self.norm(h, residual)[0]

        return IntermediateTensors(hidden_states=h, residual=residual)

class Qwen3ForCausalLM(nn.Module):
    def __init__(self,config:Qwen3Config):
        super().__init__()

        self.model = Qwen3Model(config)

        self.tie_word_embeddings = getattr(config, "tie_word_embeddings", False)
        self.lm_head = (
            ParallelLMHead(config.hidden_size, config.vocab_size, bias=False)
            if get_pp_group().is_last_rank
            else PPMissingLayer()
        )
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn: AttnInputs,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, attn, intermediate_tensors)

    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states)

    def load_weights(self, weights):
        stacked = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params = dict(self.named_parameters())
        loaded = set()
        seen: dict[str, set[str | int]] = {}
        for name, w in weights:
            layer_idx = _parse_layer_idx(name)
            if layer_idx is not None:
                if not (self.model.start_layer <= layer_idx < self.model.end_layer):
                    continue
                name = name.replace(
                    f"model.layers.{layer_idx}.",
                    f"model.layers.{layer_idx - self.model.start_layer}.",
                    1,
                )
            # Tied checkpoints may omit lm_head, including on the final PP stage.
            if self.tie_word_embeddings and name == "model.embed_tokens.weight" and "lm_head.weight" in params:
                get_weight_loader(params["lm_head.weight"])(params["lm_head.weight"], w)
                loaded.add("lm_head.weight")
            module, _, tensor_name = name.rpartition(".")
            prefix, _, projection = module.rpartition(".")
            for merged, individual, shard_id in stacked:
                if projection != individual:
                    continue
                target_name = f"{prefix}.{merged}.{tensor_name}"
                if target_name in params:
                    param = params[target_name]
                    param.weight_loader(param, w, shard_id)
                    seen.setdefault(target_name, set()).add(shard_id)
                break
            else:
                if name in params:
                    get_weight_loader(params[name])(params[name], w)
                    loaded.add(name)
        for name, shards in seen.items():
            if len(shards) == (3 if ".qkv_proj." in name else 2):
                loaded.add(name)
        unloaded = set(params) - loaded
        if unloaded:
            preview = ", ".join(sorted(unloaded)[:8])
            raise ValueError(f"checkpoint is missing {len(unloaded)} local weights: {preview}")

    def argmax(self, hidden_states):
        return self.lm_head.argmax(hidden_states)
