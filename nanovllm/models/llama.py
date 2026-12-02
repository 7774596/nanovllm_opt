from transformers import LlamaConfig

from nanovllm.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM, Qwen3Model


class LlamaDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config: LlamaConfig):
        super().__init__(config, qk_norm=False)

    def forward(self, positions, hidden_states, residual):
        if residual is None:
            normalized, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            normalized, residual = self.input_layernorm(hidden_states, residual, round_sum=True)
        attention = self.self_attn(positions, normalized)
        normalized, residual = self.post_attention_layernorm(attention, residual, round_sum=True)
        return self.mlp(normalized), residual


class LlamaModel(Qwen3Model):
    layer_class = LlamaDecoderLayer

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        normalized, _ = self.norm(hidden_states, residual, round_sum=True)
        return normalized


class LlamaForCausalLM(Qwen3ForCausalLM):
    model_class = LlamaModel
