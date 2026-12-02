from transformers import LlamaConfig

from nanovllm.models.qwen3 import Qwen3DecoderLayer, Qwen3ForCausalLM, Qwen3Model


class LlamaDecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config: LlamaConfig):
        super().__init__(config, qk_norm=False)

    def forward(self, positions, hidden_states, residual):
        if residual is not None:
            hidden_states = hidden_states + residual
        attention = self.self_attn(positions, self.input_layernorm(hidden_states))
        residual = hidden_states + attention
        return self.mlp(self.post_attention_layernorm(residual)), residual


class LlamaModel(Qwen3Model):
    layer_class = LlamaDecoderLayer

    def forward(self, input_ids, positions):
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        return self.norm(hidden_states + residual)


class LlamaForCausalLM(Qwen3ForCausalLM):
    model_class = LlamaModel
