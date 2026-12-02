from functools import lru_cache
import torch
from torch import nn


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class RotaryEmbedding(nn.Module):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        llama3_scaling: tuple[float, float, float, int] | None = None,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = 1.0 / (base**(torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        if llama3_scaling is not None:
            factor, low, high, old_length = llama3_scaling
            wavelength = 2 * torch.pi / inv_freq
            scaled = torch.where(wavelength > old_length / low, inv_freq / factor, inv_freq)
            smooth = (old_length / wavelength - low) / (high - low)
            mid = (wavelength >= old_length / high) & (wavelength <= old_length / low)
            inv_freq = torch.where(mid, (1 - smooth) * scaled / factor + smooth * scaled, scaled)
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        query = apply_rotary_emb(query, cos, sin)
        key = apply_rotary_emb(key, cos, sin)
        return query, key


class LlamaRotaryEmbedding(RotaryEmbedding):

    def forward(self, positions, query, key):
        cos, sin = self.cos_sin_cache[positions].to(query.dtype).chunk(2, dim=-1)

        def rotate(x):
            first, second = x.chunk(2, dim=-1)
            return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)

        return rotate(query), rotate(key)


@lru_cache(1)
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    llama3_scaling: tuple[float, float, float, int] | None = None,
):
    embedding = RotaryEmbedding if llama3_scaling is None else LlamaRotaryEmbedding
    rotary_emb = embedding(head_size, rotary_dim, max_position, base, llama3_scaling)
    return rotary_emb
