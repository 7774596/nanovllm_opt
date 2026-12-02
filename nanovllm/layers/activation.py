import torch
from torch import nn
import torch.nn.functional as F


class SiluAndMul(nn.Module):

    def __init__(self):
        super().__init__()
        self.use_triton = False

    @torch.compile
    def compiled_forward(self, x: torch.Tensor) -> torch.Tensor:
        x, y = x.chunk(2, -1)
        return F.silu(x) * y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton and x.is_contiguous():
            from nanovllm.layers.triton_ops import fused_silu_and_mul

            return fused_silu_and_mul(x)
        return self.compiled_forward(x)
