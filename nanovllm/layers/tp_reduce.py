import os

import torch
import torch.distributed as dist

from nanovllm.utils.context import get_context


MAX_DECODE_ELEMENTS = 1024 * 512


def configure_transport(rank, world_size):
    if world_size != 2:
        return False
    try:
        peer = torch.cuda.can_device_access_peer(rank, 1 - rank)
    except RuntimeError:
        peer = False
    if not peer:
        os.environ.setdefault("NCCL_PROTO", "LL")
        os.environ.setdefault("NCCL_ALGO", "Ring")
    return peer


class PeerAllReduce:
    """One-shot CUDA symmetric-memory reduction for small decode activations."""

    def __init__(self, dtype, peer_access):
        available = torch.tensor([int(peer_access)], dtype=torch.int32, device="cuda")
        dist.all_reduce(available, op=dist.ReduceOp.MIN)
        self.buffer = None
        if available.item() == 0:
            return
        from torch.distributed import _symmetric_memory as symmetric
        self.group = dist.group.WORLD.group_name
        try:
            buffer = symmetric.empty(MAX_DECODE_ELEMENTS, dtype=dtype, device=torch.device("cuda"))
            symmetric.rendezvous(buffer, dist.group.WORLD)
            probe = buffer[:256].fill_(dist.get_rank() + 1)
            reduced = torch.ops.symm_mem.one_shot_all_reduce(probe, "sum", self.group)
            if reduced[0].item() != 3:
                raise RuntimeError("One-shot reduction probe returned the wrong rank sum")
            self.buffer = buffer
        except (RuntimeError, NotImplementedError) as exc:
            print(f"Symmetric memory unavailable, using NCCL: {exc}", flush=True)
        ready = torch.tensor([int(self.buffer is not None)], dtype=torch.int32, device="cuda")
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
        if ready.item() == 0:
            self.buffer = None

    def __call__(self, value):
        if self.buffer is None or get_context().is_prefill or value.numel() > MAX_DECODE_ELEMENTS:
            dist.all_reduce(value)
            return value
        staged = self.buffer[:value.numel()].view(value.shape)
        staged.copy_(value)
        return torch.ops.symm_mem.one_shot_all_reduce(staged, "sum", self.group)
