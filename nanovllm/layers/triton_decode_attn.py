"""Two-stage paged decode for BF16 GQA on Hopper."""

from dataclasses import dataclass
import re

import torch
import triton
import triton.language as tl


MAX_SPLITS = 32
EVICTION = {"default": "", "first": "evict_first", "last": "evict_last"}
AUTO_CONFIGS = {2: "mma-n64-s4-w4-p2-default", 4: "mma-n64-s4-w4-p2-default"}
CONFIG_ID = re.compile(r"(head|group|mma)-n(16|32|64|128)-s(4|8|16|32)-w(2|4|8)-p([1-4])-(default|first|last)")


@dataclass(frozen=True)
class DecodeConfig:
    schedule: str
    block_n: int
    num_splits: int
    num_warps: int
    num_stages: int
    eviction: str

    @classmethod
    def resolve(cls, name, group_size):
        if name == "auto":
            name = AUTO_CONFIGS[group_size]
        match = CONFIG_ID.fullmatch(name)
        if match is None:
            raise ValueError(f"Invalid triton_decode_attn_config: {name}")
        schedule, block_n, splits, warps, stages, eviction = match.groups()
        return cls(schedule, int(block_n), int(splits), int(warps), int(stages), eviction)


class DecodeWorkspace:
    """One stream-ordered workspace per runner, reused by all decoder layers."""

    def __init__(self, max_bs, num_q_heads, head_dim, device):
        self.mid_out = torch.empty((max_bs, num_q_heads, MAX_SPLITS, head_dim),
                                   dtype=torch.float32, device=device)
        self.mid_lse = torch.empty((max_bs, num_q_heads, MAX_SPLITS),
                                   dtype=torch.float32, device=device)
        self.out = torch.empty((max_bs, num_q_heads, head_dim), dtype=torch.bfloat16, device=device)


@triton.jit
def _paged_decode_scan(
    q, k, v, lengths, tables, mid_out, mid_lse,
    QS: tl.constexpr, QH: tl.constexpr, KVH: tl.constexpr,
    LS: tl.constexpr, TB: tl.constexpr, TP: tl.constexpr, PAGE: tl.constexpr,
    D: tl.constexpr, GQA: tl.constexpr, GROUP: tl.constexpr,
    N: tl.constexpr, SPLITS: tl.constexpr, PITCH: tl.constexpr,
    SCALE: tl.constexpr, EVICT: tl.constexpr, STAGES: tl.constexpr, MMA: tl.constexpr,
):
    batch, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    length = tl.load(lengths + batch * LS)
    M: tl.constexpr = 16 if MMA else GROUP
    group_lanes = tl.arange(0, M)
    heads = head * GROUP + group_lanes
    kv_head = head if GROUP == GQA else head // GQA
    n = tl.arange(0, N)
    d = tl.arange(0, D)
    tiles_per_split = tl.cdiv(length, N * SPLITS)
    start = split * tiles_per_split * N
    end = tl.minimum(length, start + tiles_per_split * N)
    mid = (batch * QH + heads) * PITCH + split
    if start < end:
        query = tl.load(q + batch * QS + heads[:, None] * D + d[None, :], group_lanes[:, None] < GROUP, 0)
        maximum = tl.full((M,), -float("inf"), tl.float32)
        total = tl.full((M,), 0, tl.float32)
        acc = tl.full((M, D), 0, tl.float32)
        for offset in tl.range(start, end, N, num_stages=STAGES):
            token = offset + n
            # A tile starts on an N boundary, and N divides PAGE.
            page = tl.load(tables + batch * TB + offset // PAGE * TP).to(tl.int64)
            kv = ((page * PAGE + token % PAGE) * KVH + kv_head)[:, None] * D + d[None, :]
            valid = token[:, None] < end
            key = tl.load(k + kv, valid, 0, eviction_policy=EVICT)
            value = tl.load(v + kv, valid, 0, eviction_policy=EVICT)
            if MMA:
                scores = tl.dot(query, tl.trans(key)) * SCALE
            else:
                scores = tl.sum(query[:, None, :].to(tl.float32) * key[None, :, :].to(tl.float32), 2) * SCALE
            scores = tl.where(token[None, :] < end, scores, -float("inf"))
            next_max = tl.maximum(maximum, tl.max(scores, 1))
            alpha = tl.exp2((maximum - next_max) * 1.4426950408889634)
            prob = tl.exp2((scores - next_max[:, None]) * 1.4426950408889634)
            total = total * alpha + tl.sum(prob, 1)
            if MMA:
                acc = tl.dot(prob.to(value.dtype), value, acc * alpha[:, None])
            else:
                acc = acc * alpha[:, None] + tl.sum(prob[:, :, None] * value[None, :, :].to(tl.float32), 1)
            maximum = next_max
        tl.store(mid_out + mid[:, None] * D + d[None, :], acc / total[:, None], group_lanes[:, None] < GROUP)
        tl.store(mid_lse + mid, maximum + tl.log(total), group_lanes < GROUP)
    else:
        tl.store(mid_lse + mid, -float("inf"), group_lanes < GROUP)


@triton.jit
def _paged_decode_reduce(mid_out, mid_lse, out, D: tl.constexpr,
                         SPLITS: tl.constexpr, PITCH: tl.constexpr):
    row = tl.program_id(0)
    s = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    lse = tl.load(mid_lse + row * PITCH + s)
    valid = lse != -float("inf")
    maximum = tl.max(lse, 0)
    safe_max = tl.where(maximum != -float("inf"), maximum, 0.0)
    weights = tl.exp2((lse - safe_max) * 1.4426950408889634)
    total = tl.sum(weights, 0)
    values = tl.load(mid_out + (row * PITCH + s[:, None]) * D + d[None, :], valid[:, None], 0)
    output = tl.sum(values * weights[:, None], 0) / tl.where(total > 0, total, 1.0)
    tl.store(out + row * D + d, output)


def triton_paged_decode_attn(q, k, v, context_lens, block_tables, scale, workspace, config):
    """Write static scratch and return a view valid until the next workspace call."""
    bs, q_heads, head_dim = q.shape
    _, block_size, kv_heads, _ = k.shape
    gqa = q_heads // kv_heads
    group = 1 if config.schedule == "head" else gqa
    _paged_decode_scan[(bs, q_heads // group, config.num_splits)](
        q, k, v, context_lens, block_tables, workspace.mid_out, workspace.mid_lse,
        q.stride(0), q_heads, kv_heads, context_lens.stride(0), *block_tables.stride(),
        block_size, head_dim, gqa, group, config.block_n, config.num_splits, MAX_SPLITS,
        scale, EVICTION[config.eviction], config.num_stages, config.schedule == "mma", num_warps=config.num_warps,
        num_stages=config.num_stages,
    )
    _paged_decode_reduce[(bs * q_heads,)](
        workspace.mid_out, workspace.mid_lse, workspace.out,
        head_dim, config.num_splits, MAX_SPLITS, num_warps=4,
    )
    return workspace.out[:bs]
