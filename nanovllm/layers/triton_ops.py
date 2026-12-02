"""Inference kernels for packed QKV, residual normalization, and gated MLPs."""

import torch
import triton
import triton.language as tl


# Shape-specific choices can be reproduced with the Phase 2B operator benchmark.
QKV_TILINGS = {
    "head": (1, 4, False),
    "head_w1": (1, 1, False),
    "pair": (2, 4, False),
    "quad": (4, 4, False),
    "quad_token": (4, 4, True),
    "octet_token": (8, 4, True),
}
QKV_AUTO = {
    (True, False): "quad",
    (True, True): "octet_token",
    (False, False): "pair",
    (False, True): "octet_token",
}
ADD_RMS_NORM_MODELS = {"llama"}
SILU_AND_MUL_MODELS = {"llama"}


@triton.jit
def _rotate(qkv, offsets, cos, sin, weight, lanes, mask,
            HALF: tl.constexpr, NORM: tl.constexpr, LLAMA: tl.constexpr, EPS: tl.constexpr):
    dtype: tl.constexpr = qkv.dtype.element_ty
    left = tl.load(qkv + offsets, mask, 0).to(tl.float32)
    right = tl.load(qkv + offsets + HALF, mask, 0).to(tl.float32)
    if NORM:
        inverse = tl.rsqrt((tl.sum(left * left, 1) + tl.sum(right * right, 1)) / (2 * HALF) + EPS)
        wl = tl.load(weight + lanes).to(tl.float32)
        wr = tl.load(weight + lanes + HALF).to(tl.float32)
        left = (left * inverse[:, None] * wl).to(dtype).to(tl.float32)
        right = (right * inverse[:, None] * wr).to(dtype).to(tl.float32)
    if LLAMA:
        # Eager Llama RoPE rounds each product to the model dtype before add/sub.
        lc = (left * cos).to(dtype).to(tl.float32)
        rs = (right * sin).to(dtype).to(tl.float32)
        rc = (right * cos).to(dtype).to(tl.float32)
        ls = (left * sin).to(dtype).to(tl.float32)
        return lc - rs, rc + ls
    return left * cos - right * sin, right * cos + left * sin


@triton.jit
def _packed_qkv_kernel(
    qkv, q_weight, k_weight, rope, positions, slots, k_cache, v_cache, q_out, k_out,
    ROW: tl.constexpr, POSITION_STRIDE: tl.constexpr, SLOT_STRIDE: tl.constexpr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr, Q_CTAS: tl.constexpr, TOKEN_MAJOR: tl.constexpr,
    NORM: tl.constexpr, LLAMA: tl.constexpr, EPS: tl.constexpr,
    STORE_CACHE: tl.constexpr, DENSE_K: tl.constexpr,
):
    if TOKEN_MAJOR:
        token, group = tl.program_id(1), tl.program_id(0)
    else:
        token, group = tl.program_id(0), tl.program_id(1)
    lanes = tl.arange(0, D // 2)
    head = tl.arange(0, HEADS_PER_CTA)
    position = tl.load(positions + token * POSITION_STRIDE).to(tl.int64)
    cos = tl.load(rope + position * D + lanes).to(tl.float32)
    sin = tl.load(rope + position * D + D // 2 + lanes).to(tl.float32)
    if LLAMA:
        dtype: tl.constexpr = qkv.dtype.element_ty
        cos = cos.to(dtype).to(tl.float32)
        sin = sin.to(dtype).to(tl.float32)
    if group < Q_CTAS:
        heads = group * HEADS_PER_CTA + head
        mask = heads[:, None] < Q_HEADS
        offsets = heads[:, None] * D + lanes[None, :]
        left, right = _rotate(qkv, token * ROW + offsets, cos[None, :], sin[None, :],
                              q_weight, lanes, mask, D // 2, NORM, LLAMA, EPS)
        output = q_out + token * Q_HEADS * D + offsets
        tl.store(output, left, mask)
        tl.store(output + D // 2, right, mask)
    else:
        heads = (group - Q_CTAS) * HEADS_PER_CTA + head
        offsets = heads[:, None] * D + lanes[None, :]
        mask = heads[:, None] < KV_HEADS
        slot = -1
        if STORE_CACHE:
            slot = tl.load(slots + token * SLOT_STRIDE).to(tl.int64)
        if DENSE_K or slot >= 0:
            key_offsets = token * ROW + Q_HEADS * D + offsets
            left, right = _rotate(qkv, key_offsets, cos[None, :], sin[None, :],
                                  k_weight, lanes, mask, D // 2, NORM, LLAMA, EPS)
            if DENSE_K:
                output = k_out + token * KV_HEADS * D + offsets
                tl.store(output, left, mask)
                tl.store(output + D // 2, right, mask)
            if STORE_CACHE:
                value_offsets = key_offsets + KV_HEADS * D
                v_left = tl.load(qkv + value_offsets, mask & (slot >= 0), 0)
                v_right = tl.load(qkv + value_offsets + D // 2, mask & (slot >= 0), 0)
                cache_offsets = slot * KV_HEADS * D + offsets
                tl.store(k_cache + cache_offsets, left, mask & (slot >= 0))
                tl.store(k_cache + cache_offsets + D // 2, right, mask & (slot >= 0))
                tl.store(v_cache + cache_offsets, v_left, mask & (slot >= 0))
                tl.store(v_cache + cache_offsets + D // 2, v_right, mask & (slot >= 0))


def _fused_qkv(qkv, cos_sin_cache, positions, slot_mapping, k_cache, v_cache,
               num_q_heads, num_kv_heads, q_weight, k_weight, eps, llama, dense_k, tiling):
    tokens = qkv.size(0)
    head_dim = qkv.size(1) // (num_q_heads + 2 * num_kv_heads)
    if tiling == "auto":
        tiling = QKV_AUTO.get((q_weight is not None, dense_k), "pair")
    heads, warps, token_major = QKV_TILINGS[tiling]
    q_ctas = triton.cdiv(num_q_heads, heads)
    groups = q_ctas + triton.cdiv(num_kv_heads, heads)
    grid = (groups, tokens) if token_major else (tokens, groups)
    q = qkv.new_empty((tokens, num_q_heads, head_dim))
    k = qkv.new_empty((tokens, num_kv_heads, head_dim)) if dense_k else None
    store = k_cache is not None and k_cache.numel() > 0
    _packed_qkv_kernel[grid](
        qkv, q_weight, k_weight, cos_sin_cache, positions, slot_mapping, k_cache, v_cache, q, k,
        qkv.stride(0), positions.stride(0), slot_mapping.stride(0) if store else 0,
        num_q_heads, num_kv_heads, head_dim, heads, q_ctas, token_major,
        q_weight is not None, llama, eps, store, dense_k, num_warps=warps, enable_fp_fusion=not llama,
    )
    # Dense prefill also needs V. A view reuses the packed projection in FlashAttention.
    v = None
    if dense_k:
        v = qkv[:, -num_kv_heads * head_dim:].view(tokens, num_kv_heads, head_dim)
    return q, k, v


def fused_qk_norm_rope_kvcache_store(
    qkv, q_norm_weight, k_norm_weight, cos_sin_cache, positions, slot_mapping, k_cache, v_cache,
    eps, num_q_heads, num_kv_heads, *, dense_k=False, tiling="auto",
):
    return _fused_qkv(qkv, cos_sin_cache, positions, slot_mapping, k_cache, v_cache,
                      num_q_heads, num_kv_heads, q_norm_weight, k_norm_weight,
                      eps, False, dense_k, tiling)


def fused_rope_kvcache_store(
    qkv, cos_sin_cache, positions, slot_mapping, k_cache, v_cache,
    num_q_heads, num_kv_heads, *, dense_k=False, tiling="auto", llama=True,
):
    return _fused_qkv(qkv, cos_sin_cache, positions, slot_mapping, k_cache, v_cache,
                      num_q_heads, num_kv_heads, None, None, 0.0, llama, dense_k, tiling)


@triton.jit
def _add_rms_norm(x, residual, weight, out, summed, WIDTH: tl.constexpr,
                  BLOCK: tl.constexpr, EPS: tl.constexpr, ROUND_SUM: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    mask = lane < WIDTH
    offset = row * WIDTH + lane
    total = tl.load(x + offset, mask, 0).to(tl.float32)
    total += tl.load(residual + offset, mask, 0).to(tl.float32)
    dtype: tl.constexpr = x.dtype.element_ty
    rounded = total.to(dtype)
    tl.store(summed + offset, rounded, mask)
    if ROUND_SUM:
        total = rounded.to(tl.float32)
    scale = tl.rsqrt(tl.sum(total * total, 0) / WIDTH + EPS)
    norm = total * scale
    w = tl.load(weight + lane, mask, 0).to(tl.float32)
    tl.store(out + offset, norm * w, mask)


def fused_add_rms_norm(x, residual, weight, eps, *, round_sum=False):
    width = x.size(-1)
    output, summed = torch.empty_like(x), torch.empty_like(x)
    _add_rms_norm[(x.numel() // width,)](
        x, residual, weight, output, summed, width, triton.next_power_of_2(width), eps, round_sum,
        num_warps=4 if width < 4096 else 8,
    )
    return output, summed


@triton.jit
def _silu_mul(x, out, WIDTH: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = lane + lane // WIDTH * WIDTH
    a = tl.load(x + offset, lane < COUNT, 0).to(tl.float32)
    b = tl.load(x + offset + WIDTH, lane < COUNT, 0).to(tl.float32)
    act = a * tl.sigmoid(a)
    tl.store(out + lane, act * b, lane < COUNT)


def fused_silu_and_mul(x):
    width = x.size(-1) // 2
    output = x.new_empty((*x.shape[:-1], width))
    _silu_mul[(triton.cdiv(output.numel(), 256),)](x, output, width, output.numel(), 256)
    return output
