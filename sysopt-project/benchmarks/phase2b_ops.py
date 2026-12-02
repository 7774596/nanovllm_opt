"""Correctness gates and operator timings shared by the tests and tuner."""

import json
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
import triton
from triton.testing import do_bench, do_bench_cudagraph

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "nano-vllm"))

from flash_attn import flash_attn_with_kvcache
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import store_kvcache
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.rotary_embedding import LlamaRotaryEmbedding, RotaryEmbedding
from nanovllm.layers.triton_decode_attn import DecodeWorkspace, triton_paged_decode_attn
from nanovllm.layers.triton_ops import fused_add_rms_norm, fused_qk_norm_rope_kvcache_store
from nanovllm.layers.triton_ops import fused_rope_kvcache_store, fused_silu_and_mul


DEVICE = "cuda"
DTYPE = torch.bfloat16
SCALE = 128 ** -0.5
PEAK_GBS = 3350
# W2 representative middle/tail and W3 representative steady decode.
# Padding is included in the batch size. Pages are shuffled and private per row.
DECODE_CASES = {
    "w2_middle": [169 + 7 * (i % 75) for i in range(166)] + [0] * 2,
    "w2_tail": [513 + 3 * i for i in range(10)] + [0] * 6,
    "w3": [1152] * 64,
}
EDGE_LENS = [0, 1, 257, 513, 1152, 256, 1281, 0]


def guarded_gpu():
    path = os.getenv("PHASE1_GPU_METADATA")
    if not path:
        raise SystemExit("Launch through benchmarks/gpu_run.py")
    selected = json.loads(Path(path).read_text())["selected"]
    if len(selected) != 1 or os.getenv("CUDA_VISIBLE_DEVICES") != selected[0]["uuid"]:
        raise SystemExit("This operator benchmark requires one guarded H800")
    device_name = torch.cuda.get_device_name()
    if "H800" not in selected[0]["name"] or "H800" not in device_name or torch.cuda.get_device_capability() != (9, 0):
        raise SystemExit("Expected H800 with compute capability 9.0")
    return selected[0]


def measure(fn, warmup=10, rep=30):
    return 1000 * do_bench(fn, warmup=warmup, rep=rep, return_mode="median")


def measure_graph(fn, rep=30):
    return 1000 * do_bench_cudagraph(fn, rep=rep, return_mode="median")


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    graph.replay()
    return graph, output


def metrics(actual, reference, atol, min_cosine=0.99999):
    actual, reference = actual.float(), reference.float()
    delta = (actual - reference).abs().max().item()
    a, b = actual.flatten(), reference.flatten()
    cosine = F.cosine_similarity(a, b, dim=0).item() if torch.count_nonzero(b) else 1.0
    if not torch.isfinite(actual).all() or delta > atol or cosine < min_cosine:
        raise AssertionError(f"max_abs={delta}, cosine={cosine}, limit={atol}")
    return {"max_abs_diff": delta, "cosine_similarity": cosine}


def factory(seed=42):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, dtype=DTYPE, device=DEVICE, generator=generator)
    return rand


class DecodeCase:
    def __init__(self, group, lengths, q_heads=None):
        rand = factory()
        q_heads = q_heads or (16 if group == 2 else 32)
        self.group = group
        self.host_lengths = list(lengths)
        self.q = rand(len(lengths), q_heads, 128)
        self.lengths = torch.tensor(lengths, dtype=torch.int32, device=DEVICE)
        pages = [(n + 255) // 256 for n in lengths]
        count = sum(pages)
        perm = torch.randperm(count, generator=torch.Generator().manual_seed(0)).tolist()
        tables = []
        offset = 0
        for page_count in pages:
            tables.append(perm[offset:offset + page_count] + [-1] * (max(pages) - page_count))
            offset += page_count
        # DecodeStaging leaves nonunit row strides between its views.
        storage = torch.full((len(lengths), max(pages) + 3), -1, dtype=torch.int32, device=DEVICE)
        self.tables = storage[:, 2:-1]
        self.tables.copy_(torch.tensor(tables, device=DEVICE, dtype=torch.int32))
        self.k = rand(count, 256, q_heads // group, 128)
        self.v = rand(count, 256, q_heads // group, 128)
        self.workspace = DecodeWorkspace(*self.q.shape, self.q.device)
        self.logical_kv_bytes = sum(lengths) * (q_heads // group) * 128 * 2 * 2
        self.fa2_reference = self.fa2()
        self.fa2_reference[self.lengths == 0] = 0

    def fa2(self, splits=0):
        return flash_attn_with_kvcache(self.q.unsqueeze(1), self.k, self.v,
                                      cache_seqlens=self.lengths, block_table=self.tables,
                                      num_splits=splits, softmax_scale=SCALE, causal=True).squeeze(1)

    def torch_reference(self):
        rows = []
        for batch, length in enumerate(self.host_lengths):
            if length == 0:
                rows.append(torch.zeros_like(self.q[batch]))
                continue
            pages = self.tables[batch, :(length + 255) // 256].long()
            k = self.k.index_select(0, pages).flatten(0, 1)[:length].repeat_interleave(self.group, dim=1)
            v = self.v.index_select(0, pages).flatten(0, 1)[:length].repeat_interleave(self.group, dim=1)
            scores = torch.einsum("hd,thd->ht", self.q[batch].float(), k.float()) * SCALE
            rows.append(torch.einsum("ht,thd->hd", scores.softmax(-1), v.float()).to(DTYPE))
        return torch.stack(rows)

    def triton(self, config):
        return triton_paged_decode_attn(self.q, self.k, self.v, self.lengths, self.tables,
                                       SCALE, self.workspace, config)

    def verify(self, fn, torch_reference=None, check_graph=True):
        measured = metrics(fn(), self.fa2_reference, 0.0078125)
        if torch_reference is not None:
            ref = metrics(fn(), torch_reference, 0.0078125)
            measured.update(torch_max_abs_diff=ref["max_abs_diff"], torch_cosine=ref["cosine_similarity"])
        if check_graph:
            graph, out = capture(fn)
            metrics(out, self.fa2_reference, 0.0078125)
            if torch.count_nonzero(out[self.lengths == 0]):
                raise AssertionError("Nonzero output on a padded query")
            lengths = self.lengths.clone()
            self.lengths.zero_()
            graph.replay()
            if not torch.isfinite(out).all() or torch.count_nonzero(out):
                self.lengths.copy_(lengths)
                raise AssertionError("Padded replay retained data from a nonempty context")
            self.lengths.copy_(lengths)
            graph.replay()
            metrics(out, self.fa2_reference, 0.0078125)
        return measured


class PackedCase:
    def __init__(self, model, rows, dense_k, padded=False, tp=1):
        rand = factory()
        self.model = model
        self.dense_k = dense_k
        self.rows = rows
        self.q_heads = (16 if model == "qwen" else 32) // tp
        self.kv_heads = 8 // tp
        self.qkv = rand(rows, (self.q_heads + 2 * self.kv_heads) * 128)
        self.positions = torch.arange(rows, device=DEVICE)
        self.slots = torch.arange(rows, dtype=torch.int32, device=DEVICE)
        if padded:
            self.slots[::4] = -1
        live = rows - ((rows + 3) // 4 if padded else 0)
        kv_rows = 3 * live + (2 * rows if dense_k else live)
        self.logical_bytes = 128 * 2 * (2 * rows * self.q_heads + kv_rows * self.kv_heads)
        cache_shape = ((rows + 255) // 256, 256, self.kv_heads, 128)
        self.k = torch.full(cache_shape, 5.0, device=DEVICE, dtype=DTYPE)
        self.v = torch.full_like(self.k, -6.0)
        self.ref_k, self.ref_v = self.k.clone(), self.v.clone()
        rope_type = RotaryEmbedding if model == "qwen" else LlamaRotaryEmbedding
        self.rope = rope_type(128, 128, 16384, 1_000_000).cuda()
        self.q_norm = RMSNorm(128).to(device=DEVICE, dtype=DTYPE)
        self.k_norm = RMSNorm(128).to(device=DEVICE, dtype=DTYPE)
        self.q_norm.weight.copy_(0.5 + rand(128).abs() / 2)
        self.k_norm.weight.copy_(0.5 + rand(128).abs() / 2)
        self.expected = self.baseline()

    def baseline(self):
        widths = [self.q_heads * 128, self.kv_heads * 128, self.kv_heads * 128]
        q, k, v = (x.unflatten(-1, (-1, 128)) for x in self.qkv.split(widths, dim=-1))
        if self.model == "qwen":
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rope(self.positions, q, k)
        store_kvcache(k, v, self.ref_k, self.ref_v, self.slots)
        return q, k, v

    def fused(self, tiling):
        common = self.rope.cos_sin_cache, self.positions, self.slots, self.k, self.v
        if self.model == "qwen":
            return fused_qk_norm_rope_kvcache_store(
                self.qkv, self.q_norm.weight, self.k_norm.weight, *common, self.q_norm.eps,
                self.q_heads, self.kv_heads, dense_k=self.dense_k, tiling=tiling)
        return fused_rope_kvcache_store(self.qkv, *common, self.q_heads, self.kv_heads,
                                        dense_k=self.dense_k, tiling=tiling)

    def verify(self, tiling):
        q, k, v = self.fused(tiling)
        pairs = [(q, self.expected[0]), (self.k, self.ref_k), (self.v, self.ref_v)]
        if self.dense_k:
            pairs.extend(zip((k, v), self.expected[1:]))
        rows = [metrics(a, b, 0.0625) for a, b in pairs]
        torch.testing.assert_close(self.v, self.ref_v, rtol=0, atol=0)
        graph, out = capture(lambda: self.fused(tiling))
        metrics(out[0], self.expected[0], 0.0625)
        old_slots = self.slots.clone()
        self.slots.fill_(-1)
        self.k.fill_(5)
        self.v.fill_(-6)
        graph.replay()
        if not ((self.k == 5).all() and (self.v == -6).all()):
            raise AssertionError("Padded graph replay overwrote the cache")
        self.slots.copy_(old_slots)
        graph.replay()
        metrics(self.k, self.ref_k, 0.0625)
        torch.testing.assert_close(self.v, self.ref_v, rtol=0, atol=0)
        return {"max_abs_diff": max(r["max_abs_diff"] for r in rows),
                "cosine_similarity": min(r["cosine_similarity"] for r in rows)}


def pointwise_cases(model, rows, tp=1):
    rand = factory()
    width = 1024 if model == "qwen" else 4096
    mlp = (3072 if model == "qwen" else 14336) // tp
    x = rand(rows, width)
    skip = rand(rows, width)
    gate_up = rand(rows, mlp * 2)
    norm = RMSNorm(width).to(device=DEVICE, dtype=DTYPE)
    norm.weight.copy_(0.5 + rand(width).abs() / 2)
    activation = SiluAndMul().cuda()
    # Llama's eager path rounds the residual sum before normalizing.
    baseline = (lambda: norm.add_rms_forward(x, skip)) if model == "qwen" else (
        lambda: (norm.rms_forward(summed := x + skip), summed))
    return {
        "add_rms_norm": (baseline, lambda: fused_add_rms_norm(
            x, skip, norm.weight, norm.eps, round_sum=model == "llama")),
        "silu_and_mul": (lambda: activation.compiled_forward(gate_up), lambda: fused_silu_and_mul(gate_up)),
    }


def pointwise_verify(baseline, candidate):
    ref = baseline()
    actual = candidate()
    outputs = list(zip(actual, ref)) if isinstance(ref, tuple) else [(actual, ref)]
    stats = [metrics(a, b, 0.03125) for a, b in outputs]
    _, replay = capture(candidate)
    outputs = list(zip(replay, ref)) if isinstance(ref, tuple) else [(replay, ref)]
    for a, b in outputs:
        metrics(a, b, 0.03125)
    if isinstance(ref, tuple):
        torch.testing.assert_close(replay[1], ref[1], rtol=0, atol=0)
    return {"max_abs_diff": max(r["max_abs_diff"] for r in stats),
            "cosine_similarity": min(r["cosine_similarity"] for r in stats)}
