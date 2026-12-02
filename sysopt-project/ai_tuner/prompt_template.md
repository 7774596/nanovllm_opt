# Hopper paged decode and packed-QKV candidate proposal

You are optimizing BF16 single-token attention on H800. Return one JSON object
with keys `round`, `rationale`, and `candidates`. The latter is an array of
`{"kind": "decode" | "packed_qkv", "id": "..."}` objects. Respond with JSON
only, and propose 3–6 candidates not already present in the registry.

## Inputs

Target GPU and kernel contract:

```json
{{HARDWARE}}
```

Nsight Systems hotspot measurements:

```json
{{HOTSPOTS}}
```

Prior proposals including model and feedback provenance:

```json
{{PRIOR_ROUNDS}}
```

Previous measured latency (µs), logical KV GB/s, correctness, and failure records:

```json
{{FEEDBACK}}
```

## Search contract

- Decode IDs have the format `{head|group|mma}-n{16|32|64|128}-s{4|8|16|32}-w{2|4|8}-p{1|2|3|4}-{default|first|last}`.
- `head` maps a CTA to one Q head. `group` shares K/V loads across the GQA group.
  `mma` uses the same grouping with a 16-row Tensor Core tile.
  N is KV tile size, S is split count, W is warps, and P is software pipeline
  stages. The suffix is the global KV load eviction policy.
- Packed QKV IDs are `head`, `head_w1`, `pair`, `quad`, `quad_token`, and
  `octet_token`. They vary heads per CTA, CTA traversal, and warp count.
- Cover GQA ratios 2 and 4, head dimension 128, a page size of 256, and
  workload shapes with zero-context padding, short mixed contexts, and long decode.
  Both phases use the same preallocated buffers in CUDA Graph replay.
- For the next round, explain which observed latency or bandwidth difference
  motivates each change. Identify relevant differences between the W2 and W3
  shapes and distinguish a measurement from a prediction. Explain how the candidate
  could change KV reuse, register pressure, split scratch traffic or CTA coverage.
- Correctness, padded-row behavior, and CUDA Graph capture gate all timing.
  Logical KV GB/s counts one K/V read per KV head and sequence position. Treat it
  as an effective rate. Values above peak can occur with cache reuse.
