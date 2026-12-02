# Phase 3 · Formal verification of nano-vLLM inference invariants

The CPU-only suite passed **56/56 checks** with Z3 4.15.4. It proved 48 obligations by refuting their negations and caught all five deliberate mutations. Two additional SAT models expose limits of the scheduler's progress guarantee, and one SAT trace confirms that the bounded allocator model can exercise shared ownership, rollover, preemption, resurrection, and drain. The Z3 CLI independently replayed all 63 exported SMT-LIB2 queries, including seven minimality queries.

The source reference is `opt/sysopt-2026fall` at `e2cfc12cc64a58a7e6e901c953e19e86eddaebfe`, including the Phase 2B kernels. The SHA-256 fingerprints are `80127a11b1ddfae5f9fb35fedfdb2e2ea2f55ebffb2a041f4cdb1b1398673e5f` for `triton_ops.py` and `cdd5b5119172ab61059971ac7a3cffd16a724992b799d11ab967a6ac607c092a` for `triton_decode_attn.py`.

## 1. PagedAttention slot mapping

**1.1 Decode.** With block size $B$, $N$ physical pages, $0 \le b < N$, and $1 \le L \le B$, the slot $bB+L-1$ is in $[0,NB)$. This is the `ahead=0` formula. Section 3.3 covers `ahead=1`.

**1.2 Prefill.** Write $a=\texttt{num\_cached\_tokens}$, $q=\texttt{num\_scheduled\_tokens}>0$, and $e=a+q$. For each logical page $i \in [\lfloor a/B\rfloor,\lceil e/B\rceil)$, the exact source loop emits the physical image of the clipped token interval $[\max(a,iB),\min(e,(i+1)B))$ under $p\mapsto \text{table}[i]B+(p-iB)$.

- **1.2a** checks that these ranges are exactly the source's first/last-page adjustments and that every emitted slot is within capacity.
- **1.2b–c** check that adjacent intervals abut, the endpoints are $a$ and $e$, and token $p$ has emission rank $p-a$. Summing the telescoping interval lengths gives exactly $e-a=q$ emissions.
- **1.2d** checks injectivity. Equal physical addresses imply the same physical page and offset. Distinct logical pages have distinct block IDs, so equal addresses imply the same token position.

**1.3 Prefix sharing.** Writable pages of two sequences have distinct physical IDs and one owner each. A shared prefix page has at least two owners. The mixed-radix slot formula places those pages in disjoint address intervals. This covers writable/writable aliasing even when the shared prefix length is zero, and writable/shared aliasing whenever a shared prefix slot exists.

**1.4 Graph padding.** For $bs \le i < \text{bucket}$, both replay staging paths set slot to $-1$ and context length to zero. The baseline store's `slot == -1` return and the fused store's `slot >= 0` mask both suppress KV writes. Zero context gives zero tiles per split, so the Triton scan's `start < end` guard suppresses the page-table lookup. The Phase 2B kernel may still write in-bounds scratch or output entries, as checked in 3.2j. The external FlashAttention implementation is outside these SMT models.

Source anchors are `engine/model_runner.py:219,262,291`, `engine/decode_staging.py:29,57`, `layers/attention.py:11`, and `layers/triton_decode_attn.py:65–81`.

## 2. Allocator and scheduler

**2.1–2.4 Ownership and conservation.** For each physical page $b$, the model tracks free membership, used membership, and `ref_count[b]`. The invariant is $free(b)\oplus used(b)$, $used(b)\Leftrightarrow ref(b)>0$, and $ref(b)=\sum_s [b\in table_s]$. It also tracks $|free|+|used|=N$. Induction checks all-free initialization, fresh allocation and rollover, resident sharing, resurrection of a cached free page, release of an owner, and hash publication. A release returns the page exactly when the new refcount is zero. Both completion and preemption call that release path. When all owner tables are empty, every refcount is zero and all $N$ pages are free. The hash directory can still refer to cached content in a free page.

For a request needing $T$ pages with $H$ prefix hits, of which $A$ are already used, admission requires $F\ge T-A$ free pages. The exact consumption is $(T-H)+(H-A)=T-A$. After $i$ successful free removals, $F-i\ge T-A-i$, so every remaining removal has a page available. The free-list invariant excludes an already-used page from a fresh allocation. A resident hit intentionally adds a reference without popping the free list. Under `can_append`, the rollover cost is one if $L\bmod B=1$, and zero otherwise.

**Fast manager.** Removing a page at rank $r$ maps survivor index $j$ to $j-[j>r]$. The SMT check proves order and the inverse mapping. This models both deque removal and `OrderedQueue` removal, including popping rank zero. Appending a newly released page adds a unique key at the tail. The fast hash memo and the uncached recurrence use the same immutable full-block tokens and predecessor hash. Chained hash identities are assumed distinct for distinct logical prefixes in the ownership model. The proof of hash memo equivalence uses determinism, while the model of sharing assumes absence of an identity collision.

**Bounded transition model.** Physical capacity is symbolic in $[1,4]$, with two requests, at most two logical pages per request, $B=256$, and symbolic prefix identity, initial token length, event choices, and chunk endpoints. State includes independent free-queue ranks and used membership, owner counts, block tables, cached length, and the winning hash-directory entry for each key. The transition relation includes cache hits, reservation of the oldest free pages, full-block publication, decode rollover, release in reverse table order, completion, preemption and re-admission, and idling. Shared pages are fully cached for every owner. The owner-lifetime abstraction allows releases whenever the request owns pages, with no requirement to reproduce every outer scheduler microstep. The two-page bound gives at most one cached hit per admission because the actual allocator excludes the final page from lookup. The symbolic capacity conservation and admission arithmetic above apply to arbitrary page counts under the ownership assumptions.

The bounded model checks a satisfiable premise and refutes reachability of a violation at depths 0–3 directly. An arbitrary-clock step proof checks $I(S_t)\land T(S_t,S_{t+1})\Rightarrow I(S_{t+1})$. Its instances strengthen a separate depth 0–12 unrolling. The positive trace runs without those strengthening assertions. In the trace a lead request publishes page 0, rolls into a new page, shares page 0 with its peer, and releases after the peer is preempted. The peer then resurrects page 0 from the free queue and eventually releases its pages.

**2.5 Prefix-aware scheduling.** The scheduler compares exact token tuples through the end of the first uncached, nonfinal page. A leader that leaves token budget for the scan to reach another request has fully prefetched through this page. On the peer's later admission, $h$ additional reusable pages reduce its newly computed prefix work by $h$ in the isolated comparison. Among these hits, only the currently resident subset reduces free-page demand. A donor whose page is still in the free queue saves compute through resurrection and still costs a free page. The solver proves safe admission with the updated demand and unchanged work when $h=0$. At the start of a tick, `pending_prefixes` is empty, so a feasible FIFO head makes progress given positive token budget and a nonzero batch limit. Deferred peers are restored in FIFO order. An individual request's eventual admission depends on its queue position becoming feasible.

Two SAT diagnostics from the implemented FIFO policy delimit that guarantee.

| Check | Minimal example | Result |
|---|---|---|
| `2.limit.head` | 1 free page, head needs 2, later request needs 1 | Prefill stops at the head even though a later request would fit. |
| `2.limit.next` | After a two-page leader there are 2 free pages. Its two-page peer defers. A nonmatching request consumes both remaining pages. | The peer needs 1 free page at the next tick even with one resident prefix hit, and 0 are free. Immediate admission is not guaranteed. |

Source anchors are `engine/block_manager.py:36–134`, `engine/ordered_queue.py:1–28`, and `engine/scheduler.py:29–122`.

## 3. Fused operators, Split-KV, and lookahead

**3.1 Packed QKV.** For token $t$, head $h$, and dimension $d$, the source reads $tR+(h+c)D+d$, where $R$ is the projection row stride and channel bases $c$ are $0,H_q,H_q+H_{kv}$ for Q, K, and V. A contiguous row has $R=(H_q+2H_{kv})D$. The arithmetic checks equality with split/view, including the dense V tail view. The Q output address is $(tH_q+h)D+d$ and each cache's address is $(slot H_{kv}+h)D+d$. The bounds use $slot<\texttt{slot\_capacity}$ in addition to nonnegativity. The checks cover head groups, optional norm-weight reads, and RoPE coefficients under valid tensor positions. RoPE maps $(d,j)\mapsto d+j(D/2)$ for $0\le d<D/2$ and $j\in\{0,1\}$, with an inverse for every head dimension.

**3.2 Split-KV.** For $C>0$ and $S>0$, the requested partition uses $w=\lceil C/S\rceil$ and interval $[sw,\min((s+1)w,C))$. Euclidean division of any token position by $w$ supplies its unique split. The Phase 2B implementation instead uses $w=\lceil C/(\texttt{BLOCK\_N}\,S)\rceil\texttt{BLOCK\_N}$ and therefore may choose different split boundaries. Both cover exactly $[0,C)$. Division by $B$ bounds the logical page and page offset. The source loads one block-table entry per live tile at its start, so the proof also requires `BLOCK_N` to divide $B$. Every live lane then uses the tile's page and the lane's token offset modulo $B$. The scratch and reduce index checks use the actual pitched split dimension, valid launch rows, masked head lanes, and `num_splits <= PITCH`.

**3.3 Async lookahead.** The implemented guard requires an empty waiting queue, the entire running batch, `ignore_eos=True`, `completions + 1 < max_tokens`, and $L\bmod B\ne0$ for every sequence. The engine also rejects admission while a decode is pending. Appending one sampled token neither finishes a row nor creates a new page. The next decode can append without preempting, restores the same sequence order, and uses the same tables. The staged position, context length, and cache slot match the synchronous next row, and staging takes the first pass's sampled token. A certified non-EOS token would also avoid the EOS branch, although the implemented guard requires `ignore_eos=True`.

Source anchors are `models/qwen3.py:81`, `layers/rotary_embedding.py:6,46`, `layers/triton_ops.py:22–124`, `layers/triton_decode_attn.py:49–136`, `engine/llm_engine.py:49–76`, and `engine/scheduler.py:93–122`. These are integer index and state-transition proofs. GPU execution, floating-point equivalence, compiler behavior, integer overflow, and CUDA stream synchronization are outside the checked properties.

## 4. Mutation counterexamples

Every mutation returns SAT. A separate UNSAT query certifies that no lexicographically smaller witness exists in that mutation's declared domain. The objective order and both queries are recorded in the JSON.

| Mutation | Minimal model and failure | SAT check (ms) |
|---|---|---:|
| Decode slot omits `-1` | $B=N=L=1, b=0$. Correct slot 0, mutated slot 1, capacity 1. The same boundary exists for a 256-token last page. | 2.639 |
| Store ignores graph sentinel | An abstract bucket of 2 contains 1 real row. Padded row 1 has context 0, slot $-1$, and unit-stride offset $-1$. With the engine's usual bucket selection, a batch of 3 in bucket 4 exhibits the same failure on row 3. | 1.844 |
| Release enqueues before the last owner | Two owners initially. Releasing one leaves refcount 1, with both used and free membership in the mutated model. A literal premature call to the engine's `_deallocate_block` instead trips its zero-refcount assertion when assertions are enabled. | 1.482 |
| Floor-divided split drops the tail | $C=1,S=2$ gives floor width 0. Token $C-1=0$ belongs to no mutated split and to split 0 with ceil sizing. | 3.741 |
| V base uses Q stride | $N=1,H_q=2,H_{kv}=1,D=2$, with token, KV head, and dimension all 0. Correct offset 6, mutated offset 8, packed capacity 8. | 1.837 |

## Reproduction and measured runtime

```bash
cd /data/sza/nanovllm/sysopt-project
CUDA_VISIBLE_DEVICES="" /home/sza/anaconda3/bin/python ./verification/run_all_z3.py
# Shell helper exports both Z3_PYTHON and CUDA_VISIBLE_DEVICES.
./verification/run_z3.sh
```

To replay a single query from the generated JSON with the same Z3 version, select its ID. Select `minimality_smtlib2` in place of `smtlib2` to check a witness's claimed minimum.

```bash
CUDA_VISIBLE_DEVICES="" /home/sza/anaconda3/bin/python -B -c 'import json,sys; d=json.load(open("results/phase3_z3/z3_verification_summary.json")); print(next(x for x in d["checks"] if x["id"]==sys.argv[1])["smtlib2"])' 2.bmc.0-12 \
  | /home/sza/anaconda3/bin/z3 -in -T:30
```

The recorded CPU run took 3.827 s wall time. The table sums the initial property queries, with premise checks, witness minimization and SMT-LIB serialization excluded. Refer to the [JSON summary](../results/phase3_z3/z3_verification_summary.json) for per-check times and models.

| Module | Checks | Status | Solver sum (ms) | Slowest (ms) |
|---|---:|---|---:|---:|
| Slot mapping | 8 | 8 UNSAT | 56.034 | 16.643 |
| Allocator and scheduler | 23 | 20 UNSAT, 3 SAT | 1698.438 | 1014.266 |
| Fused and Split-KV indices, lookahead | 20 | 20 UNSAT | 109.845 | 48.704 |
| Mutations | 5 | 5 SAT | 11.543 | 3.741 |

The traced verification process wrote only the temporary and final JSON paths in `results/phase3_z3/` and opened no NVIDIA device path. All implementation and documentation changes made for this task are under the authorized paths.
