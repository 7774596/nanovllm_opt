"""Slot mappings from ModelRunner and replay staging."""

import z3

from smt_checks import ceil_division, division, in_range, prove


def decode_slot(block_id, block_size, last_block_num_tokens, ahead=0):
    return block_id * block_size + last_block_num_tokens + ahead - 1


def pad_row(row, batch_size, live_slot, live_context):
    return z3.If(row < batch_size, live_slot, -1), z3.If(row < batch_size, live_context, 0)


def check_cases():
    size, capacity, block, last = z3.Ints("B N block_id last_block_num_tokens")
    yield prove("1.1", "Decode slot bounds",
                z3.And(size >= 1, capacity >= 1, in_range(block, capacity), 1 <= last, last <= size),
                in_range(decode_slot(block, size, last), capacity * size))

    start, end, scheduled = z3.Ints("start end scheduled")
    first, stop, remainder = z3.Ints("start_block end_block start_remainder")
    index, physical = z3.Ints("logical_block physical_block")
    start_domain = z3.And(0 <= start, scheduled > 0, end == start + scheduled,
                          division(start, size, first, remainder), ceil_division(end, size, stop))
    page_base = index * size
    physical_base = physical * size
    slot_start = physical_base + z3.If(index == first, remainder, 0)
    slot_end = physical_base + z3.If(index == stop - 1, end - page_base, size)
    lo = z3.If(start > page_base, start, page_base)
    hi = z3.If(end < page_base + size, end, page_base + size)
    page_domain = z3.And(start_domain, first <= index, index < stop,
                         capacity >= 1, in_range(physical, capacity))
    slot = z3.Int("slot")
    yield prove("1.2a", "Prefill source ranges are bounded clipped page intervals", page_domain,
                z3.And(slot_start == physical_base + lo - page_base,
                       slot_end == physical_base + hi - page_base,
                       lo < hi, physical_base <= slot_start, slot_start < slot_end,
                       slot_end <= physical_base + size,
                       z3.Implies(z3.And(slot_start <= slot, slot < slot_end),
                                  in_range(slot, capacity * size))))

    next_index = (index + 1) * size
    next_lo = z3.If(start > next_index, start, next_index)
    yield prove("1.2b", "Prefill intervals abut and telescope to scheduled count", page_domain,
                z3.And(z3.Implies(index == first, lo == start),
                       z3.Implies(index == stop - 1, hi == end),
                       z3.Implies(index < stop - 1, hi == next_lo),
                       slot_end - slot_start == (hi - start) - (lo - start),
                       z3.Implies(index == stop - 1, hi - start == scheduled)))
    pos, off = z3.Ints("position page_offset")
    yield prove("1.2c", "Every scheduled position has its source range and emission rank",
                z3.And(start_domain, start <= pos, pos < end, division(pos, size, index, off)),
                z3.And(first <= index, index < stop, slot_start <= physical_base + off,
                       physical_base + off < slot_end,
                       (lo - start) + (physical_base + off - slot_start) == pos - start))

    p1, p2, i1, i2, r1, r2 = z3.Ints("p1 p2 i1 i2 offset1 offset2")
    table = z3.Array("block_table", z3.IntSort(), z3.IntSort())
    b1, b2 = table[i1], table[i2]
    yield prove("1.2d", "Distinct scheduled positions cannot alias",
                z3.And(start_domain, start <= p1, p1 < p2, p2 < end,
                       division(p1, size, i1, r1), division(p2, size, i2, r2),
                       in_range(b1, capacity), in_range(b2, capacity),
                       z3.Implies(i1 != i2, b1 != b2)),
                b1 * size + r1 != b2 * size + r2)

    prefix, writable1, writable2, prefix_pos = z3.Ints("shared_prefix_blocks w1 w2 prefix_position")
    wi1, wi2, pi, ro1, ro2, pro = z3.Ints("suffix_page1 suffix_page2 prefix_page woff1 woff2 poff")
    t1 = z3.Array("table1", z3.IntSort(), z3.IntSort())
    t2 = z3.Array("table2", z3.IntSort(), z3.IntSort())
    w1, w2, shared = t1[wi1], t2[wi2], t1[pi]
    refs = z3.Array("refcount", z3.IntSort(), z3.IntSort())
    suffix_domain = z3.And(prefix >= 0, division(writable1, size, wi1, ro1),
                           division(writable2, size, wi2, ro2), wi1 >= prefix, wi2 >= prefix,
                           in_range(w1, capacity), in_range(w2, capacity),
                           refs[w1] == 1, refs[w2] == 1, w1 != w2)
    yield prove("1.3a", "Two sequences cannot alias across disjoint writable suffixes",
                suffix_domain, w1 * size + ro1 != w2 * size + ro2)
    yield prove("1.3b", "Writable suffixes cannot overwrite shared prefix slots",
                z3.And(suffix_domain, division(prefix_pos, size, pi, pro),
                       in_range(pi, prefix), in_range(shared, capacity),
                       t1[pi] == t2[pi], refs[shared] >= 2),
                z3.Distinct(w1 * size + ro1, w2 * size + ro2, shared * size + pro))

    row, bs, bucket, live_slot, live_ctx = z3.Ints("row bs graph_bucket live_slot live_context")
    slot, context = pad_row(row, bs, live_slot, live_ctx)
    store_writes = slot != -1
    fused_store_writes = slot >= 0
    # The Phase 2B scan checks start < end before its page-table lookup.
    split, splits, width = z3.Ints("split splits tile_width")
    tiles_per_split = (context + width * splits - 1) / (width * splits)
    split_lo = split * tiles_per_split * width
    split_hi = z3.If(context < split_lo + tiles_per_split * width,
                     context, split_lo + tiles_per_split * width)
    yield prove("1.4", "Padded replay rows have no KV writes or guarded page access",
                z3.And(1 <= bs, bs <= row, row < bucket, width > 0, in_range(split, splits)),
                z3.And(slot == -1, context == 0, z3.Not(store_writes),
                       z3.Not(fused_store_writes), tiles_per_split == 0, split_lo >= split_hi))
