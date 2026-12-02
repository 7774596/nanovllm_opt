"""Integer index contracts for fusion, split-KV, and decode lookahead."""

import z3

from smt_checks import ceil_division, division, in_range, prove
from verify_slot_mapping import decode_slot


def split_bounds(context, width, index):
    start, stop = index * width, (index + 1) * width
    return start, z3.If(stop < context, stop, context)


def packed_v_offset(token, q_heads, kv_heads, depth, head, dim, *, wrong_stride=False):
    row_heads = q_heads + 2 * kv_heads
    v_base = q_heads + (q_heads if wrong_stride else kv_heads)
    return (token * row_heads + v_base + head) * depth + dim


def fused_index_cases():
    n, t, hq, hkv, d, half, qh, kh, j, slot, slots = z3.Ints(
        "tokens tok H_q H_kv D half q_head kv_head dim slot slot_capacity")
    domain = z3.And(n >= 1, hq >= 1, hkv >= 1, half >= 1, d == 2 * half,
                    in_range(t, n), in_range(qh, hq), in_range(kh, hkv),
                    in_range(j, d), in_range(slot, slots))
    qsize, kvsize = hq * d, hkv * d
    row_stride = qsize + kvsize + kvsize
    original_q = t * row_stride + qh * d + j
    original_k = t * row_stride + qsize + kh * d + j
    original_v = t * row_stride + qsize + kvsize + kh * d + j
    width = hq + 2 * hkv
    fused_q = (t * width + qh) * d + j
    fused_k = (t * width + hq + kh) * d + j
    fused_v = packed_v_offset(t, hq, hkv, d, kh, j)
    yield prove("3.1a", "Fused packed Q/K/V reads match split and view", domain,
                z3.And(fused_q == original_q, fused_k == original_k, fused_v == original_v,
                       in_range(qh, width), in_range(hq + kh, width),
                       in_range(hq + hkv + kh, width)))
    q_out = (t * hq + qh) * d + j
    kv_out = (slot * hkv + kh) * d + j
    yield prove("3.1b", "Q output and each KV buffer match the unfused destinations", domain,
                z3.And(q_out == t * qsize + qh * d + j,
                       kv_out == slot * kvsize + kh * d + j))
    # Apply the two-dimensional bound twice, first to the row/head grid
    # and then to the flattened head/dimension grid for each buffer above.
    rows, stride, row, col = z3.Ints("rows stride row col")
    yield prove("3.1c", "Row-major flattening is in bounds for symbolic extents",
                z3.And(in_range(row, rows), in_range(col, stride)),
                in_range(row * stride + col, rows * stride))
    a, b, side_a, side_b = z3.Ints("pair_a pair_b half_selector_a half_selector_b")
    lane_a, lane_b = a + side_a * half, b + side_b * half
    decode_a = z3.If(lane_a < half, lane_a, lane_a - half)
    encode_j = z3.If(j < half, j, j - half)
    yield prove("3.1d", "RoPE half pairing is a bijection on head dimensions",
                z3.And(half >= 1, d == 2 * half, in_range(j, d),
                       in_range(a, half), in_range(b, half),
                       in_range(side_a, 2), in_range(side_b, 2)),
                z3.And(in_range(lane_a, d), in_range(lane_b, d), decode_a == a,
                       z3.If(lane_a < half, 0, 1) == side_a,
                       in_range(encode_j, half),
                       j == encode_j + z3.If(j < half, 0, 1) * half,
                       z3.Implies(z3.Or(a != b, side_a != side_b), lane_a != lane_b)))
    heads, groups, head, grouping, group, lane, alt_group, alt_lane = z3.Ints(
        "heads groups head HEADS_PER_CTA group lane alt_group alt_lane")
    yield prove("3.1e", "Q and KV head groups cover each live head once",
                z3.And(in_range(head, heads), ceil_division(heads, grouping, groups),
                       division(head, grouping, group, lane),
                       in_range(alt_group, groups), in_range(alt_lane, grouping)),
                z3.And(in_range(group, groups),
                       z3.Implies(z3.Or(alt_group != group, alt_lane != lane),
                                  alt_group * grouping + alt_lane != head)))
    position, rope_rows, lanes = z3.Ints("input_position rope_positions rotary_lane")
    yield prove("3.1f", "RoPE coefficient and optional norm-weight reads are bounded",
                z3.And(in_range(position, rope_rows), in_range(lanes, half), d == 2 * half),
                z3.And(in_range(position * d + lanes, rope_rows * d),
                       in_range(position * d + half + lanes, rope_rows * d),
                       in_range(lanes, d), in_range(lanes + half, d)))
    row, k_base = z3.Ints("qkv_stride dense_v_slice_base")
    new_v = t * row + qsize + kh * d + j + kvsize
    yield prove("3.1g", "Kernel row stride and dense V tail view agree on V addresses",
                z3.And(domain, row >= row_stride, k_base == row_stride - kvsize),
                z3.And(new_v == t * row + k_base + kh * d + j,
                       in_range(new_v, (n - 1) * row + row_stride),
                       (t * hkv + kh) * d + j == t * kvsize + kh * d + j))


def split_kv_cases():
    ctx, splits, span, pos, s, r = z3.Ints("context_len num_splits split_size position split remainder")
    domain = z3.And(ceil_division(ctx, splits, span), span >= 1)
    _, stop = split_bounds(ctx, span, s)
    yield prove("3.2a", "Each live position has a split, including the ragged tail",
                z3.And(domain, in_range(pos, ctx), division(pos, span, s, r)),
                z3.And(in_range(s, splits), s * span <= pos, pos < stop))
    second = z3.Int("second_split")
    yield prove("3.2b", "Two distinct splits cannot both process a position",
                z3.And(domain, in_range(s, splits), in_range(second, splits), s < second,
                       in_range(pos, ctx), s * span <= pos, pos < (s + 1) * span),
                pos < second * span)
    page, size, off, page_count = z3.Ints("page_idx block_size page_off page_count")
    yield prove("3.2c", "Live paged-decode offsets are in range",
                z3.And(in_range(pos, ctx), division(pos, size, page, off),
                       ceil_division(ctx, size, page_count)),
                z3.And(in_range(page, page_count), in_range(off, size)))
    tile, tile_size, lane, other_tile, other_lane = z3.Ints(
        "tile BLOCK_N lane other_tile other_lane")
    offset = pos - s * span
    yield prove("3.2d", "Tiled split traversal has one live lane per covered position",
                z3.And(domain, in_range(s, splits), s * span <= pos, pos < stop,
                       division(offset, tile_size, tile, lane),
                       other_tile >= 0, in_range(other_lane, tile_size)),
                z3.And(tile >= 0, s * span + tile * tile_size < stop,
                       s * span + tile * tile_size + lane == pos,
                       z3.Implies(z3.Or(other_tile != tile, other_lane != lane),
                                  s * span + other_tile * tile_size + other_lane != pos)))
    yield prove("3.2e", "Empty or masked split tiles have no page lookup",
                z3.And(domain, in_range(s, splits), tile >= 0, tile_size >= 1,
                       in_range(lane, tile_size), pos == s * span + tile * tile_size + lane),
                z3.Implies(pos < stop, in_range(pos, ctx)))

    # Phase 2B rounds each split to whole tiles. Its partitions can differ
    # from 3.2a while covering the same token set.
    tiles = z3.Int("tiles_per_split")
    actual = z3.And(ceil_division(ctx, tile_size * splits, tiles),
                    splits >= 1, tile_size >= 1, tiles >= 1, span == tiles * tile_size)
    yield prove("3.2f", "Phase 2B tile-rounded split intervals cover live tokens exactly once",
                z3.And(actual, in_range(pos, ctx), division(pos, span, s, r),
                       in_range(second, splits)),
                z3.And(in_range(s, splits), s * span <= pos, pos < stop,
                       z3.Implies(z3.And(second * span <= pos, pos < (second + 1) * span),
                                  second == s)))
    tiles_per_page, tile_position, tile_in_page, lane_page, tile_page, tile_off = z3.Ints(
        "tiles_per_page tile_position tile_in_page lane_page tile_page tile_off")
    row_tile = s * tiles + tile
    tile_start = row_tile * tile_size
    yield prove("3.2g", "Phase 2B aligned tile page lookup equals each live lane lookup",
                z3.And(actual, in_range(s, splits), in_range(tile, tiles),
                       size == tiles_per_page * tile_size, tile_start < ctx,
                       division(row_tile, tiles_per_page, tile_position, tile_in_page),
                       in_range(lane, tile_size), pos == tile_start + lane, pos < ctx,
                       division(tile_start, size, tile_page, tile_off),
                       division(pos, size, lane_page, off),
                       ceil_division(ctx, size, page_count)),
                z3.And(tile_page == lane_page, lane_page == tile_position,
                       off == tile_in_page * tile_size + lane,
                       in_range(tile_page, page_count), in_range(off, size)))
    floor_width, tail = z3.Ints("floor_width tail_length")
    _, floor_end = split_bounds(ctx, floor_width, s)
    yield prove("3.2h", "Any floor-divided split ends no later than the floor coverage limit",
                z3.And(ctx >= 1, floor_width >= 0, division(ctx, splits, floor_width, tail),
                       in_range(s, splits)),
                floor_end <= splits * floor_width)

    batch_size, batch_row, q_heads, kv_heads, gqa, groups, group_size, head_group, head_lane = z3.Ints(
        "bucket batch_row q_heads kv_heads GQA groups group_size head_group head_lane")
    pitch, head_dim, dim = z3.Ints("scratch_pitch head_dim dim")
    q_head = head_group * group_size + head_lane
    kv_head = z3.If(group_size == gqa, head_group, head_group / gqa)
    q_row = batch_row * q_heads + q_head
    gid = q_row * pitch + s
    layout = z3.And(in_range(batch_row, batch_size), in_range(head_group, groups),
                    in_range(head_lane, group_size), in_range(s, splits), pitch >= splits,
                    gqa >= 1, kv_heads >= 1, q_heads == kv_heads * gqa,
                    q_heads == groups * group_size, z3.Or(group_size == 1, group_size == gqa),
                    in_range(dim, head_dim))
    yield prove("3.2i", "Live lanes of head, GQA group, and MMA schedules have valid head indices",
                layout, z3.And(in_range(q_head, q_heads), in_range(kv_head, kv_heads)))
    yield prove("3.2j", "Attention scratch and output stores are bounded even for padded rows",
                z3.And(layout, in_range(q_head, q_heads)),
                z3.And(in_range(q_row, batch_size * q_heads),
                       in_range(gid, batch_size * q_heads * pitch),
                       in_range(gid * head_dim + dim, batch_size * q_heads * pitch * head_dim),
                       in_range(q_row * head_dim + dim, batch_size * q_heads * head_dim)))


def overlap_cases():
    n, complete, limit, size, pages, last, block, free = z3.Ints(
        "length completions max_tokens block_size table_width last_tokens last_block free_count")
    waiting, running, batch, seq_cap = z3.Ints("waiting running batch max_num_seqs")
    ignore_eos, eos = z3.Bools("ignore_eos sampled_eos")
    finishing = z3.Or(z3.And(z3.Not(ignore_eos), eos), complete + 1 == limit)
    next_last = last + 1
    next_remainder = z3.If(next_last == size, 0, next_last)
    rollover = next_remainder == 1
    preempting = z3.And(rollover, free == 0)
    common = z3.And(0 < batch, batch <= seq_cap, batch == running, waiting == 0,
                    complete >= 0, complete + 1 < limit, free >= 0,
                    pages >= 1, block >= 0, 1 <= last, last < size,
                    n == (pages - 1) * size + last)
    lookahead_domain = z3.And(common, ignore_eos)
    yield prove("3.3a", "Overlap guard preserves the active sequence and table width",
                lookahead_domain,
                z3.And(z3.Not(finishing), z3.Not(rollover), z3.Not(preempting),
                       waiting + z3.If(preempting, 1, 0) == 0,
                       running - z3.If(finishing, 1, 0) == batch,
                       pages + z3.If(rollover, 1, 0) == pages,
                       ceil_division(n + 1, size, pages),
                       division(n + 1, size, z3.If(next_last == size, pages, pages - 1),
                                next_remainder),
                       decode_slot(block, size, last, ahead=1) ==
                       decode_slot(block, size, next_last)))
    row, pos, old_last, column = z3.Ints("row absolute_position old_last_token table_column")
    queue = z3.Array("running_queue", z3.IntSort(), z3.IntSort())
    entries = z3.Array("current_table", z3.IntSort(), z3.IntSort())
    sampled = z3.Array("first_pass_output", z3.IntSort(), z3.IntSort())
    reverse_rank = batch - 1 - row
    restored_rank = batch - 1 - reverse_rank
    next_row = z3.If(z3.Or(finishing, preempting), -1, queue[restored_rank])
    next_entry = z3.If(z3.Or(finishing, rollover), -1, entries[column])
    staged_input = z3.If(z3.BoolVal(True), sampled[row], old_last)
    next_input = z3.If(finishing, -1, sampled[restored_rank])
    # At an arbitrary FIFO rank, popping and restoring the full batch yields
    # the same index; lookahead replaces the staged input with the first result.
    yield prove("3.3b", "Full-batch replay preserves FIFO rank and staged row metadata",
                z3.And(lookahead_domain, in_range(row, batch), in_range(column, pages),
                       pos == n - 1),
                z3.And(next_row == queue[row], next_entry == entries[column],
                       pos + 1 == n + 1 - 1, staged_input == next_input))
    yield prove("3.3c", "A certified non-EOS next token also prevents early finish",
                z3.And(common, z3.Not(ignore_eos), z3.Not(eos)),
                z3.And(z3.Not(finishing), z3.Not(preempting), z3.Not(rollover)))


def check_cases():
    yield from fused_index_cases()
    yield from split_kv_cases()
    yield from overlap_cases()
