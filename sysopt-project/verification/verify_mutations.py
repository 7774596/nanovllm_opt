"""Minimal Z3 counterexamples for five deliberate model mutations."""

import z3

from smt_checks import ceil_division, division, exists, in_range
from verify_block_manager import release_membership
from verify_fused_kernels import packed_v_offset, split_bounds
from verify_slot_mapping import decode_slot, pad_row


def check_cases():
    size, capacity, block, last = z3.Ints("block_size num_blocks block_id last_block_num_tokens")
    maximum = capacity * size
    corrected = decode_slot(block, size, last)
    faulty = corrected + 1
    yield exists("bug.1", "Missing -1 in decode slot",
                 z3.And(size >= 1, capacity >= 1, in_range(block, capacity),
                        1 <= last, last <= size, in_range(corrected, maximum)),
                 z3.Not(in_range(faulty, maximum)),
                 {"block_size": size, "num_blocks": capacity, "block_id": block,
                  "last_block_num_tokens": last, "valid_slot": corrected,
                  "mutated_slot": faulty, "slot_capacity": maximum},
                 minimize=(size, capacity, block, last))

    bs, bucket, row, width = z3.Ints("bs bucket row cache_row_width")
    masked_slot, ctx = pad_row(row, bs, 0, 1)
    address = masked_slot * width
    yield exists("bug.2", "Missing sentinel guard permits a negative cache write",
                 z3.And(bs >= 1, bs <= row, row < bucket, width >= 1, masked_slot == -1),
                 address < 0,
                 {"batch_size": bs, "bucket_size": bucket, "padded_row": row,
                  "vector_width": width, "slot": masked_slot, "context_length": ctx,
                  "mutated_write_offset": address},
                 minimize=(bs, bucket, row, width))

    refs = z3.Int("initial_refcount")
    used, free = z3.Bools("initial_used initial_free")
    after_refs, after_used, after_free = release_membership(refs, used, free, missing_check=True)
    _, expected_used, expected_free = release_membership(refs, used, free)
    yield exists("bug.3", "Missing last-owner check enqueues a still-used block",
                 z3.And(refs >= 1, used, z3.Not(free), z3.Not(z3.And(expected_used, expected_free))),
                 z3.And(after_used, after_free),
                 {"initial_refcount": refs, "after_refcount": after_refs,
                  "mutated_used": after_used, "mutated_free": after_free,
                  "valid_free": expected_free},
                 minimize=(refs,))

    context, splits, p = z3.Ints("context_len num_splits tail_position")
    floor_width, tail, ceil_width, correct_split, offset = z3.Ints(
        "floor_width tail_length ceil_width correct_owner offset")
    safe_start, safe_end = split_bounds(context, ceil_width, correct_split)
    # By 3.2h, this exact right boundary dominates every buggy split end.
    all_floor_split_ends_at_most = splits * floor_width
    yield exists("bug.4", "Floor split sizing drops the tail position",
                 z3.And(context >= 1, p == context - 1, floor_width >= 0,
                        division(context, splits, floor_width, tail),
                        ceil_division(context, splits, ceil_width),
                        division(p, ceil_width, correct_split, offset),
                        in_range(correct_split, splits), safe_start <= p, p < safe_end),
                 p >= all_floor_split_ends_at_most,
                 {"context_len": context, "num_splits": splits, "tail_position": p,
                  "floor_split_size": floor_width, "correct_owner": correct_split},
                 minimize=(context, splits, p))

    n, token, hq, hkv, head, d, dim = z3.Ints("N tok H_q H_kv kv_head D dim")
    correct = packed_v_offset(token, hq, hkv, d, head, dim)
    bad = packed_v_offset(token, hq, hkv, d, head, dim, wrong_stride=True)
    yield exists("bug.5", "V offset advances by Q heads in place of KV heads",
                 z3.And(n >= 1, in_range(token, n), hkv >= 1, hq >= hkv, hq % hkv == 0,
                        in_range(head, hkv), d >= 2, d % 2 == 0, in_range(dim, d)),
                 bad != correct,
                 {"tokens": n, "tok": token, "H_q": hq, "H_kv": hkv, "kv_head": head, "D": d,
                  "dim": dim, "valid_v_offset": correct, "mutated_v_offset": bad,
                  "packed_capacity": n * (hq + 2 * hkv) * d},
                 minimize=(n, hq, hkv, d, token, head, dim))
