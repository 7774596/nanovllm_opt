from dataclasses import dataclass
import struct

import numpy as np


HEADER = struct.Struct("<III")
EXIT, PREFILL, DECODE = range(3)


@dataclass
class DecodeFrame:
    count: int
    width: int
    packed: np.ndarray

    def __len__(self):
        return self.count

    def columns(self, data):
        n = self.count
        return (
            data[:n], data[n:2*n], data[2*n:3*n], data[3*n:4*n],
            data[4*n:].reshape(n, self.width),
        )


@dataclass
class PrefillSlice:
    num_cached_tokens: int
    num_scheduled_tokens: int
    block_table: list[int]
    tokens: list[int]

    def __getitem__(self, key):
        assert key == slice(self.num_cached_tokens, self.num_cached_tokens + self.num_scheduled_tokens)
        return self.tokens


def capacity(config):
    blocks = (config.max_model_len + config.kvcache_block_size - 1) // config.kvcache_block_size
    decode = config.max_num_seqs * (4 + blocks)
    prefill = config.max_num_seqs * (3 + blocks) + config.max_num_batched_tokens
    return HEADER.size + 4 * max(decode, prefill)


def write_frame(buffer, method, args, block_size):
    if method == "exit":
        HEADER.pack_into(buffer, 0, EXIT, 0, 0)
        return
    if method != "run":
        raise ValueError(f"Unsupported TP message {method!r}")
    seqs, prefill = args
    count = len(seqs)
    if prefill:
        length = sum(3 + len(seq.block_table) + seq.num_scheduled_tokens for seq in seqs)
        HEADER.pack_into(buffer, 0, PREFILL, count, length)
        words = np.frombuffer(buffer, dtype="<i4", offset=HEADER.size, count=length)
        offset = 0
        for seq in seqs:
            start, length = seq.num_cached_tokens, seq.num_scheduled_tokens
            blocks = len(seq.block_table)
            words[offset:offset + 3] = start, length, blocks
            offset += 3
            words[offset:offset + blocks] = seq.block_table
            offset += blocks
            words[offset:offset + length] = seq[start:start + length]
            offset += length
        return
    width = max(len(seq.block_table) for seq in seqs)
    HEADER.pack_into(buffer, 0, DECODE, count, width)
    packed = np.frombuffer(buffer, dtype="<i4", offset=HEADER.size, count=count * (4 + width))
    ids, positions, slots, lengths, tables = DecodeFrame(count, width, packed).columns(packed)
    for row, seq in enumerate(seqs):
        ids[row] = seq.last_token
        positions[row] = len(seq) - 1
        slots[row] = seq.block_table[-1] * block_size + seq.last_block_num_tokens - 1
        lengths[row] = len(seq)
        blocks = len(seq.block_table)
        tables[row, :blocks] = seq.block_table
        tables[row, blocks:] = -1


def read_frame(buffer):
    opcode, count, size = HEADER.unpack_from(buffer)
    if opcode == EXIT:
        return "exit", ()
    if opcode == DECODE:
        packed = np.frombuffer(buffer, dtype="<i4", offset=HEADER.size, count=count * (4 + size))
        return "run", (DecodeFrame(count, size, packed), False)
    if opcode != PREFILL:
        raise ValueError(f"Invalid TP message opcode {opcode}")
    words = np.frombuffer(buffer, dtype="<i4", offset=HEADER.size, count=size)
    seqs = []
    offset = 0
    for _ in range(count):
        start, length, blocks = map(int, words[offset:offset + 3])
        offset += 3
        tables = words[offset:offset + blocks].tolist()
        offset += blocks
        tokens = words[offset:offset + length].tolist()
        offset += length
        seqs.append(PrefillSlice(start, length, tables, tokens))
    return "run", (seqs, True)
