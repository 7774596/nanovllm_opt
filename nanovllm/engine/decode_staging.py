import torch
from nanovllm.engine.tp_ipc import DecodeFrame


class DecodeStaging:
    """One packed CPU-to-CUDA transfer for a replay bucket."""

    def __init__(self, rows: int, blocks: int, persistent: bool):
        self.rows = rows
        self.blocks = blocks
        size = rows * (16 + 4 * (3 + blocks))
        self.device = torch.empty(size, device="cuda", dtype=torch.uint8)
        self.views = self._views(self.device)
        self.host = []
        if persistent:
            for _ in range(2):
                storage = torch.empty(size, device="cpu", dtype=torch.uint8, pin_memory=True)
                self.host.append((storage, tuple(view.numpy() for view in self._views(storage))))

    def _views(self, storage):
        first = self.rows * 16
        last = first + self.rows * 12
        ids, positions = storage[:first].view(torch.int64).reshape(2, self.rows)
        slots, lengths = storage[first:first + self.rows * 8].view(torch.int32).reshape(2, self.rows)
        temperatures = storage[first + self.rows * 8:last].view(torch.float32)
        tables = storage[last:].view(torch.int32).reshape(self.rows, self.blocks)
        return ids, positions, slots, lengths, temperatures, tables

    def pack(self, seqs, block_size, rank, ahead=0, buffer=0):
        count = len(seqs)
        storage, (ids, positions, slots, lengths, temperatures, tables) = self.host[buffer]
        if isinstance(seqs, DecodeFrame):
            source_ids, source_pos, source_slots, source_lens, source_tables = seqs.columns(seqs.packed)
            ids[:count], positions[:count] = source_ids, source_pos
            slots[:count], lengths[:count] = source_slots, source_lens
            tables[:count, :seqs.width] = source_tables
            tables[:count, seqs.width:] = -1
        else:
            for i, seq in enumerate(seqs):
                length = len(seq) + ahead
                ids[i] = seq.last_token
                positions[i] = length - 1
                slots[i] = seq.block_table[-1] * block_size + seq.last_block_num_tokens + ahead - 1
                lengths[i] = length
                row = seq.block_table
                tables[i, :len(row)] = row
                tables[i, len(row):] = -1
                temperatures[i] = seq.temperature if rank == 0 else 1.0
        ids[count:] = 0
        positions[count:] = 0
        slots[count:] = -1
        lengths[count:] = 0
        temperatures[count:] = 1.0
        tables[count:] = -1
        self.device.copy_(storage, non_blocking=True)

    def from_tensors(self, ids, positions, context, temperatures):
        count = ids.numel()
        graph_ids, graph_positions, slots, lengths, temps, tables = self.views
        graph_ids[:count].copy_(ids)
        graph_positions[:count].copy_(positions)
        slots[:count].copy_(context.slot_mapping)
        lengths[:count].copy_(context.context_lens)
        slots[count:].fill_(-1)
        lengths[count:].zero_()
        tables[:count, :context.block_tables.size(1)].copy_(context.block_tables)
        if temperatures is not None:
            temps[:count].copy_(temperatures)
            temps[count:].fill_(1.0)
