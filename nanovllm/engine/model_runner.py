import pickle
import os
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.decode_staging import DecodeStaging
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.topology import pin_worker
from nanovllm.engine.tp_ipc import DecodeFrame, capacity, read_frame, write_frame
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import VocabParallelEmbedding
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import RowParallelLinear
from nanovllm.layers.tp_reduce import PeerAllReduce, configure_transport
from nanovllm.models.llama import LlamaForCausalLM
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler, graph_sample
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        self.affinity_before = os.sched_getaffinity(0) if config.opt_numa_pin else None
        self.numa = pin_worker(rank, config.numa_node_override) if config.opt_numa_pin else None
        self.peer_access = None
        self.nccl_environment = {}
        if config.opt_custom_tp_allreduce and self.world_size == 2:
            self.nccl_environment = {key: os.environ.get(key) for key in ("NCCL_ALGO", "NCCL_PROTO")}
            torch.cuda.set_device(rank)
            self.peer_access = configure_transport(rank, self.world_size)
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        architectures = hf_config.architectures or []
        if "LlamaForCausalLM" in architectures:
            self.model = LlamaForCausalLM(hf_config)
        elif "Qwen3ForCausalLM" in architectures:
            self.model = Qwen3ForCausalLM(hf_config)
        else:
            raise ValueError(f"Unsupported architecture: {architectures}")
        self.configure_gpu_operators()
        self.reducer = None
        if config.opt_custom_tp_allreduce and self.world_size == 2:
            self.reducer = PeerAllReduce(hf_config.dtype, self.peer_access)
            for module in self.model.modules():
                if isinstance(module, (RowParallelLinear, VocabParallelEmbedding)):
                    module.reducer = self.reducer
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        self.decode_buckets = {}
        if config.opt_persistent_staging:
            max_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
            self.eager_staging = DecodeStaging(config.max_num_seqs, max_blocks, persistent=True)
        if config.opt_async_overlap and self.world_size == 1:
            self.host_samples = [
                torch.empty(config.max_num_seqs, dtype=torch.int64, device="cpu", pin_memory=True)
                for _ in range(2)
            ]
            self.sample_ready = [torch.cuda.Event() for _ in range(2)]
        if not self.enforce_eager:
            if config.opt_graph_logits_sampler or config.opt_persistent_staging or config.opt_triton_decode_attn:
                self.capture_decode_graphs()
            else:
                self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                size = capacity(config) if config.opt_fast_tp_ipc else 2**20
                self.shm = SharedMemory(name="nanovllm", create=True, size=size)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            if self.decode_buckets:
                torch.cuda.synchronize()
                self.decode_buckets.clear()
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()
        for key, value in self.nccl_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if self.affinity_before is not None:
            os.sched_setaffinity(0, self.affinity_before)

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        if self.config.opt_fast_tp_ipc:
            method_name, args = read_frame(self.shm.buf)
        else:
            n = int.from_bytes(self.shm.buf[0:4], "little")
            method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        if self.config.opt_fast_tp_ipc:
            write_frame(self.shm.buf, method_name, args, self.block_size)
        else:
            data = pickle.dumps([method_name, *args])
            n = len(data)
            self.shm.buf[0:4] = n.to_bytes(4, "little")
            self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def configure_gpu_operators(self):
        config = self.config
        if not (config.opt_triton_fused_ops or config.opt_triton_decode_attn):
            return
        from nanovllm.layers.triton_ops import ADD_RMS_NORM_MODELS, SILU_AND_MUL_MODELS

        device = torch.device("cuda", self.rank)
        hopper = torch.cuda.get_device_capability(device) == (9, 0)
        fused = config.opt_triton_fused_ops and hopper and config.hf_config.dtype == torch.bfloat16
        model_type = config.hf_config.model_type
        workspace = decode_config = None
        for module in self.model.modules():
            if isinstance(module, Attention):
                module.fused_ops = fused
                group = module.num_heads // module.num_kv_heads
                if (config.opt_triton_decode_attn and hopper and config.hf_config.dtype == torch.bfloat16
                        and module.head_dim == 128 and self.block_size == 256 and group in (2, 4)):
                    if workspace is None:
                        from nanovllm.layers.triton_decode_attn import DecodeConfig, DecodeWorkspace

                        decode_config = DecodeConfig.resolve(config.triton_decode_attn_config, group)
                        workspace = DecodeWorkspace(config.max_num_seqs, module.num_heads, module.head_dim, device)
                    module.decode_workspace, module.decode_config = workspace, decode_config
            elif isinstance(module, RMSNorm):
                module.use_triton_add = fused and model_type in ADD_RMS_NORM_MODELS
            elif isinstance(module, SiluAndMul):
                module.use_triton = fused and model_type in SILU_AND_MUL_MODELS

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence], ahead: int = 0):
        if isinstance(seqs, DecodeFrame):
            storage = torch.from_numpy(seqs.packed).pin_memory().cuda(non_blocking=True)
            ids, positions, slots, lengths, block_tables = seqs.columns(storage)
            set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=block_tables)
            return ids.long(), positions.long()
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) + ahead - 1)
            context_lens.append(len(seq) + ahead)
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens + ahead - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        if not is_prefill and (self.decode_buckets or self.config.opt_persistent_staging):
            tokens = self.decode(seqs)
            return tokens.tolist() if self.rank == 0 else None
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sample(logits, temperatures, seqs).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    def greedy(self, seqs):
        return self.config.opt_greedy_sampler and all(seq.temperature <= 1e-3 for seq in seqs)

    def sample(self, logits, temperatures, seqs):
        if self.greedy(seqs):
            return logits.argmax(dim=-1)
        if self.config.opt_greedy_sampler and any(seq.temperature == 0 for seq in seqs):
            safe_temperatures = torch.where(temperatures == 0, 1.0, temperatures)
            tokens = self.sampler(logits, safe_temperatures)
            return torch.where(temperatures == 0, logits.argmax(dim=-1), tokens)
        return self.sampler(logits, temperatures)

    @torch.inference_mode()
    def decode(self, seqs, ahead=0, previous=None, buffer=0):
        count = len(seqs)
        graph_bs = next((size for size in self.graph_bs if size >= count), None) if self.decode_buckets else None
        bucket = self.decode_buckets.get(graph_bs)
        if bucket is not None:
            staging, graph, output, logits, sampled = bucket
            if self.config.opt_persistent_staging:
                staging.pack(seqs, self.block_size, self.rank, ahead, buffer)
            else:
                ids, positions = self.prepare_decode(seqs, ahead)
                temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
                staging.from_tensors(ids, positions, get_context(), temperatures)
            ids, _, slots, lengths, temperatures, blocks = staging.views
            if previous is not None:
                ids[:count].copy_(previous)
            set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=blocks)
            graph.replay()
            if not self.config.opt_graph_logits_sampler:
                logits = self.model.compute_logits(output[:count])
            if self.rank == 0:
                if sampled is not None and (not self.config.opt_greedy_sampler or self.greedy(seqs)):
                    result = sampled[:count]
                elif self.config.opt_persistent_staging or self.config.opt_graph_logits_sampler:
                    if logits is None:
                        logits = self.model.compute_logits(output[:count])
                    result = self.sample(logits[:count], temperatures[:count], seqs)
                else:
                    result = self.sample(logits, self.prepare_sample(seqs), seqs)
            else:
                result = None
        else:
            if self.config.opt_persistent_staging:
                self.eager_staging.pack(seqs, self.block_size, self.rank, ahead, buffer)
                ids, positions, slots, lengths, temperatures, blocks = self.eager_staging.views
                ids, positions, temperatures = ids[:count], positions[:count], temperatures[:count]
                set_context(False, slot_mapping=slots[:count], context_lens=lengths[:count],
                            block_tables=blocks[:count])
            else:
                ids, positions = self.prepare_decode(seqs, ahead)
                temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
            if previous is not None:
                ids.copy_(previous)
            logits = self.run_model(ids, positions, False) if not self.decode_buckets else (
                self.model.compute_logits(self.model(ids, positions))
            )
            result = self.sample(logits, temperatures, seqs) if self.rank == 0 else None
        reset_context()
        return result

    def submit_decode(self, seqs, buffer, ahead=0, previous=None):
        tokens = self.decode(seqs, ahead, previous, buffer)
        self.host_samples[buffer][:len(seqs)].copy_(tokens, non_blocking=True)
        self.sample_ready[buffer].record()
        return tokens

    def read_decode(self, buffer, count):
        self.sample_ready[buffer].synchronize()
        return self.host_samples[buffer][:count].tolist()

    @torch.inference_mode()
    def capture_decode_graphs(self):
        config = self.config
        max_bs = min(config.max_num_seqs, 512)
        max_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        dense = 8 if config.opt_graph_logits_sampler else 16
        buckets = {size for size in (1, 2, 4, 8, *range(16, max_bs, dense), max_bs) if size <= max_bs}
        self.graph_bs = sorted(buckets)
        self.graphs = {}
        self.graph_pool = None
        shared_logits = None
        if config.opt_graph_logits_sampler and config.opt_greedy_sampler and self.world_size > 1 and self.rank == 0:
            shared_logits = torch.empty((max_bs, config.hf_config.vocab_size))
        for count in reversed(self.graph_bs):
            stage = DecodeStaging(count, max_blocks, config.opt_persistent_staging)
            ids, positions, slots, lengths, temperatures, tables = stage.views
            ids.zero_()
            positions.zero_()
            slots.fill_(-1)
            lengths.zero_()
            temperatures.fill_(1.0)
            tables.zero_()
            set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=tables)
            sampled = (torch.empty(count, dtype=torch.int64)
                       if config.opt_graph_logits_sampler and self.rank == 0 else None)

            def execute():
                hidden = self.model(ids, positions)
                logits = None
                if config.opt_graph_logits_sampler:
                    logits = self.model.compute_logits(hidden)
                    if sampled is not None:
                        tokens = (logits.argmax(dim=-1) if config.opt_greedy_sampler
                                  else graph_sample(logits, temperatures))
                        sampled.copy_(tokens)
                        if shared_logits is not None:
                            shared_logits[:count].copy_(logits)
                    if not config.opt_greedy_sampler or self.world_size > 1:
                        hidden = None
                    logits = shared_logits
                return hidden, logits

            execute()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, self.graph_pool):
                hidden, logits = execute()
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[count] = graph
            self.decode_buckets[count] = stage, graph, hidden, logits, sampled
            torch.cuda.synchronize()
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
