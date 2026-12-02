"""Run the Phase 2B cumulative, stochastic, or tensor-parallel ablation."""

from run_phase2a_ablation import STAGES as PHASE2A_STAGES, main

FUSED = ("opt_triton_fused_ops",)
DECODE = ("opt_triton_decode_attn",)
TP = ("opt_fast_tp_ipc", "opt_custom_tp_allreduce")
S4 = PHASE2A_STAGES["S4_greedy_parity"]
S3 = PHASE2A_STAGES["S3_async_numa"]
STAGES = {
    **PHASE2A_STAGES,
    "S5_triton_fused_ops": S4 + FUSED,
    "S6_full_opt": S4 + FUSED + DECODE,
    "S6_stochastic": S3 + FUSED + DECODE,
    "S6_tp2": S4 + FUSED + DECODE + TP,
    "S6_tp2_nccl": S4 + FUSED + DECODE + ("opt_fast_tp_ipc",),
}

if __name__ == "__main__":
    main(STAGES, phase2b=True)
