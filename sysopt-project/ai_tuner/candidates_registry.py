"""Read and validate the declarative Phase 2B search space."""

import json
from pathlib import Path

from nanovllm.layers.triton_decode_attn import DecodeConfig
from nanovllm.layers.triton_ops import QKV_TILINGS

LOG = Path(__file__).with_name("candidates_log.json")


def candidate_ids(rounds):
    seen = set()
    for expected, row in enumerate(rounds, 1):
        if row["round"] != expected or not row.get("rationale"):
            raise ValueError("Candidate rounds must be consecutive and include a rationale")
        for entry in row["candidates"]:
            kind, candidate = entry["kind"], entry["id"]
            if kind == "decode":
                if candidate == "auto":
                    raise ValueError("A tuning candidate needs an explicit decode ID")
                DecodeConfig.resolve(candidate, 2)
            elif kind == "packed_qkv":
                if candidate not in QKV_TILINGS:
                    raise ValueError(f"Unknown packed QKV tiling {candidate}")
            else:
                raise ValueError(f"Unknown candidate kind {kind}")
            if (kind, candidate) in seen:
                raise ValueError(f"Duplicate candidate {kind}/{candidate}")
            seen.add((kind, candidate))
            yield expected, kind, candidate


def load_rounds():
    rounds = json.loads(LOG.read_text(encoding="utf-8"))["rounds"]
    list(candidate_ids(rounds))
    return rounds
