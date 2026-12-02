"""Build fixed, offline token-ID workloads from synthetic technical prose."""

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer


MODEL = "/data/sza/model/Qwen3-0.6B"
OUT = Path(__file__).resolve().parent
TOPICS = (
    "regional transit", "water treatment", "weather forecasting", "grid storage",
    "hospital scheduling", "document search", "coastal surveying", "fleet dispatch",
    "warehouse inventory", "crop monitoring", "fiber networking", "sensor calibration",
)
ISSUES = (
    "a delayed handoff", "an incomplete record", "a missing observation",
    "an unexpectedly strong seasonal effect", "an inconsistent measurement",
    "a gap in the archive", "a change in the sampling interval",
)
EVIDENCE = (
    "a two-week audit", "a comparison with the previous quarter",
    "an independent field survey", "a review of the exception log",
    "a controlled trial at three sites", "a sample of archived maintenance reports",
)
PREFIXES = (
    ("Operational incident review", "Describe the incident timeline and connect each proposed action to the evidence."),
    ("Research methods briefing", "Distinguish observations, assumptions, and alternative explanations in your analysis."),
    ("Public procurement memo", "Compare the proposals by cost, delivery risk, and measurable acceptance criteria."),
    ("Engineering design review", "Summarize the design trade-offs and explain how a reviewer can reproduce the evaluation."),
)


def prose(rng, heading):
    paragraphs = [heading]
    for _ in range(26):
        topic = rng.choice(TOPICS)
        issue = rng.choice(ISSUES)
        evidence = rng.choice(EVIDENCE)
        count = rng.randint(4, 96)
        year = rng.randint(2011, 2025)
        paragraphs.append(
            f"The {topic} team reviewed {count} records from {year} after reporting {issue}. "
            f"They used {evidence} to estimate the scale of the problem. "
            "The report records how the sample was drawn and identifies which observations "
            "were excluded. The reviewers compare the proposed response with the previous "
            "procedure, then explain who will verify the result and when the estimate should "
            "be updated."
        )
    return "\n\n".join(paragraphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rng = random.Random(42)

    def tokens(text, length):
        ids = tokenizer.encode(text, add_special_tokens=False)[:length]
        assert len(ids) == length
        return ids

    prefixes = [
        tokens(prose(rng, f"{title}\n{instruction}\nReference document"), 512)
        for title, instruction in PREFIXES
    ]
    workloads = {
        "W1_shared_prefix": [
            {
                "prompt_token_ids": prefixes[i % 4] + tokens(
                    prose(rng, f"Follow-up request {i}. Review the evidence in this specific case."),
                    rng.randint(64, 256),
                ),
                "max_tokens": 128,
            }
            for i in range(128)
        ],
        "W2_mixed_varlen": [
            {
                "prompt_token_ids": tokens(
                    prose(rng, f"Review case {i}. Write a response based on the following record."),
                    rng.randint(64, 512),
                ),
                "max_tokens": rng.randint(64, 256),
            }
            for i in range(256)
        ],
        "W3_long_decode": [
            {
                "prompt_token_ids": tokens(
                    prose(rng, f"Extended assessment {i}. Develop a detailed summary of the case."),
                    1024,
                ),
                "max_tokens": 256,
            }
            for i in range(64)
        ],
    }
    assert len({tuple(prefix) for prefix in prefixes}) == 4
    assert len({tuple(row["prompt_token_ids"]) for row in workloads["W1_shared_prefix"]}) == 128
    for name in ("W2_mixed_varlen", "W3_long_decode"):
        rows = workloads[name]
        assert len({tuple(row["prompt_token_ids"][:256]) for row in rows}) == len(rows)
    for name, rows in workloads.items():
        path = args.output_dir / f"{name}.json"
        path.write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")
        print(f"{name}: {len(rows)} requests, "
              f"{sum(len(row['prompt_token_ids']) for row in rows)} input tokens, "
              f"{sum(row['max_tokens'] for row in rows)} output tokens")


if __name__ == "__main__":
    main()
