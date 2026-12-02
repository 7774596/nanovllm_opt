"""Generate W2 and W3 from the same seeded prose using the local Llama tokenizer."""

import json
import os
from pathlib import Path
import random

from transformers import AutoTokenizer
from generate_workloads import PREFIXES, prose


def main():
    root = Path(__file__).resolve().parent / "llama"
    root.mkdir(exist_ok=True)
    model = os.getenv("SYSOPT_LLAMA_MODEL", "/data/sza/model/Meta-Llama-3.1-8B")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rng = random.Random(42)
    for title, instruction in PREFIXES:
        prose(rng, f"{title}\n{instruction}\nReference document")
    for i in range(128):
        prose(rng, f"Follow-up request {i}. Review the evidence in this specific case.")
        rng.randint(64, 256)
    for name, count in (("W2_llama8b", 256), ("W3_llama8b", 64)):
        rows = []
        for i in range(count):
            if name.startswith("W2"):
                text = prose(rng, f"Review case {i}. Write a response based on the following record.")
                prompt, output = rng.randint(64, 512), rng.randint(64, 256)
            else:
                text = prose(rng, f"Extended assessment {i}. Develop a detailed summary of the case.")
                prompt, output = 1024, 256
            ids = tokenizer.encode(text, add_special_tokens=False)[:prompt]
            assert len(ids) == prompt
            rows.append({"prompt_token_ids": ids, "max_tokens": output})
        (root / f"{name}.json").write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")
        print(name, len(rows), sum(len(row["prompt_token_ids"]) for row in rows),
              sum(row["max_tokens"] for row in rows))


if __name__ == "__main__":
    main()
