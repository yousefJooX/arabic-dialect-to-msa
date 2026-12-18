"""Generate raw predictions for one system on one split. No scoring here: scoring runs locally later.

Zero-shot E1:   python -m dialect_msa.predict --data test.jsonl --out e1_test.jsonl
SFT E2:         python -m dialect_msa.predict --data test.jsonl --out e2_test.jsonl --adapter adapter_epoch1
Dev check:      add --rows-per-city 100 (same sample as scripts/eval_adapter.py: seed 42 per city)

Every system uses the same decoding: greedy, MAX_NEW_TOKENS, BATCH_SIZE and dtype from generate.py.
"""

import os

# Skip hub kernels in every from_pretrained call (they broke the RunPod runs). Set before transformers loads.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch

from dialect_msa.generate import BATCH_SIZE, MAX_NEW_TOKENS, generate_batch, load_model
from dialect_msa.parse import clean_all
from dialect_msa.prompts import build_prompt

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 42
PROGRESS_EVERY = 1000


def load_rows(path: Path, rows_per_city: int, cities: list[str] | None = None) -> pd.DataFrame:
    """All rows of a processed split, or a per-city sample (seed 42) for a quick check.
    cities keeps only those cities (to split one split across two GPUs).

    Examples:
        input:  test.jsonl, rows_per_city=0
        output: 10000 rows, file order kept

        input:  dev.jsonl, rows_per_city=100
        output: 500 rows, 100 per city
    """
    rows = pd.read_json(path, lines=True, dtype=False)
    if rows.duplicated(["city", "id"]).any():
        raise ValueError(f"{path} has duplicate (city, id) keys")
    if cities:
        unknown = set(cities) - set(rows["city"])
        if unknown:
            raise ValueError(f"unknown cities {sorted(unknown)}")
        rows = rows[rows["city"].isin(cities)]
    if rows_per_city:
        rows = rows.groupby("city").sample(n=rows_per_city, random_state=SEED)
    return rows.reset_index(drop=True)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_system(model_name: str, adapter: Path | None):
    """Base model in fp16 (as for E1 on dev), plus the LoRA adapter for E2."""
    tokenizer, model = load_model(model_name)
    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise ValueError("pad and eos are the same token")
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model.eval()
    model.config.use_cache = True
    return tokenizer, model


def generate_rows(model, tokenizer, rows: pd.DataFrame, batch_size: int) -> list[str]:
    prompts = [build_prompt(tokenizer, row.city, row.src) for row in rows.itertuples()]
    raw = []
    next_report = PROGRESS_EVERY
    start = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            raw.extend(generate_batch(model, tokenizer, prompts[i:i + batch_size]))
            if len(raw) >= next_report:
                print(f"{len(raw)}/{len(prompts)} rows, {time.perf_counter() - start:.0f} s", flush=True)
                next_report += PROGRESS_EVERY
    return raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="predictions .jsonl; a _summary.json goes next to it")
    parser.add_argument("--adapter", type=Path, default=None, help="LoRA adapter folder; omit for zero-shot")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--rows-per-city", type=int, default=0, help="0 = every row")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--cities", default="", help="comma-separated, e.g. RAB,CAI; empty = all")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.data, args.rows_per_city, [c for c in args.cities.split(",") if c])
    print(f"{args.data.name}: {len(rows)} rows, adapter={args.adapter}", flush=True)

    tokenizer, model = load_system(args.model, args.adapter)
    start = time.perf_counter()
    raw = generate_rows(model, tokenizer, rows, args.batch_size)
    seconds = time.perf_counter() - start

    predictions = rows[["city", "id", "src", "ref"]].copy()
    predictions["raw"] = raw
    predictions["hyp"] = clean_all(raw)
    predictions.to_json(args.out, orient="records", lines=True, force_ascii=False)

    hit_max = sum(len(tokenizer(t, add_special_tokens=False)["input_ids"]) >= MAX_NEW_TOKENS for t in raw)
    import peft
    import transformers

    summary = {
        "data": args.data.name,
        "rows": len(rows),
        "rows_per_city": args.rows_per_city,
        "cities": sorted(rows["city"].unique()),
        "model": args.model,
        "adapter": None if args.adapter is None else str(args.adapter),
        "adapter_sha256": None if args.adapter is None else sha256_of(args.adapter / "adapter_model.safetensors"),
        "dtype": str(next(model.parameters()).dtype),
        "decoding": {"greedy": True, "max_new_tokens": MAX_NEW_TOKENS, "batch_size": args.batch_size},
        "generation_seconds": round(seconds, 1),
        "hit_max_tokens_pct": round(100 * hit_max / len(raw), 2),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
