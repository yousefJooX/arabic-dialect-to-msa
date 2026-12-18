"""Score a saved LoRA adapter on the MADAR dev set with the same decoding as notebook 06.

Preflight (all code paths, ~20 rows):  python scripts/eval_adapter.py --adapter A --out O --rows-per-city 4
Full dev (5000 rows):                  python scripts/eval_adapter.py --adapter A --out O
"""

import os

# `kernels` is uninstalled on the pod, so every from_pretrained call must skip
# hub kernels, including the one inside BERTScore. Must be set before transformers loads.
os.environ["USE_HUB_KERNELS"] = "NO"

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from dialect_msa.generate import MAX_NEW_TOKENS, generate_batch
from dialect_msa.metrics import evaluate_by_city
from dialect_msa.parse import clean_all
from dialect_msa.prompts import build_prompt

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
GENERATION_BATCH_SIZE = 64
SEED = 42


def load_dev(data_dir: Path, rows_per_city: int) -> pd.DataFrame:
    dev = pd.read_json(data_dir / "dev.jsonl", lines=True, dtype=False)
    if len(dev) != 5000 or not dev["madar_split"].eq("corpus-6-dev").all():
        raise ValueError("dev.jsonl is not the 5000-row corpus-6-dev split")
    if rows_per_city:
        dev = dev.groupby("city").sample(n=rows_per_city, random_state=SEED)
    return dev.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--label", default="epoch1")
    parser.add_argument("--rows-per-city", type=int, default=0, help="0 = full dev")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dev = load_dev(args.data_dir, args.rows_per_city)
    print("Dev rows:", len(dev), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise ValueError("pad and eos are the same token")
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, use_kernels=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PeftModel.from_pretrained(base.to(device), args.adapter)
    model.config.use_cache = True
    model.eval()

    prompts = [build_prompt(tokenizer, row.city, row.src) for row in dev.itertuples()]
    start = time.perf_counter()
    raw = []
    with torch.no_grad():
        for i in range(0, len(prompts), GENERATION_BATCH_SIZE):
            raw.extend(generate_batch(model, tokenizer, prompts[i:i + GENERATION_BATCH_SIZE]))
    seconds = time.perf_counter() - start
    hypotheses = clean_all(raw)

    # Save predictions before scoring, so a scoring crash cannot lose the generation.
    predictions = dev[["city", "id", "src", "ref"]].copy()
    predictions["raw"] = raw
    predictions["hyp"] = hypotheses
    predictions.to_json(args.out / f"dev_{args.label}_predictions.jsonl",
                        orient="records", lines=True, force_ascii=False)

    table = evaluate_by_city(dev, hypotheses)
    table.to_csv(args.out / f"dev_{args.label}_scores.csv")

    hit_max = sum(len(tokenizer(t, add_special_tokens=False)["input_ids"]) >= MAX_NEW_TOKENS for t in raw)
    summary = {
        "model": args.model, "adapter": str(args.adapter), "label": args.label, "rows": len(dev),
        "generation_seconds": round(seconds, 1),
        "hit_max_tokens_pct": round(100 * hit_max / len(raw), 2),
        "macro": table.loc["macro"].to_dict(),
    }
    (args.out / f"dev_{args.label}_summary.json").write_text(json.dumps(summary, indent=2))
    print(table.to_string(), flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
