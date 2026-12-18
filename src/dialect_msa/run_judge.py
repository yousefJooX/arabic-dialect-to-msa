"""Run the LLM judge over prepared rows. Greedy, thinking off, short answers.

python -m dialect_msa.run_judge --data judge_rows.jsonl --out judge_outputs.jsonl --dtype fp16

The first --preflight rows are judged before the rest. If fewer than PREFLIGHT_MIN_PARSED of them parse
(for example fp16 overflow gives garbage on a T4), the script exits with code 3 and the caller retries
with another dtype.
"""

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from dialect_msa.judge import build_judge_messages, parse_judgement

JUDGE_MODEL = "unsloth/gemma-4-31B-it-unsloth-bnb-4bit"
JUDGE_MAX_NEW_TOKENS = 24
PREFLIGHT_MIN_PARSED = 0.9
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def load_judge(model_name: str, dtype: torch.dtype):
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(model_name, dtype=dtype, device_map="auto")
    model.eval()
    return tokenizer, model


def judge_batch(model, tokenizer, rows: pd.DataFrame) -> list[str]:
    prompts = []
    for row in rows.itertuples():
        messages = build_judge_messages(row.city, row.src, row.ref, row.hyp)
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False))
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=JUDGE_MAX_NEW_TOKENS, do_sample=False,
                                    temperature=None, top_p=None, top_k=None)
    return tokenizer.batch_decode(output_ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def judge_all(model, tokenizer, rows: pd.DataFrame, batch_size: int) -> list[str]:
    replies = []
    for start in range(0, len(rows), batch_size):
        replies.extend(judge_batch(model, tokenizer, rows.iloc[start:start + batch_size]))
    return replies


def parsed_share(replies: list[str]) -> float:
    if not replies:
        return 0.0
    ok = 0
    for reply in replies:
        scores = parse_judgement(reply)
        ok += scores["meaning"] is not None and scores["dialect_left"] is not None
    return ok / len(replies)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=JUDGE_MODEL)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--preflight", type=int, default=16)
    args = parser.parse_args()

    rows = pd.read_json(args.data, lines=True, dtype=False)
    print(f"{len(rows)} rows, model {args.model}, dtype {args.dtype}", flush=True)

    start = time.perf_counter()
    tokenizer, model = load_judge(args.model, DTYPES[args.dtype])
    load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    head = judge_all(model, tokenizer, rows.iloc[:args.preflight], args.batch_size)
    if head:
        share = parsed_share(head)
        print(f"preflight: {share:.0%} of {len(head)} replies parsed", flush=True)
        for reply in head[:4]:
            print("  reply:", repr(reply), flush=True)
        if share < PREFLIGHT_MIN_PARSED:
            sys.exit(3)

    replies = head + judge_all(model, tokenizer, rows.iloc[args.preflight:], args.batch_size)
    seconds = time.perf_counter() - start

    out = rows.copy()
    out["judge_raw"] = replies
    scores = [parse_judgement(reply) for reply in replies]
    out["judge_meaning"] = [s["meaning"] for s in scores]
    out["judge_dialect_left"] = [s["dialect_left"] for s in scores]
    out.to_json(args.out, orient="records", lines=True, force_ascii=False)

    import transformers

    summary = {
        "model": args.model, "dtype": args.dtype, "rows": len(rows),
        "parsed_%": round(100 * parsed_share(replies), 2),
        "load_seconds": round(load_seconds, 1), "judge_seconds": round(seconds, 1),
        "decoding": {"greedy": True, "max_new_tokens": JUDGE_MAX_NEW_TOKENS, "thinking": False,
                     "batch_size": args.batch_size},
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    args.out.with_name(args.out.stem + "_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
