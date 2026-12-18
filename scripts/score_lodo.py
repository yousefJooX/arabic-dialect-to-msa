"""Score the leave-one-dialect-out run (B2): SFT without Rabat, tested on all five cities.

input:  data/processed/test.jsonl
        results/preds/lodo_rab/lodo_rab_test_predictions.jsonl   (from notebooks/09_lodo_rab.ipynb)
        results/preds/lodo_rab/lodo_rab/train_summary.json        (training run of the same notebook)
        results/{e1_zeroshot_4b,e2_sft_4b_epoch1}_test.csv        (from scripts/score_test.py)
output: results/lodo_rab_test.csv          per city + macro
        results/lodo_rab_summary.json      chrF++ of E1 / E2 / LODO per city, gaps, training facts

The question: how much of E2's gain on Rabat survives when Rabat is never seen in training?
  gain kept = (LODO - E1) / (E2 - E1) on RAB chrF++
"""

import json
from pathlib import Path

import pandas as pd

from dialect_msa.metrics import evaluate_by_city, signatures
from error_analysis import residue_words, words   # same residue definition as Section 7 (scripts/ on sys.path)

DATA = Path("data/processed")
RESULTS = Path("results")
LODO_OUT = RESULTS / "preds" / "lodo_rab"
TEST_PREDS = RESULTS / "preds" / "kaggle_test_v1"   # E1 / E2 test predictions (notebook 07)
HELD_OUT = "RAB"


def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype=False)


def align(gold: pd.DataFrame, predictions: pd.DataFrame) -> list[str]:
    """Hypotheses in gold order, matched on (city, id). Fails on any missing or extra row."""
    merged = gold[["city", "id"]].merge(predictions[["city", "id", "hyp"]], on=["city", "id"],
                                        how="left", validate="one_to_one")
    if merged["hyp"].isna().any() or len(predictions) != len(gold):
        raise ValueError(f"predictions do not cover the {len(gold)} gold rows exactly")
    return merged["hyp"].tolist()


def residue(test: pd.DataFrame, hyps: dict[str, list[str]], city: str) -> dict:
    """Dialect words copied into the output, on one city's test rows, for each system.

    dialect_vocab = words in training sources (all 5 cities) that never occur in training references.
    """
    train = read_jsonl(DATA / "train.jsonl")
    msa_vocab = {w for ref in train["ref"] for w in words(ref)}
    dialect_vocab = {w for src in train["src"] for w in words(src)} - msa_vocab
    mask = (test["city"] == city).tolist()
    src = test.loc[mask, "src"].tolist()
    table = {}
    for system, all_hyps in hyps.items():
        hyp = [h for h, keep in zip(all_hyps, mask) if keep]
        found = [residue_words(s, h, dialect_vocab) for s, h in zip(src, hyp)]
        hyp_words = sum(len(words(h)) for h in hyp)
        table[system] = {
            "residue_words_%": round(100 * sum(map(len, found)) / max(hyp_words, 1), 2),
            "sentences_with_residue_%": round(100 * sum(map(bool, found)) / len(found), 2),
        }
    return table


def main() -> None:
    test = read_jsonl(DATA / "test.jsonl")
    if len(test) != 10000:
        raise ValueError("test.jsonl must have 10000 rows")

    hyps = align(test, read_jsonl(LODO_OUT / "lodo_rab_test_predictions.jsonl"))
    table = evaluate_by_city(test, hyps)
    table.to_csv(RESULTS / "lodo_rab_test.csv")
    print("===== lodo_rab (test, 10000)")
    print(table.to_string(), flush=True)

    chrf = pd.DataFrame({
        "e1_zeroshot": pd.read_csv(RESULTS / "e1_zeroshot_4b_test.csv", index_col=0)["chrf++"],
        "e2_all_cities": pd.read_csv(RESULTS / "e2_sft_4b_epoch1_test.csv", index_col=0)["chrf++"],
        "lodo_no_rab": table["chrf++"],
    })
    chrf["lodo_minus_e2"] = (chrf["lodo_no_rab"] - chrf["e2_all_cities"]).round(2)
    chrf["lodo_minus_e1"] = (chrf["lodo_no_rab"] - chrf["e1_zeroshot"]).round(2)
    rab = chrf.loc[HELD_OUT]
    gain_kept = (rab["lodo_no_rab"] - rab["e1_zeroshot"]) / (rab["e2_all_cities"] - rab["e1_zeroshot"])

    systems = {"e1_zeroshot": align(test, read_jsonl(TEST_PREDS / "e1_test_predictions.jsonl")),
               "e2_all_cities": align(test, read_jsonl(TEST_PREDS / "e2_test_predictions.jsonl")),
               "lodo_no_rab": hyps}
    rab_residue = residue(test, systems, HELD_OUT)
    seen_shift = chrf.drop(index=[HELD_OUT, "macro"])["lodo_minus_e2"].mean()

    train = json.loads((LODO_OUT / "lodo_rab" / "train_summary.json").read_text())
    summary = {
        "held_out": HELD_OUT,
        "chrf++_test": chrf.to_dict(orient="index"),
        "rab_gain_kept_%": round(100 * gain_kept, 1),
        "seen_cities_mean_lodo_minus_e2": round(seen_shift, 2),
        "rab_drop_vs_e2_after_seen_city_shift": round(rab["lodo_no_rab"] - rab["e2_all_cities"] - seen_shift, 2),
        "rab_residue": rab_residue,
        "lodo_macro": table.loc["macro"].to_dict(),
        "lodo_rab": table.loc[HELD_OUT].to_dict(),
        "training": {k: train.get(k) for k in [
            "train_rows", "gpus", "micro_batch", "accumulation", "effective_batch", "steps", "train_seconds",
            "tokens_per_second", "peak_gpu_memory_gb", "lora_dtypes"]},
        "signatures": signatures(),
    }
    print(chrf.to_string())
    print(f"RAB gain kept: {summary['rab_gain_kept_%']}%   seen-city shift: {seen_shift:+.2f}")
    print("RAB residue:", json.dumps(rab_residue))
    (RESULTS / "lodo_rab_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
