"""Score the official test split (10,000 pairs) for E0, E1 and E2, and check the 500-row dev reruns.

input:  data/processed/{dev,test}.jsonl
        results/preds/kaggle_test_v1/{e1,e2}_{test,dev500}_predictions.jsonl   (from notebooks/07_test_eval.ipynb)
        the saved dev predictions of E1 (fp16 T4) and E2 (bf16 A40) for the dev check
output: results/{e0_identity,e1_zeroshot_4b,e2_sft_4b_epoch1}_test.csv   per city + macro
        results/test_summary.json                                         macro table, dev check, signatures

E0 only:  python scripts/score_test.py --e0-only
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from dialect_msa.metrics import corpus_scores, evaluate_by_city, signatures

DATA = Path("data/processed")
RESULTS = Path("results")
KAGGLE_OUT = RESULTS / "preds" / "kaggle_test_v1"
OLD_DEV = {
    "e1": RESULTS / "preds" / "kaggle_eval_v4" / "e1_zeroshot_dev_v4_predictions.jsonl",
    "e2": RESULTS / "preds" / "runpod_e2_full_v3" / "dev_epoch1_predictions.jsonl",
}
NAMES = {"e0": "e0_identity", "e1": "e1_zeroshot_4b", "e2": "e2_sft_4b_epoch1"}


def read_jsonl(path: Path) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype=False)


def align(gold: pd.DataFrame, predictions: pd.DataFrame) -> list[str]:
    """Hypotheses in gold order, matched on (city, id). Fails on any missing or extra row."""
    merged = gold[["city", "id"]].merge(predictions[["city", "id", "hyp"]], on=["city", "id"],
                                        how="left", validate="one_to_one")
    if merged["hyp"].isna().any() or len(predictions) != len(gold):
        raise ValueError(f"predictions do not cover the {len(gold)} gold rows exactly")
    return merged["hyp"].tolist()


def dev_check(system: str, dev: pd.DataFrame) -> dict:
    """Kaggle rerun on 500 dev rows vs the saved dev predictions on the same rows."""
    new = read_jsonl(KAGGLE_OUT / f"{system}_dev500_predictions.jsonl")
    old = read_jsonl(OLD_DEV[system])
    both = new[["city", "id", "hyp"]].merge(old[["city", "id", "hyp"]], on=["city", "id"],
                                           suffixes=("_new", "_old"), validate="one_to_one")
    both = both.merge(dev[["city", "id", "ref"]], on=["city", "id"], validate="one_to_one")
    if len(both) != 500:
        raise ValueError(f"{system}: dev check matched {len(both)} rows, expected 500")
    return {
        "rows": len(both),
        "identical_%": round(100 * (both["hyp_new"] == both["hyp_old"]).mean(), 2),
        "chrf++_new": corpus_scores(both["hyp_new"].tolist(), both["ref"].tolist())["chrf++"],
        "chrf++_old": corpus_scores(both["hyp_old"].tolist(), both["ref"].tolist())["chrf++"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--e0-only", action="store_true")
    args = parser.parse_args()

    test = read_jsonl(DATA / "test.jsonl")
    if len(test) != 10000:
        raise ValueError("test.jsonl must have 10000 rows")

    hypotheses = {"e0": test["src"].tolist()}
    if not args.e0_only:
        for system in ("e1", "e2"):
            hypotheses[system] = align(test, read_jsonl(KAGGLE_OUT / f"{system}_test_predictions.jsonl"))

    macro = {}
    for system, hyps in hypotheses.items():
        table = evaluate_by_city(test, hyps)
        table.to_csv(RESULTS / f"{NAMES[system]}_test.csv")
        macro[NAMES[system]] = table.loc["macro"].to_dict()
        print(f"===== {NAMES[system]} (test, 10000)")
        print(table.to_string(), flush=True)

    summary = {"split": "test (corpus-6-test, 10000 pairs, 2000 per city)", "macro": macro,
               "signatures": signatures()}
    if not args.e0_only:
        dev = read_jsonl(DATA / "dev.jsonl")
        summary["dev500_check"] = {system: dev_check(system, dev) for system in ("e1", "e2")}
        print(json.dumps(summary["dev500_check"], indent=2))
        name = "test_summary.json"
    else:
        name = "test_summary_e0.json"
    (RESULTS / name).write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
