"""B1: agreement between Joox and the Gemma judge, then the judge's E1-vs-E2 comparison.

input:  results/preds/b1/label_sheet_output.csv                Joox's ratings (100 E2 test outputs)
        results/preds/b1/judge_output/judge_outputs.jsonl      from notebooks/08_llm_judge.ipynb
output: results/b1_judge_summary.json                          aggregates only

Decided before seeing any judge score: the judge is valid if the quadratic-weighted Cohen's kappa on
meaning (1-5) is >= 0.6. Unweighted kappa, kappa on "acceptable" (meaning >= 4) and kappa on
dialect_left are reported as well.
"""

import json
from pathlib import Path

import pandas as pd

from dialect_msa.judge import cohen_kappa

B1 = Path("results/preds/b1")
JUDGED = B1 / "judge_output" / "judge_outputs.jsonl"
SUMMARY = Path("results/b1_judge_summary.json")
KAPPA_THRESHOLD = 0.6
ACCEPTABLE = 4


def agreement(sheet: pd.DataFrame, judged: pd.DataFrame) -> dict:
    b1 = judged[judged["set"] == "b1"].copy()
    b1["n"] = b1["key"].str.removeprefix("b1-").astype(int)
    both = sheet.merge(b1[["n", "judge_meaning", "judge_dialect_left"]], on="n", validate="one_to_one")
    if len(both) != 100:
        raise ValueError(f"matched {len(both)} B1 rows, expected 100")
    unparsed = int(both["judge_meaning"].isna().sum() + both["judge_dialect_left"].isna().sum())
    both = both.dropna(subset=["judge_meaning", "judge_dialect_left"])

    human = both["meaning_1to5"].astype(int).tolist()
    judge = both["judge_meaning"].astype(int).tolist()
    human_dialect = both["dialect_left_0or1"].astype(int).tolist()
    judge_dialect = both["judge_dialect_left"].astype(int).tolist()
    scale = [1, 2, 3, 4, 5]

    weighted = cohen_kappa(human, judge, scale, weights="quadratic")
    return {
        "rows": len(both),
        "judge_unparsed_scores": unparsed,
        "meaning_kappa_quadratic": round(weighted, 3),
        "meaning_kappa_unweighted": round(cohen_kappa(human, judge, scale), 3),
        "acceptable_kappa": round(cohen_kappa([h >= ACCEPTABLE for h in human], [j >= ACCEPTABLE for j in judge],
                                              [False, True]), 3),
        "dialect_left_kappa": round(cohen_kappa(human_dialect, judge_dialect, [0, 1]), 3),
        "meaning_exact_agreement_%": round(100 * sum(h == j for h, j in zip(human, judge)) / len(human), 1),
        "meaning_within_1_%": round(100 * sum(abs(h - j) <= 1 for h, j in zip(human, judge)) / len(human), 1),
        "mean_meaning": {"joox": round(sum(human) / len(human), 2), "judge": round(sum(judge) / len(judge), 2)},
        "dialect_left_%": {"joox": round(100 * sum(human_dialect) / len(human), 1),
                           "judge": round(100 * sum(judge_dialect) / len(judge), 1)},
        "judge_valid": weighted >= KAPPA_THRESHOLD,
        "confusion_meaning_human_rows_judge_cols": [
            [sum(h == r and j == c for h, j in zip(human, judge)) for c in range(1, 6)] for r in range(1, 6)],
    }


def comparison(judged: pd.DataFrame) -> dict:
    cmp = judged[judged["set"] == "cmp"].dropna(subset=["judge_meaning", "judge_dialect_left"])
    table = {}
    for system, group in cmp.groupby("system"):
        faithful = group["judge_meaning"] >= ACCEPTABLE
        msa = group["judge_dialect_left"] == 0
        table[system] = {
            "rows": len(group),
            "mean_meaning": round(group["judge_meaning"].mean(), 2),
            "acceptable_%": round(100 * (group["judge_meaning"] >= ACCEPTABLE).mean(), 1),
            "dialect_left_%": round(100 * group["judge_dialect_left"].mean(), 1),
            "mean_meaning_by_city": group.groupby("city")["judge_meaning"].mean().round(2).to_dict(),
            "outcome_%": {
                "faithful_and_msa": round(100 * (faithful & msa).mean(), 1),
                "faithful_but_dialect": round(100 * (faithful & ~msa).mean(), 1),
                "not_faithful": round(100 * (~faithful).mean(), 1),
            },
        }
    paired = cmp.pivot_table(index=["city", "id"], columns="system", values="judge_meaning").dropna()
    diff = paired["e2"] - paired["e1"]
    table["paired_e2_vs_e1"] = {
        "sentences": len(paired),
        "e2_better_%": round(100 * (diff > 0).mean(), 1),
        "tie_%": round(100 * (diff == 0).mean(), 1),
        "e1_better_%": round(100 * (diff < 0).mean(), 1),
    }
    return table


def main() -> None:
    sheet = pd.read_csv(B1 / "label_sheet_output.csv", dtype=str, keep_default_na=False)
    missing = sheet[(sheet["meaning_1to5"] == "") | (sheet["dialect_left_0or1"] == "")]
    if len(missing):
        raise ValueError(f"{len(missing)} rows are not rated yet, e.g. n={missing['n'].head(5).tolist()}")
    sheet["n"] = sheet["n"].astype(int)
    judged = pd.read_json(JUDGED, lines=True, dtype=False)

    summary = {"agreement_on_100_e2_outputs": agreement(sheet, judged), "judge_comparison": comparison(judged),
               "rule": f"judge valid if quadratic-weighted kappa on meaning >= {KAPPA_THRESHOLD}"}
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
