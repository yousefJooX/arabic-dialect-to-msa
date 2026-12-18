"""Error analysis of E1 (4B zero-shot) and E2 (4B + LoRA) on dev or test.

Writes only aggregate numbers to results/ (safe to commit). Real sentences go to the git-ignored
results/preds/error_analysis_<split>/ folder, for reading by hand.

python scripts/error_analysis.py --split dev
python scripts/error_analysis.py --split test

Questions it answers:
  1. Dialect residue: how many output words are copied dialect-only words (seen in train sources, never in refs)?
  2. Rare words: are rare reference words recovered less often than frequent ones?
  3. Unseen input words: do sentences with words never seen in training score lower?
  4. Noisy references: how do systems score on suspicious pairs (length ratio > 3 or < 1/3, as in 01_eda)?
  5. Quote artifacts: how do systems score on refs that keep MADAR's CSV escaping?
  6. Overlap with train: score on inputs that also appear in train (src_in_train).
  7. E2 vs E1 per sentence: wins, ties and losses by sentence chrF++.
  8. Foreign script: outputs with Cyrillic, CJK or Latin letters that the input does not have.
  9. Over-rewriting: E2 vs E1 by how close the input already is to the reference (identity chrF++).
 10. Short inputs: sentence chrF++ by input length.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from sacrebleu.metrics import CHRF

DATA = Path("data/processed")
RESULTS = Path("results")
PREDS = RESULTS / "preds"
PREDICTIONS = {
    "dev": {
        "e1": PREDS / "kaggle_eval_v4" / "e1_zeroshot_dev_v4_predictions.jsonl",
        "e2": PREDS / "runpod_e2_full_v3" / "dev_epoch1_predictions.jsonl",
    },
    "test": {
        "e1": PREDS / "kaggle_test_v1" / "e1_test_predictions.jsonl",
        "e2": PREDS / "kaggle_test_v1" / "e2_test_predictions.jsonl",
    },
}
SYSTEMS = ("e1", "e2")
SENTENCE_CHRF = CHRF(word_order=2)
TIE_MARGIN = 1.0                       # sentence chrF++ points; smaller differences count as a tie
FREQ_BUCKETS = [(0, 0, "0 (unseen)"), (1, 4, "1-4"), (5, 49, "5-49"), (50, None, "50+")]
WORD = re.compile(r"[ء-ي]+")           # Arabic letter runs: drops punctuation, digits and Latin
EXAMPLES_PER_CITY = 5
FOREIGN = re.compile(r"[A-Za-z\u0400-\u04FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]")
CLOSENESS_BINS = [0, 20, 40, 60, 101]   # identity chrF++ (input vs reference)
LENGTH_BINS = [0, 3, 6, 10, 1000]       # input words


def foreign_letters(src: str, hyp: str) -> bool:
    """True when the output has foreign-script letters that the input does not have.

    Examples:
        src: "وين القصر؟"                  hyp: "أين дворец ؟"
        output: True

        src: "عندك فيزا Visa؟"             hyp: "هل لديك Visa ؟"
        output: False                      (the Latin word comes from the input)
    """
    return bool(set(FOREIGN.findall(hyp)) - set(FOREIGN.findall(src)))


def words(text: str) -> list[str]:
    """Arabic words only.

    Examples:
        input:  "هل يمكن أن تغير مقعدي من فضلك ؟"
        output: ["هل", "يمكن", "أن", "تغير", "مقعدي", "من", "فضلك"]
    """
    return WORD.findall(text)


def residue_words(src: str, hyp: str, dialect_vocab: set[str]) -> list[str]:
    """Output words copied from the dialect input that are known dialect-only words.

    dialect_vocab = words seen in training sources but never in training references.
    A copied name that never appeared in train at all (مانشستر) is not counted.

    Examples (dialect_vocab contains "دلوقتي"):
        src: "انا عايز اروح دلوقتي"    hyp: "أريد أن أذهب دلوقتي"
        output: ["دلوقتي"]
    """
    source = set(words(src))
    return [w for w in words(hyp) if w in source and w in dialect_vocab]


def bucket_name(count: int) -> str:
    for low, high, name in FREQ_BUCKETS:
        if count >= low and (high is None or count <= high):
            return name
    raise ValueError(count)


def load(split: str) -> pd.DataFrame:
    gold = pd.read_json(DATA / f"{split}.jsonl", lines=True, dtype=False)
    for system in SYSTEMS:
        predictions = pd.read_json(PREDICTIONS[split][system], lines=True, dtype=False)
        predictions = predictions[["city", "id", "hyp"]].rename(columns={"hyp": f"hyp_{system}"})
        gold = gold.merge(predictions, on=["city", "id"], how="left", validate="one_to_one")
        if gold[f"hyp_{system}"].isna().any():
            raise ValueError(f"{system} predictions do not cover every {split} row")
    return gold


def add_features(rows: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    msa_vocab = {w for ref in train["ref"] for w in words(ref)}
    src_vocab = {w for src in train["src"] for w in words(src)}
    dialect_vocab = src_vocab - msa_vocab

    rows = rows.copy()
    src_len = rows["src"].map(lambda s: max(len(s.split()), 1))
    rows["len_ratio"] = rows["ref"].map(lambda s: len(s.split())) / src_len
    rows["suspicious_ref"] = (rows["len_ratio"] > 3) | (rows["len_ratio"] < 1 / 3)
    rows["quoted_ref"] = rows["ref"].str.contains('""', regex=False)
    rows["unseen_src_word"] = rows["src"].map(lambda s: any(w not in src_vocab for w in words(s)))

    for system in SYSTEMS:
        hyp = rows[f"hyp_{system}"]
        rows[f"chrf_{system}"] = [SENTENCE_CHRF.sentence_score(h, [r]).score for h, r in zip(hyp, rows["ref"])]
        rows[f"residue_{system}"] = [residue_words(s, h, dialect_vocab) for s, h in zip(rows["src"], hyp)]
        rows[f"hyp_ref_len_{system}"] = hyp.map(lambda s: len(s.split())) / rows["ref"].map(lambda s: max(len(s.split()), 1))

    for system in SYSTEMS:
        rows[f"foreign_{system}"] = [foreign_letters(s, h) for s, h in zip(rows["src"], rows[f"hyp_{system}"])]
    rows["identity_chrf"] = [SENTENCE_CHRF.sentence_score(s, [r]).score for s, r in zip(rows["src"], rows["ref"])]
    rows["closeness"] = pd.cut(rows["identity_chrf"], CLOSENESS_BINS, right=False,
                               labels=["<20", "20-40", "40-60", "60+"])
    rows["src_words"] = pd.cut(rows["src"].map(lambda s: len(s.split())), LENGTH_BINS,
                               labels=["1-3", "4-6", "7-10", "11+"])

    diff = rows["chrf_e2"] - rows["chrf_e1"]
    rows["e2_vs_e1"] = pd.cut(diff, [-1e9, -TIE_MARGIN, TIE_MARGIN, 1e9], labels=["loss", "tie", "win"])
    return rows


def residue_table(rows: pd.DataFrame) -> pd.DataFrame:
    table = {}
    for system in SYSTEMS:
        for city, group in list(rows.groupby("city")) + [("all", rows)]:
            hyp_words = sum(len(words(h)) for h in group[f"hyp_{system}"])
            residue = group[f"residue_{system}"]
            table[(system, city)] = {
                "sentences_with_residue_%": round(100 * residue.map(bool).mean(), 2),
                "residue_words_%": round(100 * residue.map(len).sum() / max(hyp_words, 1), 2),
                "hyp/ref_length": round(group[f"hyp_ref_len_{system}"].mean(), 3),
            }
    return pd.DataFrame.from_dict(table, orient="index")


def rare_word_recall(rows: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """Share of reference words that also appear in the output, by how often the word occurs in train refs."""
    # Each MSA reference appears once per city in train, so count each reference sentence once.
    unique_refs = train.drop_duplicates("id")["ref"]
    ref_freq = Counter(w for ref in unique_refs for w in words(ref))
    found = {system: Counter() for system in SYSTEMS}
    total = Counter()
    for row in rows.itertuples():
        hyps = {system: set(words(getattr(row, f"hyp_{system}"))) for system in SYSTEMS}
        for w in set(words(row.ref)):
            bucket = bucket_name(ref_freq[w])
            total[bucket] += 1
            for system in SYSTEMS:
                found[system][bucket] += w in hyps[system]
    table = {}
    for _, _, bucket in FREQ_BUCKETS:
        table[bucket] = {"ref_words": total[bucket]}
        for system in SYSTEMS:
            table[bucket][f"recall_{system}_%"] = round(100 * found[system][bucket] / max(total[bucket], 1), 2)
    return pd.DataFrame.from_dict(table, orient="index")


def subset_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean sentence chrF++ on each subset vs the rest."""
    table = {}
    for flag in ["suspicious_ref", "quoted_ref", "unseen_src_word", "src_in_train"]:
        for value, group in rows.groupby(rows[flag].astype(bool)):
            name = f"{flag}={value}"
            table[name] = {"rows": len(group)}
            for system in SYSTEMS:
                table[name][f"chrf_{system}"] = round(group[f"chrf_{system}"].mean(), 2)
    return pd.DataFrame.from_dict(table, orient="index")


def win_table(rows: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(rows["city"], rows["e2_vs_e1"], normalize="index").mul(100).round(2)
    counts.loc["all"] = rows["e2_vs_e1"].value_counts(normalize=True).mul(100).round(2)
    return counts


def foreign_table(rows: pd.DataFrame) -> pd.DataFrame:
    table = {}
    for city, group in list(rows.groupby("city")) + [("all", rows)]:
        table[city] = {f"foreign_{system}_%": round(100 * group[f"foreign_{system}"].mean(), 2) for system in SYSTEMS}
    return pd.DataFrame.from_dict(table, orient="index")


def bucket_table(rows: pd.DataFrame, column: str) -> pd.DataFrame:
    """Rows, mean sentence chrF++ per system and E2 win/loss share in each bucket."""
    table = {}
    for bucket, group in rows.groupby(column, observed=True):
        table[str(bucket)] = {
            "rows": len(group),
            "chrf_e1": round(group["chrf_e1"].mean(), 2),
            "chrf_e2": round(group["chrf_e2"].mean(), 2),
            "e2_win_%": round(100 * (group["e2_vs_e1"] == "win").mean(), 2),
            "e2_loss_%": round(100 * (group["e2_vs_e1"] == "loss").mean(), 2),
        }
    return pd.DataFrame.from_dict(table, orient="index")


def write_examples(rows: pd.DataFrame, out_dir: Path) -> None:
    """Private: worst E2 sentences and the biggest E2 losses vs E1, per city."""
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["city", "id", "src", "ref", "hyp_e1", "hyp_e2", "chrf_e1", "chrf_e2",
               "residue_e1", "residue_e2", "suspicious_ref", "quoted_ref"]
    rows = rows.assign(e2_minus_e1=rows["chrf_e2"] - rows["chrf_e1"])
    worst = rows.sort_values("chrf_e2").groupby("city").head(EXAMPLES_PER_CITY)
    losses = rows.sort_values("e2_minus_e1").groupby("city").head(EXAMPLES_PER_CITY)
    worst[columns].to_json(out_dir / "worst_e2.jsonl", orient="records", lines=True, force_ascii=False)
    losses[columns + ["e2_minus_e1"]].to_json(out_dir / "e2_losses_vs_e1.jsonl", orient="records",
                                               lines=True, force_ascii=False)
    top = {}
    for system in SYSTEMS:
        top[system] = Counter(w for r in rows[f"residue_{system}"] for w in r).most_common(30)
    (out_dir / "top_residue_words.json").write_text(json.dumps(top, ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    args = parser.parse_args()

    train = pd.read_json(DATA / "train.jsonl", lines=True, dtype=False)
    rows = add_features(load(args.split), train)

    tables = {
        "residue": residue_table(rows),
        "rare_word_recall": rare_word_recall(rows, train),
        "subsets": subset_table(rows),
        "e2_vs_e1": win_table(rows),
        "foreign_script": foreign_table(rows),
        "by_closeness": bucket_table(rows, "closeness"),
        "by_src_length": bucket_table(rows, "src_words"),
    }
    report = {}
    for name, table in tables.items():
        print(f"===== {name} ({args.split})")
        print(table.to_string(), flush=True)
        table.index = [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in table.index]
        report[name] = table.to_dict(orient="index")
    (RESULTS / f"error_analysis_{args.split}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    write_examples(rows, PREDS / f"error_analysis_{args.split}")


if __name__ == "__main__":
    main()
