"""Evaluation metrics for dialect-to-MSA rewriting."""

import re

import bert_score
import pandas as pd
import transformers
from sacrebleu.metrics import BLEU, CHRF

transformers.logging.set_verbosity_error()


# --- sacreBLEU: BLEU + chrF++ -------------------------------------------------

BLEU_METRIC = BLEU(force=True)
CHRF_METRIC = CHRF(word_order=2)  # word_order=2 -> chrF++


def corpus_scores(hypotheses: list[str], references: list[str]) -> dict[str, float]:
    """sacreBLEU and chrF++ for one system's outputs."""
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} references")

    bleu = BLEU_METRIC.corpus_score(hypotheses, [references]).score
    chrf = CHRF_METRIC.corpus_score(hypotheses, [references]).score
    return {"bleu": round(bleu, 2), "chrf++": round(chrf, 2)}


def signatures() -> dict[str, str]:
    """sacreBLEU signatures. Call after corpus_scores, since nrefs is only known then."""
    return {
        "bleu": str(BLEU_METRIC.get_signature()),
        "chrf++": str(CHRF_METRIC.get_signature()),
    }


# --- Copy and invalid outputs -------------------------------------------------

MIN_WORDS_FOR_REPEAT = 6
MIN_UNIQUE_RATIO = 0.5


def copy_rate(sources: list[str], hypotheses: list[str]) -> float:
    """Percent of outputs identical to their dialect input."""
    if len(sources) != len(hypotheses):
        raise ValueError(f"{len(sources)} sources but {len(hypotheses)} hypotheses")
    if not sources:
        raise ValueError("copy_rate needs at least one sentence")

    copies = 0
    for source, hypothesis in zip(sources, hypotheses):
        if source.strip() == hypothesis.strip():
            copies += 1
    return round(100 * copies / len(sources), 2)


def is_invalid(hypothesis: str) -> bool:
    """Empty output, or a long output that mostly repeats the same words."""
    words = hypothesis.split()
    if not words:
        return True
    if len(words) < MIN_WORDS_FOR_REPEAT:
        return False
    unique_ratio = len(set(words)) / len(words)
    return unique_ratio < MIN_UNIQUE_RATIO


def invalid_rate(hypotheses: list[str]) -> float:
    """Percent of outputs that are empty or degenerate (repetitive)."""
    if not hypotheses:
        raise ValueError("invalid_rate needs at least one sentence")

    invalid = 0
    for hypothesis in hypotheses:
        if is_invalid(hypothesis):
            invalid += 1
    return round(100 * invalid / len(hypotheses), 2)


# --- Orthographic normalization (secondary, diagnostic score only) ------------

DIACRITICS = re.compile(r"[ً-ْٰ]")
TATWEEL = "ـ"
LETTER_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})
SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,?!؟،])")


def normalize_arabic(text: str) -> str:
    """Orthographic normalization for the secondary (diagnostic) score only."""
    text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = text.translate(LETTER_MAP)
    text = SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return text.strip()


# --- BERTScore ----------------------------------------------------------------

# bert-score's default for non-English; L9 is its recommended layer.
BERTSCORE_MODEL = "bert-base-multilingual-cased"
BERTSCORE_LAYER = 9


def bertscore(hypotheses: list[str], references: list[str]) -> float:
    """Mean BERTScore F1 with a multilingual encoder (no baseline rescaling for Arabic)."""
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} references")

    _, _, f1 = bert_score.score(
        hypotheses,
        references,
        model_type=BERTSCORE_MODEL,
        num_layers=BERTSCORE_LAYER,
        verbose=False,
    )
    return round(f1.mean().item() * 100, 2)


# --- Per-city evaluation ------------------------------------------------------

REQUIRED_COLUMNS = {"city", "src", "ref"}


def score_one_city(sources: list[str], hypotheses: list[str], references: list[str]) -> dict[str, float]:
    """Every metric for one set of outputs: raw, normalized, semantic, copy and invalid."""
    raw = corpus_scores(hypotheses, references)

    norm_hypotheses = [normalize_arabic(h) for h in hypotheses]
    norm_references = [normalize_arabic(r) for r in references]
    norm = corpus_scores(norm_hypotheses, norm_references)

    return {
        "bleu": raw["bleu"],
        "chrf++": raw["chrf++"],
        "bleu_norm": norm["bleu"],
        "chrf++_norm": norm["chrf++"],
        "bertscore_f1": bertscore(hypotheses, references),
        "copy_%": copy_rate(sources, hypotheses),
        "invalid_%": invalid_rate(hypotheses),
    }


def evaluate_by_city(pairs: pd.DataFrame, hypotheses: list[str]) -> pd.DataFrame:
    """All metrics per city plus the macro average (NADI style)."""
    missing = REQUIRED_COLUMNS - set(pairs.columns)
    if missing:
        raise ValueError(f"pairs is missing columns: {sorted(missing)}")
    if len(pairs) != len(hypotheses):
        raise ValueError(f"{len(pairs)} pairs but {len(hypotheses)} hypotheses")

    scored = pairs.assign(hyp=hypotheses)

    rows = {}
    for city, group in scored.groupby("city"):
        rows[city] = score_one_city(group["src"].tolist(), group["hyp"].tolist(), group["ref"].tolist())

    table = pd.DataFrame.from_dict(rows, orient="index")
    table.loc["macro"] = table.mean().round(2)
    return table
