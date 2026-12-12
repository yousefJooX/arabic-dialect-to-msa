"""Evaluation metrics for dialect-to-MSA rewriting."""

from sacrebleu.metrics import BLEU, CHRF

BLEU_METRIC = BLEU()
CHRF_METRIC = CHRF(word_order=2) # like we need  chrf++




def corpus_scores(hypotheses: list[str], references: list[str]) -> dict[str, float]:
    """sacreBLEU and chrF++ for one system's outputs."""
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} references")

    bleu = BLEU_METRIC.corpus_score(hypotheses, [references]).score
    chrf = CHRF_METRIC.corpus_score(hypotheses, [references]).score
    return {"bleu": round(bleu, 2), "chrf++": round(chrf, 2)}


# --- TODO (Joox types these next session; code is in the chat / Notes.md) ---


def signatures() -> dict[str, str]:
    """sacreBLEU signatures. Call after corpus_scores, since nrefs is only known then."""
    ...


def copy_rate(sources: list[str], hypotheses: list[str]) -> float:
    """Percent of outputs identical to their dialect input."""
    ...


def invalid_rate(hypotheses: list[str]) -> float:
    """Percent of outputs that are empty or degenerate (repetitive)."""
    ...


def normalize_arabic(text: str) -> str:
    """Orthographic normalization for the secondary (diagnostic) score only."""
    ...


def bertscore(hypotheses: list[str], references: list[str]) -> float:
    """Mean BERTScore F1 with a multilingual/Arabic encoder."""
    ...


def evaluate_by_city(pairs, hypotheses: list[str]):
    """All metrics per city plus the macro average (NADI style)."""
    ...