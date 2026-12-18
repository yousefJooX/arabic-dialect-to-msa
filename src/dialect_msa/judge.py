"""LLM-as-judge for B1: the same two questions Joox answers by hand (results/preds/b1/GUIDELINES.md).

The judge sees the city, the dialect sentence, the reference and the candidate, never the system name.
"""

import re

CITY_ENGLISH = {"CAI": "Cairo", "BEI": "Beirut", "DOH": "Doha", "TUN": "Tunis", "RAB": "Rabat"}

JUDGE_SYSTEM = (
    "You are an expert annotator of Arabic. You rate a rewrite of an Arabic dialect sentence "
    "into Modern Standard Arabic (MSA)."
)

JUDGE_TEMPLATE = """Dialect (city): {city}
Dialect sentence: {src}
Reference MSA (one valid version; other wordings can be equally correct): {ref}
Candidate MSA: {hyp}

Rate the candidate.

meaning (1-5): does the candidate keep the meaning of the dialect sentence?
5 = same meaning, nothing missing or added
4 = same meaning, a small detail lost or added (tense, a polite word)
3 = main idea kept, one important part wrong or missing
2 = only loosely related
1 = different meaning or hallucinated
A valid paraphrase that differs from the reference keeps full credit.

dialect_left (0 or 1): 1 if the candidate still contains any dialect word or construction, otherwise 0.

Answer with exactly two lines and nothing else:
meaning: <1-5>
dialect_left: <0 or 1>"""

MEANING = re.compile(r"meaning\s*[:：]\s*\**\s*([1-5])", re.IGNORECASE)
DIALECT_LEFT = re.compile(r"dialect_left\s*[:：]\s*\**\s*([01])", re.IGNORECASE)


def build_judge_messages(city: str, src: str, ref: str, hyp: str) -> list[dict[str, str]]:
    """Chat messages for one judgement.

    Examples:
        input:  "CAI", "انا عايز اروح", "أريد أن أذهب .", "أريد الذهاب ."
        output: [system, user]; the user turn starts with "Dialect (city): Cairo"
    """
    if city not in CITY_ENGLISH:
        raise ValueError(f"unknown city {city!r}, expected one of {sorted(CITY_ENGLISH)}")
    user = JUDGE_TEMPLATE.format(city=CITY_ENGLISH[city], src=src, ref=ref, hyp=hyp)
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def parse_judgement(text: str) -> dict[str, int | None]:
    """The two scores from the judge's reply; None for a score it did not give.

    Examples:
        input:  "meaning: 4\\ndialect_left: 0"
        output: {"meaning": 4, "dialect_left": 0}

        input:  "**Meaning:** 5\\n**Dialect_left:** 1"
        output: {"meaning": 5, "dialect_left": 1}

        input:  "meaning: 7\\ndialect_left: 0"
        output: {"meaning": None, "dialect_left": 0}    (out of range -> not parsed)

        input:  "I cannot rate this."
        output: {"meaning": None, "dialect_left": None}
    """
    text = text.replace("*", "")
    meaning = MEANING.search(text)
    dialect_left = DIALECT_LEFT.search(text)
    return {
        "meaning": int(meaning.group(1)) if meaning else None,
        "dialect_left": int(dialect_left.group(1)) if dialect_left else None,
    }


def cohen_kappa(a: list[int], b: list[int], labels: list[int], weights: str | None = None) -> float:
    """Cohen's kappa between two raters: agreement beyond chance. weights=None or "quadratic".

    kappa = 1 - observed_disagreement / expected_disagreement
    (unweighted: disagreement is 0/1; quadratic: (i - j)^2 / (k - 1)^2, so 4 vs 5 costs less than 1 vs 5)

    Examples:
        input:  [1, 2, 3], [1, 2, 3], labels=[1, 2, 3]
        output: 1.0                                  (perfect agreement)

        input:  [0, 0, 1, 1], [0, 1, 0, 1], labels=[0, 1]
        output: 0.0                                  (agreement equals chance)
    """
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equally long, non-empty rating lists")
    k = len(labels)
    index = {label: i for i, label in enumerate(labels)}
    n = len(a)

    observed = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        observed[index[x]][index[y]] += 1 / n
    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]

    def cost(i: int, j: int) -> float:
        if weights is None:
            return 0.0 if i == j else 1.0
        if weights == "quadratic":
            return (i - j) ** 2 / (k - 1) ** 2
        raise ValueError(f"unknown weights {weights!r}")

    disagree_observed = sum(cost(i, j) * observed[i][j] for i in range(k) for j in range(k))
    disagree_expected = sum(cost(i, j) * row[i] * col[j] for i in range(k) for j in range(k))
    if disagree_expected == 0:
        return 1.0
    return 1 - disagree_observed / disagree_expected
