"""Clean raw model outputs: strip the wrapping, never edit the translation itself.

Pipeline (clean_output):
    1. answer_line    pick the line that holds the answer
    2. strip_quotes   remove quotes or bold around the whole line
    3. strip_prefix   remove a known label such as "الفصحى:"
    4. strip_quotes   again, for quotes that sat after the label
"""

import re

from dialect_msa.prompts import CITY_NAMES

# Explicit answer labels: the line that starts with one is the answer, even after an echoed dialect line.
ANSWER_LABELS = ("الجملة بالفصحى:", "الجُملة بالفصحى:", "الجملة في الفصحى:")

# Every label removed from the chosen line. Longer labels come before "الجملة:" so they match first.
PREFIXES = ANSWER_LABELS + (
    "الفصحى:",
    "الترجمة:",
    "MSA:",
    "الجملة:",
    "حوّل الجملة من اللهجة العربية إلى الفصحى:",
)

QUOTE_PAIRS = (("**", "**"), ('"', '"'), ("«", "»"), ("“", "”"))
INTRO_END = ":"


def build_dialect_header() -> re.Pattern:
    """Regex for the echoed prompt header, built from the same city names as the prompt.

    Examples:
        input:  "اللهجة: القاهرة"
        output: match

        input:  "اللهجة :بيروت"
        output: match                              (spaces around ':' are allowed)

        input:  "اللهجة: القاهرة جميلة."
        output: no match with fullmatch            (extra words -> real content)
    """
    city_options = []
    for city_name in CITY_NAMES.values():
        city_options.append(re.escape(city_name))
    pattern = r"اللهجة\s*:\s*(?:" + "|".join(city_options) + ")"
    return re.compile(pattern)


DIALECT_HEADER = build_dialect_header()


def is_metadata(line: str) -> bool:
    """True for lines that are never the answer: empty, an intro ending with ':', or the dialect header.

    Examples:
        input:  ""
        output: True

        input:  "إليك الترجمة:"
        output: True

        input:  "اللهجة: تونس"
        output: True

        input:  "يدرس الطلاب ."
        output: False
    """
    if not line:
        return True
    if line.endswith(INTRO_END):
        return True
    if DIALECT_HEADER.fullmatch(line):
        return True
    return False


def answer_line(text: str) -> str:
    """Step 1: the line that holds the answer.

    An explicit answer label wins, even after an echoed dialect sentence.
    Otherwise the first line that is not metadata.

    Examples:
        input:  "  يدرس الطلاب ."
        output: "يدرس الطلاب ."

        input:  "إليك الترجمة:\\nيدرس الطلاب ."
        output: "يدرس الطلاب ."

        input:  "يدرس الطلاب .\\n\\nملاحظة: شرح."
        output: "يدرس الطلاب ."

        input:  "أنا ماشي\\nالجملة في الفصحى:\\nسأغادر ."
        output: "سأغادر ."                         (explicit label after the echo wins)

        input:  "سأغادر .\\nالفصحى: لغة العرب ."
        output: "سأغادر ."                         (generic label later = explanation, ignored)

        input:  "\\n  \\n"
        output: ""
    """
    lines = []
    for line in text.splitlines():
        lines.append(line.strip())

    start = 0
    for index, line in enumerate(lines):
        if line.startswith(ANSWER_LABELS):
            start = index
            break

    for line in lines[start:]:
        if not is_metadata(line):
            return line
    return ""


def strip_prefix(line: str) -> str:
    """Step 3: remove a known label such as 'الترجمة:' from the start of the line.

    Examples:
        input:  "الجملة بالفصحى: يدرس الطلاب ."
        output: "يدرس الطلاب ."

        input:  "يدرس الطلاب ."
        output: "يدرس الطلاب ."                    (no label -> unchanged)

        input:  "قال الأستاذ الترجمة: سهلة ."
        output: "قال الأستاذ الترجمة: سهلة ."      (label not at the start -> unchanged)
    """
    for prefix in PREFIXES:
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return line


def strip_quotes(line: str) -> str:
    """Steps 2 and 4: remove quotes or markdown bold only when they wrap the whole line.

    Examples:
        input:  '"يدرس الطلاب ."'
        output: "يدرس الطلاب ."

        input:  "«يدرس الطلاب .»"
        output: "يدرس الطلاب ."

        input:  "**يدرس الطلاب .**"
        output: "يدرس الطلاب ."

        input:  'قال "مرحبًا" ثم ذهب .'
        output: 'قال "مرحبًا" ثم ذهب .'           (quote inside the sentence -> unchanged)
    """
    for opening, closing in QUOTE_PAIRS:
        wrapped = line.startswith(opening) and line.endswith(closing)
        long_enough = len(line) >= len(opening) + len(closing)
        if wrapped and long_enough:
            return line[len(opening):len(line) - len(closing)].strip()
    return line


def clean_output(raw: str) -> str:
    """Raw model reply -> the MSA sentence only (steps 1 to 4).

    Examples:
        input:  "بالتأكيد! إليك الترجمة:\\nالترجمة: «يدرس الطلاب .»\\n\\nملاحظة: شرح."
        step 1: "الترجمة: «يدرس الطلاب .»"
        step 2: "الترجمة: «يدرس الطلاب .»"        (quotes do not wrap the whole line yet)
        step 3: "«يدرس الطلاب .»"
        step 4: "يدرس الطلاب ."
        output: "يدرس الطلاب ."

        input:  "«الفصحى: أريد الماء .»"
        step 2: "الفصحى: أريد الماء ."
        step 3: "أريد الماء ."
        output: "أريد الماء ."

        input:  ""
        output: ""                                   (counted later by invalid_reason)
    """
    line = answer_line(raw)
    line = strip_quotes(line)
    line = strip_prefix(line)
    line = strip_quotes(line)
    return line


def clean_all(raw_outputs: list[str]) -> list[str]:
    """clean_output for every reply, keeping the order.

    Examples:
        input:  ["الترجمة: أريد الماء .", '"أين المكتبة ؟"']
        output: ["أريد الماء .", "أين المكتبة ؟"]
    """
    cleaned = []
    for raw in raw_outputs:
        cleaned.append(clean_output(raw))
    return cleaned


def changed_rate(raw_outputs: list[str], cleaned: list[str]) -> float:
    """Percent of replies the parser had to change (beyond surrounding spaces).

    Examples:
        input:  raw     = ["الترجمة: أريد الماء .", "  أين المكتبة ؟  "]
                cleaned = ["أريد الماء .", "أين المكتبة ؟"]
        output: 50.0                                 (only the first had real wrapping)
    """
    if len(raw_outputs) != len(cleaned):
        raise ValueError(f"{len(raw_outputs)} raw outputs but {len(cleaned)} cleaned")
    if not raw_outputs:
        raise ValueError("changed_rate needs at least one output")

    changed = 0
    for raw, clean in zip(raw_outputs, cleaned):
        if raw.strip() != clean:
            changed += 1
    return round(100 * changed / len(raw_outputs), 2)
