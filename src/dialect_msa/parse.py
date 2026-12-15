"""Clean raw model outputs: strip the wrapping, never edit the translation itself.

Pipeline: skip metadata, unwrap outer quotes, strip a known label, unwrap the sentence.
"""

import re

MSA_LABELS = ("الجملة بالفصحى:", "الجُملة بالفصحى:", "الجملة في الفصحى:", "الفصحى:", "الترجمة:", "MSA:")
PREFIXES = [
    *MSA_LABELS, "الجملة:",
    "حوّل الجملة من اللهجة العربية إلى الفصحى:",
]
DIALECT_HEADER = re.compile(r"اللهجة\s*:\s*(?:القاهرة|بيروت|تونس|الدوحة|الرباط)")
QUOTE_PAIRS = [('"', '"'), ("«", "»"), ("“", "”")]
INTRO_END = ":"


def first_content_line(text: str) -> str:
    """Prefer an explicitly labelled answer over an echoed prompt, else take the first content line.

    Examples:
        input:  "  يدرس الطلاب ."
        output: "يدرس الطلاب ."

        input:  "إليك الترجمة:\\nيدرس الطلاب ."
        output: "يدرس الطلاب ."

        input:  "يدرس الطلاب .\\n\\nملاحظة: شرح."
        output: "يدرس الطلاب ."

        input:  "\\n  \\n"
        output: ""
    """
    lines = [line.strip() for line in text.splitlines()]
    for index, line in enumerate(lines):
        if line.startswith(MSA_LABELS):
            # A standalone label introduces the following line.
            lines = lines[index:]
            break
    for line in lines:
        if not line:
            continue
        if line.endswith(INTRO_END) or DIALECT_HEADER.fullmatch(line):
            continue
        return line
    return ""


def strip_prefix(line: str) -> str:
    """Step 2: remove a known label such as 'الترجمة:' from the start of the line.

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
    """Step 3: remove quotes only when they wrap the whole line.

    Examples:
        input:  '"يدرس الطلاب ."'
        output: "يدرس الطلاب ."

        input:  "«يدرس الطلاب .»"
        output: "يدرس الطلاب ."

        input:  'قال "مرحبًا" ثم ذهب .'
        output: 'قال "مرحبًا" ثم ذهب .'           (quote inside the sentence -> unchanged)
    """
    for opening, closing in QUOTE_PAIRS:
        if len(line) >= 2 and line.startswith(opening) and line.endswith(closing):
            return line[1:-1].strip()
    return line


def clean_output(raw: str) -> str:
    """Raw model reply -> the MSA sentence only (steps 1, 2, 3).

    Examples:
        input:  "بالتأكيد! إليك الترجمة:\\nالترجمة: «يدرس الطلاب .»\\n\\nملاحظة: شرح."
        step 1: "الترجمة: «يدرس الطلاب .»"
        step 2: "«يدرس الطلاب .»"
        step 3: "يدرس الطلاب ."
        output: "يدرس الطلاب ."

        input:  ""
        output: ""                                   (counted later by is_invalid)
    """
    line = strip_quotes(first_content_line(raw))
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
