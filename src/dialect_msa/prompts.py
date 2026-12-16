"""Prompt construction for dialect-to-MSA rewriting (shared by zero-shot and SFT)."""

SYSTEM_PROMPT = "حوّل الجملة من اللهجة العربية إلى الفصحى. أخرج الجملة فقط."

CITY_NAMES = {
    "CAI": "القاهرة",
    "BEI": "بيروت",
    "DOH": "الدوحة",
    "TUN": "تونس",
    "RAB": "الرباط",
}


def build_messages(city: str, source: str) -> list[dict[str, str]]:
    """Chat messages for one sentence: system instruction + dialect + sentence."""
    if city not in CITY_NAMES:
        raise ValueError(f"unknown city {city!r}, expected one of {sorted(CITY_NAMES)}")

    user_content = f"اللهجة: {CITY_NAMES[city]}\nالجملة: {source}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_prompt(tokenizer, city: str, source: str, *, enable_thinking: bool | None = None) -> str:
    """Full prompt text in the model's own chat template, ready for generation.

    enable_thinking=None  keeps the template default (Qwen3-4B-Instruct-2507 has no thinking mode).
    enable_thinking=False turns thinking off for the Qwen3 hybrid models (8B, 14B, 32B).
    """
    messages = build_messages(city, source)
    if enable_thinking is None:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
