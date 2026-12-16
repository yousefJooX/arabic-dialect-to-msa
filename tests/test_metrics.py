import pytest

from dialect_msa.metrics import copy_rate, invalid_rate, invalid_reason, is_invalid


@pytest.mark.parametrize("text, expected", [
    ("", "empty"),
    ("Can you help me?", "no_arabic_letters"),
    ("١٢٣؟!", "no_arabic_letters"),
    ("ــَ", "no_arabic_letters"),
    ("نعم نعم نعم نعم نعم نعم", "repetitive"),
    ("هل يقبل هذا الفندق Visa؟", None),
    ("أهلاً!", None),
    ("أهلا أهلا أهلا", None),
    ("نعم نعم نعم لا لا شكرا", None),
])
def test_invalid_reason(text, expected):
    assert invalid_reason(text) == expected
    assert is_invalid(text) == (expected is not None)


def test_rate_denominator_and_exact_copy():
    assert invalid_rate(["", "Hello", "مرحبًا", "شكرًا"]) == 50
    assert copy_rate(["انا", " أهلاً "], ["أنا", "أهلاً"]) == 50
