import pytest

from dialect_msa.parse import (
    answer_line,
    changed_rate,
    clean_all,
    clean_output,
    is_metadata,
    strip_prefix,
    strip_quotes,
)

ANSWER_LINE_CASES = [
    # input                                          expected
    ("  يدرس الطلاب .",                               "يدرس الطلاب ."),
    ("إليك الترجمة:\nيدرس الطلاب .",                  "يدرس الطلاب ."),
    ("يدرس الطلاب .\n\nملاحظة: شرح.",                 "يدرس الطلاب ."),
    ("\n  \n",                                        ""),
    ("أنا ماشي\nالجملة في الفصحى:\nسأغادر .",          "سأغادر ."),
    ("سأغادر .\nالفصحى: لغة العرب .",                  "سأغادر ."),
    ("سأغادر .\nالترجمة: شرح الكلمات .",               "سأغادر ."),
]

METADATA_CASES = [
    # line                    expected
    ("",                      True),
    ("إليك الترجمة:",          True),
    ("اللهجة: القاهرة",        True),
    ("اللهجة: بيروت",          True),
    ("اللهجة: الدوحة",         True),
    ("اللهجة: تونس",           True),
    ("اللهجة :الرباط",         True),
    ("اللهجة: القاهرة جميلة.", False),
    ("يدرس الطلاب .",          False),
]

PREFIX_CASES = [
    # input                                  expected
    ("الجملة بالفصحى: يدرس الطلاب .",         "يدرس الطلاب ."),
    ("يدرس الطلاب .",                         "يدرس الطلاب ."),
    ("قال الأستاذ الترجمة: سهلة .",           "قال الأستاذ الترجمة: سهلة ."),
]

QUOTE_CASES = [
    # input                                  expected
    ('"يدرس الطلاب ."',                       "يدرس الطلاب ."),
    ("«يدرس الطلاب .»",                       "يدرس الطلاب ."),
    ('قال "مرحبًا" ثم ذهب .',                 'قال "مرحبًا" ثم ذهب .'),
    ("**يدرس الطلاب .**",                     "يدرس الطلاب ."),
    ("يدرس **الطلاب** .",                     "يدرس **الطلاب** ."),
    ('"',                                     '"'),
    ("**",                                    "**"),
]

CLEAN_CASES = [
    # input                                                              expected
    ("بالتأكيد! إليك الترجمة:\nالترجمة: «يدرس الطلاب .»\n\nملاحظة: شرح.",  "يدرس الطلاب ."),
    ("",                                                                  ""),
]


@pytest.mark.parametrize("text, expected", ANSWER_LINE_CASES)
def test_answer_line(text, expected):
    assert answer_line(text) == expected


@pytest.mark.parametrize("line, expected", METADATA_CASES)
def test_is_metadata(line, expected):
    assert is_metadata(line) == expected


@pytest.mark.parametrize("line, expected", PREFIX_CASES)
def test_strip_prefix(line, expected):
    assert strip_prefix(line) == expected


@pytest.mark.parametrize("line, expected", QUOTE_CASES)
def test_strip_quotes(line, expected):
    assert strip_quotes(line) == expected


@pytest.mark.parametrize("raw, expected", CLEAN_CASES)
def test_clean_output(raw, expected):
    assert clean_output(raw) == expected


def test_clean_all_keeps_order():
    raw = ["الترجمة: أريد الماء .", '"أين المكتبة ؟"']
    assert clean_all(raw) == ["أريد الماء .", "أين المكتبة ؟"]


def test_changed_rate_ignores_surrounding_spaces():
    raw = ["الترجمة: أريد الماء .", "  أين المكتبة ؟  "]
    assert changed_rate(raw, clean_all(raw)) == 50.0


def test_changed_rate_length_mismatch_raises():
    with pytest.raises(ValueError):
        changed_rate(["أ", "ب"], ["أ"])


def test_changed_rate_empty_raises():
    with pytest.raises(ValueError):
        changed_rate([], [])


@pytest.mark.parametrize("raw, expected", [
    ("اللهجة: القاهرة  \nالجملة: أريد المغادرة.", "أريد المغادرة."),
    ("اللهجة: بيروت", ""),
    ("«الفصحى: أريد المغادرة.»", "أريد المغادرة."),
    ("الجُملة بالفصحى: «مساء الخير»", "مساء الخير"),
    ("حوّل الجملة من اللهجة العربية إلى الفصحى: مساء الخير", "مساء الخير"),
    ("اللهجة: القاهرة جميلة.", "اللهجة: القاهرة جميلة."),
    ("الجملة في الفصحى: أريد المغادرة.", "أريد المغادرة."),
    ("الجملة: أنا ماشي\nالجملة بالفصحى: سأغادر.", "سأغادر."),
    ("أنا ماشي\nالجملة في الفصحى:\nسأغادر.", "سأغادر."),
    ("سأغادر.\nالفصحى: لغة العرب.", "سأغادر."),
    ("بالطبع. إليك الجملة في الفصحى:\n\n**سأغادر غدًا.**", "سأغادر غدًا."),
])
def test_clean_wrapping(raw, expected):
    assert clean_output(raw) == expected
