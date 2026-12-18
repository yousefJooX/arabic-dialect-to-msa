import pytest

from dialect_msa.judge import build_judge_messages, cohen_kappa, parse_judgement


def test_messages_have_system_and_user_with_all_fields():
    messages = build_judge_messages("TUN", "SRC", "REF", "HYP")
    assert [m["role"] for m in messages] == ["system", "user"]
    user = messages[1]["content"]
    assert user.startswith("Dialect (city): Tunis")
    for field in ("Dialect sentence: SRC", "Reference MSA", ": REF", "Candidate MSA: HYP"):
        assert field in user


def test_unknown_city_is_rejected():
    with pytest.raises(ValueError):
        build_judge_messages("ALX", "a", "b", "c")


@pytest.mark.parametrize("text, expected", [
    ("meaning: 4\ndialect_left: 0", {"meaning": 4, "dialect_left": 0}),
    ("**Meaning:** 5\n**Dialect_left:** 1", {"meaning": 5, "dialect_left": 1}),
    ("meaning : 3\ndialect_left : 1\nThe candidate drops a word.", {"meaning": 3, "dialect_left": 1}),
    ("meaning: 7\ndialect_left: 0", {"meaning": None, "dialect_left": 0}),
    ("I cannot rate this.", {"meaning": None, "dialect_left": None}),
    ("", {"meaning": None, "dialect_left": None}),
])
def test_parse_judgement(text, expected):
    assert parse_judgement(text) == expected




def test_kappa_perfect_and_chance():
    assert cohen_kappa([1, 2, 3], [1, 2, 3], labels=[1, 2, 3]) == 1.0
    assert cohen_kappa([0, 0, 1, 1], [0, 1, 0, 1], labels=[0, 1]) == 0.0


def test_kappa_matches_hand_example():
    # 10 items: both say 1 on 4, both say 0 on 4, they disagree on 2 (one each way).
    # p_o = 0.8, p_e = 0.5*0.5 + 0.5*0.5 = 0.5 -> kappa = (0.8 - 0.5) / (1 - 0.5) = 0.6
    a = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    b = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
    assert abs(cohen_kappa(a, b, labels=[0, 1]) - 0.6) < 1e-9


def test_quadratic_weights_forgive_near_misses():
    a = [5, 4, 3, 2, 1, 5, 4, 3]
    near = [4, 4, 3, 2, 1, 5, 5, 3]          # two off-by-one disagreements
    assert cohen_kappa(a, near, labels=[1, 2, 3, 4, 5], weights="quadratic") > \
           cohen_kappa(a, near, labels=[1, 2, 3, 4, 5])
