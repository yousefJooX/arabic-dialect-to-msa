import pytest

from dialect_msa.prompts import build_prompt
from dialect_msa.sft_data import IGNORE_INDEX, build_example, pad_batch


class FakeTokenizer:
    """One ID per character (its Unicode number), enough to test the masking logic."""

    eos_token_id = 2

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = ""
        for message in messages:
            text += "<" + message["role"] + ">" + message["content"]
        if add_generation_prompt:
            text += "<assistant>"
        return text

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for character in text:
            ids.append(ord(character))
        return {"input_ids": ids}


SOURCE = "انا هروح بكرة"
TARGET = "سأذهب غدا"


def test_prompt_tokens_are_masked_and_answer_is_kept():
    tokenizer = FakeTokenizer()
    example = build_example(tokenizer, "CAI", SOURCE, TARGET)

    prompt = build_prompt(tokenizer, "CAI", SOURCE)
    prompt_length = len(tokenizer(prompt)["input_ids"])
    answer_ids = tokenizer(TARGET)["input_ids"] + [tokenizer.eos_token_id]

    assert example["labels"][:prompt_length] == [IGNORE_INDEX] * prompt_length
    assert example["labels"][prompt_length:] == answer_ids


def test_all_lists_have_the_same_length():
    example = build_example(FakeTokenizer(), "CAI", SOURCE, TARGET)

    assert len(example["labels"]) == len(example["input_ids"])
    assert example["attention_mask"] == [1] * len(example["input_ids"])


def test_last_token_is_eos():
    example = build_example(FakeTokenizer(), "CAI", SOURCE, TARGET)

    assert example["input_ids"][-1] == FakeTokenizer.eos_token_id
    assert example["labels"][-1] == FakeTokenizer.eos_token_id


@pytest.mark.parametrize("target", ["", "   "])
def test_empty_target_raises(target):
    with pytest.raises(ValueError):
        build_example(FakeTokenizer(), "CAI", SOURCE, target)


def test_pad_batch_pads_on_the_right():
    long_example = {"input_ids": [11, 12, 13, 14, 99], "attention_mask": [1, 1, 1, 1, 1], "labels": [-100, -100, 13, 14, 99]}
    short_example = {"input_ids": [21, 22, 99], "attention_mask": [1, 1, 1], "labels": [-100, 22, 99]}

    batch = pad_batch([long_example, short_example], pad_token_id=0)

    assert batch["input_ids"].shape == (2, 5)
    assert batch["input_ids"][1].tolist() == [21, 22, 99, 0, 0]
    assert batch["attention_mask"][1].tolist() == [1, 1, 1, 0, 0]
    assert batch["labels"][1].tolist() == [-100, 22, 99, -100, -100]


def test_pad_batch_keeps_eos_when_pad_equals_eos():
    long_example = {"input_ids": [11, 12, 99], "attention_mask": [1, 1, 1], "labels": [-100, 12, 99]}
    short_example = {"input_ids": [21, 99], "attention_mask": [1, 1], "labels": [-100, 99]}

    batch = pad_batch([long_example, short_example], pad_token_id=99)

    assert batch["labels"][1].tolist() == [-100, 99, -100]


def test_pad_batch_rejects_empty_batch():
    with pytest.raises(ValueError):
        pad_batch([], pad_token_id=0)


def test_pad_batch_rejects_mismatched_lengths():
    broken_example = {"input_ids": [11, 12, 99], "attention_mask": [1, 1, 1], "labels": [-100, 99]}

    with pytest.raises(ValueError):
        pad_batch([broken_example], pad_token_id=0)