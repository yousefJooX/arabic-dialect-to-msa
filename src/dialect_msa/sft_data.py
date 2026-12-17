"""Turn one (dialect, MSA) pair into token IDs and labels for SFT (loss on the MSA answer only)."""
import torch
from dialect_msa.prompts import build_prompt

IGNORE_INDEX = -100


def build_example(tokenizer, city: str, source: str, target: str) -> dict[str, list[int]]:
    """Input IDs, attention mask and labels for one training pair.

    input:  city="CAI", source="انا هروح بكرة", target="سأذهب غدا"
    output: input_ids      = prompt IDs + target IDs + [eos]
            attention_mask = 1 for every token
            labels         = -100 for every prompt token, then target IDs + [eos]
    """
    if not target.strip():
        raise ValueError("target must not be empty")
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer has no eos token")

    prompt = build_prompt(tokenizer, city, source)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
    answer_ids.append(tokenizer.eos_token_id)

    input_ids = prompt_ids + answer_ids
    attention_mask = [1] * len(input_ids)
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

def pad_batch(examples: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad examples to the longest one and stack them into tensors.

    input:  two examples of length 5 and 3, pad_token_id=0
    output: input_ids      shape (2, 5), the short row ends with 0, 0
            attention_mask shape (2, 5), the short row ends with 0, 0
            labels         shape (2, 5), the short row ends with -100, -100
    """
    if not examples:
        raise ValueError("examples must not be empty")

    max_length = 0
    for example in examples:
        if len(example["input_ids"]) > max_length:
            max_length = len(example["input_ids"])

    batch_input_ids = []
    batch_attention_mask = []
    batch_labels = []
    for example in examples:
        if len(example["labels"]) != len(example["input_ids"]):
            raise ValueError("labels and input_ids must have the same length")

        padding_length = max_length - len(example["input_ids"])
        batch_input_ids.append(example["input_ids"] + [pad_token_id] * padding_length)
        batch_attention_mask.append(example["attention_mask"] + [0] * padding_length)
        batch_labels.append(example["labels"] + [IGNORE_INDEX] * padding_length)

    return {
        "input_ids": torch.tensor(batch_input_ids),
        "attention_mask": torch.tensor(batch_attention_mask),
        "labels": torch.tensor(batch_labels),
    }