"""Batched greedy generation with a causal LM (identical decoding for every system)."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_NEW_TOKENS = 96
BATCH_SIZE = 16


def load_model(model_name: str, dtype: torch.dtype = torch.float16): # fp16: Kaggle's T4 has no fast bf16, and fp16 halves memory (~8GB for 4B)
    """Tokenizer (left padding, for ONLY generation) and model on the available GPU."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left") # left padding: every prompt must end at the same column so generation continues correctly
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto")
    model.eval() # we are use the  model  not  training  it  
    return tokenizer, model


def generate_batch(model, tokenizer, prompts: list[str]) -> list[str]:
    """Greedy-decode one batch of prompts; return only the newly generated text."""
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    inputs = inputs.to(model.device)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False, #  alwes  greedy  i mean the  highest value  not   random 
    )

    prompt_length = inputs["input_ids"].shape[1]
    new_ids = output_ids[:, prompt_length:]
    return tokenizer.batch_decode(new_ids, skip_special_tokens=True)


def generate_all(model, tokenizer, prompts: list[str], batch_size: int = BATCH_SIZE) -> list[str]:
    """Generate for every prompt, batch by batch, keeping the input order."""
    outputs = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        outputs.extend(generate_batch(model, tokenizer, batch))
    return outputs