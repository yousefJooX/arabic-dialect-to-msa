"""SFT-LoRA training as a script, for Kaggle T4s (fp16, gradient checkpointing, optional 2-GPU DDP).

Same recipe as notebooks/06_sft_e2.ipynb (E2): LoRA r=16 alpha=32 dropout 0.05 on 7 projections, lr 1e-4,
100 warmup steps, linear decay planned over 2 epochs, effective batch 16, length-grouped batches, seed 42,
loss on the MSA answer only. --stop-after-epoch 1 stops where E2's chosen epoch 1 ended, with the same
learning-rate curve up to that point.

Leave-one-dialect-out (B2), 2 GPUs:
    torchrun --nproc_per_node 2 -m dialect_msa.train_sft --data train.jsonl --exclude-city RAB --out lodo_rab
Speed check:
    python -m dialect_msa.train_sft --data train.jsonl --exclude-city RAB --out sanity --max-steps 30
"""

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

from dialect_msa.sft_data import IGNORE_INDEX, build_example, pad_batch

MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"
SEED = 42
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LEARNING_RATE = 1e-4
SCHEDULE_EPOCHS = 2          # E2's linear decay was planned over 2 epochs
EFFECTIVE_BATCH = 16         # E2: 8 x 2 accumulation on one GPU
WARMUP_STEPS = 100


class StopAfterEpoch(TrainerCallback):
    """End training at the end of a given epoch, keeping the longer learning-rate schedule."""

    def __init__(self, epoch: int):
        self.epoch = epoch

    def on_epoch_end(self, args, state, control, **kwargs):
        if round(state.epoch) >= self.epoch:
            control.should_training_stop = True


def is_main_process() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def load_train(path: Path, exclude_city: str | None) -> pd.DataFrame:
    train = pd.read_json(path, lines=True, dtype=False)
    if len(train) != 45000:
        raise ValueError(f"expected the 45000-row train split, got {len(train)}")
    if exclude_city:
        if exclude_city not in set(train["city"]):
            raise ValueError(f"unknown city {exclude_city!r}")
        train = train[train["city"] != exclude_city]
    return train.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-city", default=None)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--stop-after-epoch", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=-1, help="> 0 = speed check only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    accumulation = EFFECTIVE_BATCH // (args.micro_batch * world_size)
    if accumulation < 1 or accumulation * args.micro_batch * world_size != EFFECTIVE_BATCH:
        raise ValueError(f"micro batch {args.micro_batch} x {world_size} GPUs does not divide {EFFECTIVE_BATCH}")

    transformers.set_seed(SEED)
    train = load_train(args.data, args.exclude_city)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise ValueError("tokenizer needs a pad token different from eos")

    examples = [build_example(tokenizer, row.city, row.src, row.ref) for row in train.itertuples()]
    answer = [t for t in examples[0]["labels"] if t != IGNORE_INDEX]
    if tokenizer.decode(answer) != train.loc[0, "ref"] + tokenizer.eos_token:
        raise ValueError("labels do not decode to the reference + eos")
    total_tokens = sum(len(e["input_ids"]) for e in examples)
    if is_main_process():
        print(f"train rows {len(train)} {train['city'].value_counts().to_dict()}, tokens/epoch {total_tokens}, "
              f"GPUs {world_size}, micro batch {args.micro_batch}, accumulation {accumulation}", flush=True)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)
    model.to(f"cuda:{local_rank}")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    lora = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                      target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)   # LoRA weights stay fp32; fp16 autocast + loss scaling below
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_dtypes = {str(p.dtype) for p in model.parameters() if p.requires_grad}

    training_args = TrainingArguments(
        output_dir=str(args.out / "trainer"),
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=accumulation,
        num_train_epochs=SCHEDULE_EPOCHS,
        max_steps=args.max_steps,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="linear",
        warmup_steps=WARMUP_STEPS,
        logging_steps=10 if args.max_steps > 0 else 50,
        train_sampling_strategy="group_by_length",
        save_strategy="no",
        report_to="none",
        fp16=True,
        seed=SEED,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=examples,
        data_collator=lambda batch: pad_batch(batch, tokenizer.pad_token_id),
        callbacks=[StopAfterEpoch(args.stop_after_epoch)],
    )

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - start

    if not is_main_process():
        return
    losses = [round(e["loss"], 4) for e in trainer.state.log_history if "loss" in e]
    steps = trainer.state.global_step
    tokens_seen = total_tokens * steps * EFFECTIVE_BATCH / len(examples)
    summary = {
        "model": args.model, "exclude_city": args.exclude_city, "train_rows": len(train),
        "tokens_per_epoch": total_tokens, "gpus": world_size, "micro_batch": args.micro_batch,
        "accumulation": accumulation, "effective_batch": EFFECTIVE_BATCH,
        "steps": steps, "epoch_reached": round(trainer.state.epoch, 3),
        "train_seconds": round(seconds, 1), "tokens_per_second": round(tokens_seen / seconds, 1),
        "estimated_hours_per_epoch": round(total_tokens / (tokens_seen / seconds) / 3600, 2),
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "trainable_params": trainable, "lora_dtypes": sorted(lora_dtypes), "train_losses": losses,
        "precision": "fp16 base, fp32 LoRA, fp16 autocast + loss scaling", "gradient_checkpointing": True,
        "gpu": torch.cuda.get_device_name(0),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    if args.max_steps <= 0:
        model.save_pretrained(args.out / f"adapter_epoch{args.stop_after_epoch}")
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
