"""Train a LoRA adapter with DPO on the pairs built by prepare.py."""

import argparse
import os
import math
from pathlib import Path

from common import DATA_DIR, MODEL, OUTPUT_DIR, SEED, MODEL_REVISION, model_dtype, read_jsonl

import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer
from preference_data import load_training_pairs



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--train-file", default=str(DATA_DIR / "pairs_train.jsonl"))
    parser.add_argument("--val-file", default=str(DATA_DIR / "pairs_validation.jsonl"))
    parser.add_argument("--output", default=str(OUTPUT_DIR / "dpo"))
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--allow-unversioned-data", action="store_true", help="offline CPU wiring test with a local model only")
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.beta, args.epochs)) or min(args.batch_size, args.accumulation, args.max_length) <= 0 or args.max_steps == 0 or args.max_steps < -1:
        raise ValueError("training rates, sizes and epochs must be positive and finite; max_steps must be -1 or positive")
    if args.allow_unversioned_data:
        if os.environ.get("HF_JOB_ID") or not Path(args.model).is_dir():
            raise ValueError("unversioned data exception is restricted to offline local-model CPU tests")
        raw_data = {"train": read_jsonl(args.train_file), "val": read_jsonl(args.val_file)}
        if not all(raw_data.values()):
            raise ValueError("training and validation pair files must be nonempty")
    else:
        raw_data = load_training_pairs(args.train_file, args.val_file)
    torch.manual_seed(SEED)

    revision = MODEL_REVISION if args.model == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision, dtype=model_dtype())

    # Pair files are small; in-memory loading avoids Windows cache-lock path limits.
    data = DatasetDict({
        "train": Dataset.from_list(raw_data["train"]),
        "val": Dataset.from_list(raw_data["val"]),
    })

    def fits(row):
        # TRL cuts long rows from the end, which would remove the answer
        sizes = [
            len(tokenizer(row[key], add_special_tokens=False).input_ids)
            for key in ("prompt", "chosen", "rejected")
        ]
        return sizes[0] + max(sizes[1:]) + 2 <= args.max_length

    for split in list(data):
        before = len(data[split])
        data[split] = data[split].filter(fits).select_columns(["prompt", "chosen", "rejected"])
        print(f"{split} rows: {len(data[split])} of {before} fit")
        if not len(data[split]):
            raise ValueError(f"{split} has no usable preference pairs; inspect preparation output")

    use_cuda = torch.cuda.is_available()
    planned_steps = args.max_steps if args.max_steps > 0 else math.ceil(math.ceil(len(data["train"]) / (args.batch_size * args.accumulation)) * args.epochs)
    warmup = 0 if planned_steps <= 2 else min(25, max(1, round(planned_steps * 0.1)))
    config = DPOConfig(
        output_dir=args.output,
        beta=args.beta,
        max_length=args.max_length,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=warmup,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,
        gradient_checkpointing=True,
        eval_strategy="steps",
        eval_steps=50,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        bf16=use_cuda and torch.cuda.is_bf16_supported(),
        fp16=use_cuda and not torch.cuda.is_bf16_supported(),
        use_cpu=not use_cuda,
        report_to="none",
        seed=SEED,
    )
    lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")

    # With peft_config, TRL uses the model with adapters disabled as the reference
    trainer = DPOTrainer(
        model=model,
        args=config,
        train_dataset=data["train"],
        eval_dataset=data["val"],
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(f"{args.output}/final")
    tokenizer.save_pretrained(f"{args.output}/final")
    print(trainer.evaluate())
    if use_cuda:
        print(f"TRAIN_PEAK_VRAM_GIB={torch.cuda.max_memory_allocated() / 2**30:.3f}", flush=True)


if __name__ == "__main__":
    main()
