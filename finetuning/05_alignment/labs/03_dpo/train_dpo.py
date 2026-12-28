"""Train a LoRA adapter with DPO on the pairs built by prepare.py."""

import argparse

from common import DATA_DIR, MODEL, OUTPUT_DIR, SEED, model_dtype, read_jsonl

import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--train-file", default=str(DATA_DIR / "pairs_train.jsonl"))
    parser.add_argument("--val-file", default=str(DATA_DIR / "pairs_validation.jsonl"))
    parser.add_argument("--output", default=str(OUTPUT_DIR / "dpo"))
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1536)
    args = parser.parse_args()
    torch.manual_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=model_dtype())

    # Pair files are small; in-memory loading avoids Windows cache-lock path limits.
    data = DatasetDict({
        "train": Dataset.from_list(read_jsonl(args.train_file)),
        "val": Dataset.from_list(read_jsonl(args.val_file)),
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
    config = DPOConfig(
        output_dir=args.output,
        beta=args.beta,
        max_length=args.max_length,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        warmup_steps=0 if 0 < args.max_steps <= 2 else 25,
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
