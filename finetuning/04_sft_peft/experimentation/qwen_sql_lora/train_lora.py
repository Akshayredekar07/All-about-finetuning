"""train_lora.py - LoRA SFT of Qwen/Qwen3-0.6B on text-to-SQL (prompt-completion strings).

NOT executed in the authoring environment (no GPU, no TRL). Run with --smoke first.
Data files: JSONL rows with keys: context, question, answer.

  uv run python train_lora.py --render-only          # print rendered examples + label mask, then exit
  uv run python train_lora.py --smoke                # 64 rows, 20 steps
  uv run python train_lora.py                        # full run
"""
import argparse
import json
import os
import random

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3-0.6B"
INSTR = "Return only the SQL query."


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def user_msg(r):
    return f"Schema:\n{r['context']}\n\nQuestion: {r['question']}\n\n{INSTR}"


def to_prompt_completion(rows, tok):
    out = []
    for r in rows:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": user_msg(r)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,  # adds the empty <think></think> block, same as inference
        )
        out.append({"prompt": prompt, "completion": r["answer"].strip() + "<|im_end|>"})
    return Dataset.from_list(out)


def render_check(trainer, tok, path):
    ex = trainer.train_dataset[0]
    lines = [f"keys: {list(ex.keys())}", f"eos_token: {tok.eos_token!r}", f"pad_token: {tok.pad_token!r}"]
    ids = ex["input_ids"]
    lines.append("FULL DECODE:\n" + tok.decode(ids))
    if "completion_mask" in ex:
        trained = [t for t, m in zip(ids, ex["completion_mask"]) if m]
        lines.append("TRAINED-ON DECODE:\n" + tok.decode(trained))
        lines.append(f"count of <|im_end|> in trained tokens: {tok.decode(trained).count('<|im_end|>')} (want exactly 1)")
        lines.append(f"'<think>' in trained tokens: {'<think>' in tok.decode(trained)} (want False)")
    else:
        lines.append("WARNING: no completion_mask key; inspect the labels/collator manually before training.")
    text = "\n".join(lines)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="outputs/qwen3-0.6b-sql-lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    assert torch.cuda.is_available(), "No CUDA device"
    major, minor = torch.cuda.get_device_capability()
    use_bf16 = major >= 8  # T4 is 7.5 -> fp16 path. is_bf16_supported() can say True on T4 via emulation.
    print(f"GPU={torch.cuda.get_device_name()} capability={major}.{minor} use_bf16={use_bf16}")
    print(f"torch.cuda.is_bf16_supported()={torch.cuda.is_bf16_supported()} (do not trust alone on T4)")

    tok = AutoTokenizer.from_pretrained(MODEL)
    train_rows = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    val_rows = load_jsonl(os.path.join(args.data_dir, "val.jsonl"))
    if args.smoke:
        train_rows, val_rows = train_rows[:64], val_rows[:32]
    train_ds, val_ds = to_prompt_completion(train_rows, tok), to_prompt_completion(val_rows, tok)

    cfg = SFTConfig(
        output_dir=args.out_dir,
        num_train_epochs=args.epochs,
        max_steps=20 if args.smoke else -1,
        per_device_train_batch_size=args.bs,
        per_device_eval_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.0,
        logging_steps=5 if args.smoke else 10,
        eval_strategy="steps",
        eval_steps=10 if args.smoke else 50,
        save_strategy="steps",
        save_steps=10 if args.smoke else 50,
        save_total_limit=3,
        fp16=not use_bf16,
        bf16=use_bf16,
        model_init_kwargs={"dtype": torch.bfloat16 if use_bf16 else torch.float32},
        max_length=args.max_length,        # older TRL versions call this max_seq_length
        completion_only_loss=True,         # default for prompt-completion data; explicit on purpose
        packing=False,
        gradient_checkpointing=args.grad_ckpt,
        dataloader_num_workers=0,          # safe on Windows
        seed=args.seed,
        report_to="none",
    )
    lora = LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        target_modules="all-linear", task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(model=MODEL, args=cfg, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=tok, peft_config=lora)

    render_check(trainer, tok, "logs/render_check.txt")
    trainer.model.print_trainable_parameters()
    if args.render_only:
        return

    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    final_eval = trainer.evaluate()
    trainer.save_model(os.path.join(args.out_dir, "adapter"))
    tok.save_pretrained(os.path.join(args.out_dir, "adapter"))

    summary = {
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "final_eval": final_eval,
        "args": vars(args),
        "log_history": trainer.state.log_history,
    }
    with open(os.path.join(args.out_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("peak VRAM (GB):", summary["peak_vram_gb"], "| final eval:", final_eval)


if __name__ == "__main__":
    main()