"""train_lora.py - LoRA SFT of Qwen/Qwen3-0.6B on text-to-SQL (prompt-completion strings).

Verified on HF Jobs with an NVIDIA L4. Run with --smoke first for a new environment.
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
    # HARD checks: do not train if the mask or the end token is wrong (note 01 section 6.7)
    ex = trainer.train_dataset[0]
    lines = [f"keys: {list(ex.keys())}", f"eos_token: {tok.eos_token!r}", f"pad_token: {tok.pad_token!r}"]
    ids = ex["input_ids"]
    lines.append("FULL DECODE:\n" + tok.decode(ids))
    if "completion_mask" not in ex and "labels" not in ex:
        raise RuntimeError(
            "processed example has neither completion_mask nor labels - "
            "cannot verify that prompt tokens are excluded from the loss; "
            "check TRL version and completion_only_loss handling"
        )
    mask = ex.get("completion_mask", [1 if l != -100 else 0 for l in ex.get("labels", [])])
    trained = [t for t, m in zip(ids, mask) if m]
    trained_text = tok.decode(trained)
    n_im_end = trained_text.count("<|im_end|>")
    has_think = "<think>" in trained_text
    lines.append("TRAINED-ON DECODE:\n" + trained_text)
    lines.append(f"count of <|im_end|> in trained tokens: {n_im_end} (want exactly 1)")
    lines.append(f"'<think>' in trained tokens: {has_think} (want False)")
    if "labels" in ex:
        n_masked = sum(1 for l in ex["labels"] if l == -100)
        lines.append(f"labels with -100 (prompt/pad, excluded from loss): {n_masked}")
        if n_masked == 0:
            raise RuntimeError("no -100 labels: prompt tokens are being trained on")
    if n_im_end != 1:
        raise RuntimeError(f"expected exactly 1 <|im_end|> in trained tokens, got {n_im_end}")
    if has_think:
        raise RuntimeError("<think> present in trained tokens; use enable_thinking=False")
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
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    assert torch.cuda.is_available(), "No CUDA device"
    torch.cuda.reset_peak_memory_stats()   # measure peak from here so model loading is included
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

    # truncation check: rows longer than max_length lose their tail - the <|im_end|> may be cut
    n_trunc = n_end_cut = longest = 0
    for split_rows in (train_rows, val_rows):
        for r in split_rows:
            ids = tok.apply_chat_template(
                [{"role": "user", "content": user_msg(r)},
                 {"role": "assistant", "content": r["answer"].strip()}],
                tokenize=True, enable_thinking=False,
            )
            longest = max(longest, len(ids))
            if len(ids) > args.max_length:
                n_trunc += 1
                if tok.decode(ids[:args.max_length]).count("<|im_end|>") < tok.decode(ids).count("<|im_end|>"):
                    n_end_cut += 1
    print(f"truncation: {n_trunc} rows exceed max_length={args.max_length}; "
          f"{n_end_cut} of them lose the <|im_end|> token")
    if n_trunc:
        raise ValueError(
            f"Refusing to truncate {n_trunc} examples. Longest rendered example: {longest} tokens. "
            f"Re-run with --max_length at least {longest}; reduce --bs if GPU memory is tight."
        )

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
        # fp16 path: load weights in fp16 (not fp32) or the base alone can exceed VRAM
        model_init_kwargs={"dtype": torch.bfloat16 if use_bf16 else torch.float16},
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

    trainer.train()
    final_eval = trainer.evaluate()   # separate from the step-wise evals during training
    trainer.save_model(os.path.join(args.out_dir, "adapter"))
    tok.save_pretrained(os.path.join(args.out_dir, "adapter"))

    import transformers, trl, peft, datasets
    from huggingface_hub import HfApi
    summary = {
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),  # includes model load (reset early)
        "final_eval": final_eval,
        "args": vars(args),
        "log_history": trainer.state.log_history,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "trl": trl.__version__, "peft": peft.__version__, "datasets": datasets.__version__},
        "model_revision": HfApi().model_info(MODEL).sha,
        "truncation": {"rows_over_max_length": n_trunc, "end_token_cut": n_end_cut},
        "note": "eval loss is not SQL correctness - run eval_baseline.py for quick execution accuracy",
    }
    with open(os.path.join(args.out_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("peak VRAM (GB):", summary["peak_vram_gb"], "| final eval:", final_eval)


if __name__ == "__main__":
    main()
