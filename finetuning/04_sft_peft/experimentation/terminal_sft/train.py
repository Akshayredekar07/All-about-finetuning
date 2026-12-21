"""LoRA SFT training for Muse Glimmer 1.5 30B on the sampled train rows.

Runs inside an HF Job on GPU (launch.py submits it). Downloads the sampled
train parquet from the private data repo at a pinned revision, renders rows
with the pinned tokenizer (assistant-only labels via the native mask), trains
QLoRA (NF4, double quant, bf16 compute) with a manual loop, saves the adapter,
verifies it reloads, and uploads adapter + metrics to the runs repo.

Wall-clock is hard-capped by --max-seconds (the budget control): the adapter
is saved before exit so a capped run still produces a usable artifact.

Local dry run (no GPU, no model download):
  python train.py --config config.yaml --dry-run
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def load_config(path):
    import yaml
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def render_kwargs(config):
    model = config["model"]
    return {
        "reasoning_effort": model["reasoning_effort"],
        "current_date": model["current_date"],
    }


def fetch_data(config, args):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id=args.data_repo,
        repo_type="dataset",
        filename="train.parquet",
        revision=args.data_revision,
    )
    return path


def load_rows(parquet_path, rows, seed):
    import pyarrow.parquet as pq
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    rng = random.Random(seed)
    rng.shuffle(records)
    return records[:rows]


def render_rows(tokenizer, records, kwargs, hard_cap):
    """Render rows to input_ids + assistant-only labels; skip over-cap rows."""
    rendered = []
    skipped = 0
    for record in records:
        messages = record["messages"]
        out = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            **kwargs,
        )
        input_ids = out["input_ids"]
        if len(input_ids) > hard_cap:
            skipped += 1
            continue
        mask = list(out["assistant_masks"])
        if not any(mask) or all(mask):
            raise ValueError(f"bad assistant mask on row {record.get('trial_name')}: "
                             "expected both supervised and masked tokens")
        labels = [token if keep else -100 for token, keep in zip(input_ids, mask)]
        rendered.append({"input_ids": input_ids, "labels": labels,
                         "trial_name": record.get("trial_name", "")})
    return rendered, skipped


def chunked_loss(logits, labels, chunk_size=1024):
    """Mean cross-entropy over supervised tokens, in checkpointed sequence chunks.

    The stock ForCausalLMLoss upcasts the full [tokens, vocab] logits to fp32
    (13 GB at 16k tokens with this 202k vocab) plus an equal log-softmax
    buffer, which OOMs the A100 on long rows. Checkpointing each chunk saves
    only its inputs, so the fp32 buffers exist one chunk at a time during
    both forward and backward. Mathematically identical to the stock mean
    over non-ignored tokens: same next-token pairing, same sum / count.
    """
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    vocab_size = logits.shape[-1]
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    supervised = int((shift_labels != -100).sum())
    if supervised == 0:
        raise ValueError("row has no supervised tokens")

    def chunk_sum(chunk_logits, chunk_labels):
        return F.cross_entropy(chunk_logits.float().reshape(-1, vocab_size),
                               chunk_labels.reshape(-1),
                               ignore_index=-100, reduction="sum")

    total = None
    for start in range(0, shift_logits.shape[1], chunk_size):
        end = min(start + chunk_size, shift_logits.shape[1])
        value = checkpoint(chunk_sum, shift_logits[:, start:end, :],
                           shift_labels[:, start:end], use_reentrant=False)
        total = value if total is None else total + value
    return total / supervised


def dry_run(config, args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["name"], revision=config["model"]["revision"])
    records = load_rows(args.data_path or "data/sft/train.parquet", args.rows, args.seed)
    rendered, skipped = render_rows(tokenizer, records, render_kwargs(config), args.hard_cap)
    log(f"dry run: {len(records)} rows loaded, {len(rendered)} rendered, {skipped} over cap")
    for row in rendered[:2]:
        total = len(row["input_ids"])
        labeled = sum(1 for value in row["labels"] if value != -100)
        log(f"row {row['trial_name']}: {total} tokens, {labeled} assistant tokens "
            f"({100 * labeled / total:.1f}%)")
    log("dry run OK: data path, rendering and label masking work")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-repo", default="")
    parser.add_argument("--data-revision", default="")
    parser.add_argument("--data-path", default="", help="local parquet override (dry run)")
    parser.add_argument("--rows", type=int, default=0, help="0 = config sft.train_rows")
    parser.add_argument("--epochs", type=int, default=0, help="0 = config training.epochs")
    parser.add_argument("--max-seconds", type=int, default=0, help="hard wall-clock cap")
    parser.add_argument("--out-repo", default="")
    parser.add_argument("--hard-cap", type=int, default=20000, help="skip rows over this")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="", help="run folder name; default unix timestamp")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.dry_run:
        dry_run(config, args)
        return 0

    import torch
    from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, PeftModel

    started = time.time()
    training = config["training"]
    sft = config["sft"]
    rows = args.rows or sft["train_rows"]
    epochs = args.epochs or training["epochs"]
    max_seconds = args.max_seconds or 3600
    out_repo = args.out_repo or config["hf"]["runs_repo"]
    run_id = args.run_id or str(int(started))

    log(f"loading tokenizer {config['model']['name']}@{config['model']['revision'][:8]}")
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["name"], revision=config["model"]["revision"])

    log(f"downloading train.parquet from {args.data_repo}@{args.data_revision[:8]}")
    parquet_path = fetch_data(config, args)
    records = load_rows(parquet_path, rows, args.seed)
    rendered, skipped = render_rows(tokenizer, records, render_kwargs(config), args.hard_cap)
    log(f"rendered {len(rendered)} rows ({skipped} skipped over {args.hard_cap} tokens)")
    if not rendered:
        log("ERROR: no renderable rows")
        return 1

    log("loading base model in 4bit NF4 (double quant, bf16 compute)")
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        # Proven in the old smoke with this model: keep the vision stack and
        # lm_head in bf16 instead of quantizing them.
        llm_int8_skip_modules=["model.vision_tower", "model.vision_adapter",
                               "model.vision_projection", "lm_head"],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        config["model"]["name"],
        revision=config["model"]["revision"],
        quantization_config=quant,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.activation_checkpointing_enable()
    model.config.use_cache = False

    lora = LoraConfig(
        r=training["lora_r"],
        lora_alpha=training["lora_alpha"],
        lora_dropout=training["lora_dropout"],
        target_modules=training["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    # Critical with gradient checkpointing and a frozen 4bit base: without
    # this, no gradient reaches the LoRA layers (the old script got it free
    # from the Trainer; a manual loop must call it explicitly).
    model.enable_input_require_grads()
    # The transformers 5 checkpoint wrapper only activates when the module is
    # in training mode; from_pretrained leaves the model in eval mode, which
    # silently disabled checkpointing and OOMed on the first long row.
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable parameters: {trainable:,}")
    log(f"VRAM after load: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    total_steps = len(rendered) * epochs
    warmup = max(1, int(total_steps * training["warmup_ratio"]))
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=training["learning_rate"],
    )

    def lr_at(step):
        if step < warmup:
            return training["learning_rate"] * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return training["learning_rate"] * 0.5 * (1 + torch.cos(torch.tensor(3.14159 * min(1.0, progress))).item())

    log(f"training: {len(rendered)} rows x {epochs} epochs = {total_steps} steps, "
        f"lr {training['learning_rate']}, wall cap {max_seconds}s")
    metrics_path = Path("metrics.jsonl")
    step = 0
    stop = False
    for epoch in range(epochs):
        if stop:
            break
        rng = random.Random(args.seed + epoch)
        order = list(range(len(rendered)))
        rng.shuffle(order)
        for index in order:
            if time.time() - started > max_seconds:
                log(f"wall cap {max_seconds}s reached at step {step}; saving adapter")
                stop = True
                break
            row = rendered[index]
            input_ids = torch.tensor([row["input_ids"]], device="cuda")
            labels = torch.tensor([row["labels"]], device="cuda")
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(input_ids=input_ids)
                row_loss = chunked_loss(outputs.logits, labels)
                loss = row_loss / training["gradient_accumulation_steps"]
            loss.backward()
            if (step + 1) % training["gradient_accumulation_steps"] == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            if step % training["logging_steps"] == 0:
                elapsed = time.time() - started
                record = {"step": step, "epoch": epoch, "loss": round(row_loss.item(), 4),
                          "lr": round(optimizer.param_groups[0]["lr"], 8),
                          "elapsed_s": round(elapsed, 1)}
                with open(metrics_path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                log(f"step {step}/{total_steps} loss {record['loss']} elapsed {elapsed:.0f}s "
                    f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
            step += 1

    log("saving adapter")
    model.save_pretrained("adapter")
    tokenizer.save_pretrained("adapter")

    log("reload check: fresh base + adapter, one forward pass")
    del model
    torch.cuda.empty_cache()
    base = AutoModelForImageTextToText.from_pretrained(
        config["model"]["name"],
        revision=config["model"]["revision"],
        quantization_config=quant,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    reloaded = PeftModel.from_pretrained(base, "adapter")
    row = rendered[0]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        reload_ids = torch.tensor([row["input_ids"]], device="cuda")
        reload_labels = torch.tensor([row["labels"]], device="cuda")
        reload_logits = reloaded(input_ids=reload_ids).logits
        reload_loss = chunked_loss(reload_logits, reload_labels)
    log(f"reload OK: forward loss {reload_loss.item():.4f}")

    summary = {
        "steps": step,
        "rows": len(rendered),
        "epochs": epochs,
        "elapsed_s": round(time.time() - started, 1),
        "reload_check": "passed",
        "final_loss": round(reload_loss.item(), 4),
        "run_id": run_id,
        "config_model": config["model"]["name"],
        "config_model_revision": config["model"]["revision"],
        "data_repo": args.data_repo,
        "data_revision": args.data_revision,
    }
    Path("run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"uploading adapter + metrics to {out_repo}")
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id=out_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(repo_id=out_repo, repo_type="model", folder_path="adapter",
                      path_in_repo=f"runs/{run_id}/adapter")
    api.upload_file(repo_id=out_repo, repo_type="model", path_or_fileobj=str(metrics_path),
                    path_in_repo=f"runs/{run_id}/metrics.jsonl")
    api.upload_file(repo_id=out_repo, repo_type="model", path_or_fileobj="run_summary.json",
                    path_in_repo=f"runs/{run_id}/run_summary.json")
    log(f"DONE in {time.time() - started:.0f}s; run folder runs/{run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
