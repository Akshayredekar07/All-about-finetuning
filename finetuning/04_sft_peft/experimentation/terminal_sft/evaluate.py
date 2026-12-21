"""Teacher-forced loss evaluation for base vs SFT on the same eval rows.

Runs inside an HF Job on GPU (launch.py submits it). Downloads the sampled
eval parquet from the private data repo at a pinned revision, renders rows
with the pinned tokenizer (identical kwargs to training), and computes the
per-row mean loss over assistant tokens only, with no gradient.

Modes:
  base  evaluate the base model only
  sft   evaluate base + adapter (needs --adapter-repo and --adapter-path)
  both  evaluate base, then attach the adapter to the SAME loaded model and
        evaluate again; one model load, paired per-row losses by trial_name

Local dry run (no GPU, no model download):
  python evaluate.py --config config.yaml --dry-run
"""

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")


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


def load_rows(parquet_path, rows, seed):
    import pyarrow.parquet as pq
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    rng = random.Random(seed)
    rng.shuffle(records)
    return records[:rows]


def render_rows(tokenizer, records, kwargs, hard_cap):
    rendered = []
    skipped = 0
    for record in records:
        out = tokenizer.apply_chat_template(
            record["messages"],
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
            raise ValueError(f"bad assistant mask on row {record.get('trial_name')}")
        labels = [token if keep else -100 for token, keep in zip(input_ids, mask)]
        rendered.append({"input_ids": input_ids, "labels": labels,
                         "trial_name": record.get("trial_name", "")})
    return rendered, skipped


def dry_run(config, args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["name"], revision=config["model"]["revision"])
    records = load_rows(args.data_path or "data/sft/eval.parquet", args.rows, args.seed)
    rendered, skipped = render_rows(tokenizer, records, render_kwargs(config), args.hard_cap)
    log(f"dry run: {len(records)} rows loaded, {len(rendered)} rendered, {skipped} over cap")
    for row in rendered[:2]:
        total = len(row["input_ids"])
        labeled = sum(1 for value in row["labels"] if value != -100)
        log(f"row {row['trial_name']}: {total} tokens, {labeled} assistant tokens")
    log("dry run OK: eval data path and rendering work")


def run_eval(model, rendered, max_seconds, started, label):
    import torch
    losses = []
    path = Path(f"eval_losses_{label}.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        for index, row in enumerate(rendered):
            if time.time() - started > max_seconds:
                log(f"{label}: wall cap reached after {index} rows")
                break
            input_ids = torch.tensor([row["input_ids"]], device="cuda")
            labels = torch.tensor([row["labels"]], device="cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, labels=labels)
            record = {"trial_name": row["trial_name"], "loss": round(out.loss.item(), 6),
                      "tokens": len(row["input_ids"])}
            handle.write(json.dumps(record) + "\n")
            losses.append(record)
            if index % 25 == 0:
                log(f"{label}: row {index}/{len(rendered)} loss {record['loss']:.4f} "
                    f"elapsed {time.time() - started:.0f}s")
    return losses, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-repo", default="")
    parser.add_argument("--data-revision", default="")
    parser.add_argument("--data-path", default="", help="local parquet override (dry run)")
    parser.add_argument("--rows", type=int, default=0, help="0 = config sft.eval_rows")
    parser.add_argument("--mode", choices=["base", "sft", "both"], required=True)
    parser.add_argument("--adapter-repo", default="")
    parser.add_argument("--adapter-path", default="", help="adapter folder inside adapter-repo")
    parser.add_argument("--adapter-revision", default="")
    parser.add_argument("--out-repo", default="")
    parser.add_argument("--max-seconds", type=int, default=0)
    parser.add_argument("--hard-cap", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="", help="run folder name; default mode-timestamp")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.dry_run:
        dry_run(config, args)
        return 0

    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
    from peft import PeftModel

    started = time.time()
    sft = config["sft"]
    rows = args.rows or sft["eval_rows"]
    max_seconds = args.max_seconds or 3600
    out_repo = args.out_repo or config["hf"]["runs_repo"]
    run_id = args.run_id or f"{args.mode}-{int(started)}"

    log(f"loading tokenizer {config['model']['name']}@{config['model']['revision'][:8]}")
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["name"], revision=config["model"]["revision"])

    log(f"downloading eval.parquet from {args.data_repo}@{args.data_revision[:8]}")
    parquet_path = hf_hub_download(
        repo_id=args.data_repo, repo_type="dataset",
        filename="eval.parquet", revision=args.data_revision)
    records = load_rows(parquet_path, rows, args.seed)
    rendered, skipped = render_rows(tokenizer, records, render_kwargs(config), args.hard_cap)
    log(f"rendered {len(rendered)} rows ({skipped} skipped over {args.hard_cap} tokens)")
    if not rendered:
        log("ERROR: no renderable rows")
        return 1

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
    log(f"loading base model in 4bit, mode={args.mode}")
    model = AutoModelForImageTextToText.from_pretrained(
        config["model"]["name"],
        revision=config["model"]["revision"],
        quantization_config=quant,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    adapter_dir = None
    if args.mode in ("sft", "both"):
        if not args.adapter_repo or not args.adapter_path:
            log("ERROR: sft/both mode needs --adapter-repo and --adapter-path")
            return 1
        log(f"downloading adapter from {args.adapter_repo} {args.adapter_path}")
        api = HfApi()
        revision = args.adapter_revision or None
        for item in api.list_repo_files(args.adapter_repo, repo_type="model", revision=revision):
            if item.startswith(args.adapter_path + "/"):
                local = hf_hub_download(repo_id=args.adapter_repo, repo_type="model",
                                        filename=item, revision=revision)
                adapter_dir = str(Path(local).parent)

    results = {}
    if args.mode in ("base", "both"):
        log(f"evaluating base on {len(rendered)} rows, wall cap {max_seconds}s")
        losses, path = run_eval(model, rendered, max_seconds, started, "base")
        results["base"] = (losses, path)
    if args.mode in ("sft", "both"):
        log("attaching adapter to the loaded model")
        model = PeftModel.from_pretrained(model, adapter_dir)
        log(f"evaluating sft on {len(rendered)} rows")
        losses, path = run_eval(model, rendered, max_seconds, started, "sft")
        results["sft"] = (losses, path)

    summary = {"mode": args.mode, "rows": len(rendered), "elapsed_s": round(time.time() - started, 1),
               "data_repo": args.data_repo, "data_revision": args.data_revision,
               "seed": args.seed, "adapter_path": args.adapter_path or None}
    for label, (losses, _path) in results.items():
        values = [record["loss"] for record in losses]
        summary[f"{label}_rows"] = len(values)
        summary[f"{label}_mean_loss"] = round(statistics.fmean(values), 6) if values else None
        summary[f"{label}_median_loss"] = round(statistics.median(values), 6) if values else None
    Path("eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"summary: {json.dumps(summary)}")

    log(f"uploading results to {out_repo} under eval/{run_id}")
    api = HfApi()
    api.create_repo(repo_id=out_repo, repo_type="model", private=True, exist_ok=True)
    for label, (_losses, path) in results.items():
        api.upload_file(repo_id=out_repo, repo_type="model", path_or_fileobj=str(path),
                        path_in_repo=f"eval/{run_id}/eval_losses_{label}.jsonl")
    api.upload_file(repo_id=out_repo, repo_type="model", path_or_fileobj="eval_summary.json",
                    path_in_repo=f"eval/{run_id}/eval_summary.json")
    log(f"DONE in {time.time() - started:.0f}s; results at eval/{run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
