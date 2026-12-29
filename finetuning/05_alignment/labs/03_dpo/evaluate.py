"""Score a model on a held-out split, or compare two scored runs."""

import argparse
import json
import gc
import time
from collections import Counter
from math import comb, sqrt

import common  # Apply CPU-only local policy before importing torch.
import torch
from tqdm import tqdm

from common import (
    MODEL, MODEL_REVISION, DATASET_REVISION, OUTPUT_DIR, SCORING_VERSION, classify, load_model, load_rows, read_jsonl,
    render_prompt, write_jsonl,
)

from preference_data import decode_generation


def generate_batch(model, tokenizer, prompts, max_new_tokens):
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    try:
        with torch.inference_mode():
            generated = model.generate(**encoded, do_sample=False, max_new_tokens=max_new_tokens,
                                       pad_token_id=tokenizer.pad_token_id)
        return generated[:, encoded["input_ids"].shape[1]:].tolist()
    finally:
        del encoded


def generated_batches(model, tokenizer, items, batch_size, max_new_tokens):
    """Retry an OOM at a smaller batch without dropping or duplicating rows."""
    start, current_size = 0, batch_size
    while start < len(items):
        batch = items[start:start + current_size]
        try:
            tokens = generate_batch(model, tokenizer, [prompt for _, prompt in batch], max_new_tokens)
        except torch.OutOfMemoryError:
            if current_size == 1:
                raise
            current_size = max(1, current_size // 2)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"OOM retry: evaluation batch size reduced to {current_size}", flush=True)
            continue
        if len(tokens) != len(batch):
            raise RuntimeError("generation batch lost rows")
        yield batch, tokens
        start += len(batch)


def run(args):
    if min(args.batch_size, args.limit, args.max_new_tokens) <= 0:
        raise ValueError("batch size, row limit and generation length must be positive")
    model, tokenizer = load_model(args.model, args.adapter)
    rows = load_rows(args.split, args.limit)
    if len(rows) != args.limit:
        raise ValueError(f"requested {args.limit} valid evaluation rows, got {len(rows)}")
    original_order = {row["id"]: index for index, row in enumerate(rows)}
    items = [(row, render_prompt(tokenizer, row["query"], row["tools"])) for row in rows]
    # Bucket similar prompt lengths to reduce left-padding work. Saved IDs retain
    # source order, and both models use the same selection and ordering rule.
    items.sort(key=lambda item: len(tokenizer(item[1], add_special_tokens=False).input_ids))
    results, counts, defaults_counts, total_tokens = [], Counter(), Counter(), 0
    actual_batch_sizes = Counter()
    started = time.perf_counter()
    with tqdm(total=len(rows), desc=args.name) as progress:
        for batch, token_lists in generated_batches(model, tokenizer, items, args.batch_size, args.max_new_tokens):
            actual_batch_sizes[len(batch)] += 1
            for (row, _), token_ids in zip(batch, token_lists):
                sample = decode_generation(tokenizer, token_ids, model.generation_config.eos_token_id)
                total_tokens += len(sample["generated_token_ids"])
                text = sample["text"]
                label = classify(text, row["gold"], row["tools"]) if sample["finished"] else "truncated"
                defaults_label = classify(text, row["gold"], row["tools"], policy="defaults") if sample["finished"] else "truncated"
                counts[label] += 1
                defaults_counts[defaults_label] += 1
                results.append({"id": row["id"], "label": label, "defaults_label": defaults_label,
                                "output": text, "finished": sample["finished"],
                                "raw_completion": sample["raw_completion"],
                                "scoring_version": SCORING_VERSION, "comparison_policy": "exact",
                                "source_revision": DATASET_REVISION})
            progress.update(len(batch))
    elapsed = time.perf_counter() - started
    results.sort(key=lambda row: original_order[row["id"]])

    write_jsonl(OUTPUT_DIR / "eval" / f"{args.name}_{args.split}.jsonl", results)
    total = len(results)
    parsed = counts["correct"] + counts["wrong_arguments"] + counts["wrong_function_or_count"]
    print(f"rows: {total}")
    print(f"scoring version: {SCORING_VERSION}")
    print(f"default-equivalence accuracy: {defaults_counts['correct'] / total:.2%}")
    print(f"exact accuracy: {counts['correct'] / total:.2%}")
    print(f"parse rate: {parsed / total:.2%}")
    print(f"function accuracy: {(counts['correct'] + counts['wrong_arguments']) / total:.2%}")
    print(f"mean output tokens: {total_tokens / total:.1f}")
    print(f"labels: {dict(counts)}")
    print(f"generation seconds: {elapsed:.1f}; requested batch size: {args.batch_size}; batches: {dict(actual_batch_sizes)}")
    summary = {"scoring_version": SCORING_VERSION, "comparison_policy": "exact",
               "exact_accuracy": counts["correct"] / total,
               "defaults_accuracy": defaults_counts["correct"] / total,
               "rows": total, "labels": dict(counts), "defaults_labels": dict(defaults_counts),
               "dataset_revision": DATASET_REVISION, "model": args.model,
               "model_revision": MODEL_REVISION if args.model == MODEL else None,
               "generation_eos_ids": model.generation_config.eos_token_id,
               "requested_batch_size": args.batch_size, "actual_batch_sizes": dict(actual_batch_sizes),
               "padding_side": tokenizer.padding_side, "batch_order": "prompt_length",
               "generation_seconds": elapsed, "rows_per_second": total / elapsed,
               "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None}
    (OUTPUT_DIR / "eval" / f"{args.name}_{args.split}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def compare(args):
    old_rows, new_rows = read_jsonl(args.old), read_jsonl(args.new)
    for rows in (old_rows, new_rows):
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise SystemExit("evaluation files must have nonempty, unique IDs")
    contract = lambda rows: {(r.get("scoring_version"), r.get("comparison_policy"), r.get("source_revision")) for r in rows}
    if len(contract(old_rows)) != 1 or contract(old_rows) != contract(new_rows):
        raise SystemExit("cannot compare different scoring versions, policies, or source revisions")
    old = {row["id"]: row["label"] == "correct" for row in old_rows}
    new = {row["id"]: row["label"] == "correct" for row in new_rows}
    if old.keys() != new.keys():
        raise SystemExit("the two files cover different rows")

    total = len(old)
    gained = sum(new[key] and not old[key] for key in old)
    lost = sum(old[key] and not new[key] for key in old)
    changed = gained + lost
    # McNemar exact test on the rows where the two models disagree
    tail = sum(comb(changed, k) for k in range(min(gained, lost) + 1)) / 2 ** changed
    diff = (gained - lost) / total
    half = 1.96 * sqrt(max(changed - (gained - lost) ** 2 / total, 0)) / total

    print("─" * 40)
    print(f"gained: {gained} lost: {lost}")
    print(f"accuracy change: {diff:+.2%}")
    if changed:
        print(f"approximate 95% interval: {diff - half:+.2%} to {diff + half:+.2%}")
    else:
        print("95% interval: not estimated; no discordant answers (does not establish equivalence)")
    print(f"p-value: {min(1.0, 2 * tail):.4f}")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)

    scoring = commands.add_parser("run")
    scoring.add_argument("--name", required=True)
    scoring.add_argument("--model", default=MODEL)
    scoring.add_argument("--adapter")
    scoring.add_argument("--split", default="validation", choices=["validation", "test"])
    scoring.add_argument("--limit", type=int, default=500)
    scoring.add_argument("--batch-size", type=int, default=4)
    scoring.add_argument("--max-new-tokens", type=int, default=256)
    scoring.set_defaults(handler=run)

    comparing = commands.add_parser("compare")
    comparing.add_argument("old")
    comparing.add_argument("new")
    comparing.set_defaults(handler=compare)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
