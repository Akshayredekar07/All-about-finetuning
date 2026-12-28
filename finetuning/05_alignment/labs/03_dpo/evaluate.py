"""Score a model on a held-out split, or compare two scored runs."""

import argparse
from collections import Counter
from math import comb, sqrt

import common  # Apply CPU-only local policy before importing torch.
import torch
from tqdm import tqdm

from common import (
    MODEL, OUTPUT_DIR, classify, load_model, load_rows, read_jsonl,
    render_prompt, write_jsonl,
)


def run(args):
    model, tokenizer = load_model(args.model, args.adapter)
    rows = load_rows(args.split, args.limit)
    results, counts, total_tokens = [], Counter(), 0

    for start in tqdm(range(0, len(rows), args.batch_size)):
        batch = rows[start:start + args.batch_size]
        prompts = [render_prompt(tokenizer, row["query"], row["tools"]) for row in batch]
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded, do_sample=False, max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[:, encoded["input_ids"].shape[1]:]
        total_tokens += (new_tokens != tokenizer.pad_token_id).sum().item()
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for row, text in zip(batch, texts):
            label = classify(text, row["gold"], row["tools"])
            counts[label] += 1
            results.append({"id": row["id"], "label": label, "output": text})

    write_jsonl(OUTPUT_DIR / "eval" / f"{args.name}_{args.split}.jsonl", results)
    total = len(results)
    parsed = counts["correct"] + counts["wrong_arguments"] + counts["wrong_function_or_count"]
    print(f"rows: {total}")
    print(f"exact accuracy: {counts['correct'] / total:.2%}")
    print(f"parse rate: {parsed / total:.2%}")
    print(f"function accuracy: {(counts['correct'] + counts['wrong_arguments']) / total:.2%}")
    print(f"mean output tokens: {total_tokens / total:.1f}")
    print(f"labels: {dict(counts)}")


def compare(args):
    old = {row["id"]: row["label"] == "correct" for row in read_jsonl(args.old)}
    new = {row["id"]: row["label"] == "correct" for row in read_jsonl(args.new)}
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
    print(f"95% interval: {diff - half:+.2%} to {diff + half:+.2%}")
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
