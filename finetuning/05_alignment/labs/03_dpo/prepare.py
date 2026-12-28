"""Sample answers from the model, score them and build preference pairs."""

import argparse
import json
import random
from collections import Counter

import common  # Apply CPU-only local policy before importing torch.
import torch
from tqdm import tqdm

from common import (
    DATA_DIR, MODEL, SEED, classify, keys_of, load_model, load_rows,
    parse_calls, render_prompt, write_jsonl,
)


# ── 1. Pair construction ──
def render_call(call):
    lines = [f"<function={call['name']}>"]
    for name, value in call["arguments"].items():
        is_nested = isinstance(value, (list, dict))
        text = json.dumps(value, ensure_ascii=False) if is_nested else str(value)
        lines.append(f"<parameter={name}>\n{text}\n</parameter>")
    return "<tool_call>\n" + "\n".join(lines) + "\n</function>\n</tool_call>"


def looks_acceptable(text, gold, tools):
    # Flags answers that only add words to the gold value, for manual review
    calls = parse_calls(text, tools)
    if len(calls) != 1 or len(gold) != 1 or calls[0]["name"] != gold[0]["name"]:
        return False
    got, want = calls[0]["arguments"], gold[0]["arguments"]
    if got.keys() != want.keys():
        return False
    return all(
        set(str(want[key]).casefold().split()) <= set(str(got[key]).casefold().split())
        for key in want
    )


def pairs_for(row, prompt, samples, end, per_prompt):
    tools, gold = row["tools"], row["gold"]
    labelled = [(text, classify(text, gold, tools)) for text in samples]
    chosen = next(
        (text for text, label in labelled if label == "correct"),
        "\n".join(render_call(call) for call in gold),
    )
    pairs, review, seen = [], [], set()
    for text, label in labelled:
        if label == "correct":
            continue
        key = tuple(keys_of(parse_calls(text, tools))) or (label,)
        if key in seen:
            continue
        seen.add(key)
        item = {
            "id": row["id"], "prompt": prompt, "chosen": chosen + end,
            "rejected": text + end, "type": label,
        }
        if label == "wrong_arguments" and looks_acceptable(text, gold, tools):
            review.append(item)
        elif len(pairs) < per_prompt:
            pairs.append(item)
    return pairs, review


# ── 2. Sampling ──
def build_split(model, tokenizer, split, args):
    pairs, review = [], []
    rows = load_rows(split, args.train_prompts if split == "train" else args.val_prompts)
    for row in tqdm(rows, desc=split):
        if not row["gold"]:
            continue
        prompt = render_prompt(tokenizer, row["query"], row["tools"])
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded, do_sample=True, temperature=0.8, top_p=0.95,
                num_return_sequences=args.samples, max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[:, encoded["input_ids"].shape[1]:]
        # Unfinished answers are dropped so they do not become false negatives
        finished = [(ids == tokenizer.eos_token_id).any().item() for ids in new_tokens]
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        samples = [text for text, done in zip(texts, finished) if done]
        kept, held = pairs_for(row, prompt, samples, tokenizer.eos_token, args.per_prompt)
        pairs += kept
        review += held
    return pairs, review


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--train-prompts", type=int, default=1000)
    parser.add_argument("--val-prompts", type=int, default=200)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--per-prompt", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    random.seed(SEED)
    model, tokenizer = load_model(args.model)

    for split in ("train", "validation"):
        pairs, review = build_split(model, tokenizer, split, args)
        write_jsonl(DATA_DIR / f"pairs_{split}.jsonl", pairs)
        write_jsonl(DATA_DIR / f"review_{split}.jsonl", review)
        print(f"{split} pairs: {len(pairs)} review: {len(review)}")
        for name, count in Counter(pair["type"] for pair in pairs).most_common():
            print(f"  {name}: {count} ({count / len(pairs):.1%})")
        if split == "train":
            audit = random.sample(pairs, min(200, len(pairs)))
            write_jsonl(DATA_DIR / "audit.jsonl", [{**pair, "verdict": ""} for pair in audit])


if __name__ == "__main__":
    main()
