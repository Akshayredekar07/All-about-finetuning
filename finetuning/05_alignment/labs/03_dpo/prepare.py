"""Sample answers from the model, score them and build preference pairs."""

import argparse
import json
import random
from collections import Counter

import common  # Apply CPU-only local policy before importing torch.
import torch
from tqdm import tqdm

from common import (
    DATA_DIR, MODEL, MODEL_REVISION, DATASET_REVISION, SEED,
    load_model, load_rows, render_prompt, write_jsonl,
)


from preference_data import decode_generation, pairs_for
from tool_calls import render_call  # Public compatibility for lab examples.


# ── 2. Sampling ──
def build_split(model, tokenizer, split, args):
    pairs, review, raw_records = [], [], []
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
        stop_ids = model.generation_config.eos_token_id
        stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
        samples = []
        raw_file = f"generations_{split}.jsonl"
        for index, token_ids in enumerate(new_tokens.tolist()):
            sample = decode_generation(tokenizer, token_ids, stop_ids)
            sample["raw_file"] = raw_file
            samples.append(sample)
            raw_records.append({**sample, "id": row["id"], "sample_index": index,
                                "model": args.model,
                                "model_revision": MODEL_REVISION if args.model == MODEL else None,
                                "dataset_revision": DATASET_REVISION})
        kept, held = pairs_for(row, prompt, samples, tokenizer.eos_token, args.per_prompt)
        pairs += kept
        review += held
    write_jsonl(DATA_DIR / f"generations_{split}.jsonl", raw_records)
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
