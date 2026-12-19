"""prep_data.py - build data/train.jsonl and data/val.jsonl for train_lora.py.

Source: b-mc2/sql-create-context (Hub dataset, columns already match the
required keys: context = CREATE TABLE schema, question, answer = SQL).
Alternative if you prefer more rows/domains: gretelai/synthetic_text_to_sql
(map its sql_context -> context, question -> question, sql -> answer).

CPU only; needs `datasets` + a HF read token. Run on the HF platform or locally:

  python prep_data.py                      # 1000 train / 200 val
  python prep_data.py --train 2000 --val 200
  python prep_data.py --dataset gretelai/synthetic_text_to_sql --train 8000 --val 500
"""
import argparse
import json
import os
import random

from datasets import load_dataset

DEFAULT_DATASET = "b-mc2/sql-create-context"
# column mapping per dataset: (context, question, answer)
COLUMNS = {
    DEFAULT_DATASET: ("context", "question", "answer"),
    "gretelai/synthetic_text_to_sql": ("sql_context", "question", "sql"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--train", type=int, default=1000)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()

    # 1. no silent fallback for unknown datasets
    if args.dataset not in COLUMNS:
        raise SystemExit(
            f"no column mapping registered for {args.dataset!r}; "
            f"known: {sorted(COLUMNS)} - add one to COLUMNS"
        )
    ctx_col, q_col, a_col = COLUMNS[args.dataset]

    # streaming=True: never downloads/loads the whole dataset, only the rows we take
    ds = load_dataset(args.dataset, split="train", streaming=True)
    buffer = (args.train + args.val) * 4   # extra headroom for filtering + dedup
    ds = ds.shuffle(seed=args.seed, buffer_size=buffer)
    rows, seen = [], set()
    for r in ds:
        # 2. validate types and strip; drop whitespace-only or non-string fields
        vals = [r.get(c) for c in (ctx_col, q_col, a_col)]
        if not all(isinstance(v, str) for v in vals):
            continue
        ctx, q, a = (v.strip() for v in vals)
        if not (ctx and q and a):
            continue
        # 5. drop exact duplicates
        key = (ctx, q, a)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"context": ctx, "question": q, "answer": a})
        if len(rows) >= buffer:
            break

    # 3. verify enough examples exist before splitting
    if len(rows) < args.train + args.val:
        raise SystemExit(
            f"only {len(rows)} usable rows after filtering/dedup, "
            f"need {args.train + args.val} (train+val); lower --train/--val or pick another dataset"
        )

    # 6. group split by schema so the same CREATE TABLE never leaks across train/val
    groups = {}
    for r in rows:
        groups.setdefault(r["context"], []).append(r)
    keys = list(groups)
    random.Random(args.seed).shuffle(keys)
    val_rows, train_rows = [], []
    for k in keys:
        if len(val_rows) < args.val:
            take = groups[k][: max(0, args.val - len(val_rows))]
            val_rows += take
            train_rows += groups[k][len(take):]
        else:
            train_rows += groups[k]
    train_rows = train_rows[: args.train]

    os.makedirs(args.out_dir, exist_ok=True)
    for name, data in [("train.jsonl", train_rows), ("val.jsonl", val_rows)]:
        path = os.path.join(args.out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {path}: {len(data)} rows")

    print("example:", json.dumps(train_rows[0], ensure_ascii=False)[:300])


if __name__ == "__main__":
    main()


# DRY RUN of THIS script (CPU only; streams from the Hub, never loads the full dataset)
#
#   python prep_data.py                       # default: 1000 train / 200 val
#   python prep_data.py --train 2000 --val 200
#
# console output:
#   wrote data/train.jsonl: 1000 rows
#   wrote data/val.jsonl: 200 rows
#   example: {"context": "CREATE TABLE ...", "question": "...", "answer": "SELECT ..."}
#
# files created (tree):
#   qwen_sql_lora/
#   └── data/
#       ├── train.jsonl   1000 rows, one JSON per line
#       └── val.jsonl      200 rows, held out for sql_metrics.py
#
# row format (keys required by train_lora.py):
#   {"context": "CREATE TABLE singer (name TEXT, ...); ...",
#    "question": "How many singers are there?",
#    "answer":   "SELECT COUNT(*) FROM singer"}
#
# how it reads data: load_dataset(..., streaming=True) + shuffle(buffer_size=2400),
# stops after 2400 rows - the full Hub dataset is never downloaded.

