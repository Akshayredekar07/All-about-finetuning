"""leak_check.py - Canary and leakage gate for terminal agent SFT data.

MUST pass before every training run and before publishing. Checks:
  1. Canary strings - Terminal-Bench task files carry strings requesting no training
  2. Task overlap - training task descriptions must not match eval task descriptions
     (exact match or word-set Jaccard >= 0.85)
  3. Duplicate detection - no duplicate trajectories within training data

Usage:
  python leak_check.py --train data/train.jsonl --val data/val.jsonl
  python leak_check.py --train data/train.jsonl --eval_tasks terminal_bench_tasks.json

Exit code 0 = pass, 1 = fail (leakage detected).
"""
import argparse
import json
import re
import sys
from pathlib import Path

# Terminal-Bench canary patterns - these strings indicate benchmark content
# that must never appear in training data.
CANARY_PATTERNS = [
    re.compile(r"canary", re.I),
    re.compile(r"do\s+not\s+train", re.I),
    re.compile(r"not\s+for\s+training", re.I),
    re.compile(r"terminal[-_]?bench", re.I),
    re.compile(r"tbench", re.I),
    re.compile(r"harbor[-_]?framework", re.I),
    re.compile(r"laude[-_]?institute", re.I),
]

# Jaccard threshold for task description overlap
JACCARD_THRESHOLD = 0.85


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_task_text(row):
    """Extract the task description (first user message) from a trajectory row."""
    for key in ("instruction", "description", "prompt"):
        if isinstance(row.get(key), str) and row[key].strip():
            return row[key]
    messages = row.get("messages", [])
    for m in messages:
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def word_set(text):
    """Convert text to a set of lowercase words for Jaccard comparison."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(set_a, set_b):
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def check_canary(rows, label):
    """Check for canary strings in any message content."""
    failures = []
    for i, row in enumerate(rows):
        messages = row.get("messages", [])
        for m in messages:
            content = m.get("content", "")
            for pattern in CANARY_PATTERNS:
                if pattern.search(content):
                    failures.append({
                        "row": i,
                        "task_id": row.get("task_id", "unknown"),
                        "pattern": pattern.pattern,
                        "content_preview": content[:100],
                    })
                    break
    if failures:
        print(f"FAIL [{label}]: {len(failures)} rows contain canary strings")
        for f in failures[:10]:
            print(f"  row {f['row']} ({f['task_id']}): matched {f['pattern']!r} in {f['content_preview']!r}")
    else:
        print(f"PASS [{label}]: no canary strings in {len(rows)} rows")
    return failures


def check_overlap(train_rows, eval_rows, label):
    """Check for task description overlap between train and eval sets."""
    failures = []
    eval_texts = [(extract_task_text(r), word_set(extract_task_text(r)), r.get("task_id", "?"))
                  for r in eval_rows]
    for i, train_row in enumerate(train_rows):
        train_text = extract_task_text(train_row)
        train_words = word_set(train_text)
        train_id = train_row.get("task_id", "unknown")
        for eval_text, eval_words, eval_id in eval_texts:
            # Exact match
            if train_text.strip().lower() == eval_text.strip().lower():
                failures.append({"type": "exact", "train_row": i, "train_id": train_id,
                                 "eval_id": eval_id, "text": train_text[:100]})
                continue
            # Jaccard similarity
            sim = jaccard(train_words, eval_words)
            if sim >= JACCARD_THRESHOLD:
                failures.append({"type": "jaccard", "train_row": i, "train_id": train_id,
                                 "eval_id": eval_id, "similarity": round(sim, 3),
                                 "text": train_text[:100]})
    if failures:
        print(f"FAIL [{label}]: {len(failures)} train/eval overlaps detected")
        for f in failures[:10]:
            print(f"  {f['type']}: train[{f['train_row']}]={f['train_id']} vs eval={f['eval_id']} "
                  f"({f.get('similarity', 'exact')}) : {f['text']!r}")
    else:
        print(f"PASS [{label}]: no train/eval overlap ({len(train_rows)} train vs {len(eval_rows)} eval)")
    return failures


def check_duplicates(rows, label):
    """Check for duplicate task_ids within a dataset."""
    seen = {}
    failures = []
    for i, row in enumerate(rows):
        tid = row.get("task_id", f"row_{i}")
        if tid in seen:
            failures.append({"task_id": tid, "first_row": seen[tid], "dup_row": i})
        else:
            seen[tid] = i
    if failures:
        print(f"FAIL [{label}]: {len(failures)} duplicate task_ids")
        for f in failures[:10]:
            print(f"  {f['task_id']}: rows {f['first_row']} and {f['dup_row']}")
    else:
        print(f"PASS [{label}]: no duplicates in {len(rows)} rows")
    return failures


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True, help="path to train.jsonl")
    ap.add_argument("--val", default=None, help="path to val.jsonl (checked for overlap with train)")
    ap.add_argument("--eval_tasks", required=True, help="path to eval task definitions JSON")
    args = ap.parse_args()

    all_failures = []

    train_rows = load_jsonl(args.train)
    if not train_rows:
        raise ValueError("Empty training data")
    print(f"Loaded {len(train_rows)} training rows from {args.train}")

    # 1. Canary check on training data
    all_failures.extend(check_canary(train_rows, "train_canary"))

    # 2. Duplicate check on training data
    all_failures.extend(check_duplicates(train_rows, "train_duplicates"))

    # 3. Overlap check: train vs val
    if args.val:
        val_rows = load_jsonl(args.val)
        if not val_rows:
            raise ValueError("Empty validation data")
        all_failures.extend(check_duplicates(val_rows, "val_duplicates"))
        print(f"Loaded {len(val_rows)} validation rows from {args.val}")
        all_failures.extend(check_canary(val_rows, "val_canary"))
        all_failures.extend(check_overlap(train_rows, val_rows, "train_vs_val"))

    # 4. Overlap check: train vs external eval tasks
    if args.eval_tasks:
        from runtime import load_eval
        eval_rows = load_eval(args.eval_tasks)
        print(f"Loaded {len(eval_rows)} eval tasks from {args.eval_tasks}")
        all_failures.extend(check_overlap(train_rows, eval_rows, "train_vs_eval"))
        if args.val:
            all_failures.extend(check_overlap(val_rows, eval_rows, "val_vs_eval"))

    print()
    if all_failures:
        print(f"LEAK CHECK FAILED: {len(all_failures)} total issues")
        sys.exit(1)
    else:
        print("LEAK CHECK PASSED: all gates clear")
        sys.exit(0)


if __name__ == "__main__":
    main()
