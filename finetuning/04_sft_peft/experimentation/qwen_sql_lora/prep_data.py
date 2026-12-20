"""prep_data.py - Spider text-to-SQL data prep for train_lora.py.

Source: xlangai/spider (parquet: db_id, question, sql). The parquet has NO schema
text, so CREATE TABLE statements are rebuilt from each database's sqlite_master.
You need the full Spider databases (including train DBs):
  download and unzip spider database.zip, then:  python prep_data.py --db_dir <spider>/database
(Sofficial mirror: taoyds/spider repo / test-suite-sql-eval; see SPIDER_DB_ZIP below.)

Outputs rows with keys: context (schema), question, answer (SQL), db_id (for execution eval).
  data/train.jsonl  - from the spider train split (use --train 1000 / 3000 / -1 for full; --val 200 by default)
  data/val.jsonl    - the official dev split (1034 rows) - this is the Spider dev test set

CPU only; needs `datasets` + a HF read token.

  python prep_data.py --db_dir ./spider/database                 # 1000 train + 200 dev (defaults)
  python prep_data.py --db_dir ./spider/database --train 1000     # learning-curve point
"""
import argparse
import json
import os
import random
import sqlite3
import zipfile
import urllib.request
from itertools import islice
from pathlib import Path

from datasets import load_dataset

SPIDER_DATASET = "xlangai/spider"
# official Spider databases zip (taoyds/spider). If this URL moves, download manually.
SPIDER_DB_ZIP = "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip"  # pinned re-host of the official Spider sqlite DBs


def ensure_databases(db_dir):
    def find_root():
        for file in sorted(Path(db_dir).rglob("*.sqlite")):
            if file.stem == file.parent.name:
                return str(file.parent.parent)
        return None

    existing = find_root()
    if existing:
        return existing
    os.makedirs(db_dir, exist_ok=True)
    zpath = os.path.join(db_dir, "database.zip")
    print("downloading Spider databases (one-time, ~100MB)...")
    urllib.request.urlretrieve(SPIDER_DB_ZIP, zpath)
    with zipfile.ZipFile(zpath) as z:
        root = Path(db_dir).resolve()
        for member in z.infolist():
            if not (root / member.filename).resolve().is_relative_to(root):
                raise ValueError(f"Archive entry outside database directory: {member.filename}")
        z.extractall(db_dir)
    resolved = find_root()
    if not resolved:
        raise FileNotFoundError(f"No nested Spider databases found in {db_dir}")
    return resolved


def schema_text(db_path):
    """Rebuild CREATE TABLE statements from sqlite_master for one database."""
    con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    rows = con.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    con.close()
    return "\n".join(r[0] + ";" for r in rows if r[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db_dir", default="spider_db")
    ap.add_argument("--train", type=int, default=1000, help="rows from train split; -1 = full (~7000)")
    ap.add_argument("--val", type=int, default=200, help="rows from the dev split (official Spider dev)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="data")
    args = ap.parse_args()

    db_dir = ensure_databases(args.db_dir)

    def to_row(r, split):
        db = r["db_id"]
        db_path = os.path.join(db_dir, db, f"{db}.sqlite")
        if not os.path.exists(db_path):
            db_path = os.path.join(db_dir, f"{db}.sqlite")
        return {"context": schema_text(db_path), "question": r["question"],
                "answer": r["query"], "db_id": db, "split": split}

    train = load_dataset(SPIDER_DATASET, split="train", streaming=True).shuffle(seed=args.seed, buffer_size=10000)
    train_rows = [to_row(r, "train") for r in (islice(train, args.train) if args.train > 0 else train)]

    dev = load_dataset(SPIDER_DATASET, split="validation")  # official dev set
    # Prefixes are grouped by database. Sample a repeatable subset instead;
    # preserve official ordering when evaluating the complete dev split.
    dev_rows = list(dev)
    if args.val > len(dev_rows):
        ap.error(f"--val {args.val} exceeds the {len(dev_rows)} available dev examples; use -1 for all")
    if 0 < args.val < len(dev_rows):
        dev_rows = random.Random(args.seed).sample(dev_rows, args.val)
    val_rows = [to_row(r, "dev") for r in dev_rows]

    os.makedirs(args.out_dir, exist_ok=True)
    for name, rows in [("train.jsonl", train_rows), ("val.jsonl", val_rows)]:
        path = os.path.join(args.out_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {path}: {len(rows)} rows")
    print("example:", json.dumps({k: v[:120] for k, v in train_rows[0].items()}, ensure_ascii=False))
    with open(os.path.join(args.out_dir, "data_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": SPIDER_DATASET, "db_dir": db_dir,
                   "train_rows": len(train_rows), "val_rows": len(val_rows), "seed": args.seed,
                   "val_selection": "seeded_sample" if 0 < args.val < len(dev) else "official_order",
                   "val_databases": len({r["db_id"] for r in val_rows})}, f, indent=2)


if __name__ == "__main__":
    main()
