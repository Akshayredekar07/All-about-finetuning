"""eval_baseline.py - rigorous Spider-dev evaluation: zero-shot, 3-shot, and SFT adapter.

Runs on the HF cloud GPU. For each mode it generates SQL for data/val.jsonl (Spider dev),
then reports:
  - valid-SQL rate and SQL-cleaner acceptance rate
  - execution accuracy on the real sqlite DBs (result-set equality, Spider-style)
  - Wilson 95% CI per metric, and paired McNemar test (SFT vs 3-shot)

Headline number should also be reproduced with the official scorer:
  git clone https://github.com/taoyds/test-suite-sql-eval && python evaluation.py ...

  python eval_baseline.py --mode zeroshot
  python eval_baseline.py --mode 3shot
  python eval_baseline.py --mode sft --adapter outputs/qwen3-0.6b-sql-lora/adapter
  python eval_baseline.py --all --adapter outputs/qwen3-0.6b-sql-lora/adapter
"""
import argparse
import json
import math
import os
import re
import sqlite3
import gc
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
INSTR = "Return only the SQL query."


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def user_msg(r):
    return f"Schema:\n{r['context']}\n\nQuestion: {r['question']}\n\n{INSTR}"


def few_shot_msg(train_rows, r, k):
    shots = train_rows[:k]
    parts = []
    for s in shots:
        parts.append(f"Schema:\n{s['context']}\n\nQuestion: {s['question']}\n\nSQL: {s['answer']}")
    parts.append(user_msg(r))
    return "\n\n".join(parts)


def clean_sql(text):
    """format-clean: strip fences/prefixes; return SQL or None if unparseable-ish."""
    text = text.strip()
    text = re.sub(r"^```(sql)?", "", text).replace("```", "").strip()
    text = re.sub(r"^SQL:\s*", "", text, flags=re.I).strip()
    if not text.lower().startswith(("select", "with", "pragma")):
        return None
    return text.rstrip(";") + ";"


def is_valid_sql(db_path, sql):
    con = None
    try:
        con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=1.0)
        con.execute("EXPLAIN " + sql)
        return True
    except Exception:
        return False
    finally:
        if con is not None:
            con.close()


def exec_match(db_path, gold, pred, timeout=5.0, max_rows=10000, errors=None):
    def run(q):
        deadline = time.monotonic() + timeout
        con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True,
                              timeout=min(timeout, 1.0))
        try:
            con.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            cur = con.execute(q)
            rows = set()
            for count, row in enumerate(cur, 1):
                if time.monotonic() >= deadline:
                    raise TimeoutError("SQL query time limit exceeded")
                if count > max_rows:
                    raise RuntimeError(f"SQL result exceeds {max_rows} rows")
                rows.add(repr(row))
            return rows  # Quick unordered comparison, not the official Spider scorer.
        finally:
            con.close()
    phase = "gold"
    try:
        expected = run(gold)
        phase = "prediction"
        return expected == run(pred)
    except Exception as exc:
        if errors is not None:
            errors.append(f"{phase}: {type(exc).__name__}: {exc}")
        return False


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def mcnemar_exact(b, c):
    """paired McNemar, exact binomial two-sided p. b = baseline wrong & sft right, c = opposite."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zeroshot", "3shot", "sft"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--skip_3shot", action="store_true", help="Exclude the 3-shot baseline")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--db_dir", default="spider_db/database")
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--shots", type=int, default=3)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--sql_timeout", type=float, default=5.0)
    ap.add_argument("--max_result_rows", type=int, default=10000)
    args = ap.parse_args()
    if args.sql_timeout <= 0 or args.max_result_rows <= 0:
        ap.error("SQL timeout and result row limit must be positive")
    if not args.all and args.mode is None:
        ap.error("pass --mode or --all")
    if (args.all or args.mode == "sft") and not args.adapter:
        ap.error("SFT evaluation requires --adapter")

    modes = ["zeroshot", "3shot", "sft"] if args.all else [args.mode]
    if args.skip_3shot:
        modes = [mode for mode in modes if mode != "3shot"]
    if not modes:
        ap.error("--skip_3shot excludes the only requested evaluation mode")
    val = load_jsonl(os.path.join(args.data_dir, "val.jsonl"))
    train = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    if args.limit > 0:
        val = val[: args.limit]
    if not val:
        ap.error("validation data is empty")
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    results = {}
    for mode in modes:
        print(f"[{mode}] Loading model; {len(val)} questions to evaluate", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, device_map="auto", dtype=torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
        if mode == "sft":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        print(f"[{mode}] Model device: {model.device}; device map: {getattr(model, 'hf_device_map', None)}", flush=True)

        correct, valid, clean = [], [], []
        preds = []
        progress_path = os.path.join(args.out_dir, f"preds_{mode}.jsonl")
        # Truncate a prior local attempt; append and flush every completed question.
        open(progress_path, "w", encoding="utf-8").close()
        n_sql_errors = 0
        for index, r in enumerate(val, 1):
            started = time.monotonic()
            print(f"[{mode}] {index}/{len(val)} db={r['db_id']} generating SQL...", flush=True)
            msg = few_shot_msg(train, r, args.shots) if mode == "3shot" else user_msg(r)
            text = tok.apply_chat_template([{"role": "user", "content": msg}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=256, do_sample=False)
            gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            sql = clean_sql(gen)
            clean.append(sql is not None)
            print(f"[{mode}] {index}/{len(val)} generated in {time.monotonic()-started:.1f}s; checking SQL...", flush=True)
            db_path = os.path.join(args.db_dir, r["db_id"], f"{r['db_id']}.sqlite")
            ok_valid = sql is not None and is_valid_sql(db_path, sql)
            valid.append(ok_valid)
            errors = []
            ok_exec = ok_valid and exec_match(db_path, r["answer"], sql,
                timeout=args.sql_timeout, max_rows=args.max_result_rows, errors=errors)
            n_sql_errors += bool(errors)
            correct.append(ok_exec)
            preds.append({"db_id": r["db_id"], "question": r["question"], "gold": r["answer"],
                          "pred": sql or gen, "exec_ok": ok_exec, "sql_errors": errors})
            with open(progress_path, "a", encoding="utf-8") as progress:
                progress.write(json.dumps(preds[-1], ensure_ascii=False) + "\n")
            print(f"[{mode}] {index}/{len(val)} valid={ok_valid} correct={ok_exec} "
                  f"elapsed={time.monotonic()-started:.1f}s running_correct={sum(correct)}/{index}"
                  + (f" SQL_ERROR={errors}" if errors else ""), flush=True)

        n = len(val)
        res = {
            "n": n,
            "valid_sql": sum(valid), "format_clean": sum(clean), "exec_acc": sum(correct),
            "wilson_exec": wilson(sum(correct), n),
            "sql_execution_errors": n_sql_errors,
            "sql_timeout_seconds": args.sql_timeout,
            "max_result_rows": args.max_result_rows,
        }
        results[mode] = res
        with open(os.path.join(args.out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[{mode}] n={n} valid={res['valid_sql']}/{n} clean={res['format_clean']}/{n} "
              f"exec_acc={res['exec_acc']}/{n} = {res['exec_acc']/n:.3f} CI={tuple(round(x,3) for x in res['wilson_exec'])}")

        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, f"preds_{mode}.jsonl"), "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        del model, out, ids
        gc.collect()
        torch.cuda.empty_cache()

    for baseline in ("zeroshot", "3shot"):
        if "sft" not in results or baseline not in results:
            continue
        sft = [json.loads(l) for l in open(os.path.join(args.out_dir, "preds_sft.jsonl"), encoding="utf-8")]
        base = [json.loads(l) for l in open(os.path.join(args.out_dir, f"preds_{baseline}.jsonl"), encoding="utf-8")]
        b = sum(1 for s, b_ in zip(sft, base) if (not b_["exec_ok"]) and s["exec_ok"])
        c = sum(1 for s, b_ in zip(sft, base) if (not s["exec_ok"]) and b_["exec_ok"])
        p = mcnemar_exact(b, c)
        results[f"mcnemar_sft_vs_{baseline}"] = {"b": b, "c": c, "p": p}
        print(f"McNemar SFT vs {baseline}: b={b} c={c} p={p:.4f}", flush=True)

    with open(os.path.join(args.out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    main()
