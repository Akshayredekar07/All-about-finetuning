"""sql_metrics.py - stdlib-only metrics for text-to-SQL eval (no GPU needed).

Metrics: format_clean, valid_sql, normalized_exact_match, execution_match.
"""
import re
import sqlite3
import random
from collections import Counter

_NUMERIC_HINTS = ("INT", "REAL", "NUM", "FLOA", "DOUB", "DEC")


def strip_think(s: str) -> str:
    return re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()


def strip_fences(s: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.*?)```", s, flags=re.S | re.I)
    return m.group(1).strip() if m else s.strip()


def normalize_sql(s: str) -> str:
    s = strip_fences(strip_think(s))
    s = s.strip().rstrip(";").strip()
    s = re.sub(r"\s+", " ", s)
    return s.lower()


def _connect(context: str):
    conn = sqlite3.connect(":memory:")
    conn.executescript(context)
    return conn


def valid_sql(context: str, sql: str) -> bool:
    """True if sql parses AND resolves tables/columns against the schema."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        return False
    try:
        conn = _connect(context)
        conn.execute("EXPLAIN " + sql)
        conn.close()
        return True
    except Exception:
        return False


def format_clean(raw: str, context: str) -> bool:
    """Model returned ONLY one SQL statement: no fences, no think block, no prose."""
    if "```" in raw or "<think>" in raw or "</think>" in raw:
        return False
    return valid_sql(context, raw)


def normalized_exact_match(pred: str, gold: str) -> bool:
    return normalize_sql(pred) == normalize_sql(gold)


def _literals(sql: str):
    strs = re.findall(r"'([^']*)'", sql)
    nums = [float(x) if "." in x else int(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", sql)]
    return strs, nums


def _populate(conn, gold_sql: str, seed: int = 0, n_rows: int = 30):
    rng = random.Random(seed)
    strs, nums = _literals(gold_sql)
    text_pool = strs + [f"v{i}" for i in range(8)]
    num_pool = nums + list(range(0, 60))
    tables = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    for t in tables:
        cols = conn.execute(f'PRAGMA table_info("{t}")').fetchall()
        for _ in range(n_rows):
            row = []
            for c in cols:
                is_num = any(h in (c[2] or "").upper() for h in _NUMERIC_HINTS)
                row.append(rng.choice(num_pool) if is_num else rng.choice(text_pool))
            ph = ",".join("?" * len(row))
            conn.execute(f'INSERT INTO "{t}" VALUES ({ph})', row)
    conn.commit()


def _run(conn, sql: str, max_steps: int = 2_000_000):
    steps = {"n": 0}

    def guard():
        steps["n"] += 1
        return 1 if steps["n"] > max_steps // 1000 else 0

    conn.set_progress_handler(guard, 1000)
    try:
        return conn.execute(sql.strip().rstrip(";")).fetchall()
    finally:
        conn.set_progress_handler(None, 0)


def execution_match(context: str, pred: str, gold: str, seed: int = 0):
    """Returns True/False, or None if the GOLD query itself cannot execute
    (exclude None from the denominator and report how many there were)."""
    pred = strip_fences(strip_think(pred))
    try:
        conn = _connect(context)
        _populate(conn, gold, seed=seed)
        gold_rows = _run(conn, gold)
    except Exception:
        return None
    try:
        pred_rows = _run(conn, pred)
    except Exception:
        return False
    if re.search(r"\border\s+by\b", gold, flags=re.I):
        return pred_rows == gold_rows
    return Counter(map(repr, pred_rows)) == Counter(map(repr, gold_rows))


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def mcnemar_exact(a_correct, b_correct):
    """Exact two-sided McNemar test on paired booleans (same test rows, systems A and B).
    Returns (b_only_wins, a_only_wins, p_value). Rows where both agree carry no information."""
    from math import comb
    b_only = sum((not a) and b for a, b in zip(a_correct, b_correct))
    a_only = sum(a and (not b) for a, b in zip(a_correct, b_correct))
    n = b_only + a_only
    if n == 0:
        return b_only, a_only, 1.0
    k = min(b_only, a_only)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return b_only, a_only, p


if __name__ == "__main__":
    ctx = "CREATE TABLE head (age INTEGER, name VARCHAR, dept VARCHAR)"
    gold = "SELECT COUNT(*) FROM head WHERE age > 56"
    cases = {
        "exact": "SELECT COUNT(*) FROM head WHERE age > 56;",
        "fenced": "```sql\nselect count(*) from head where age > 56\n```",
        "alias_equiv": "SELECT COUNT(name) FROM head WHERE age > 56",
        "wrong_filter": "SELECT COUNT(*) FROM head WHERE age > 10",
        "bad_col": "SELECT COUNT(*) FROM head WHERE years > 56",
        "think_leak": "<think>\n\n</think>\n\nSELECT COUNT(*) FROM head WHERE age > 56",
        "prose": "Here is the query: SELECT COUNT(*) FROM head WHERE age > 56",
    }
    print("──── metrics dry run ────")
    for k, v in cases.items():
        print(f"{k:13s} clean={format_clean(v, ctx)!s:5s} valid={valid_sql(ctx, strip_fences(strip_think(v)))!s:5s} "
              f"nem={normalized_exact_match(v, gold)!s:5s} exec={execution_match(ctx, v, gold)}")
    print("wilson(240/300) =", tuple(round(x, 3) for x in wilson_ci(240, 300)))
    a = [True] * 150 + [False] * 150
    b = [True] * 150 + [True] * 30 + [False] * 120   # B wins 30 rows, loses 0
    print("mcnemar (B-only, A-only, p) =", mcnemar_exact(a, b))