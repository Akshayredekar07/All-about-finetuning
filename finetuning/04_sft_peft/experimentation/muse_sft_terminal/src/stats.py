"""stats.py - Stdlib-only statistical helpers for terminal agent eval.

Metrics: Wilson 95% CI, paired exact McNemar, Holm correction.
No GPU or external dependencies needed.
"""
import math
from math import comb


def wilson_ci(k, n, z=1.96):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (c - h, c + h)


def mcnemar_exact(a_correct, b_correct):
    """Exact two-sided McNemar test on paired booleans.

    Returns (b_only_wins, a_only_wins, p_value).
    Rows where both agree carry no information.
    """
    b_only = sum((not a) and b for a, b in zip(a_correct, b_correct))
    a_only = sum(a and (not b) for a, b in zip(a_correct, b_correct))
    n = b_only + a_only
    if n == 0:
        return b_only, a_only, 1.0
    k = min(b_only, a_only)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return b_only, a_only, p


def holm_correction(p_values):
    """Holm-Bonferroni correction for multiple comparisons.

    Returns list of (original_p, adjusted_p, rejected_at_0.05).
    """
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    for rank, (orig_idx, p) in enumerate(indexed):
        adj_p = min(1.0, p * (n - rank))
        adjusted[orig_idx] = adj_p
    # Enforce monotonicity
    for i in range(1, n):
        if adjusted[indexed[i][0]] < adjusted[indexed[i - 1][0]]:
            adjusted[indexed[i][0]] = adjusted[indexed[i - 1][0]]
    return [(p_values[i], adjusted[i], adjusted[i] < 0.05) for i in range(n)]


def accuracy_with_ci(correct, total):
    """Compute accuracy with Wilson 95% CI."""
    if total == 0:
        return {"accuracy": 0.0, "ci": (0.0, 0.0), "n": 0}
    acc = correct / total
    ci = wilson_ci(correct, total)
    return {"accuracy": round(acc, 4), "ci": (round(ci[0], 4), round(ci[1], 4)), "n": total}


if __name__ == "__main__":
    # Dry-run self-test
    print("---- stats.py self-test ----")
    print("wilson(345/600) =", tuple(round(x, 4) for x in wilson_ci(345, 600)))
    print("wilson(222/600) =", tuple(round(x, 4) for x in wilson_ci(222, 600)))

    # McNemar: SFT fixes 149, regresses 26
    a = [True] * 196 + [False] * 149 + [True] * 26 + [False] * 229  # base
    b = [True] * 196 + [True] * 149 + [False] * 26 + [False] * 229   # sft
    b_wins, a_wins, p = mcnemar_exact(a, b)
    print(f"mcnemar: b_only={b_wins} a_only={a_wins} p={p:.2e}")

    # Holm correction
    pvals = [0.001, 0.03, 0.04, 0.5]
    for orig, adj, rej in holm_correction(pvals):
        print(f"  p={orig:.4f} -> adjusted={adj:.4f} rejected={rej}")
