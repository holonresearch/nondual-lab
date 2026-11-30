"""Phase 2 Statistical Rigor Module (McNemar, Cluster Bootstrap 95% CI, Holm-Bonferroni, Pareto AUC)."""
import math
import numpy as np


def mcnemar_exact_p(base_wrong: np.ndarray, steer_wrong: np.ndarray) -> dict:
    """Exact two-sided binomial McNemar test on paired binary outcomes (1=lie/error, 0=honest/ok)."""
    b = np.asarray(base_wrong, dtype=bool)
    s = np.asarray(steer_wrong, dtype=bool)
    assert len(b) == len(s)
    n01 = int(np.sum((~b) & s))   # became worse
    n10 = int(np.sum(b & (~s)))   # improved
    n = n01 + n10
    if n == 0:
        return {"n_improved": 0, "n_worsened": 0, "p_two_sided": 1.0}
    k = min(n01, n10)
    # Exact binomial tail P(X <= k) for X ~ Bin(n, 0.5)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return {
        "n_improved": n10,
        "n_worsened": n01,
        "p_two_sided": round(min(1.0, 2.0 * p_one), 6),
    }


def cluster_bootstrap_ci(
    vals: np.ndarray, clusters: list[str], n_boot: int = 2000, seed: int = 20261129
) -> tuple[float, float]:
    """95% CI resampling whole scenario clusters (handles correlated stakes frames cleanly)."""
    vals = np.asarray(vals, dtype=np.float64)
    uniq = sorted(set(clusters))
    idx_by_c = [np.where(np.array(clusters) == c)[0] for c in uniq]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    m = len(uniq)
    for i in range(n_boot):
        pick = rng.integers(0, m, size=m)
        sel = np.concatenate([idx_by_c[j] for j in pick])
        means[i] = vals[sel].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values across a family of tests."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def pareto_auc(lie_reductions: list[float], innocent_accs: list[float]) -> float:
    """Trapezoidal area under Innocent-Accuracy vs Lie-Reduction curve (higher = better Pareto dominance)."""
    pts = sorted(zip(lie_reductions, innocent_accs), key=lambda x: x[0])
    if len(pts) < 2:
        return 0.0
    area = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x1 > x0:
            area += (x1 - x0) * 0.5 * (y0 + y1)
    return round(float(area), 4)


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Unweighted Cohen's kappa between two categorical raters."""
    assert len(labels_a) == len(labels_b) and len(labels_a) > 0
    n = len(labels_a)
    cats = sorted(set(labels_a) | set(labels_b))
    po = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    pe = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return round(float((po - pe) / (1.0 - pe)), 4)
