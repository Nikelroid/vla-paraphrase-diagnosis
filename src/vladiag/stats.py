"""Small statistics helpers that need only NumPy: Wilson intervals, exact paired tests and bootstraps."""

from __future__ import annotations

import math
from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation, absolute error below 1.2e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p > hi:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    else:
        q = p - 0.5
        r = q * q
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    # One Halley step against the exact CDF brings the error near machine precision.
    e = 0.5 * math.erfc(-x / math.sqrt(2)) - p
    u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
    return x - u / (1 + x * u / 2)


def wilson(k: int, n: int, conf: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (0, 1) when n is 0."""
    if n <= 0:
        return (0.0, 1.0)
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    z = norm_ppf(1 - (1 - conf) / 2)
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def binom_two_sided_half(k: int, n: int) -> float:
    """Two-sided exact p-value for k successes in n trials under p = 0.5."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact McNemar test. b and c are the two discordant counts of a paired binary comparison."""
    return binom_two_sided_half(b, b + c)


def paired_table(a: Dict[Hashable, bool], b: Dict[Hashable, bool]) -> Dict:
    """Compare two conditions on their shared keys. Returns the 2x2 counts, the rate difference and the exact p."""
    keys = sorted(set(a) & set(b), key=str)
    n11 = sum(1 for k in keys if a[k] and b[k])
    n10 = sum(1 for k in keys if a[k] and not b[k])
    n01 = sum(1 for k in keys if (not a[k]) and b[k])
    n00 = len(keys) - n11 - n10 - n01
    n = len(keys)
    return {
        "n": n,
        "both": n11,
        "only_a": n10,
        "only_b": n01,
        "neither": n00,
        "rate_a": (n11 + n10) / n if n else None,
        "rate_b": (n11 + n01) / n if n else None,
        "diff_a_minus_b": (n10 - n01) / n if n else None,
        "p_mcnemar_exact": mcnemar_exact(n10, n01),
    }


def bootstrap_ci(
    n_units: int,
    stat: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 0,
    conf: float = 0.95,
    strata: Optional[Sequence[Hashable]] = None,
) -> Tuple[float, float]:
    """Percentile bootstrap over unit indices.

    `stat` receives an integer index array (with repeats) and returns a number. If `strata` is given (one label per
    unit), units are resampled within each stratum, which keeps fixed factors such as the ten tasks fixed.
    """
    rng = np.random.RandomState(seed)
    if strata is None:
        groups = [np.arange(n_units)]
    else:
        labels = np.asarray([str(s) for s in strata])
        groups = [np.where(labels == s)[0] for s in sorted(set(labels.tolist()))]
    values = []
    for _ in range(n_boot):
        idx = np.concatenate([g[rng.randint(0, len(g), size=len(g))] for g in groups if len(g)])
        v = stat(idx)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            values.append(v)
    if not values:
        return (float("nan"), float("nan"))
    alpha = (1 - conf) / 2
    return (float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha)))


def cluster_indices(clusters: Sequence[Hashable]) -> Tuple[List[np.ndarray], List[str]]:
    """Row indices of each cluster, for a cluster bootstrap (resample clusters, keep all their rows)."""
    labels = np.asarray([str(c) for c in clusters])
    names = sorted(set(labels.tolist()))
    return [np.where(labels == c)[0] for c in names], names


def share_table(codes: Sequence[str], order: Sequence[str], conf: float = 0.95) -> List[Dict]:
    """Share of each code with a Wilson interval. Codes outside `order` are counted under 'other'."""
    codes = list(codes)
    n = len(codes)
    rows = []
    listed = set(order)
    extra = sum(1 for c in codes if c not in listed)
    for code in list(order) + (["other"] if extra else []):
        k = extra if code == "other" else sum(1 for c in codes if c == code)
        lo, hi = wilson(k, n, conf)
        rows.append({"code": code, "count": k, "n": n, "share": (k / n) if n else None, "lo": lo, "hi": hi})
    return rows


def holm(pvalues: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted
