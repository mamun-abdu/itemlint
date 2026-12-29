"""Test-theory statistics on a models x items score matrix."""

from __future__ import annotations

import math

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((a + m2 - 1) * (a + m2)),
            -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(log_front + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * betainc(df / 2, 0.5, df / (df + t * t))
    return tail if t < 0 else 1.0 - tail


def corr_pvalue_less(r: float, n: int) -> float:
    """One-sided p-value for the alternative that the correlation is negative."""
    if not math.isfinite(r) or n < 3:
        return math.nan
    if r <= -1 + 1e-12:
        return 0.0
    if r >= 1 - 1e-12:
        return 1.0
    df = n - 2
    return t_cdf(r * math.sqrt(df / (1 - r * r)), df)


def bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values. NaNs are skipped and kept."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.flatnonzero(~np.isnan(p))
    m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx], kind="stable")]
    scaled = p[order] * m / np.arange(1, m + 1)
    out[order] = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
    return out


def cronbach_alpha(x) -> float:
    """Cronbach's alpha. Equals KR-20 when scores are 0/1."""
    x = np.asarray(x, dtype=float)
    n, k = x.shape
    if n < 2 or k < 2:
        return math.nan
    total_var = x.sum(axis=1).var(ddof=1)
    if total_var <= 1e-12:
        return math.nan
    return float(k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / total_var))


def alpha_ci(x, level: float = 0.95, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for alpha, resampling models."""
    x = np.asarray(x, dtype=float)
    n, k = x.shape
    if n < 3 or k < 2 or n_boot <= 0:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    totals = x.sum(axis=1)
    sq = (x * x).sum(axis=1)
    vals = []
    for start in range(0, n_boot, 100):
        w = rng.multinomial(n, np.full(n, 1 / n), size=min(100, n_boot - start)).astype(float)
        item_var = (w @ sq - ((w @ x) ** 2).sum(axis=1) / n) / (n - 1)
        total_var = (w @ totals**2 - (w @ totals) ** 2 / n) / (n - 1)
        ok = total_var > 1e-9
        vals.append(k / (k - 1) * (1 - item_var[ok] / total_var[ok]))
    v = np.concatenate(vals)
    if len(v) < n_boot / 2:
        return math.nan, math.nan
    lo, hi = np.quantile(v, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def spearman_brown(reliability: float, factor: float) -> float:
    """Predicted reliability after multiplying test length by factor."""
    if not 0 < reliability <= 1:
        raise ValueError("reliability must be in (0, 1]")
    if factor <= 0:
        raise ValueError("factor must be positive")
    return factor * reliability / (1 + (factor - 1) * reliability)


def items_needed(reliability: float, n_items: int, target: float) -> int:
    """Number of items needed to reach target reliability (inverse Spearman-Brown)."""
    if not 0 < reliability < 1:
        raise ValueError("reliability must be between 0 and 1")
    if not 0 < target < 1:
        raise ValueError("target must be between 0 and 1")
    if n_items < 1:
        raise ValueError("n_items must be positive")
    factor = target * (1 - reliability) / (reliability * (1 - target))
    return max(1, math.ceil(factor * n_items - 1e-9))


def item_rest(x) -> np.ndarray:
    """Correlation of each item with the total score on all other items."""
    x = np.asarray(x, dtype=float)
    rest = x.sum(axis=1, keepdims=True) - x
    xc = x - x.mean(axis=0)
    rc = rest - rest.mean(axis=0)
    sx, sr = (xc**2).sum(axis=0), (rc**2).sum(axis=0)
    out = np.full(x.shape[1], np.nan)
    ok = (sx > 1e-10) & (sr > 1e-10)
    out[ok] = np.clip((xc[:, ok] * rc[:, ok]).sum(axis=0) / np.sqrt(sx[ok] * sr[ok]), -1, 1)
    return out


def group_means(x, frac: float = 1 / 3) -> tuple[np.ndarray, np.ndarray]:
    """Mean item score of the strongest and weakest models.

    For each item the models are ranked by their score on all other items.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    g = max(1, round(n * frac))
    rest = x.sum(axis=1, keepdims=True) - x
    ranked = np.take_along_axis(x, np.argsort(rest, axis=0, kind="stable"), axis=0)
    return ranked[n - g :].mean(axis=0), ranked[:g].mean(axis=0)


def rankdata(a) -> np.ndarray:
    _, inv, counts = np.unique(np.asarray(a, dtype=float), return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return (ends - (counts - 1) / 2)[inv.ravel()]


def spearman(a, b) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if len(ra) < 2 or ra.std() == 0 or rb.std() == 0:
        return math.nan
    return float(np.corrcoef(ra, rb)[0, 1])
