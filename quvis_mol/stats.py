"""The statistics the experiment plan's criteria use, in the standard library only (math and random), so a Colab
job can ship this same file and check it on known answers before any result depends on it.

    t_cdf, t_ppf                    Student's t distribution
    mean_ci_t                       two-sided t-interval for a mean
    t_test_less                     one-sample (or paired-difference) t-test for mean < 0
    bootstrap_ci                    percentile bootstrap interval for a mean
    hierarchical_bootstrap_ci       two-level bootstrap: resample units, then items within each group
    holm                            Holm's step-down adjustment of p-values

t_cdf uses the regularized incomplete beta function, by Lentz's continued fraction; t_ppf inverts it by
bisection. Bootstraps draw with random.Random(seed).choices, so a seed gives the same interval everywhere.
"""
from __future__ import annotations

import math
import random

_EPS, _TINY, _MAXIT = 1e-15, 1e-300, 500


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, _MAXIT + 1):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > _TINY else _TINY)
            c = 1.0 + aa / c
            c = c if abs(c) > _TINY else _TINY
            h *= d * c
        if abs(d * c - 1.0) < _EPS:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(x: float, df: float) -> float:
    """P(T <= x) for Student's t with df degrees of freedom."""
    if x == 0:
        return 0.5
    tail = 0.5 * _betai(df / 2.0, 0.5, df / (df + x * x))   # P(T > |x|)
    return 1.0 - tail if x > 0 else tail


def t_ppf(p: float, df: float) -> float:
    """The x with t_cdf(x, df) = p, to about 1e-10."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -t_ppf(1.0 - p, df)
    lo, hi = 0.0, 1.0
    while t_cdf(hi, df) < p:
        lo, hi = hi, hi * 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return (lo + hi) / 2.0


def _mean_se(xs: list[float]) -> tuple[float, float, int]:
    n = len(xs)
    if n < 2:
        raise ValueError("needs at least 2 values")
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n), n


def mean_ci_t(xs: list[float], level: float) -> tuple[float, float]:
    """The two-sided t-interval at `level` for the mean of xs (df = n - 1)."""
    m, se, n = _mean_se(xs)
    half = t_ppf((1.0 + level) / 2.0, n - 1) * se
    return m - half, m + half


def t_test_less(xs: list[float]) -> tuple[float, float]:
    """(one-sided p for mean < 0, two-sided p) of a one-sample t-test on xs, df = n - 1. With no spread at all,
    the one-sided p is 0 for a negative mean, 1 for a positive one and 0.5 for zero."""
    m, se, n = _mean_se(xs)
    if se == 0:
        one = 0.0 if m < 0 else 1.0 if m > 0 else 0.5
        return one, 1.0 if m == 0 else 0.0
    one = t_cdf(m / se, n - 1)
    return one, min(1.0, 2.0 * min(one, 1.0 - one))


def _percentile(sorted_stats: list[float], level: float) -> tuple[float, float]:
    n, alpha = len(sorted_stats), 1.0 - level
    lo = sorted_stats[int(math.floor(alpha / 2.0 * n))]
    hi = sorted_stats[int(math.ceil((1.0 - alpha / 2.0) * n)) - 1]
    return lo, hi


def bootstrap_ci(xs: list[float], level: float, n: int = 10_000, seed: int = 2026) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of xs: n resamples of len(xs) with replacement; the bounds are
    the sorted means at index floor(alpha/2 * n) and ceil((1 - alpha/2) * n) - 1."""
    rng, k = random.Random(seed), len(xs)
    if k < 1:
        raise ValueError("needs at least 1 value")
    return _percentile(sorted(sum(rng.choices(xs, k=k)) / k for _ in range(n)), level)


def _hier_stat(units: list[list[list[float]]]) -> float:
    return sum(sum(sum(items) / len(items) for items in groups) / len(groups) for groups in units) / len(units)


def hierarchical_bootstrap_ci(units: list[list[list[float]]], level: float, n: int = 10_000,
                              seed: int = 2026) -> tuple[float, float]:
    """Percentile interval for the mean over units of (the equal-weight mean over a unit's groups of the mean of
    each group's items), resampling units with replacement and then items within each group."""
    rng, k = random.Random(seed), len(units)
    if k < 1 or any(not groups or any(not items for items in groups) for groups in units):
        raise ValueError("every unit needs at least one group and every group at least one item")
    stats = []
    for _ in range(n):
        drawn = [[rng.choices(items, k=len(items)) for items in groups] for groups in rng.choices(units, k=k)]
        stats.append(_hier_stat(drawn))
    return _percentile(sorted(stats), level)


def holm(ps: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given: monotone in the sorted order and capped at 1."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    out, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out
