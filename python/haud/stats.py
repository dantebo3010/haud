"""Small, dependency-free statistics for the experiment tables (copied from
the rus robotics runtime's ``rus_gym.stats``, plus a Wilson interval).

Student-t confidence intervals and paired t-tests over per-seed values. The
t distribution's CDF is computed from the regularized incomplete beta function
(continued fraction, as in Numerical Recipes), so no SciPy is needed.
"""

from __future__ import annotations

import math
import statistics


def _betacf(a: float, b: float, x: float) -> float:
    tiny, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    """Two-sided p-value of a Student t statistic."""
    if math.isinf(t):
        return 0.0
    return betai(df / 2.0, 0.5, df / (df + t * t))


def t_crit95(df: int) -> float:
    """Two-sided 95% critical value of Student t (bisection on the CDF)."""
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def mean_ci(xs: list[float]) -> tuple[float, float]:
    """Mean and half-width of the two-sided 95% Student-t interval (nan if n < 2)."""
    n = len(xs)
    m = statistics.fmean(xs)
    if n < 2:
        return m, float("nan")
    return m, t_crit95(n - 1) * statistics.stdev(xs) / math.sqrt(n)


def paired_test(a: list[float], b: list[float]) -> dict:
    """Paired t-test of a - b (same seeds, same order).

    Returns mean difference, 95% CI half-width, t, two-sided p, n and the number
    of seeds where a > b, a == b, a < b. If every difference is equal (zero
    variance), p is 1 when they are all 0 and 0 otherwise.
    """
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("paired_test needs two equal-length samples of n >= 2")
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    m = statistics.fmean(d)
    sd = statistics.stdev(d)
    if sd == 0.0:
        t = 0.0 if m == 0.0 else math.copysign(math.inf, m)
        p = 1.0 if m == 0.0 else 0.0
        ci = 0.0
    else:
        t = m / (sd / math.sqrt(n))
        p = t_two_sided_p(t, n - 1)
        ci = t_crit95(n - 1) * sd / math.sqrt(n)
    return {
        "mean": m, "ci": ci, "t": t, "p": p, "n": n,
        "wins": sum(x > 0 for x in d), "ties": sum(x == 0 for x in d),
        "losses": sum(x < 0 for x in d),
    }


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Proportion ``k/n`` with its 95% Wilson score interval ``(p, lo, hi)``.
    Well behaved at 0 and n, where the normal interval collapses."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)
