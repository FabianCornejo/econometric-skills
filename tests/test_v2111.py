"""v2.11.1: the Wilson interval at the boundaries, the old routing graders anchored on the object of the error, and the
level of a credible interval in statistics-foundations.md §15.

- inference._wilson (one implementation, also used by forecasting): 0 exactly at x = 0, 1 exactly at x = n, never
  outside [0, 1], checked against an independent route (bisection of the score equation in 60-digit decimal
  arithmetic, which does not use the closed form) and through every public function that shows a Wilson limit;
- (sections added below with the graders and the texts).
"""
import sys
from decimal import Decimal, getcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import contextlib  # noqa: E402
import io  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

import bayes  # noqa: E402
import forecasting  # noqa: E402
import inference  # noqa: E402
import simulation  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ------------------------------------------------------------------ 1. Wilson: reference by bisection
getcontext().prec = 60
LEVELS = (0.01, 0.05, 0.1, 0.2)


def score_roots(x, n, z):
    """Both roots of n (x/n - t)^2 = z^2 t (1 - t) in [0, 1], by bisection in Decimal (the Wilson interval is the set
    of t the score test does not reject). Independent of the closed form: only the defining equation is evaluated."""
    X, N, Z = Decimal(x), Decimal(n), Decimal(z)          # Decimal(float) is the exact binary value of z
    ph = X / N

    def g(t):
        return N * (ph - t) ** 2 - Z * Z * t * (1 - t)

    def bisect(a, b):                                       # g(a) >= 0 >= g(b) or the reverse
        ga = g(a)
        for _ in range(200):                                # 2^-200 of the bracket: far below a double's precision
            m = (a + b) / 2
            gm = g(m)
            if (gm >= 0) == (ga >= 0):
                a, ga = m, gm
            else:
                b = m
        return (a + b) / 2

    lo = Decimal(0) if x == 0 else bisect(Decimal(0), ph)  # g(0) = n ph^2 > 0, g(ph) < 0
    hi = Decimal(1) if x == n else bisect(Decimal(1), ph)  # g(1) = n (1 - ph)^2 > 0
    return lo, hi


def rel_err(v, r):
    return float(abs(Decimal(v) - r) / r) if r != 0 else (0.0 if v == 0 else float("inf"))


NS = list(range(1, 81)) + [97, 200, 501, 1000, 2000, 10 ** 4, 10 ** 6, 10 ** 9]
worst = 0.0
where = None
for n in NS:
    for a in LEVELS:
        z = float(stats.norm.ppf(1 - a / 2))
        for x in sorted(v for v in {0, 1, 2, n // 3, n // 2, (n + 1) // 2, n - 2, n - 1, n} if 0 <= v <= n):
            lo, hi = inference._wilson(x, n, z)
            rlo, rhi = score_roots(x, n, z)
            e = max(rel_err(lo, rlo), rel_err(hi, rhi))
            if e > worst:
                worst, where = e, (x, n, a, lo, hi)
check("Wilson: both limits agree with the bisection of the score equation to 2e-15 relative, x in {0, 1, 2, n/3, "
      "n/2, n - 2, n - 1, n}, n from 1 to 10^9, four levels (the old centre +/- half gave a non-zero lower limit at x = 0; "
      "the mirror 1 - lower(n - x) alone missed by 1e-7 at n = 10^9, x = 0)", worst <= 2e-15, (worst, where))

# exact boundaries, symmetry and range on a dense grid (float only)
bad = {"x=0": 0, "x=n": 0, "range": 0, "order": 0, "mirror": 0}
for n in range(1, 2001):
    for a in LEVELS:
        z = float(stats.norm.ppf(1 - a / 2))
        for x in sorted(v for v in {0, 1, n // 2, n - 1, n} if 0 <= v <= n):
            lo, hi = inference._wilson(x, n, z)
            mlo, mhi = inference._wilson(n - x, n, z)
            bad["x=0"] += x == 0 and lo != 0.0
            bad["x=n"] += x == n and hi != 1.0
            bad["range"] += not (0.0 <= lo and hi <= 1.0)
            bad["order"] += not lo < hi
            bad["mirror"] += abs(hi - (1 - mlo)) > 4e-16 or abs(lo - (1 - mhi)) > 4e-16
check("Wilson, n = 1 to 2000 at four levels: lower exactly 0 at x = 0, upper exactly 1 at x = n, never below 0 or "
      "above 1, lower < upper, and symmetric (upper(x) = 1 - lower(n - x) to 2 ulp) (before: 3958 upper limits "
      "different from 1 at x = n, 1450 above 1; 954 negative lower limits at x = 0)", not any(bad.values()), bad)

# ------------------------------------------------------------------ 2. Wilson through the public functions
r = inference.proportion_ci(12, 12, show=False)
r0 = inference.proportion_ci(0, 12, show=False)
check("proportion_ci: 12 of 12 gives an upper limit of exactly 1 and 0 of 12 a lower limit of exactly 0 (Wilson)",
      r["ci_high"] == 1.0 and r0["ci_low"] == 0.0 and r["table"].loc["wilson", "ci_high"] == 1.0, (r["ci_high"], r0["ci_low"]))
check("proportion_ci: Wilson at 12 of 12 is the bisection root (lower 0.7575, the value printed before too)",
      abs(r["ci_low"] - float(score_roots(12, 12, stats.norm.ppf(0.975))[0])) < 1e-15, r["ci_low"])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    inference.proportion_ci(0, 7)
out = buf.getvalue()
check("proportion_ci(0, 7) prints '95% CI [0, 0.3543]' and no 'e-17' (it printed [5.551e-17, 0.3543])",
      "95% CI [0, 0.3543]" in out and "e-1" not in out, out[:200])
for alt in ("two-sided", "greater", "less"):
    rn = inference.proportion_test(20, 20, value=0.5, alternative=alt, show=False)
    r0 = inference.proportion_test(0, 20, value=0.5, alternative=alt, show=False)
    check(f"proportion_test, one sample, {alt}: the Wilson limits at x = n and x = 0 are exactly 1 and 0",
          rn["ci_high"] == 1.0 and r0["ci_low"] == 0.0, (rn["ci_low"], rn["ci_high"], r0["ci_low"], r0["ci_high"]))
rd = inference.proportion_test([15, 0], [15, 15], show=False)
check("proportion_test, two samples (Newcombe) with 15/15 against 0/15: the difference is 1 and its upper limit is "
      "exactly 1, never above (it combines Wilson limits of both groups)", rd["estimate"] == 1.0 and rd["ci_high"] == 1.0,
      rd["ci_high"])
rd2 = inference.proportion_test([0, 15], [15, 15], show=False)
check("proportion_test, two samples with 0/15 against 15/15: the lower limit of the difference is exactly -1",
      rd2["ci_low"] == -1.0, rd2["ci_low"])
bb = bayes.beta_binomial(12, 12, show=False)
check("bayes.beta_binomial(12, 12): the Wilson interval shown beside the credible interval ends at exactly 1",
      bb["confidence"]["ci_high"] == 1.0, bb["confidence"])
check("forecasting._wilson is the same implementation (one Wilson in the skill): equal to inference._wilson at any "
      "level, and 1 at full coverage",
      forecasting._wilson(30, 30) == (inference._wilson(30, 30, stats.norm.ppf(0.975))[0], 1.0)
      and forecasting._wilson(7, 21, 0.9) == inference._wilson(7, 21, stats.norm.ppf(0.95))
      and forecasting._wilson(0, 30)[0] == 0.0)
rng = np.random.default_rng(1)
act = rng.normal(size=120)
fc = act + rng.normal(scale=0.1, size=120)
cf = forecasting.conformal_intervals(act, fc, alpha=0.01, method="aci", show=False)
check("conformal_intervals with every observed target covered: coverage 1 and its Wilson interval ends at exactly 1",
      cf["coverage"] == 1.0 and cf["coverage_ci"][1] == 1.0, (cf["coverage"], cf["coverage_ci"]))
with contextlib.redirect_stdout(io.StringIO()):
    cov = simulation.demo_credible_coverage(n=30, thetas=(0.0, 1.0, 0.5))["table"]["Wilson"]
check("demo_credible_coverage: the Wilson interval covers theta = 0 and theta = 1 with probability 1 (theta = 1 "
      "gave 0 because the upper limit at k = n was 0.9999999999999999); theta = 0.5 unchanged (0.9572)",
      cov[0.0] == 1.0 and cov[1.0] == 1.0 and abs(cov[0.5] - 0.9572260547429323) < 1e-12, cov.to_dict())

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
