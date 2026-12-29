"""inference.detectable_effect (v2.12.38): for a coefficient already estimated, the two-sided test, its interval and the smallest
effect that test would detect with a given power. The function computes the power of the t test by one integral against the normal
density; here it is checked by routes that do not use that integral:

  - R's power.t.test(strict = TRUE) (tools/r_reference/detectable_v21238_reference.R, run once on R 4.6.2), in the cells where the
    effect is within the 37.62 standard errors up to which R documents its noncentral t;
  - the power at the returned effect computed again, by an integral over the chi-square density written here (every cell), by
    scipy's noncentral t (where it returns a number) and, with 1 degree of freedom, by the bivariate normal;
  - the normal case by bisection of its closed form with the standard library;
  - the interval and the p-value against statsmodels, classical and clustered;
  - a known truth: the test rejects in the stated share of samples drawn with the detectable effect as the true mean.

Run from the repository root:  python3 tests/test_inference.py
"""
import contextlib
import io
import json
import math
import re
import statistics
import sys
import warnings
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import integrate, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import inference as inf  # noqa: E402
import reporting  # noqa: E402

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except Exception as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    if isinstance(cond, tuple):
        cond, info = cond
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def same(mine, theirs, tol):
    """Relative agreement with an external reference (tools/validation_diffs.py measures these calls)."""
    return abs(float(mine) - float(theirs)) <= tol * max(abs(float(theirs)), 1e-300)


def quiet(*a, **k):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        res = inf.detectable_effect(*a, **k)
    return res, buf.getvalue()


def det(df, alpha=0.05, power=0.8):
    return quiet(0.0, 1.0, df=df, alpha=alpha, power=power, show=False)[0]["detectable"]


def raises(fn):
    try:
        fn()
    except ValueError as e:
        return str(e).startswith("detectable_effect: ")
    except Exception:  # noqa: BLE001
        return False
    return False


def power_by_chi2(nc, df, alpha):
    """P(|T| > c), T = (Z + nc) / S with S = sqrt(chi2(df) / df): given S, Z + nc is normal, so the power is the mean over S of the two
    normal tails. Integrated over the density of S, with the place where the first tail steps as a break point, and divided by the integral
    of that density: with 1e7 degrees of freedom scipy's density is right to about 8 digits only (its logarithm is a difference of terms
    of the order of 1e8), and that error is the same factor above and below."""
    c = stats.t.ppf(1 - alpha / 2, df)
    lo, hi = (math.sqrt(q / df) for q in (stats.chi2.ppf(1e-18, df), stats.chi2.isf(1e-18, df)))
    d = lambda s: 2 * df * s * stats.chi2.pdf(df * s * s, df)  # noqa: E731
    f = lambda s: d(s) * (stats.norm.sf(c * s - nc) + stats.norm.cdf(-c * s - nc))  # noqa: E731
    pts = sorted({x for x in (nc / c, 1.0) if lo < x < hi})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        num, den = (integrate.quad(h, lo, hi, points=pts, epsabs=1e-13, epsrel=1e-13, limit=2000)[0] for h in (f, d))
    return num / den


# ---------------------------------------------------------------------------------- R
REF = json.loads((ROOT / "tools/r_reference/output/detectable_v21238_reference.json").read_text(encoding="utf-8"))
CELLS = [(c["df"], c["alpha"], c["power"], c["effect_in_se"]) for c in REF["cells"]]
# R documents its noncentral t up to a noncentrality of 37.62 in absolute value (?pt) and gives no warning beyond it. These are the
# cells of the grid where the effect is above that, by the function and by the two other routes below; R's number is not used there.
R_LIMIT = 37.62
BEYOND = {(1, 0.001, 0.5), (1, 0.001, 0.8), (1, 0.001, 0.9), (1, 0.001, 0.999), (1, 0.01, 0.5), (1, 0.01, 0.8), (1, 0.01, 0.9),
          (1, 0.01, 0.999), (1, 0.05, 0.999), (2, 0.001, 0.8), (2, 0.001, 0.9), (2, 0.001, 0.999)}
MINE = {(df, a, pw): det(df, a, pw) for df, a, pw, _ in CELLS}
inside = [(k, r) for *k, r in CELLS if tuple(k) not in BEYOND]
r_bad = [(k, MINE[tuple(k)], r) for k, r in inside if not same(MINE[tuple(k)], r, 1e-9)]
check("detectable_effect: R power.t.test(strict = TRUE), relative 1e-9, in the 116 cells of the grid (8 degrees of freedom, 4 levels, "
      "4 powers) whose effect is within R's limit of 37.62 standard errors",
      (not r_bad and len(inside) == 116 and len(CELLS) == 128 and all(c["ok"] for c in REF["cells"]) and "R version 4.6.2" in REF["r"],
       r_bad[:3]))
check("the 12 cells left out of the comparison with R are those where the effect is above 37.62 standard errors, by the function, and "
      "no other cell is",
      lambda: ({k for k, v in MINE.items() if v > R_LIMIT} == BEYOND, sorted(k for k, v in MINE.items() if v > R_LIMIT)))

# ---------------------------------------------------------------------------------- the power at the returned effect, by other routes
GRID = sorted(set(MINE) | {(df, a, pw) for df in (1.5, 2.5, 1e5, 1e7) for a in (0.001, 0.05, 0.2) for pw in (0.5, 0.8, 0.999)})
ALL = {k: MINE.get(k) or det(*k) for k in GRID}


def _chi2_route():
    worst = max(((abs(power_by_chi2(v, k[0], k[1]) - k[2]), k) for k, v in ALL.items()), key=lambda x: x[0])
    return worst[0] <= 1e-10 and len(ALL) == 164, worst


check("the power of the test at the returned effect, by an integral over the chi-square density written in the test, is the power "
      "asked to 1e-10: the 128 cells of R's grid and 36 more (1.5, 2.5, 1e5 and 1e7 degrees of freedom at the ends and the middle of alpha and "
      "power)",
      _chi2_route)


def _nct_route():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = {k: stats.nct.sf(stats.t.ppf(1 - k[1] / 2, k[0]), k[0], v) + stats.nct.cdf(-stats.t.ppf(1 - k[1] / 2, k[0]), k[0], v)
               for k, v in ALL.items()}
    fin = {k: p for k, p in got.items() if np.isfinite(p)}
    worst = max((abs(p - k[2]), k) for k, p in fin.items())
    print("   scipy's noncentral t returns a number in", len(fin), "of", len(got), "cells")
    return worst[0] <= 1e-9 and len(fin) >= 100, (worst, len(fin))


check("the same by scipy's noncentral t, to 1e-9, in the cells where it returns a number (at least 100 of the 164)", _nct_route)


def _bvn_route():
    """With 1 degree of freedom S = |W|, W standard normal: Z + nc > c |W| is two normals with correlation (1 - c^2) / (1 + c^2) both above
    -h, h = nc / sqrt(1 + c^2)."""
    worst = (-1.0, (0.0, 0.0))
    for (df, a, pw), v in MINE.items():
        if df != 1:
            continue
        c = stats.t.ppf(1 - a / 2, 1)
        h, rho = v / math.sqrt(1 + c * c), (1 - c * c) / (1 + c * c)
        mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]])
        worst = max(worst, (abs(mvn.cdf([h, h]) + mvn.cdf([-h, -h]) - pw), (a, pw)))
    return worst[0] <= 1e-6, worst


check("with 1 degree of freedom, the same by the bivariate normal (16 cells, 9 of them beyond R's limit), to 1e-6", _bvn_route)
def _level():
    """With no effect the test rejects with the probability its critical value leaves in the two tails, 2 * P(T > c), which scipy's t gives in
    closed form; the function's integral has to give that. The level asked is another matter: the quantile of scipy 1.14.1 (the oldest in
    CI) is off in the 11th digit for some cells (t(5) at 0.9), so the tails of its c differ from alpha by 8e-12, and that is checked apart."""
    e, q = {}, {}
    for df in (1, 1.01, 1.5, 2, 2.5, 3.3, 5, 59, 1e3, 1e6, 1e9, np.inf):
        for a in (0.001, 0.05, 0.2):
            c = float(stats.t.ppf(1 - a / 2, df) if np.isfinite(df) else stats.norm.ppf(1 - a / 2))
            tails = float(2 * stats.t.sf(c, df) if np.isfinite(df) else 2 * stats.norm.sf(c))
            e[(df, a)], q[(df, a)] = abs(inf._two_sided_power(0.0, df, c) - tails), abs(tails - a)
    return (max(e.values()) <= 1e-11 and max(v for (df, _), v in e.items() if df <= 1e6 or np.isinf(df)) <= 1e-12 and max(q.values()) <= 1e-10,
            (max(e.items(), key=lambda x: x[1]), max(q.items(), key=lambda x: x[1])))


check("under H0 the power is the level: the integral of the function at an effect of 0 gives the two tails of the critical value (2 * P(T > c) "
      "by scipy's t) to 1e-12 from 1 to 1e6 degrees of freedom (whole or not: 1.01, 1.5, 2.5, 3.3) and with the normal, and to 1e-11 at 1e9; "
      "those tails are the level asked to 1e-10", _level)

# ---------------------------------------------------------------------------------- the normal
N = statistics.NormalDist()


def normal_root(alpha, power):
    z = N.inv_cdf(1 - alpha / 2)
    lo, hi = 0.0, 20.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if N.cdf(mid - z) + N.cdf(-z - mid) < power else (lo, mid)
    return (lo + hi) / 2


check("df=None is the z test: the effect equals the root of the two-tailed normal power found by bisection with the standard library, "
      "relative 1e-10, at the ends of alpha and power; df=inf is the same call",
      lambda: (all(abs(det(None, a, pw) / normal_root(a, pw) - 1) <= 1e-10 and det(np.inf, a, pw) == det(None, a, pw)
                   for a in (0.001, 0.01, 0.05, 0.2) for pw in (0.5, 0.8, 0.9, 0.999))))
check("with many degrees of freedom the effect goes to the normal one: within 1e-6 of it at 1e7, 1e-8 at 1e9, relative",
      lambda: (abs(det(1e7) / det(None) - 1) <= 1e-6 and abs(det(1e9) / det(None) - 1) <= 1e-8, (det(1e7), det(1e9), det(None))))
DOC = inf.detectable_effect.__doc__


def _docstring_numbers():
    zz = N.inv_cdf(0.975) + N.inv_cdf(0.8)
    above, b59, b10 = zz / det(None) - 1, 1 - zz / det(59), 1 - zz / det(10)
    said = re.search(r"is ([\d.e-]+) above it with the normal at 5% and 80%,\s+and below it with few degrees of freedom \(([\d.]+)% "
                     r"with 59, ([\d.]+)% with 10\)", DOC)
    return (said is not None and float(f"{above:.1e}") == float(said.group(1)) and f"{100 * b59:.1f}" == said.group(2)
            and f"{100 * b10:.1f}" == said.group(3)), (above, b59, b10, said and said.groups())


check("the three numbers of the docstring on the usual formula (z + z) * se are those computed here: how far above the exact effect it is "
      "with the normal, and how far below with 59 and with 10 degrees of freedom", _docstring_numbers)

# ---------------------------------------------------------------------------------- interval and p against statsmodels
rng = np.random.default_rng(21238)
g = np.repeat(np.arange(12), 15)
x = rng.normal(size=180) + rng.normal(size=12)[g]
y = 0.05 * x + rng.normal(size=180) + rng.normal(size=12)[g]
X = sm.add_constant(x)


def _against_statsmodels():
    out = []
    for fit, df in ((sm.OLS(y, X).fit(), 178), (sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True), 11),
                    (sm.OLS(y, X).fit(cov_type="HC1"), None)):
        r = quiet(fit.params[1], fit.bse[1], df=df, show=False)[0]
        lo, hi = fit.conf_int()[1]
        out.append(max(abs(r["ci_low"] / lo - 1), abs(r["ci_high"] / hi - 1), abs(r["p"] / fit.pvalues[1] - 1),
                       abs(r["statistic"] / fit.tvalues[1] - 1)))
    return max(out) <= 1e-10, out


check("interval, p-value and statistic equal statsmodels' for a slope, relative 1e-10: classical with the residual degrees of freedom, "
      "clustered in 12 groups with df = 11 (use_t), robust with the normal (df=None)", _against_statsmodels)

# ---------------------------------------------------------------------------------- known truth
BANDS = {}


def _monte_carlo(n, sigma, reps, seed, alpha=0.05, power=0.8, known=False):
    """Share of samples of n normals with the detectable effect as their mean in which the test of mean = 0 rejects; and the coverage of
    the function's interval built on each sample's own mean and standard error."""
    se = sigma / math.sqrt(n)
    d = quiet(0.0, se, df=None if known else n - 1, alpha=alpha, power=power, show=False)[0]["detectable"]
    draws = np.random.default_rng(seed).normal(d, sigma, size=(reps, n))
    m = draws.mean(axis=1)
    s = np.full(reps, se) if known else draws.std(axis=1, ddof=1) / math.sqrt(n)
    crit = stats.norm.ppf(1 - alpha / 2) if known else stats.t.ppf(1 - alpha / 2, n - 1)
    rej = float(np.mean(np.abs(m / s) > crit))
    one = quiet(m[0], s[0], df=None if known else n - 1, alpha=alpha, show=False)[0]
    half = (one["ci_high"] - one["ci_low"]) / 2 / s[0]            # the function's critical value, read from its own interval
    cover = float(np.mean(np.abs(m - d) <= half * s))
    return rej, cover


for name, kw, target in (("20 observations (19 df)", dict(n=20, sigma=2.0, reps=40000, seed=1), 0.8),
                         ("2 observations (1 df), the smallest the function takes", dict(n=2, sigma=1.0, reps=40000, seed=2), 0.8),
                         ("60 observations in another unit (sigma 1e-4), power 0.9 at the 1% level",
                          dict(n=60, sigma=1e-4, reps=40000, seed=3, alpha=0.01, power=0.9), 0.9),
                         ("sigma known (the z test), 30 observations", dict(n=30, sigma=3.0, reps=40000, seed=4, known=True), 0.8)):
    half_band = 3 * math.sqrt(target * (1 - target) / kw["reps"])                 # 3 Monte Carlo standard errors, fixed before running
    lvl = 1 - kw.get("alpha", 0.05)
    cov_band = 3 * math.sqrt(lvl * (1 - lvl) / kw["reps"])
    check(f"known truth, {name}: with the detectable effect as the true mean, the test rejects in {target:.0%} of 40000 samples (within 3 "
          "Monte Carlo standard errors), and the interval of the function covers that mean at its level (same band)",
          lambda kw=kw, target=target, half_band=half_band, lvl=lvl, cov_band=cov_band: (
              (lambda r: (abs(r[0] - target) <= half_band and abs(r[1] - lvl) <= cov_band, r))(_monte_carlo(**kw))))

# ---------------------------------------------------------------------------------- units, the null, the verdict
base = quiet(-0.0302, 0.0666, df=59, label="lagged price", show=False)[0]


def _units():
    out = []
    for k in (1e6, 1e-6, 3.7e-11, 2.0 ** 40):
        r = quiet(-0.0302 * k, 0.0666 * k, df=59, label="lagged price", show=False)[0]
        out.append(max(abs(r[q] / (base[q] * k) - 1) for q in ("detectable", "ci_low", "ci_high", "se", "estimate")))
        out.append(abs(r["p"] / base["p"] - 1) + abs(r["statistic"] / base["statistic"] - 1) + (r["rejects"] != base["rejects"]))
    return max(out) <= 1e-12, out


check("another unit: with estimate and se multiplied by 1e6, 1e-6, 3.7e-11 or 2^40, the detectable effect and the interval are multiplied by "
      "the same and p, the statistic and the verdict do not change (relative 1e-12)", _units)


def _null():
    r = quiet(-1.1554, 0.0613, df=59, label="elasticity", null=-1.0, show=False)[0]
    z = quiet(-0.1554, 0.0613, df=59, label="elasticity", show=False)[0]
    w = quiet(-1.02, 0.0613, df=59, label="elasticity", null=-1.0, show=False)[0]
    return (abs(r["statistic"] - z["statistic"]) <= 1e-12 and abs(r["p"] - z["p"]) <= 1e-14 and r["detectable"] == z["detectable"]
            and abs(r["ci_low"] - (z["ci_low"] - 1)) <= 1e-12 and r["h0"] == "elasticity = -1" and r["null"] == -1.0 and r["rejects"]
            and "detect" not in r["verdict"] and r["verdict"].startswith("rejects H0 (elasticity = -1) at the 5% level (p = ")
            and not w["rejects"] and "would detect a difference from -1 of " in w["verdict"]
            and "would detect an effect of " in base["verdict"]), (r["verdict"], w["verdict"])


check("null=-1: the statistic and p are those of (estimate + 1) against 0, the interval stays around the estimate, the detectable effect "
      "does not depend on the null, and the verdict names the null; a verdict that rejects gives no detectable effect, one that does not "
      "says 'a difference from -1'", _null)


def _both_sides():
    out = []
    for df in (1, 11, 59, None):
        for a in (0.001, 0.05, 0.2):
            crit = stats.norm.ppf(1 - a / 2) if df is None else stats.t.ppf(1 - a / 2, df)
            lo = quiet(crit * (1 - 1e-9), 1.0, df=df, alpha=a, show=False)[0]
            hi = quiet(-crit * (1 + 1e-9), 1.0, df=df, alpha=a, show=False)[0]
            out.append(not lo["rejects"] and hi["rejects"] and lo["verdict"].startswith("does not reject H0 (effect = 0) at the ")
                       and hi["verdict"].startswith("rejects H0 (effect = 0) at the ") and lo["ci_low"] < 0 < lo["ci_high"]
                       and hi["ci_high"] < 0)
    return all(out), out


check("each side of the level, with 1, 11 and 59 degrees of freedom and the normal, at alpha 0.001, 0.05 and 0.2: a statistic just inside the "
      "critical value does not reject and its interval has 0 in it; one just outside rejects and its interval does not", _both_sides)

# ---------------------------------------------------------------------------------- what is printed and returned
PRINTED = ("\nTwo-sided t test of one coefficient (t(59))\n"
           "  lagged price: -0.0302, 95% CI [-0.16347, 0.1031]  (SE 0.0666)\n"
           "  Verdict: does not reject H0 (lagged price = 0) at the 5% level (p = 0.6519), which is not evidence that H0 is true: with 80% "
           "power this test would detect an effect of 0.1897 or more in absolute value. Report the interval and that number with the "
           "result\n")
shown, text = quiet(-0.0302, 0.0666, df=59, label="lagged price")
silent, nothing = quiet(-0.0302, 0.0666, df=59, label="lagged price", show=False)


def _printed_numbers():
    r59 = next(r for df, a, pw, r in CELLS if (df, a, pw) == (59, 0.05, 0.8))
    c = stats.t.ppf(0.975, 59)
    p = 2 * stats.t.sf(0.0302 / 0.0666, 59)
    return (f"{r59 * 0.0666:.4f}" == "0.1897" and f"{-0.0302 - c * 0.0666:.5f}" == "-0.16347" and f"{-0.0302 + c * 0.0666:.4f}" == "0.1031"
            and f"{-0.0302 - c * 0.0666:.4f}" == "-0.1635" and f"{p:.4f}" == "0.6519"), (r59 * 0.0666, c, p)


check("show=True prints these lines, word for word: the method, the estimate with its interval and standard error, and the verdict with the "
      "detectable effect; show=False prints nothing and returns the same result", (text == PRINTED and nothing == "" and shown == silent, text))
check("the numbers of those lines are right by another route: the detectable effect is R's number for 59 degrees of freedom times the "
      "standard error, the interval and p are scipy's t; the lower limit, -0.1635 to 4 digits, is printed with one more (-0.16347) "
      "because it would end in a rounded 5", _printed_numbers)
KEYS = ["estimand", "estimate", "se", "ci_low", "ci_high", "p", "n", "statistic", "df", "null", "alpha", "power", "rejects", "detectable",
        "h0", "verdict", "method", "used"]


def _keys():
    block = DOC.split("Returns a dict (v2.12.38: keys exact):\n", 1)[1].split("\n\n", 1)[0]
    listed = [k for line in block.split("\n") if line.lstrip().startswith('"')       # Python 3.13 takes the indentation out of __doc__
              for k in re.findall(r'"(\w+)"', re.match(r'((?:"\w+"(?:, )?)+)', line.lstrip()).group(1))]
    z = quiet(1.0, 2.0, show=False)[0]
    return (list(base) == KEYS and listed == KEYS and base["n"] is None and base["df"] == 59.0 and z["df"] is None
            and "warnings" not in base and list(base["used"]) == ["reference", "alpha", "power", "null", "skill_version"]
            and base["used"] == {"reference": "t(59)", "alpha": 0.05, "power": 0.8, "null": 0.0,
                                 "skill_version": reporting.SKILL_VERSION}
            and z["used"]["reference"] == "normal" and z["method"] == "Two-sided z test of one coefficient (normal)"
            and base["estimand"] == "lagged price" and type(base["rejects"]) is bool and type(base["detectable"]) is float), (listed, list(base))


check("the result has the keys of the docstring's Returns block, all and only, in its order; n is None, df is None with the normal, "
      "there is no \"warnings\" entry (the function gives no finding), and `used` says the reference, alpha, power, the null and the skill version", _keys)

# ---------------------------------------------------------------------------------- what is refused, and what is not
nan, big = float("nan"), float("inf")
REFUSED = {"se 0": lambda: quiet(1.0, 0.0), "se negative": lambda: quiet(1.0, -0.1), "se NaN": lambda: quiet(1.0, nan),
           "se inf": lambda: quiet(1.0, big), "se a text": lambda: quiet(1.0, "0.1"), "se a list": lambda: quiet(1.0, [0.1, 0.2]),
           "se True": lambda: quiet(1.0, True), "estimate NaN": lambda: quiet(nan, 1.0), "estimate inf": lambda: quiet(big, 1.0),
           "estimate None": lambda: quiet(None, 1.0), "estimate an array": lambda: quiet(np.array([1.0, 2.0]), 1.0),
           "null NaN": lambda: quiet(1.0, 1.0, null=nan), "null a text": lambda: quiet(1.0, 1.0, null="0"),
           "df 0": lambda: quiet(1.0, 1.0, df=0), "df 0.99": lambda: quiet(1.0, 1.0, df=0.99), "df -3": lambda: quiet(1.0, 1.0, df=-3),
           "df NaN": lambda: quiet(1.0, 1.0, df=nan), "df -inf": lambda: quiet(1.0, 1.0, df=-big), "df a text": lambda: quiet(1.0, 1.0, df="59"),
           "alpha 0.0009": lambda: quiet(1.0, 1.0, alpha=0.0009), "alpha 0.21": lambda: quiet(1.0, 1.0, alpha=0.21),
           "alpha NaN": lambda: quiet(1.0, 1.0, alpha=nan), "alpha None": lambda: quiet(1.0, 1.0, alpha=None),
           "power 0.49": lambda: quiet(1.0, 1.0, power=0.49), "power 0.9991": lambda: quiet(1.0, 1.0, power=0.9991),
           "power 1": lambda: quiet(1.0, 1.0, power=1.0), "power NaN": lambda: quiet(1.0, 1.0, power=nan),
           "label empty": lambda: quiet(1.0, 1.0, label=" "), "label None": lambda: quiet(1.0, 1.0, label=None),
           "an interval that overflows": lambda: quiet(1e308, 1e308), "a detectable effect that overflows": lambda: quiet(0.0, 1e308, df=1)}
not_refused = [k for k, f in REFUSED.items() if not raises(f)]
check(f"{len(REFUSED)} calls are refused with a ValueError of the function ('detectable_effect: ...'): se, estimate, null, df, alpha, power "
      "and label out of what the docstring allows, and values that overflow", (not not_refused and len(REFUSED) == 31, not_refused))


def _accepted():
    from decimal import Decimal
    from fractions import Fraction
    ends = [det(1, 0.001, 0.5), det(1, 0.2, 0.999), det(None, 0.001, 0.999), det(None, 0.2, 0.5)]
    kinds = [quiet(v, s, df=d, show=False)[0]["detectable"] for v, s, d in (
        (np.float64(0.1), np.float32(0.5), np.int64(7)), (1, 2, 7), (Decimal("0.1"), Fraction(1, 2), 7.0), (np.array(0.1), np.array(0.5), 7))]
    tiny = quiet(4.34e-7, 5e-7, df=59, show=False)[0]
    huge = quiet(0.0, 1e300, show=False)[0]
    return (all(np.isfinite(ends)) and all(v > 0 for v in ends) and max(abs(k / kinds[1] * 4 - 1) for k in kinds[2:] + kinds[:1]) <= 1e-7
            and abs(tiny["detectable"] / (det(59) * 5e-7) - 1) <= 1e-12 and np.isfinite(huge["detectable"])), (ends, kinds)


check("accepted: the ends of the ranges (alpha 0.001 and 0.2, power 0.5 and 0.999, df 1); numpy, Decimal and Fraction numbers and 0-d "
      "arrays; a standard error of 5e-7 and one of 1e300", _accepted)


def _small_numbers_printed():
    t = quiet(0.000434, 0.0005, df=59, label="mean return")[1]
    c = stats.t.ppf(0.975, 59)
    r60 = next(r for df, a, pw, r in CELLS if (df, a, pw) == (59, 0.05, 0.8))
    return ("  mean return: 0.000434, 95% CI [-0.000566498, 0.001434]  (SE 0.0005)\n" in t and "an effect of 0.001424 or more" in t
            and f"{0.000434 - c * 0.0005:.4g}" == "-0.0005665" and f"{0.000434 - c * 0.0005:.6g}" == "-0.000566498"
            and f"{0.000434 + c * 0.0005:.4g}" == "0.001434" and f"{r60 * 0.0005:.4g}" == "0.001424"), t


check("a small estimate keeps its digits on the screen: 0.000434 with SE 0.0005 prints as such, with 4 significant digits in the upper limit "
      "and in the detectable effect (R's number times the SE) and 6 in the lower limit, which with 4 would end in a rounded 5; not as 0.0004 "
      "and 0.0000", _small_numbers_printed)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
