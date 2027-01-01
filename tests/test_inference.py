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
ok = []


def _stopped(kind, error, tb):
    """An error outside a check (the import of the module, or a call with an accepted value that came to be refused) leaves a FAIL
    line and the final line, as a failed check does; the exit code is 1 either way (reviews r1 and r2 of v2.12.38)."""
    import traceback
    traceback.print_exception(kind, error, tb)
    print(f"FAIL the file ran to its end: {kind.__name__}: {error}")
    print(f"\n{sum(ok)}/{len(ok) + 1} checks passed")


sys.excepthook = _stopped
import _console  # noqa: E402,F401
import inference as inf  # noqa: E402
import reporting  # noqa: E402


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
def _two_way():
    """60 stores and 24 months, both with their own shocks: statsmodels' interval with t, clustered in the two, against the df of the docstring."""
    g = np.random.default_rng(7)
    u, m = np.repeat(np.arange(60), 24), np.tile(np.arange(24), 60)
    x, e = (g.normal(size=60)[u] + g.normal(size=24)[m] + 2 * g.normal(size=1440) for _ in range(2))
    got = {}
    for name, groups in (("one", u), ("two", np.column_stack([u, m]))):
        fit = sm.OLS(0.1 * x + e, sm.add_constant(x)).fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
        got[name] = [d for d in (59, 23, 1438, None)
                     if np.allclose([quiet(fit.params[1], fit.bse[1], df=d)[0][k] for k in ("ci_low", "ci_high")], fit.conf_int()[1], rtol=1e-9, atol=0)]
    return got == {"one": [59], "two": [23]} and "(60 stores and 24 months: 23)" in inf.detectable_effect.__doc__, got


check("df with a standard error clustered in two ways is the smaller number of groups minus 1, as the docstring says: with 60 stores and 24 "
      "months the interval equals statsmodels' (use_t=True) with df = 23 and not with 59; with the stores alone, with 59", _two_way)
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
           "an interval that overflows": lambda: quiet(1e308, 1e308), "a detectable effect that overflows": lambda: quiet(0.0, 1e308, df=1),
           # review r1 of v2.12.38
           "df 1.0001e12": lambda: quiet(1.0, 1.0, df=1.0001e12), "df 1e306": lambda: quiet(1.0, 1.0, df=1e306),
           "a statistic that overflows": lambda: quiet(1e300, 1e-300, df=5), "se below the smallest normal float": lambda: quiet(0.0, 5e-320),
           "label of two lines": lambda: quiet(1.0, 1.0, label="price\nlagged"), "estimate masked": lambda: quiet(np.ma.masked, 1.0),
           "se a time difference": lambda: quiet(1.0, np.timedelta64(1, "s")), "null a date": lambda: quiet(1.0, 1.0, null=np.datetime64("2026-01-01")),
           "se 1e-310, estimate 0": lambda: quiet(0.0, 1e-310), "label ending in a line break": lambda: quiet(1.0, 1.0, label="price\n"),
           "label with a carriage return": lambda: quiet(1.0, 1.0, label="price\rlagged"),
           "label with a line separator": lambda: quiet(1.0, 1.0, label="price\u2028lagged"),
           "estimate a masked 0-d array": lambda: quiet(np.ma.masked_array(0.3, mask=True), 1.0)}
not_refused = [k for k, f in REFUSED.items() if not raises(f)]
check(f"{len(REFUSED)} calls are refused with a ValueError of the function ('detectable_effect: ...'): se, estimate, null, df, alpha, power "
      "and label out of what the docstring allows (a masked value or 0-d array, a date, a subnormal standard error and a label "
      "with any line break among them), and values that overflow", (not not_refused and len(REFUSED) == 44, not_refused))


def _accepted():
    from decimal import Decimal
    from fractions import Fraction
    ends = [det(1, 0.001, 0.5), det(1, 0.2, 0.999), det(None, 0.001, 0.999), det(None, 0.2, 0.5)]
    kinds = [quiet(v, s, df=d, show=False)[0]["detectable"] for v, s, d in (
        (np.float64(0.1), np.float32(0.5), np.int64(7)), (1, 2, 7), (Decimal("0.1"), Fraction(1, 2), 7.0), (np.array(0.1), np.array(0.5), 7))]
    tiny = quiet(4.34e-7, 5e-7, df=59, show=False)[0]
    huge = quiet(0.0, 1e300, show=False)[0]
    single = [quiet(1.0, 1.0, df=d, alpha=np.float32(a), power=np.float32(pw), show=False)[0] for d, a, pw in ((1e12, 0.2, 0.999), (1, 0.001, 0.5))]
    return (all(np.isfinite(ends)) and all(v > 0 for v in ends) and max(abs(k / kinds[1] * 4 - 1) for k in kinds[2:] + kinds[:1]) <= 1e-7
            and abs(tiny["detectable"] / (det(59) * 5e-7) - 1) <= 1e-12 and np.isfinite(huge["detectable"])
            and [(r["alpha"], r["power"]) for r in single] == [(0.2, 0.999), (float(np.float32(0.001)), 0.5)]
            and abs(single[0]["detectable"] / det(None, 0.2, 0.999) - 1) <= 1e-9
            and quiet(np.ma.array(0.3), 1.0, show=False)[0]["estimate"] == 0.3
            and quiet(0.3, 1.0, label="price\tlagged")[1].split("\n")[2].startswith("  price\tlagged: 0.30, 95% CI [")), (
        ends, kinds, [(r["alpha"], r["power"]) for r in single])


check("accepted: the ends of the ranges (alpha 0.001 and 0.2, power 0.5 and 0.999, df 1 and 1e12), also when alpha and power are a bound "
      "in single precision that falls outside (np.float32(0.2) is 0.2000000030 and np.float32(0.999) 0.9990000129: the result says 0.2 and "
      "0.999); numpy, Decimal and Fraction numbers and 0-d arrays, a masked array with no mask too; a label with a tab, which is one "
      "line; a standard error of 5e-7 and one of 1e300", _accepted)


def _small_numbers_printed():
    t = quiet(0.000434, 0.0005, df=59, label="mean return")[1]
    c = stats.t.ppf(0.975, 59)
    r60 = next(r for df, a, pw, r in CELLS if (df, a, pw) == (59, 0.05, 0.8))
    return ("  mean return: 0.000434, 95% CI [-0.000566, 0.001434]  (SE 0.0005)\n" in t and "an effect of 0.001424 or more" in t
            and f"{0.000434 - c * 0.0005:.6f}" == "-0.000566" and f"{0.000434 + c * 0.0005:.6f}" == "0.001434"
            and f"{r60 * 0.0005:.6f}" == "0.001424"), t


check("a small estimate keeps its digits on the screen: 0.000434 with SE 0.0005 prints as such, the limits and the detectable effect (R's "
      "number times the SE) with 6 decimals, the third significant digit of the standard error; not as 0.0004 and 0.0000",
      _small_numbers_printed)


# ---------------------------------------------------------------------------------- review r1 of v2.12.38: what is printed off 5% and 80%
def r_cell(df, a, pw):
    return next(r for d_, a_, p_, r in CELLS if (d_, a_, p_) == (df, a, pw))


def _levels_printed():
    """alpha 0.001 with power 0.999, the ends the docstring names: the whole text, its numbers by another route (scipy's t for the limits,
    R's cell for the detectable effect). Then a level and a power that are not whole percentages."""
    res, t = quiet(-0.0302, 0.0666, df=59, alpha=0.001, power=0.999, label="lagged price")
    c = stats.t.ppf(1 - 0.0005, 59)
    lo, hi, d = f"{-0.0302 - c * 0.0666:.4f}", f"{-0.0302 + c * 0.0666:.4f}", f"{r_cell(59, 0.001, 0.999) * 0.0666:.4f}"
    want = ("\nTwo-sided t test of one coefficient (t(59))\n"
            f"  lagged price: -0.0302, 99.9% CI [{lo}, {hi}]  (SE 0.0666)\n"
            "  Verdict: does not reject H0 (lagged price = 0) at the 0.1% level (p = 0.6519), which is not evidence that H0 is true: with "
            f"99.9% power this test would detect an effect of {d} or more in absolute value. Report the interval and that number with the "
            "result\n")
    res2, t2 = quiet(-0.0302, 0.0666, df=59, alpha=0.05 / 3, power=0.625)
    res3, t3 = quiet(-1.155359, 0.0613, df=59, alpha=0.001, label="log price")
    return (t == want and (lo, hi, d) == ("-0.2608", "0.2004", "0.4459") and (res["alpha"], res["power"]) == (0.001, 0.999)
            and (res["used"]["alpha"], res["used"]["power"]) == (0.001, 0.999)
            and ", 98.33% CI [" in t2 and " at the 1.667% level (p = 0.6519)" in t2 and ": with 62.5% power this test would detect" in t2
            and (res2["alpha"], res2["power"], res2["used"]["alpha"], res2["used"]["power"]) == (0.05 / 3, 0.625, 0.05 / 3, 0.625)
            and ", 99.9% CI [" in t3 and t3.endswith("  Verdict: rejects H0 (log price = 0) at the 0.1% level (p = 1.198e-26)\n")
            and [inf._pct(x) for x in (0.05, 0.001, 0.999, 0.2, 0.5, 0.8, 0.025, 0.975, 0.01, 0.99, 0.1, 0.9, 1 - 0.001, 1 - 0.2)]
            == ["5%", "0.1%", "99.9%", "20%", "50%", "80%", "2.5%", "97.5%", "1%", "99%", "10%", "90%", "99.9%", "80%"]), (t, t2, t3)


check("the level, the level of the interval and the power are printed as given, not as whole percentages: alpha 0.001 with power 0.999 "
      "prints '99.9% CI', 'at the 0.1% level' and 'with 99.9% power' (word for word, the numbers by another route), alpha 0.05/3 with power "
      "0.625 prints 98.33%, 1.667% and 62.5%, a test that rejects at 0.1% says so; the result and `used` carry the alpha and the power given",
      _levels_printed)


def _rejecting_line():
    res, t = quiet(-1.155359, 0.0613, df=59, label="log price")
    c = stats.t.ppf(0.975, 59)
    lo, hi, p = f"{-1.155359 - c * 0.0613:.4f}", f"{-1.155359 + c * 0.0613:.4f}", f"{2 * stats.t.sf(1.155359 / 0.0613, 59):.4g}"
    want = ("\nTwo-sided t test of one coefficient (t(59))\n"
            f"  log price: -1.1554, 95% CI [{lo}, {hi}]  (SE 0.0613)\n"
            f"  Verdict: rejects H0 (log price = 0) at the 5% level (p = {p})\n")
    res1, t1 = quiet(-1.155359, 0.0613, df=59, null=-1.0, label="log price")
    p1 = f"{2 * stats.t.sf(0.155359 / 0.0613, 59):.4g}"
    return (t == want and (lo, hi, p) == ("-1.2780", "-1.0327", "1.198e-26") and "detect" not in t and res["rejects"]
            and t1.endswith(f"  Verdict: rejects H0 (log price = -1) at the 5% level (p = {p1})\n") and p1 == "0.01394"), (t, t1)


check("a test that rejects prints its three lines, word for word: the limits with the 4 decimals the standard error 0.0613 gives them "
      "(-1.2780, not -1.278), the p-value by scipy's t (1.198e-26; 0.01394 against -1), and no detectable effect", _rejecting_line)


def _null_and_reference_text():
    res, t = quiet(1.2, 0.4, df=20, null=1.0)
    res2, t2 = quiet(1.0, 2.0, df=7, null=1.0000004)
    res3, t3 = quiet(0.1, 0.4, df=1234567.89, null=-0.0)
    d = f"{det(20) * 0.4:.3f}"
    return (f"H0 (effect = 1) at the 5% level" in t and f"this test would detect a difference from 1 of {d} or more" in t
            and res["used"]["null"] == 1.0 and res["null"] == 1.0 and res["h0"] == "effect = 1"
            and abs(res["statistic"] - 0.5) <= 1e-12 and res2["h0"] == "effect = 1.0000004" and "a difference from 1.0000004 of " in t2
            and res3["h0"] == "effect = 0" and "would detect an effect of " in t3 and "(t(1234567.89))" in t3
            and res3["used"]["reference"] == "t(1234567.89)"), (t, t2, t3)


check("the null and the reference are printed as given: a positive null reads 'a difference from 1' (and `used` carries it), 1.0000004 is "
      "not printed as 1, -0.0 is 0 and reads 'an effect', and 1234567.89 degrees of freedom are 't(1234567.89)'", _null_and_reference_text)


def _digits_by_se():
    c = stats.t.ppf(0.975, 12345.6)
    _, big_ = quiet(1234567.2, 50, df=12345.6, null=1234567.89)
    lo, hi, d = f"{1234567.2 - c * 50:.1f}", f"{1234567.2 + c * 50:.1f}", f"{det(12345.6) * 50:.1f}"
    _, whole = quiet(123456.0, 4321.0)
    z = stats.norm.ppf(0.975)
    _, small = quiet(3.2e-11, 3.7e-11, df=30)
    c59 = stats.t.ppf(0.975, 59)
    _, five_est = quiet(0.12346, 0.0666, df=59)                      # 0.1235 to 4 decimals: a 5 that rounding put there
    _, five_hi = quiet(0.40246 - c59 * 0.0666, 0.0666, df=59)        # the upper limit is 0.40246
    _, zero = quiet(-1e-9, 0.0666, df=59)
    return (f"  effect: 1234567.2, 95% CI [{lo}, {hi}]  (SE 50)\n" in big_ and (lo, hi, d) == ("1234469.2", "1234665.2", "140.1")
            and f"a difference from 1234567.89 of {d} or more" in big_
            and f"  effect: 123456, 95% CI [{123456 - z * 4321:.0f}, {123456 + z * 4321:.3f}]  (SE 4321)\n" in whole
            and f"{123456 + z * 4321:.3f}" == "131925.004"
            and "  effect: 3.2e-11, 95% CI [-4.36e-11, 1.076e-10]  (SE 3.7e-11)\n" in small
            and "  effect: 0.12346, 95% CI [" in five_est and f"{0.12346:.4f}" == "0.1235"
            and ", 0.40246]  (SE 0.0666)\n" in five_hi and "  effect: 0.0000, 95% CI [-0.1333, 0.1333]" in zero), (big_, whole, small, five_est, five_hi, zero)


check("the estimate and the limits are printed down to the third significant digit of the standard error, whatever their size: 1234567.2 "
      "with SE 50 keeps its decimal (limits 1234469.2 and 1234665.2 by scipy's t, not 1.234e+06), 123456 with SE 4321 is printed whole (its upper limit, 131925.004, with the digits that show the side of "
      "the 5), "
      "3.2e-11 with SE 3.7e-11 in significant digits; an estimate and an upper limit that would end in a rounded 5 get one digit more "
      "(0.12346, 0.40246); an estimate of -1e-9 with SE 0.0666 is 0.0000, without the sign", _digits_by_se)


def _docstring_limits():
    flat = " ".join(DOC.split())
    m = re.search(r"df below ([\d.e]+) or above ([\d.e]+) \(there, df=None\), alpha outside \[([\d.]+), ([\d.]+)\], power outside "
                  r"\[([\d.]+), ([\d.]+)\]", flat)
    d0, d1, a0, a1, p0, p1 = (float(x) for x in m.groups())
    inside_ok = all(np.isfinite(quiet(1.0, 1.0, df=d, alpha=a, power=pw, show=False)[0]["detectable"])
                    for d, a, pw in ((d0, a0, p0), (d1, a1, p1), (d0, a1, p0), (d1, a0, p1)))
    outside = [lambda: quiet(1.0, 1.0, df=d0 * 0.999), lambda: quiet(1.0, 1.0, df=d1 * 1.001), lambda: quiet(1.0, 1.0, alpha=a0 * 0.999),
               lambda: quiet(1.0, 1.0, alpha=a1 * 1.001), lambda: quiet(1.0, 1.0, power=p0 * 0.999), lambda: quiet(1.0, 1.0, power=p1 * 1.0005)]
    return ((d0, d1, a0, a1, p0, p1) == (1.0, 1e12, 0.001, 0.2, 0.5, 0.999) and inside_ok and all(raises(f) for f in outside)
            and "with a standard error clustered in G groups, G - 1; clustered in two ways, the smaller of the two numbers of groups, minus 1" in flat
            and "with a classical one, the residual degrees of freedom" in flat
            and "Nor is it a bound on the coefficient" in flat), m.groups()


check("the limits the docstring gives are the code's: df from 1 to 1e12, alpha from 0.001 to 0.2 and power from 0.5 to 0.999 are taken at "
      "both ends and refused just outside; it says G - 1 for G clusters, and that the detectable effect is not a bound on the coefficient",
      _docstring_limits)


# ---------------------------------------------------------------------------------- power_curve and n_for_power (v2.12.38)
# The power of the t test was scipy's noncentral t, which returns no number for some cells (scipy 1.18.1: a power of 1 among them), and
# n_for_power stopped at an n that was too small. It is now the integral of the function above, for the three alternatives.
def tail_by_chi2(nc, df, c, two_sided):
    """P(T > c), or P(|T| > c), as power_by_chi2: the mean over S of the normal tail (or tails), over the density of S, normalized."""
    lo, hi = (math.sqrt(q / df) for q in (stats.chi2.ppf(1e-18, df), stats.chi2.isf(1e-18, df)))
    d = lambda s: 2 * df * s * stats.chi2.pdf(df * s * s, df)  # noqa: E731
    f = lambda s: d(s) * (stats.norm.sf(c * s - nc) + (stats.norm.cdf(-c * s - nc) if two_sided else 0.0))  # noqa: E731
    pts = sorted({x for x in (nc / c, 1.0) if lo < x < hi})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        num, den = (integrate.quad(h, lo, hi, points=pts, epsabs=1e-13, epsrel=1e-13, limit=2000)[0] for h in (f, d))
    return num / den


def curve(effect, n, **k):
    return float(inf.power_curve(effect, n, show=False, **k)["power"].iloc[0])


def design_of(design, n, effect):
    """Degrees of freedom and noncentrality of the design (sd 1, groups of the same size), written here."""
    return (n - 1, effect * math.sqrt(n)) if design == "one_sample" else (2 * n - 2, effect / math.sqrt(2 / n))


pc_r = [(k, curve(r / math.sqrt(k[0] + 1), k[0] + 1, design="one_sample", alpha=k[1]), k[2]) for k, r in inside]
pc_bad = [x for x in pc_r if not same(x[1], x[2], 1e-9)]
check("power_curve: R power.t.test(strict = TRUE), relative 1e-9: at the effect R gives for each of the 116 cells within its limit, the "
      "power of the one-sample two-sided t test with n = df + 1 is the power R was asked for", (not pc_bad and len(pc_r) == 116, pc_bad[:3]))
PGRID = [(design, alt, n, e, a) for design in ("one_sample", "two_sample") for alt in ("two-sided", "greater", "less")
         for n in (2, 5, 20, 50, 400) for e in (-1.0, 0.0, 0.3, 1.0, 2.5) for a in (0.001, 0.05)]


def _curve_grid():
    worst, nct_worst, nct_none = (0.0, None), (0.0, None), 0
    for design, alt, n, e, a in PGRID:
        df, nc = design_of(design, n, e)
        c = stats.t.ppf(1 - a / 2, df) if alt == "two-sided" else stats.t.ppf(1 - a, df)
        mine = curve(e, n, design=design, alternative=alt, alpha=a)
        if not (np.isfinite(mine) and 0 <= mine <= 1):
            return False, ("not a probability", design, alt, n, e, a, mine)
        ref = tail_by_chi2(-nc if alt == "less" else nc, df, c, alt == "two-sided")
        worst = max(worst, (abs(mine - ref), (design, alt, n, e, a)), key=lambda x: x[0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sp = (stats.nct.sf(c, df, nc) + stats.nct.cdf(-c, df, nc) if alt == "two-sided" else stats.nct.sf(c, df, nc) if alt == "greater"
                  else stats.nct.cdf(-c, df, nc))
        if np.isfinite(sp):
            nct_worst = max(nct_worst, (abs(mine - sp), (design, alt, n, e, a)), key=lambda x: x[0])
        else:
            nct_none += 1
    print("   power_curve: scipy's noncentral t returns no number in", nct_none, "of", len(PGRID), "cells of the grid")
    return worst[0] <= 1e-10 and nct_worst[0] <= 1e-9 and len(PGRID) == 300, (worst, nct_worst)


check("power_curve gives a probability in the 300 cells of a grid (one and two samples, the three alternatives, n from 2 to 400, effects "
      "from -1 to 2.5 SD, alpha 0.001 and 0.05), equal to 1e-10 to the integral over the chi-square density written in this test, and to "
      "1e-9 to scipy's noncentral t where it returns a number", _curve_grid)


def _curve_was_nan():
    t = inf.power_curve([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], [10, 20, 50], design="two_sample", show=False)
    high = {(n, e): float(t[(t.n == n) & (t.effect == e)]["power"].iloc[0]) for n, e in ((20, 3.0), (50, 2.0), (50, 2.5))}
    edge = float(inf.power_curve(0.5, 1, design="one_sample", show=False)["power"].iloc[0])
    return (len(t) == 18 and bool(np.isfinite(t["power"]).all()) and all(1 - 1e-12 <= v <= 1 for v in high.values())
            and bool(((t["power"] + t["beta"] - 1).abs() <= 1e-15).all()) and np.isnan(edge)
            and abs(curve(0.3, 20, alternative="less") - curve(-0.3, 20, alternative="greater")) <= 1e-15
            and abs(curve(0.3, 20, alpha=0.05) - curve(0.3, 20, alpha=0.025, alternative="greater")
                    - curve(0.3, 20, alpha=0.025, alternative="less")) <= 1e-14
            and inf._t_power(0.7, 5, 0.0, two_sided=True) == 1.0 and inf._t_power(0.7, 5, -1.0, two_sided=True) == 1.0
            and abs(inf._t_power(0.7, 5, 0.0) - stats.norm.cdf(0.7)) <= 1e-15
            and abs(curve(0.3, 20, alpha=0.6, alternative="greater") - stats.nct.sf(stats.t.ppf(0.4, 38), 38, 0.3 / math.sqrt(0.1))) <= 1e-9), (high, edge)


check("power_curve returns a number where scipy 1.18.1's noncentral t returned none: effects 0.5 to 3 SD with 10, 20 and 50 a group are 18 "
      "powers, 1 to 1e-12 with (20, 3), (50, 2) and (50, 2.5); 'less' mirrors 'greater', the two tails at alpha/2 add up to the two-sided "
      "power, a critical value of 0 or below (alpha 0.6, one-sided) is handled (two-sided, such a test always rejects), and n = 1 in one "
      "sample, which has no degrees of freedom, "
      "is NaN as the docstring says", _curve_was_nan)


def _n_for_power():
    known = inf.n_for_power(0.5, power=0.999, alpha=0.001, show=False)
    bad = []
    for design in ("two_sample", "one_sample"):
        for alt in ("two-sided", "greater"):
            for e in (0.2, 0.5, 0.8):
                for pw in (0.8, 0.9, 0.99, 0.999):
                    for a in (0.05, 0.001):
                        r = inf.n_for_power(e, power=pw, alpha=a, design=design, alternative=alt, show=False)
                        at = []
                        for n in (r["n"], r["n"] - 1):
                            df, nc = design_of(design, n, e)
                            c = stats.t.ppf(1 - a / 2, df) if alt == "two-sided" else stats.t.ppf(1 - a, df)
                            at.append(tail_by_chi2(nc, df, c, alt == "two-sided") if df >= 1 else 0.0)
                        if not (at[0] >= pw > at[1] and r["power"] >= pw and abs(r["power"] - at[0]) <= 1e-10):
                            bad.append((design, alt, e, pw, a, r["n"], r["power"], at))
    return known["n"] == 329 and known["power"] >= 0.999 and not bad, (known["n"], known["power"], bad[:3])


check("n_for_power returns the smallest n that reaches the power, by the integral over the chi-square density written in this test: the "
      "power at n is the target or more and at n - 1 below it, in 96 cells (one and two samples, two-sided and one-sided, effects 0.2 to "
      "0.8 SD, power 0.8 to 0.999, alpha 0.05 and 0.001); 329 a group for 0.5 SD with power 0.999 at alpha 0.001, where it returned 281 "
      "with scipy 1.18.1's noncentral t (power 0.9954)", _n_for_power)



def _n_search():
    z = statistics.NormalDist()
    bad = []
    for design, alt, e in [(d, a, e) for d in ("two_sample", "one_sample") for a in ("two-sided", "greater") for e in (3.0, 5.0, 10.0, 30.0)]:
        r = inf.n_for_power(e, design=design, alternative=alt, show=False)
        at = []
        for n in (r["n"], r["n"] - 1):
            df, nc = design_of(design, n, e)
            c = stats.t.ppf(0.975, df) if alt == "two-sided" else stats.t.ppf(0.95, df)
            at.append(tail_by_chi2(nc, df, c, alt == "two-sided") if df >= 1 else 0.0)
        if not (at[0] >= 0.8 > at[1] and 2 <= r["n"] <= 4):
            bad.append((design, alt, e, r["n"], at))
    capped = [inf.n_for_power(0.43, max_n=m, show=False)["n"] for m in (86, 100, 127, 128, 10 ** 6)]
    try:
        inf.n_for_power(0.43, max_n=85, show=False)
        refused = "no error"
    except ValueError as err:
        refused = str(err)
    large = inf.n_for_power(0.004733, show=False)
    crit = z.inv_cdf(0.975)

    def z_power(n):                               # the two tails: the far one is 1e-6 here, and moves n by 2
        return z.cdf(0.004733 * math.sqrt(n / 2) - crit) + z.cdf(-0.004733 * math.sqrt(n / 2) - crit)
    nz = math.ceil(2 * ((crit + z.inv_cdf(0.8)) / 0.004733) ** 2)                 # one tail: an n that is enough for the z test
    while z_power(nz - 1) >= 0.8:
        nz -= 1                                   # the z test's smallest n; the t test needs it or 1 or 2 more
    uneven = [inf.n_for_power(e, ratio=1.5, show=False) for e in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)]
    return (not bad and capped == [86] * 5 and refused == "power 0.8 not reached with n up to max_n = 85"
            and 524288 < nz <= large["n"] <= nz + 2 and z_power(nz) >= 0.8 > z_power(nz - 1)
            and large["power"] >= 0.8 > curve(0.004733, large["n"] - 1)
            and any(r["n"] % 2 for r in uneven) and all(r["n_total"] == r["n"] + math.ceil(1.5 * r["n"]) for r in uneven)), (
        bad[:3], capped, refused, large["n"], nz, [(r["n"], r["n_total"]) for r in uneven])


check("n_for_power searches from n = 2 up to max_n, included: with effects of 3 to 30 SD the n is 2 to 4 and the smallest by the integral "
      "of this test (16 cells); 0.43 SD needs 86 a group and gets it with max_n = 86, 100 and 127, where it was refused below 128, and "
      "with max_n = 85 the error says that no n up to max_n reaches the power; 0.004733 SD, refused before with the default max_n, gets "
      "the smallest n of the z test by its two-tailed closed form (standard library) or 1 or 2 more, above 524288, with the power below "
      "the target at n - 1; n_total is n + ceil(ratio * n)",
      _n_search)


def _max_n():
    """max_n as a budget divided by a cost gives it. The search is counted: one that does not end is a FAIL, not a test that hangs."""
    curve_of, calls, got = inf.power_curve, [0], {}

    def counted(*a, **k):
        calls[0] += 1
        if calls[0] > 200:
            raise RuntimeError("the search does not end")
        return curve_of(*a, **k)

    def smallest(e, **k):
        calls[0] = 0
        try:
            return inf.n_for_power(e, show=False, **k)["n"]
        except (ValueError, RuntimeError) as err:
            return str(err)
    inf.power_curve = counted
    try:
        for e, m, pw in ((0.43, 86.5, 0.8), (0.43, 86.0, 0.8), (0.43, 100.7, 0.8), (0.43, 127.99, 0.8), (0.43, math.inf, 0.8), (30, 2, 0.8), (30, 2.5, 0.8),
                         (0.43, 85.9, 0.8), (0.43, 2, 0.9), (30, 1, 0.8), (30, 1.9, 0.8), (30, 1.97, 0.8), (30, 0, 0.8), (30, -5, 0.8), (30, math.nan, 0.8)):
            got[(e, str(m))] = smallest(e, max_n=m, power=pw)
        rng, wrong = np.random.default_rng(39), []
        for m in rng.uniform(80, 172, 60):                       # the smallest n is 86: found when max_n reaches it, refused when not
            n = smallest(0.43, max_n=m)
            if n != (86 if m >= 86 else f"power 0.8 not reached with n up to max_n = {math.floor(m)}"):
                wrong.append((m, n))
        far = [smallest(0.003, max_n=m) for m in (5e6, 1744193.9, math.inf)]                 # beyond the default of max_n
        others = [smallest(0.1, max_n=1571.5) == 1571, *(smallest(0.3, design=d, max_n=90.5) == 90 for d in ("one_sample", "paired"))]
    finally:
        inf.power_curve = curve_of
    norm, nz, top = statistics.NormalDist(), 2, 4_000_000
    crit = norm.inv_cdf(0.975)
    while top - nz > 1:                                 # the z test, both tails, by the standard library: the t test needs 1 more here
        mid = (nz + top) // 2
        d = 0.003 * math.sqrt(mid / 2)
        nz, top = (mid, top) if norm.cdf(d - crit) + norm.cdf(-d - crit) < 0.8 else (nz, mid)
    others.append(far == [1744193] * 3 and top == 1744192)
    low = {(30, m): f"max_n must be 2 or more (the search starts at n = 2), not {m}" for m in ("1", "1.9", "1.97", "0", "-5", "nan")}
    want = {**{(0.43, m): 86 for m in ("86.5", "86.0", "100.7", "127.99", "inf")}, (30, "2"): 2, (30, "2.5"): 2,
            (0.43, "85.9"): "power 0.8 not reached with n up to max_n = 85", (0.43, "2"): "power 0.9 not reached with n up to max_n = 2", **low}
    return got == want and not wrong and all(others), ({k: v for k, v in got.items() if v != want.get(k)}, wrong[:3], others, far, top)


check("n_for_power with a max_n that is not a whole number ends (in v2.12.38 86.5 and 85.9 did not): 0.43 SD, which needs 86 a group, gets it "
      "with 86.5, 100.7, 127.99 and infinity and with each of 60 random max_n between 80 and 172 that reaches 86, and is refused by the "
      "others with the whole number in the error; so do 0.1 SD with 1571.5, 0.3 SD in one sample and in pairs with 90.5, and 0.003 SD "
      "(1744193) with 5e6 and infinity; a max_n below 2, or NaN, is refused and gives no n of 2 above it", _max_n)


def _n_dict():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = inf.n_for_power(0.123456, power=0.975, max_n=10 ** 5)
    return (r["effect"] == 0.123456 and r["target_power"] == 0.975 and r["method"].endswith("smallest n with power >= 0.975")
            and out.getvalue().startswith("\nTo detect a difference of 0.123456 (d = 0.123) with power 97.5% ")), (r, out.getvalue())


check("n_for_power returns and prints the effect and the target power as given, and names the target in `method` (0.975, not 98%)", _n_dict)


def _n_line():
    def line(*a, **k):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            inf.n_for_power(*a, **k)
        return buf.getvalue()
    return (line(0.5, power=0.999, alpha=0.001) == "\nTo detect a difference of 0.5 (d = 0.5) with power 99.9% at alpha 0.001: n = 329 per group (power 0.999)\n"
            and "with power 99.99% at alpha 0.05: n = 259 per group (power 0.9999)" in line(0.5, power=0.9999)
            and "with power 97.5% at alpha 0.0005: n = 240 per group (power 0.975" in line(0.5, power=0.975, alpha=0.0005)
            and line(0.5) == "\nTo detect a difference of 0.5 (d = 0.5) with power 80% at alpha 0.05: n = 64 per group (power 0.8015)\n"
            and "(d = 0.00473) with power 80%" in line(0.004733, max_n=2 ** 21)
            and "n = 34 observations (power " in line(0.5, design="one_sample") and line(0.5, show=False) == ""
            and "n = 34 pairs (power " in line(0.5, design="paired") and "a difference of 1 (d = 0.5) with" in line(1.0, sd=2.0)
            and "a difference of -0.5 (d = -0.5) with" in line(-0.5)), line(0.5, power=0.999, alpha=0.001)


check("n_for_power prints the target power as given, not as a whole percentage: 'with power 99.9%' for 0.999 at alpha 0.001 (the line word "
      "for word, with n = 329 and the power reached), 99.99% and 97.5%; the standardized effect with 3 significant digits (0.00473, not "
      "0.005), with its sign and apart from the effect when sd is not 1; pairs and observations by their names; show=False prints nothing", _n_line)


def _n_line_ratio():
    """v2.12.41 (INF-11): with groups of different size the line gives the two sizes and the total. With ratio 4 the first is the
    smallest whose power, by statsmodels with those two sizes, reaches the target. With ratio 0.4 the function searches with a second
    group of 0.4 n, a fraction, and prints its ceiling: the sizes printed reach the target by statsmodels, and here the first is one
    above the smallest that does (111 and 45 reach it too; the power printed is that of 112 and 44.8). With other ratios it can be two
    above, and the ceiling of ratio * n in floating point can be one more than the exact product: not corrected in v2.12.41."""
    from statsmodels.stats.power import TTestIndPower
    def line(*a, **k):
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            r = inf.n_for_power(*a, **k)
        return buf.getvalue(), r
    t4, r4 = line(0.5, ratio=4)
    t04, r04 = line(0.5, ratio=0.4)
    t1, r1 = line(0.5, ratio=0.999)
    pw = TTestIndPower().power
    first4 = next(n for n in range(2, 500) if pw(0.5, nobs1=n, alpha=0.05, ratio=4.0) >= 0.8)
    pw04 = lambda n: pw(0.5, nobs1=n, alpha=0.05, ratio=np.ceil(0.4 * n) / n)          # noqa: E731
    return (t4 == "\nTo detect a difference of 0.5 (d = 0.5) with power 80% at alpha 0.05: n = 40 in the first group and 160 in the "
                  "second (ratio 4), 200 in all (power 0.8036)\n"
            and (r4["n"], r4["n_total"]) == (first4, 5 * first4) == (40, 200)
            and t04 == "\nTo detect a difference of 0.5 (d = 0.5) with power 80% at alpha 0.05: n = 112 in the first group and 45 in "
                       "the second (ratio 0.4), 157 in all (power 0.8026)\n"
            and (r04["n"], r04["n_total"]) == (112, 112 + int(np.ceil(0.4 * 112))) == (112, 157) and pw04(112) >= 0.8 > pw04(110)
            and "per group" not in t4 + t04
            and ": n = 64 per group (power " in t1 and r1["n_total"] == 128), (t4, t04, t1, first4, pw04(112), pw04(110))


check("n_for_power with groups of different size prints the size of each group and the total (v2.12.41: it said 'n = 40 per "
      "group' with a second group of 160); the sizes are the ones statsmodels' power confirms; equal sizes keep 'per group'",
      _n_line_ratio)


def _limit_side():
    z, out = statistics.NormalDist().inv_cdf(0.975), []
    for est, null, low, verdict in ((0.1957, 0.0, "-0.0003", "does not reject"), (0.1963, 0.0, "0.0003", "rejects"),
                                    (1.1957, 1.0, "0.9997", "does not reject"), (1.1963, 1.0, "1.0003", "rejects")):
        r, text = quiet(est, 0.1, label="slope", null=null)
        lines = text.split("\n")
        out.append((lines[2] == f"  slope: {est:.3f}, 95% CI [{low}, {est + 0.196:.3f}]  (SE 0.1)" and lines[3].startswith(f"  Verdict: {verdict} H0 (slope = {null:g})")
                    and (est - z * 0.1 > null) == r["rejects"] and abs(float(low) - (est - z * 0.1)) < 5e-5, lines[2]))
    t59 = stats.t.ppf(0.975, 59)
    for limit, null, side, df, text, verdict in (
            (0.0003, 0.0, 1, None, "0.0003", "does not reject"), (-0.0003, 0.0, 1, None, "-0.0003", "rejects"),            # the upper limit
            (0.00002, 0.0, 0, None, "0.00002", "rejects"), (0.0000002, 0.0, 0, None, "0.0000002", "rejects"),              # 2 and 4 steps more
            (0.12344, 0.1234, 0, None, "0.12344", "rejects"), (0.12336, 0.1234, 0, None, "0.12336", "does not reject"),
            (1.0003, 1.0, 1, None, "1.0003", "does not reject"), (-1.0003, -1.0, 0, None, "-1.0003", "does not reject"),
            (0.0003, 0.0, 0, 59, "0.0003", "rejects"), (-0.0003, 0.0, 0, 59, "-0.0003", "does not reject")):
        crit = z if df is None else t59
        r, screen = quiet(limit - crit * 0.1 if side else limit + crit * 0.1, 0.1, df=df, label="slope", null=null)
        lines = screen.split("\n")
        shown = re.search(r"CI \[(\S+), (\S+)\]", lines[2]).group(1 + side)
        out.append((shown == text and lines[3].startswith(f"  Verdict: {verdict} H0 (slope = {null:g})"), lines[2]))
    usual = quiet(0.5, 0.1, label="slope")[1].split("\n")[2]
    return all(o[0] for o in out) and usual == "  slope: 0.500, 95% CI [0.304, 0.696]  (SE 0.1)", ([o[1] for o in out], usual)


check("a limit of the interval that would read as the null gets the decimals that show its side: with SE 0.1, the lower limit of 0.1957 "
      "is printed -0.0003 (the test does not reject) and that of 0.1963 is 0.0003 (it rejects), not 0.000 both; the same around a null "
      "of 1 (0.9997 and 1.0003), to the upper limit, to limits that need more decimals (0.00002, 0.0000002), to a null of 0.1234 (0.12344 "
      "and 0.12336, not 0.1234 both) and of -1, and with 59 degrees of freedom; the limits by the normal quantile of the standard library; a limit away from the null keeps 3 decimals",
      _limit_side)


def _nan_and_infinite():
    nan = float("nan")
    return (all(math.isnan(v) for v in (inf._two_sided_power(nan, 38, 2.02), inf._two_sided_power(nan, 38, 2.02, upper_only=True),
                                        inf._two_sided_power(1.0, nan, 2.0), inf._two_sided_power(1.0, 38, nan), inf._t_power(nan, 38, 2.02),
                                        inf._t_power(1.0, 38, nan), inf._t_power(nan, 38, 0.0, two_sided=True), curve(nan, 20),
                                        curve(nan, 20, alternative="greater")))
            and inf._t_power(1.0, 5, math.inf) == 0.0 and inf._t_power(1.0, 5, math.inf, two_sided=True) == 0.0
            and inf._t_power(1.0, 5, -math.inf) == 1.0 and 1 - 1e-12 <= inf._two_sided_power(40.0, 5, 2.0) <= 1.0
            and all(0.0 <= curve(e, n) <= 1.0 for e in (2.0, 2.5, 3.0, 6.0) for n in (20, 50, 400)))


check("a NaN in the effect, the degrees of freedom or the critical value gives NaN, in the integral and in power_curve, not a power of 1 "
      "or the normal's; an infinite critical value gives 0 (1 when it is minus infinity, one-sided); the power never exceeds 1",
      _nan_and_infinite)


def _screen_edges():
    def line(*a, **k):
        return quiet(*a, **k)[1].split("\n")[2]
    det02 = quiet(0.1, 0.2, df=59)
    return (line(4e-7, 1.23e-5) == "  effect: 0.0000004, 95% CI [-0.0000237, 0.00002451]  (SE 1.23e-05)"
            and line(1e7, 50.0).startswith("  effect: 10000000.0, 95% CI [9999902.0, 10000098.0]")
            and line(1.23456789e-5, 1e-12).startswith("  effect: 1.23456789e-05, 95% CI [")
            and line(0.0, 1e-9).startswith("  effect: 0, 95% CI [-1.96e-09, 1.96e-09]")
            and f"of {det(59) * 0.2:.3f} or more" in det02[1] and f"of {det(59) * 0.2:.4f} or more" not in det02[1]
            and quiet(1.0, 0.5, null=1.00000000004)[0]["h0"] == "effect = 1.00000000004"), (
        line(4e-7, 1.23e-5), line(1e7, 50.0), line(1.23456789e-5, 1e-12), line(0.0, 1e-9), det02[1].split("\n")[3][-90:])


check("the screen at the edges of the rule of digits: 8 decimals at most (0.0000004 with SE 1.23e-5, not 4e-07), decimals up to 1e15 "
      "(10000000.0 with SE 50), significant digits beyond (1.23456789e-05 with SE 1e-12; an estimate of 0 with SE 1e-9 is 0), the "
      "detectable effect by the standard error too (3 decimals with SE 0.2, where 4 significant digits would be 4), and a null with 12 "
      "significant digits", _screen_edges)

sys.excepthook = sys.__excepthook__
print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
