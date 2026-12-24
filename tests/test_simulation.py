"""Tests of simulation.monte_carlo (T4: tests by module; v2.12.15, VALIDATION.md level D -> A).

References do not reuse the implementation:
- the mean of n normal draws has SD sigma/sqrt(n) (closed form), and the interval mean +- z s/sqrt(n) covers the true
  mean with probability P(|t(n-1)| <= z) (the t distribution of the studentized mean; scipy), here 0.9383 at n 25;
- the Monte Carlo standard errors are recomputed from counts written here (binomial for the coverage, SD/sqrt(R) from
  the replications redrawn with the same generator);
- replications that fail are planted by a counter, so their number is known by construction.
Bands were fixed before running: 4 Monte Carlo standard errors around the closed form.

Run from the repository root:  python3 tests/test_simulation.py
"""
import contextlib
import io
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import simulation as sim  # noqa: E402

results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def run(*a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        t = sim.monte_carlo(*a, **kw)
    return t, buf.getvalue()


def err(*a, **kw):
    try:
        run(*a, **kw)
    except ValueError as e:
        return str(e)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return "no error"


NOATTR = [{"level": "attrs has no 'warnings'", "message": "", "action": ""}] * 99   # a FAIL line, not a KeyError
N, MU, SIGMA, R = 25, 1.0, 2.0, 8000


def dgp(rng):
    return rng.normal(MU, SIGMA, N)


def mean_se(d):
    return d.mean(), d.std(ddof=1) / math.sqrt(len(d))


Z = stats.norm.ppf(0.975)
COVER = 1 - 2 * stats.t.sf(Z, N - 1)                      # 0.9383: the z interval with s at n 25
t, out = run(dgp, {"mean": mean_se, "median": lambda d: float(np.median(d))}, R=R, truth=MU, seed=3)
# the replications redrawn here with the same generator
g = np.random.default_rng(3)
draws = np.array([mean_se(g.normal(MU, SIGMA, N)) for _ in range(R)])
hit = np.abs(draws[:, 0] - MU) <= Z * draws[:, 1]
check("columns exact, in the documented order; index named 'estimator'; nothing printed without a finding",
      list(t.columns) == ["mean", "median", "sd", "mean_mcse", "n_valid", "bias", "median_bias", "rmse", "coverage",
                          "rejection_rate", "coverage_mcse", "n_ci"] and t.index.name == "estimator"
      and list(t.index) == ["mean", "median"] and out == "" and t.attrs.get("warnings", NOATTR) == [], (list(t.columns), out))
check("mean, median, sd (ddof 1), bias and rmse equal the replications redrawn with the same generator (1e-12)",
      abs(t.loc["mean", "mean"] - draws[:, 0].mean()) < 1e-12 and abs(t.loc["mean", "sd"] - draws[:, 0].std(ddof=1)) < 1e-12
      and abs(t.loc["mean", "median"] - np.median(draws[:, 0])) < 1e-12
      and abs(t.loc["mean", "bias"] - (draws[:, 0].mean() - MU)) < 1e-12
      and abs(t.loc["mean", "median_bias"] - (np.median(draws[:, 0]) - MU)) < 1e-12
      and abs(t.loc["mean", "rmse"] - math.sqrt(np.mean((draws[:, 0] - MU) ** 2))) < 1e-12, t.loc["mean"])
check("closed form: the SD of the mean is sigma/sqrt(n) = 0.4 within 4 of its Monte Carlo standard errors "
      "(0.4/sqrt(2R)), and the bias is 0 within 4 mean_mcse",
      abs(t.loc["mean", "sd"] - SIGMA / math.sqrt(N)) < 4 * 0.4 / math.sqrt(2 * R)
      and abs(t.loc["mean", "bias"]) < 4 * t.loc["mean", "mean_mcse"], t.loc["mean"])
check("mean_mcse = sd/sqrt(R) and n_valid = R, from the redrawn replications",
      abs(t.loc["mean", "mean_mcse"] - draws[:, 0].std(ddof=1) / math.sqrt(R)) < 1e-14 and t.loc["mean", "n_valid"] == R
      and t.loc["median", "n_valid"] == R, t[["mean_mcse", "n_valid"]])
check("coverage = the count of intervals that contain the truth over R, rejection_rate = 1 - coverage, "
      "coverage_mcse = sqrt(c(1-c)/R) from that count, n_ci = R",
      abs(t.loc["mean", "coverage"] - hit.sum() / R) < 1e-15
      and abs(t.loc["mean", "rejection_rate"] - (R - hit.sum()) / R) < 1e-15
      and abs(t.loc["mean", "coverage_mcse"] - math.sqrt(hit.sum() * (R - hit.sum()) / R ** 3)) < 1e-15
      and t.loc["mean", "n_ci"] == R, t.loc["mean"])
check("closed form: the coverage is P(|t24| <= 1.96) = 0.9383 within 4 Monte Carlo standard errors, and that number "
      "(not 95%) is the one in the docstring",
      abs(COVER - 0.9383) < 5e-5 and abs(t.loc["mean", "coverage"] - COVER) < 4 * math.sqrt(COVER * (1 - COVER) / R)
      and abs(t.loc["mean", "coverage"] - 0.95) > 2 * t.loc["mean", "coverage_mcse"]
      and "covers 93.8% by this measure, P(|t24| <= 1.96)" in " ".join(sim.monte_carlo.__doc__.split()),
      (t.loc["mean", "coverage"], COVER))
check("an estimator without a standard error has NaN in coverage, rejection_rate, coverage_mcse and n_ci, and its "
      "other columns filled", t.loc["median", ["coverage", "rejection_rate", "coverage_mcse", "n_ci"]].isna().all()
      and np.isfinite(t.loc["median", ["mean", "sd", "mean_mcse", "bias", "rmse"]].astype(float)).all(), t.loc["median"])
check("attrs['used'] records R, seed, alpha, the critical value and the truth",
      t.attrs["used"] == {"R": R, "seed": 3, "alpha": 0.05, "critical_value": float(Z), "truth": MU}, t.attrs["used"])
t90, _ = run(dgp, {"mean": mean_se}, R=2000, truth=MU, seed=3, alpha=0.10)
hit90 = np.abs(draws[:2000, 0] - MU) <= stats.norm.ppf(0.95) * draws[:2000, 1]
check("alpha = 0.10 uses z(0.95): the coverage equals the count with 1.645 on the same replications, and attrs['used'] "
      "says alpha 0.10 and that critical value",
      abs(t90.loc["mean", "coverage"] - hit90.mean()) < 1e-15 and t90.loc["mean", "coverage"] < t.loc["mean", "coverage"]
      and t90.attrs["used"]["alpha"] == 0.10 and abs(t90.attrs["used"]["critical_value"] - stats.norm.ppf(0.95)) < 1e-15,
      (t90, t90.attrs["used"]))
tn, _ = run(dgp, {"mean": mean_se}, R=300, seed=3)
check("without truth: mean, median, sd, mean_mcse and n_valid only", list(tn.columns) == ["mean", "median", "sd", "mean_mcse", "n_valid"],
      list(tn.columns))

# replications that fail: planted by a counter --------------------------------------------------------------------
BAD_EST, BAD_SE = {7, 100, 101}, {9: np.nan, 10: 0.0, 11: -0.3, 12: np.inf}


def fragile():
    state = {"i": 0}

    def f(d):
        state["i"] += 1
        e, s = mean_se(d)
        # replication 100 fails with an infinite estimate (review r1: it must not count as valid), 7 and 101 with NaN
        return ((np.inf if state["i"] == 100 else np.nan) if state["i"] in BAD_EST else e), BAD_SE.get(state["i"], s)
    return f


R2 = 600
tf, outf = run(dgp, {"ok": mean_se, "fragile": fragile()}, R=R2, truth=MU, seed=5)
g = np.random.default_rng(5)
d2 = np.array([mean_se(g.normal(MU, SIGMA, N)) for _ in range(R2)])
keep_e = np.array([i + 1 not in BAD_EST for i in range(R2)])
keep_c = keep_e & np.array([i + 1 not in BAD_SE for i in range(R2)])
hit2 = np.abs(d2[:, 0] - MU) <= Z * d2[:, 1]
check("3 estimates that are NaN or infinite in 600: n_valid 597, and mean, median, sd, bias, median_bias and rmse are "
      "those of the 597 valid replications (before: all NaN)", tf.loc["fragile", "n_valid"] == 597
      and abs(tf.loc["fragile", "mean"] - d2[keep_e, 0].mean()) < 1e-12
      and abs(tf.loc["fragile", "median"] - np.median(d2[keep_e, 0])) < 1e-12
      and abs(tf.loc["fragile", "median_bias"] - (np.median(d2[keep_e, 0]) - MU)) < 1e-12
      and abs(tf.loc["fragile", "bias"] - (d2[keep_e, 0].mean() - MU)) < 1e-12
      and abs(tf.loc["fragile", "sd"] - d2[keep_e, 0].std(ddof=1)) < 1e-12
      and abs(tf.loc["fragile", "rmse"] - math.sqrt(np.mean((d2[keep_e, 0] - MU) ** 2))) < 1e-12
      and abs(tf.loc["fragile", "mean_mcse"] - d2[keep_e, 0].std(ddof=1) / math.sqrt(597)) < 1e-14, tf.loc["fragile"])
check("4 unusable standard errors (NaN, 0, negative, inf) among the 597: n_ci 593 and the coverage is the count over "
      "those 593 (before: the coverage vanished, or the NaN estimate counted as a miss)",
      tf.loc["fragile", "n_ci"] == 593 and int(keep_c.sum()) == 593
      and abs(tf.loc["fragile", "coverage"] - hit2[keep_c].mean()) < 1e-15
      and abs(tf.loc["fragile", "rejection_rate"] - (593 - hit2[keep_c].sum()) / 593) < 1e-15
      and abs(tf.loc["fragile", "rejection_rate"] - (600 - hit2[keep_c].sum()) / 600) > 1e-6       # not over R
      and abs(tf.loc["fragile", "coverage_mcse"]
              - math.sqrt(hit2[keep_c].mean() * (1 - hit2[keep_c].mean()) / 593)) < 1e-15, tf.loc["fragile"])
wf = tf.attrs.get("warnings", NOATTR)
check("two findings of level warning name the estimator and the counts (3 of 600; 4 of the 597), each with an action; "
      "printed once each; the estimator that works has none and its row equals a run of its own",
      len(wf) == 2 and all(w["level"] == "warning" and w["action"] for w in wf)
      and wf[0]["message"].startswith("fragile: 3 of 600 replications gave no finite estimate")
      and "over the 597 that did" in wf[0]["message"]
      and wf[1]["message"].startswith("fragile: 4 of the 597 replications with an estimate have a standard error")
      and "over the 593 with a usable one" in wf[1]["message"]
      and outf.count("WARNING: fragile: 3 of 600") == 1 and outf.count("WARNING: fragile: 4 of the 597") == 1
      and outf.count("action:") == 2 and not any(w["message"].startswith("ok:") for w in wf)
      and tf.loc["ok", "n_valid"] == 600 and tf.loc["ok", "n_ci"] == 600
      and abs(tf.loc["ok", "coverage"] - hit2.mean()) < 1e-15, (wf, outf))
import _quiet  # noqa: E402  (v2.12.28: with show=False a returned warning is printed, each text once in a process)
_quiet._SHOWN.clear()
_quiet._CAPPED.clear()
tq, outq = run(dgp, {"fragile": fragile()}, R=R2, truth=MU, seed=5, show=False)
def _lines_of_quiet(func, ws):
    """What a call with show=False prints for these findings since v2.12.28 (scripts/_quiet.py), written from the
    findings: the line of the call, then level and message, and the action, of each."""
    return (f"  {func} (show=False) returned {len(ws)} warning{'s' if len(ws) != 1 else ''}:\n"
            + "".join(f"    {w['level'].upper()}: {w['message']}\n      action: {w['action']}\n" for w in ws))


check("show=False prints the line of the call and the two findings, and no table (v2.12.28; nothing until v2.12.27)",
      len(tq.attrs["warnings"]) == 2 and outq == _lines_of_quiet("simulation.monte_carlo", tq.attrs["warnings"]), outq)
tz, _ = run(dgp, {"never": lambda d: (np.nan, 1.0)}, R=20, truth=MU)
check("an estimator that never gives an estimate: n_valid 0, NaN statistics, n_ci 0, and the warning says 20 of 20",
      tz.loc["never", "n_valid"] == 0 and tz.loc["never", "n_ci"] == 0 and np.isnan(tz.loc["never", "mean"])
      and np.isnan(tz.loc["never", "coverage"]) and "never: 20 of 20" in tz.attrs.get("warnings", NOATTR)[0]["message"], tz)

# what an estimator may return -------------------------------------------------------------------------------------
try:                                     # a refusal here must be a FAIL line, not a crash of the file
    tl, _ = run(dgp, {"tuple": mean_se, "list": lambda d: list(mean_se(d)), "array": lambda d: np.array(mean_se(d)),
                      "three": lambda d: (*mean_se(d), 24), "np scalar": lambda d: np.float64(d.mean()),
                      "one": lambda d: (d.mean(),)}, R=200, truth=MU, seed=9)
except Exception as _e:  # noqa: BLE001
    tl = None
    print("the call with a list, an array and a tuple of three raised:", type(_e).__name__, _e)
check("a list, an array and a tuple of three give the same row as the pair; a numpy scalar and a tuple of one give the "
      "estimate without coverage (before: a list or an array met numpy's 'inhomogeneous shape' error)",
      tl is not None
      and all(np.allclose(tl.loc["tuple"].to_numpy(float), tl.loc[k].to_numpy(float), rtol=0, atol=0) for k in ("list", "array", "three"))
      and all(abs(tl.loc[k, "mean"] - tl.loc["tuple", "mean"]) < 1e-15 and np.isnan(tl.loc[k, "coverage"])
              for k in ("np scalar", "one")), tl)
bad = {"dict": err(dgp, {"e": lambda d: {"est": 1.0}}, R=5), "text": err(dgp, {"e": lambda d: "1.0"}, R=5),
       "None": err(dgp, {"e": lambda d: None}, R=5), "matrix": err(dgp, {"e": lambda d: np.eye(2)}, R=5),
       "empty": err(dgp, {"e": lambda d: ()}, R=5)}
check("a dict, a text, None, a matrix and an empty tuple are refused with the estimator's name and what to return",
      all(v.startswith("estimator 'e' returned ") and "(estimate, se)" in v for v in bad.values()), bad)
check("R of 1, 0, 2.5 and True, alpha of 0, 1, 1.5 and a text, and estimators empty or not a dict are refused with "
      "their own message (before: NaN with numpy warnings, an IndexError, a coverage of 0)",
      all(err(dgp, {"m": mean_se}, R=r).startswith("R must be an integer of at least 2") for r in (1, 0, 2.5, True))
      and all(err(dgp, {"m": mean_se}, R=5, alpha=a).startswith("alpha must be between 0 and 1") for a in (0, 1, 1.5, "0.05"))
      and all(err(dgp, e, R=5).startswith("estimators must be a dict") for e in ({}, [mean_se], None)),
      (err(dgp, {"m": mean_se}, R=1), err(dgp, {"m": mean_se}, R=5, alpha=1.5), err(dgp, {}, R=5)))
t2, _ = run(dgp, {"m": mean_se}, R=2, truth=MU)
check("R = 2 is the smallest run: sd and its Monte Carlo error are finite", np.isfinite(t2.loc["m", ["sd", "mean_mcse"]].astype(float)).all(), t2)

# ---- review r1 of v2.12.15 -----------------------------------------------------------------------------------------
def attempt(*a, **kw):
    """(table, printed) or the error as text: a refusal must be a FAIL line, never stop the file."""
    try:
        return run(*a, **kw)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


COV4 = ["coverage", "rejection_rate", "coverage_mcse", "n_ci"]
ra = attempt(dgp, {"se always NaN": lambda d: (d.mean(), np.nan)}, R=50, truth=MU, seed=2)
rb = attempt(dgp, {"works": mean_se, "se always NaN": lambda d: (d.mean(), np.nan), "no se": lambda d: d.mean()},
             R=50, truth=MU, seed=2)
check("an estimator that returns a pair and NEVER a usable se (review r1, F6: it lost its coverage columns without a "
      "word): alone, and next to one that works, it has coverage NaN, n_ci 0 and the warning '50 of the 50'; the "
      "estimator that returns no se has n_ci NaN and no warning",
      not isinstance(ra, str) and not isinstance(rb, str)
      and all(c in ra[0].columns for c in COV4) and ra[0].loc["se always NaN", "n_ci"] == 0
      and bool(np.isnan(ra[0].loc["se always NaN", "coverage"]))
      and [w["message"][:40] for w in ra[0].attrs.get("warnings", NOATTR)] == ["se always NaN: 50 of the 50 replications"]
      and ra[1].count("WARNING: se always NaN: 50 of the 50") == 1
      and rb[0].loc["se always NaN", "n_ci"] == 0 and bool(np.isnan(rb[0].loc["no se", "n_ci"]))
      and rb[0].loc["works", "n_ci"] == 50
      and [w["message"][:40] for w in rb[0].attrs.get("warnings", NOATTR)] == ["se always NaN: 50 of the 50 replications"],
      (ra if isinstance(ra, str) else ra[0], rb if isinstance(rb, str) else rb[0]))
rc = attempt(dgp, {"a": lambda d: d.mean(), "b": lambda d: (d.mean(), None), "c": lambda d: (d.mean(),)}, R=30, truth=MU)
check("with truth and no estimator that returns a se (a number, (estimate, None), a tuple of one), the table has no "
      "coverage column, as the Returns block says, and no warning",
      not isinstance(rc, str) and list(rc[0].columns) == ["mean", "median", "sd", "mean_mcse", "n_valid", "bias",
                                                           "median_bias", "rmse"]
      and rc[0].attrs.get("warnings", NOATTR) == [] and rc[1] == ""
      and "at least one estimator that returns (estimate, se)" in sim.monte_carlo.__doc__, rc)
rd = attempt(dgp, {"pair": mean_se, "arrays of one": lambda d: (np.array([d.mean()]), np.array([d.std(ddof=1) / 5.0])),
                   "array of one": lambda d: np.array([d.mean()]), "se None": lambda d: (d.mean(), None)},
             R=100, truth=MU, seed=4)
check("(estimate, se) as two arrays of one number each gives the row of the pair; an array of one number and "
      "(estimate, None) give the estimate without coverage (review r1, F7)",
      not isinstance(rd, str)
      and np.allclose(rd[0].loc["pair"].to_numpy(float), rd[0].loc["arrays of one"].to_numpy(float), rtol=0, atol=1e-15)
      and all(abs(rd[0].loc[k, "mean"] - rd[0].loc["pair", "mean"]) < 1e-15 and bool(np.isnan(rd[0].loc[k, "coverage"]))
              for k in ("array of one", "se None")), rd)
bad2 = {"texts in a pair": err(dgp, {"e": lambda d: ("1.5", "0.2")}, R=5),
        "text as se": err(dgp, {"e": lambda d: (1.5, "0.2")}, R=5),
        "bool as estimate in a pair": err(dgp, {"e": lambda d: (True, 0.1)}, R=5),
        "bool as se": err(dgp, {"e": lambda d: (0.1, np.True_)}, R=5),
        "vector as estimate": err(dgp, {"e": lambda d: (np.array([1.0, 2.0]), 0.1)}, R=5)}
check("texts inside a pair, a bool inside a pair and a vector as the estimate are refused with the estimator's name "
      "(texts in a pair were read as numbers)",
      all(v.startswith("estimator 'e' returned ") and "both numbers" in v for v in bad2.values()), bad2)
badt = {repr(v): err(dgp, {"m": mean_se}, R=5, truth=v) for v in (float("nan"), float("inf"), "1.0", [1.0, 2.0], True,
                                                                    np.array([1.0, 1.0]))}
ti = attempt(dgp, {"m": mean_se}, R=20, truth=1)
t0d = attempt(dgp, {"m": mean_se}, R=20, truth=np.array(1.0))
check("truth as a 0-d array (what np.squeeze gives) is taken like the number (review r2: it was refused)",
      not isinstance(t0d, str) and not isinstance(ti, str) and t0d[0].equals(ti[0])
      and t0d[0].attrs.get("used", {}).get("truth") == 1.0, t0d)
check("truth must be one finite number: NaN, inf, a text, a list, a bool and an array are refused with its own message "
      "(NaN and inf printed a coverage of 0 without a word); an integer is taken, and attrs['used'] keeps it as a float",
      all(v.startswith("truth must be None or one finite number") for v in badt.values()) and len(badt) == 6
      and not isinstance(ti, str) and ti[0].attrs.get("used", {}).get("truth") == 1.0
      and isinstance(ti[0].attrs.get("used", {}).get("truth"), float), badt)
tw = attempt(lambda r: r.normal(MU, SIGMA, N), {"wide": lambda d: (d.mean(), 100.0)}, R=20, truth=MU)
check("every interval covers (se 100): coverage 1 and coverage_mcse 0, and the docstring says that 0 means 'no miss "
      "seen', not 'exact'",
      not isinstance(tw, str) and tw[0].loc["wide", "coverage"] == 1.0 and tw[0].loc["wide", "coverage_mcse"] == 0.0
      and 'which says "no miss seen in n_ci", not "exact"' in " ".join(sim.monte_carlo.__doc__.split()), tw)

# ---- review r2 of v2.12.15 -----------------------------------------------------------------------------------------
rej = attempt(dgp, {"rejects": lambda d: abs(d.mean() - MU) / (d.std(ddof=1) / math.sqrt(N)) > Z,
                    "python bool": lambda d: bool(d.mean() > MU)}, R=400, seed=6)
g = np.random.default_rng(6)
d6 = np.array([mean_se(g.normal(MU, SIGMA, N)) for _ in range(400)])
rate6 = float(np.mean(np.abs(d6[:, 0] - MU) / d6[:, 1] > Z))
check("an estimator that returns True or False (did the test reject?) is read as 1 or 0, as on v2.12.14: 'mean' is the "
      "rejection rate counted here on the same replications, and mean_mcse its binomial error with ddof 1 (review r2: "
      "the bool was refused)",
      not isinstance(rej, str) and abs(rej[0].loc["rejects", "mean"] - rate6) < 1e-15
      and abs(rej[0].loc["rejects", "mean_mcse"] - math.sqrt(rate6 * (1 - rate6) / 399)) < 1e-12
      and abs(rej[0].loc["python bool", "mean"] - float(np.mean(d6[:, 0] > MU))) < 1e-15
      and "A bare True or False is read as 1 or 0" in " ".join(sim.monte_carlo.__doc__.split()), rej)


def alternating():
    state = {"i": 0}

    def f(d):
        state["i"] += 1
        e, s = mean_se(d)
        return (e, s) if state["i"] % 2 == 1 else e      # a pair in replications 1, 3, 5, ...; a number in the others
    return f


ral = attempt(dgp, {"alt": alternating(), "third is a text": lambda d: (*mean_se(d), "label")}, R=400, truth=MU, seed=6)
odd = np.arange(400) % 2 == 0
hit6 = np.abs(d6[:, 0] - MU) <= Z * d6[:, 1]
check("an estimator that returns a pair in half of the replications and a number in the others: coverage over the 200 "
      "with a pair (counted here), n_ci 200, and the warning says 200 of the 400; a third element that is not a "
      "number is ignored, as the docstring says",
      not isinstance(ral, str) and ral[0].loc["alt", "n_ci"] == 200
      and abs(ral[0].loc["alt", "coverage"] - hit6[odd].mean()) < 1e-15
      and [w["message"][:44] for w in ral[0].attrs.get("warnings", NOATTR)] == ["alt: 200 of the 400 replications with an est"]
      and ral[0].loc["third is a text", "n_ci"] == 400
      and abs(ral[0].loc["third is a text", "coverage"] - hit6.mean()) < 1e-15, ral)

# the demos that use monte_carlo keep working and carry the new columns ------------------------------------------
with contextlib.redirect_stdout(io.StringIO()):
    dh = sim.demo_heteroskedasticity(R=300, seed=0)
th = dh["table"] if isinstance(dh, dict) and "table" in dh else dh
check("demo_heteroskedasticity (300 replications): the table has the Monte Carlo errors, and the classical interval "
      "under-covers by more than 4 of them while HC3 is within 4 of 95%",
      {"coverage", "coverage_mcse", "n_ci", "mean_mcse"} <= set(th.columns)
      and 0.95 - th.loc["classical SE", "coverage"] > 4 * th.loc["classical SE", "coverage_mcse"]
      and abs(th.loc["HC3 SE", "coverage"] - 0.95) < 4 * th.loc["HC3 SE", "coverage_mcse"], th)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
