"""Tests of forecasting.py functions added from v2.7.0 on (T4: tests by module): conformal_intervals.

References do not reuse the implementation:
- MAPIE 1.6.0 (BSD-3) SplitConformalRegressor, run outside this repository by
  claude/scripts/v270/ref_mapie_split.py in the development notes, on deterministic data rebuilt here; its
  half-widths are fixed below;
- the split quantile by counting (smallest error with at least ceil((m+1)(1-alpha)) errors at or below it);
- ACI by an explicit loop over time written here, with the level updated when each target is observed;
- known truth: exact finite-sample coverage ceil((m+1)(1-alpha))/(m+1) under i.i.d. errors (Lei et al. 2018,
  Theorem 2.2), and the deterministic long-run bound of Gibbs and Candès (2021, Prop. 4.1) on any sequence;
- Wilson interval against statsmodels' proportion_confint.

Run from the repository root:  python3 tests/test_forecasting.py
"""
import contextlib
import warnings
import io
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import forecasting as fc  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError as e:
        return str(e) or True
    return False


def quiet(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a, **k)
    return out, buf.getvalue()


CI = fc.conformal_intervals

# ============================================================ 1. split against MAPIE and against counting
t = np.arange(1, 121)
fcast = np.sin(t / 7.0)
u = np.clip(np.modf(np.abs(np.sin(12.9898 * t) * 43758.5453))[0], 1e-6, 1 - 1e-6)
y = fcast + 0.8 * stats.t.ppf(u, 3)
# the noise goes through scipy's t quantile; older scipy (1.14 in the minimum job) differs in the last digits, so the
# MAPIE comparison is relaxed by exactly the input's difference (lesson of v2.6.4), and that difference must be small
Y_REF = np.array([1.6467635298957353, -1.483645605996513, 0.543009971283822])
d_in = float(np.max(np.abs(y[:3] / Y_REF - 1)))
tol = max(1e-12, 10 * d_in)
check(f"MAPIE data rebuilt: first values as in ref_mapie_split.txt (relative difference {d_in:.1e} < 1e-9)",
      d_in < 1e-9)
MAPIE = {0.05: 3.123412528720399, 0.10: 1.7654884581187231}
for alpha, ref in MAPIE.items():
    r = CI(pd.Series(y), pd.Series(fcast), alpha=alpha, method="split", calib_size=60, show=False)
    half = (r["table"]["upper"] - r["table"]["forecast"]).dropna()
    check(f"split, alpha {alpha}: half-width equal to MAPIE SplitConformalRegressor (rel {tol:.0e}), on every test row",
          len(half) == 60 and np.allclose(half, ref, rtol=tol, atol=0), (half.iloc[0], ref))


def split_by_counting(err, alpha):
    err = np.abs(err)
    need = math.ceil((len(err) + 1) * (1 - alpha))
    cands = [e for e in np.sort(err) if (err <= e).sum() >= need]
    return cands[0] if cands else np.inf


ok = True
rng = np.random.default_rng(27102)
for m in (19, 20, 37, 50, 199):
    for alpha in (0.05, 0.1, 0.2):
        if m < math.ceil((1 - alpha) / alpha):
            continue
        e = rng.standard_normal(m + 5)
        r = CI(pd.Series(e), pd.Series(np.zeros(m + 5)), alpha=alpha, method="split", calib_size=m, show=False)
        ok &= abs(r["table"]["upper"].iloc[-1] - split_by_counting(e[:m], alpha)) == 0
check("split: half-width equal to the counting definition of the conformal quantile (m from 19 to 199)", ok)

# ============================================================ 2. exact finite-sample coverage under i.i.d. errors
# one test point per replication right after a calibration block of m errors: coverage = ceil((m+1)(1-a))/(m+1)
for m, reps in ((19, 6000), (50, 6000)):
    rng = np.random.default_rng(27100 + m)
    hits = 0
    for _ in range(reps):
        e = rng.standard_normal(m + 1)
        r = CI(pd.Series(e), pd.Series(np.zeros(m + 1)), method="split", calib_size=m, show=False)
        hits += int(r["table"]["covered"].iloc[-1])
    exact = math.ceil((m + 1) * 0.95) / (m + 1)
    se = math.sqrt(exact * (1 - exact) / reps)
    check(f"split, m = {m}: coverage {hits / reps:.4f} within 4 MC SE ({4 * se:.4f}) of the exact {exact:.4f}",
          abs(hits / reps - exact) < 4 * se)

# ============================================================ 3. no look-ahead with h > 1 (rolling and ACI)
rng = np.random.default_rng(27103)
n, t0 = 120, 70
base = pd.Series(rng.standard_normal(n))
zero = pd.Series(np.zeros(n))
poisoned = base.copy()
poisoned.iloc[t0:] *= 1000.0           # errors of targets t0, t0+1, ... become huge
for method in ("rolling", "aci"):
    for h in (1, 3, 6):
        a = CI(base, zero, method=method, h=h, show=False)["table"]
        b = CI(poisoned, zero, method=method, h=h, show=False)["table"]
        same = np.allclose(a["upper"].iloc[:t0 + h], b["upper"].iloc[:t0 + h], rtol=0, atol=0, equal_nan=True)
        moved = a["upper"].iloc[t0 + h] != b["upper"].iloc[t0 + h]
        check(f"{method}, h = {h}: rows up to t0 + h - 1 ignore the errors of targets >= t0; row t0 + h uses them",
              same and moved)

# ============================================================ 4. ACI against an explicit loop over time
def aci_reference(y, f, alpha, gamma, h, m_min):
    """Time runs t = 0, 1, ...; at time t the target t is observed and the level moves by gamma (alpha - err_t);
    the forecast of row i is issued at origin i - h with the level in force then and the errors of rows <= i - h."""
    n = len(y)
    err = np.abs(y - f)
    level_at = {}                       # level in force right after time t has been processed
    a_t = alpha
    half = np.full(n, np.nan)
    for i in range(n):
        o = i - h
        lev = 1 - (level_at[o] if o >= 0 else alpha)
        lev = 0.0 if abs(lev) < 1e-12 else lev
        known = np.sort(err[:o + 1]) if o >= 0 else np.array([])
        if len(known) >= m_min:
            m = len(known)
            if lev <= 0:
                half[i] = np.nan
                miss = 1.0
            else:
                # counting definition: the smallest known error with at least (m + 1) * level errors at or below
                # it (levels within 1e-12 of 1 count as 1, of 0 as 0: the running sum is rounded)
                need = (m + 1) * (1.0 if abs(1 - lev) < 1e-12 else lev)
                cands = [e for e in known if (known <= e).sum() >= need - 1e-9]
                half[i] = np.inf if lev >= 1 - 1e-12 or not cands else cands[0]
                miss = float(err[i] > half[i])
            a_t = a_t + gamma * (alpha - miss)
        level_at[i] = a_t
    return half


ok = True
rng = np.random.default_rng(27104)
for h in (1, 2, 5):
    for gamma in (0.005, 0.05):
        e = rng.standard_normal(300) * np.exp(np.linspace(0, 2, 300))     # drifting scale
        r = CI(pd.Series(e), pd.Series(np.zeros(300)), method="aci", h=h, gamma=gamma, show=False)
        ref = aci_reference(e, np.zeros(300), 0.05, gamma, h, 19)
        ours = (r["table"]["upper"]).to_numpy()
        ok &= np.array_equal(np.isnan(ours), np.isnan(ref)) and np.allclose(ours[~np.isnan(ref)], ref[~np.isnan(ref)],
                                                                            rtol=0, atol=0)
check("aci: intervals equal to an explicit loop over time (h = 1, 2, 5; gamma 0.005 and 0.05; drifting errors)", ok)

# ============================================================ 5. ACI long-run bound on any sequence
def worst_excess(seq_errors, gamma, h):
    r = CI(pd.Series(seq_errors), pd.Series(np.zeros(len(seq_errors))), method="aci", h=h, gamma=gamma, show=False)
    T = r["n_evaluated"]
    miss = 1 - r["coverage"]
    bound = (max(0.05, 0.95) + h * gamma) / (T * gamma)
    lev = r["table"]["level"].dropna()
    return abs(miss - 0.05) - bound, lev.min(), lev.max()


rng = np.random.default_rng(27105)
seqs = {
    "iid": rng.standard_normal(2000),
    "AR(1) 0.95": np.asarray(pd.Series(rng.standard_normal(2000)).ewm(alpha=0.05).mean()) * 10,
    "scale x100 jump": np.r_[rng.standard_normal(1000), 100 * rng.standard_normal(1000)],
    "adversarial (miss whenever possible)": np.r_[rng.standard_normal(100), 10.0 ** np.linspace(0, 12, 1900)],
}
ok, info = True, []
for nm, s in seqs.items():
    for h in (1, 4):
        for gamma in (0.05, 0.2):
            ex, lmin, lmax = worst_excess(s, gamma, h)
            ok &= ex <= 1e-12 and lmin >= -h * gamma - 1e-12 and lmax <= 1 + h * gamma + 1e-12
            info.append((nm, h, gamma, round(ex, 4), round(lmin, 3), round(lmax, 3)))
check("aci: |share of misses - alpha| within (max(a, 1-a) + h gamma)/(T gamma), level in [-h gamma, 1 + h gamma], "
      "on i.i.d., persistent, jumping and adversarial errors", ok, info)
ex = worst_excess(seqs["adversarial (miss whenever possible)"], 0.05, 1)
check("aci: the adversarial sequence comes close to the bound (the check can fail)", ex[0] > -0.1, ex)

# ============================================================ 6. coverage under i.i.d. errors (rolling and ACI, h = 1)
rng = np.random.default_rng(27106)
cov = {"rolling": [], "aci": []}
for _ in range(300):
    e = pd.Series(rng.standard_normal(219))
    for mth in cov:
        cov[mth].append(CI(e, e * 0, method=mth, calib_size=50, show=False)["coverage"])
for mth, v in cov.items():
    se = np.std(v, ddof=1) / math.sqrt(len(v))
    check(f"{mth}, i.i.d. errors, window 50: mean coverage {np.mean(v):.4f} within 4 MC SE of 0.95 "
          f"(rolling: exact {math.ceil(51 * 0.95) / 51:.4f})",
          abs(np.mean(v) - (math.ceil(51 * 0.95) / 51 if mth == "rolling" else 0.95)) < 4 * se + (0.006 if mth == "aci" else 0))

# ============================================================ 7. future rows, Wilson interval, used
rng = np.random.default_rng(27107)
e = pd.Series(rng.standard_normal(100), index=pd.date_range("2020-01-01", periods=100, freq="D"))
a = e.copy()
a.iloc[-4:] = np.nan
r = CI(a, e * 0, show=False)
tab = r["table"]
check("future rows (no actual yet) get an interval and stay out of the coverage",
      tab["upper"].iloc[-4:].notna().all() and tab["covered"].iloc[-4:].isna().all() and r["used"]["n_future"] == 4
      and r["n_evaluated"] == int(tab["covered"].notna().sum()))
k = int(np.nansum(tab["covered"]))
lo, hi = proportion_confint(k, r["n_evaluated"], alpha=0.05, method="wilson")
check("coverage interval equal to statsmodels' Wilson interval", abs(r["coverage_ci"][0] - lo) < 1e-12
      and abs(r["coverage_ci"][1] - hi) < 1e-12)
check("warm-up: the first 19 rows have no interval (h = 1, alpha 0.05)",
      tab["upper"].iloc[:19].isna().all() and tab["upper"].iloc[19:].notna().all() and r["used"]["warm_up_rows"] == 19)
check("used records method, alpha, h, gamma, calibration and version",
      r["used"]["method"] == "aci" and r["used"]["gamma"] == 0.005 and r["used"]["min_calib_errors"] == 19
      and "skill_version" in r["used"])

# a level that the running sum leaves a hair above 0 is the empty set, as the exact level 0 (review r1-A S1: it took
# the largest error, a +-100 interval among +-1 ones)
y_ = np.ones(30)
y_[0] = 100.0
t_ = CI(pd.Series(y_), pd.Series(np.zeros(30)), alpha=0.2, gamma=0.5, show=False)["table"]
lv_ = t_["level"]
tiny = lv_[(lv_.abs() < 1e-12)]
check("aci: every level within 1e-12 of 0 gives the empty set, never the largest error (alpha 0.2, gamma 0.5)",
      len(tiny) >= 3 and (tiny > 0).any() and t_.loc[tiny.index, "empty"].all() and t_.loc[tiny.index, "upper"].isna().all(),
      t_.loc[tiny.index])
low = t_[(lv_ > 1e-12) & (lv_ <= 0.6)]
check("aci: with the same data, every level from 0.1 to 0.6 uses the smallest error (half-width 1), not 100",
      len(low) > 10 and ((low["upper"] - low["forecast"]) == 1.0).all())

# ============================================================ 8. refusals
s = pd.Series(np.arange(50.0))
for nm, kw in (("unknown method", dict(method="bootstrap")), ("calib_size below 19", dict(calib_size=18)),
               ("h = 0", dict(h=0)), ("alpha = 1", dict(alpha=1.0)), ("gamma = 0", dict(gamma=0.0))):
    check(f"refuses {nm}", raises(CI, s, s * 0, show=False, **kw))
check("accepts calib_size = 19 (the fewest errors for a finite 95% interval)", not raises(CI, s, s * 0, calib_size=19, show=False))
check("refuses an index out of time order (newest first)", raises(CI, s[::-1], s[::-1] * 0, show=False))
check("refuses a repeated target date", raises(CI, pd.Series(np.arange(50.0), index=[0] * 2 + list(range(1, 49))),
                                              pd.Series(np.zeros(50), index=[0] * 2 + list(range(1, 49))), show=False))
inf_ = s.copy()
inf_.iloc[5] = np.inf
check("refuses infinite actuals and forecasts", raises(CI, inf_, s * 0, show=False) and raises(CI, s, inf_, show=False))
check("refuses h = True and h or calib_size = nan with the whole-number message",
      all("whole number" in str(raises(CI, s, s * 0, show=False, **kw)) for kw in (dict(h=True), dict(h=float("nan")),
                                                                                   dict(calib_size=float("nan")))))
check("refuses a fractional horizon or calibration size", raises(CI, s, s * 0, h=2.9, show=False)
      and raises(CI, s, s * 0, calib_size=25.5, show=False))
holes = s.copy()
holes.iloc[10] = np.nan
check("refuses a missing actual before the last observed row", raises(CI, holes, s * 0, show=False))
f_holes = s * 0
f_holes.iloc[3] = np.nan
check("refuses missing forecasts", raises(CI, s, f_holes, show=False))
check("refuses misaligned indexes", raises(CI, s, pd.Series(np.zeros(50), index=range(1, 51)), show=False))
# v2.7.1: a record too short for the default block (half of the rows with an actual) returns the "no row could be
# evaluated" finding, as aci and rolling do, instead of raising (review NIT of v2.7.0; the check used to expect the
# exception); an explicit calib_size below 19 is still refused
r_short = CI(s.iloc[:30], s.iloc[:30] * 0, method="split", show=False)
check("split with a default calibration block below 19 errors: no row evaluated, with a warning (v2.7.1)",
      r_short["n_evaluated"] == 0 and any("no row could be evaluated" in x["message"] for x in r_short["warnings"])
      and raises(CI, s.iloc[:30], s.iloc[:30] * 0, method="split", calib_size=15, show=False))

# split with h > 1: the first row with an interval is the first whose origin has seen the whole calibration block
e = pd.Series(np.random.default_rng(27110).standard_normal(80))
for h_ in (1, 3):
    tab_ = CI(e, e * 0, method="split", calib_size=40, h=h_, show=False)["table"]
    check(f"split, h = {h_}: rows up to 40 + {h_} - 2 have no interval, row 40 + {h_} - 1 has one",
          tab_["upper"].iloc[:40 + h_ - 1].isna().all() and np.isfinite(tab_["upper"].iloc[40 + h_ - 1]))
# the slack that ACI prints uses h * gamma for h > 1 (and gamma for h = 1)
for h_ in (1, 4):
    r_ = CI(e, e * 0, h=h_, gamma=0.05, show=False)
    want = (0.95 + h_ * 0.05) / (r_["n_evaluated"] * 0.05)
    check(f"aci, h = {h_}: printed slack (0.95 + h·gamma)/(T·gamma) = {want:.4f}", abs(r_["guarantee"]["slack"] - want) < 1e-15)

# ============================================================ 9. findings (T3), one case on each side
lv = lambda r: [w["level"] for w in r["warnings"]]  # noqa: E731
rng = np.random.default_rng(27108)
iid = pd.Series(rng.standard_normal(400))
ar = pd.Series(np.asarray(pd.Series(rng.standard_normal(400)).ewm(alpha=0.1).mean()))
check("rolling, i.i.d. errors, h = 1, window 60: no finding",
      lv(CI(iid, iid * 0, method="rolling", calib_size=60, show=False)) == [])
w = CI(iid, iid * 0, method="rolling", h=4, calib_size=60, show=False)["warnings"]
check("rolling, h = 4: warning that overlapping errors void the guarantee, with the ACI action",
      [x["level"] for x in w] == ["warning"] and "overlap" in w[0]["message"] and "method='aci'" in w[0]["action"])
w = CI(ar, ar * 0, method="split", calib_size=200, show=False)["warnings"]
check("split, autocorrelated errors: warning names Ljung-Box", any(x["level"] == "warning" and "Ljung-Box" in x["message"]
                                                                   for x in w))
check("rolling with a short window (19): notice about few calibration errors",
      "notice" in lv(CI(iid, iid * 0, method="rolling", calib_size=19, show=False)))
check("aci, h = 4: notice that the delayed bound is derived, not published",
      any("not published" in x["message"] and "proved for this" in x["message"] for x in CI(iid, iid * 0, h=4, gamma=0.5, show=False)["warnings"]))
# slack = (0.95 + 0.05) / (T * 0.05) = 20 / T: T = 399 gives 0.0501 (notice), T = 400 gives 0.05 (no notice)
for T_, want in ((399, True), (400, False)):
    e = pd.Series(np.random.default_rng(27109).standard_normal(T_ + 19))
    r = CI(e, e * 0, gamma=0.05, show=False)
    has = any("not informative" in x["message"] for x in r["warnings"])
    check(f"aci, gamma 0.05, T = {r['n_evaluated']}: 'not informative' notice {'present' if want else 'absent'}",
          r["n_evaluated"] == T_ and has == want, r["guarantee"])
# under-coverage beyond the Wilson interval: calibration on small errors, then errors 5 times larger
big = pd.Series(np.r_[rng.standard_normal(100), 5 * rng.standard_normal(100)])
w = CI(big, big * 0, method="split", calib_size=100, show=False)["warnings"]
check("split after a scale jump: warning that empirical coverage is below the level",
      any("empirical coverage" in x["message"] and x["level"] == "warning" for x in w))
# coverage below the level but inside its Wilson interval: no warning (47 of 50 = 94%, Wilson upper bound about 98%)
cal = np.linspace(0.01, 1.0, 100)
tst = np.r_[np.full(47, 0.5), np.full(3, 2.0)]
edge = pd.Series(np.r_[cal, tst])
r_ = CI(edge, edge * 0, method="split", calib_size=100, show=False)
check(f"split, coverage {r_['coverage']:.0%} below 95% but inside its Wilson interval: no under-coverage warning",
      abs(r_["coverage"] - 0.94) < 1e-12 and r_["coverage_ci"][1] > 0.95
      and not any("empirical coverage" in x["message"] for x in r_["warnings"]))
same = pd.Series(rng.standard_normal(200))
check("split, same scale: no under-coverage warning",
      not any("empirical coverage" in x["message"] for x in CI(same, same * 0, method="split", calib_size=100,
                                                               show=False)["warnings"]))

# Ljung-Box screen at a fixed 5%, whatever the interval's alpha; on the errors and on their size (review r1-A S6)
rng = np.random.default_rng(27111)
fires = 0
for _ in range(200):
    e_ = pd.Series(rng.standard_normal(200))
    fires += any("autocorrelated" in x["message"] for x in CI(e_, e_ * 0, alpha=0.2, method="rolling", calib_size=60,
                                                               show=False)["warnings"])
check(f"rolling, alpha 0.2, i.i.d. errors: the dependence warning fires in {fires} of 200 series (at most 5% + 3 SE)",
      fires / 200 <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / 200))
sgn = pd.Series(np.asarray(pd.Series(rng.standard_normal(300)).ewm(alpha=0.2).mean()))
check("split: autocorrelated signed errors are caught by the screen on the errors themselves",
      any("autocorrelated" in x["message"] for x in CI(sgn, sgn * 0, method="split", calib_size=150, show=False)["warnings"]))
alt = pd.Series((-1.0) ** np.arange(300) * (1 + 0.1 * rng.standard_normal(300)))   # sign alternates, size i.i.d.
w_alt = CI(alt, alt * 0, method="split", calib_size=150, show=False)["warnings"]
check("split: errors whose sign alternates (size i.i.d.) are caught by the screen on the signed errors",
      any("autocorrelated" in x["message"] for x in w_alt), w_alt)
# size persistent, sign i.i.d. (volatility clustering): only the screen on |errors| sees it (review r2)
ls_ = np.asarray(pd.Series(rng.standard_normal(300)).ewm(alpha=0.05).mean()) * 4
vol = pd.Series(np.where(rng.random(300) < 0.5, -1.0, 1.0) * np.exp(ls_))
w_vol = CI(vol, vol * 0, method="split", calib_size=150, show=False)["warnings"]
check("split: errors with persistent size and random sign are caught by the screen on their size",
      any("autocorrelated" in x["message"] for x in w_vol), w_vol)
# infinite or empty intervals are counted in a finding
r_ = CI(pd.Series(y_), pd.Series(np.zeros(30)), alpha=0.2, gamma=0.5, show=False)
# v2.7.1: the text of the notice changed ("N empty because the level went past 0 (a sure miss)")
check("aci: a notice counts the empty intervals",
      any("empty because the level went past 0 (a sure miss)" in x["message"] for x in r_["warnings"]))
r_ = CI(iid, iid * 0, method="rolling", calib_size=60, show=False)
check("rolling with finite intervals only: no such notice", not any("infinite" in x["message"] for x in r_["warnings"]))
# no evaluated row: no slack notice with inf or nan, and the action gives the record needed
r_ = CI(pd.Series(np.arange(20.0)), pd.Series(np.zeros(20)), h=3, show=False)
check("aci with nothing evaluated: one warning, asking for calib + h = 22 forecasts, no 'inf' or 'nan' text",
      r_["n_evaluated"] == 0 and [x["level"] for x in r_["warnings"]].count("warning") == 1
      and "22 forecasts" in next(x for x in r_["warnings"] if x["level"] == "warning")["action"] and "nan" not in str(r_["warnings"]) and "inf" not in str(r_["warnings"]),
      r_["warnings"])
# the coverage interval is a 95% Wilson interval whatever alpha; the level prints with its digits (97.5%)
r_ = CI(iid, iid * 0, alpha=0.025, show=False)
lo_, hi_ = proportion_confint(round(r_["coverage"] * r_["n_evaluated"]), r_["n_evaluated"], alpha=0.05, method="wilson")
check("alpha 0.025: coverage interval is the 95% Wilson interval", abs(r_["coverage_ci"][0] - lo_) < 1e-12
      and abs(r_["coverage_ci"][1] - hi_) < 1e-12)
_, out = quiet(CI, iid, iid * 0, alpha=0.025)
check("alpha 0.025: printed as level 97.5%", "level 97.5%" in out, out[:200])
# under-coverage action depends on the method
big2 = pd.Series(np.r_[rng.standard_normal(100), 8 * rng.standard_normal(60)])
w_ = CI(big2, big2 * 0, calib_size=100, show=False)["warnings"]
check("aci under-covering: the action does not tell the user to switch to aci",
      any("empirical coverage" in x["message"] for x in w_) and not any("method='aci'" in x["action"] for x in w_
                                                                          if "empirical coverage" in x["message"]), w_)

# ============================================================ 10. what show prints
_, out = quiet(CI, iid, iid * 0, method="rolling", h=4, calib_size=60)
check("show: header, coverage with its Wilson interval, and the finding with level and action",
      "Conformal prediction intervals (rolling, level 95%, horizon 4)" in out and "Wilson 95% CI" in out
      and "WARNING: errors of 4-step forecasts overlap" in out and "action: use method='aci'" in out, out)
_, out = quiet(CI, iid, iid * 0)
check("show (aci): the long-run guarantee with its slack and the notice", "long-run guarantee: share of misses within ±"
      in out and "NOTICE: the long-run guarantee says only" in out, out)

# ---------------------------------------------------------------------------------------------------------------
# v2.12.10 (VALIDATION.md level C -> A): forecast_metrics against values written here (RMSE, MAE, bias, MAPE, Theil
# U, MASE on small vectors; the Pesaran-Timmermann 1992 statistic from the counts of the 2 x 2 table of signs, not
# from shares), and rolling_origin with the mean model (order (0, 0, 0), constant), whose forecast is the mean of
# the estimation window (Gaussian likelihood: the MLE of the constant is the sample mean), so the window, refit_every,
# h and the origin and target dates are checked against means computed here. Tolerance 1e-12 relative for the
# metrics; 1e-8 for rolling_origin (the constant comes from SARIMAX's optimizer; 4.4e-16 measured).
# ---------------------------------------------------------------------------------------------------------------
_a = np.array([3.0, 5.0, 2.0, 8.0])
_f = np.array([2.5, 6.0, 2.0, 7.0])
_nv = np.array([2.0, 3.0, 5.0, 2.0])
_fm = fc.forecast_metrics(_a, _f, naive=_nv, insample_scale=2.0)
_e = [0.5, -1.0, 0.0, 1.0]
_rmse = math.sqrt(sum(v * v for v in _e) / 4)
check("v2.12.10: forecast_metrics by hand: RMSE sqrt(2.25/4), MAE 2.5/4, bias 0.5/4 (actual - forecast), MAPE 100 x "
      "mean(|e/a|), Theil U RMSE/RMSE(naive) with naive errors 1, 2, -3, 6, MASE MAE/2; no directional keys without "
      "last_actual",
      abs(_fm["RMSE"] / _rmse - 1) < 1e-12 and abs(_fm["MAE"] - 0.625) < 1e-12 and abs(_fm["bias(mean error)"] - 0.125) < 1e-12
      and abs(_fm["MAPE_%"] - 100 * (0.5 / 3 + 1 / 5 + 0 + 1 / 8) / 4) < 1e-12
      and abs(_fm["Theil_U(RMSE/RMSE_naive)"] / (_rmse / math.sqrt((1 + 4 + 9 + 36) / 4)) - 1) < 1e-12
      and abs(_fm["MASE"] - 0.3125) < 1e-12 and "PT_p_value" not in _fm, _fm)
check("v2.12.10: forecast_metrics: MAPE left out when an actual is 0 and with direction='return'",
      "MAPE_%" not in fc.forecast_metrics([0.0, 1.0], [0.5, 1.0])
      and "MAPE_%" not in fc.forecast_metrics(_a, _f, direction="return"))


def _pt_counts(a, f):
    """Pesaran-Timmermann (1992) from the 2 x 2 table of signs (zeros left out)."""
    pairs = [(x > 0, y > 0) for x, y in zip(a, f) if x != 0 and y != 0]
    n = len(pairs)
    n11 = sum(1 for x, y in pairs if x and y)
    n10 = sum(1 for x, y in pairs if x and not y)
    n01 = sum(1 for x, y in pairs if not x and y)
    n00 = n - n11 - n10 - n01
    P = (n11 + n00) / n
    Py, Px = (n11 + n10) / n, (n11 + n01) / n
    Ps = Py * Px + (1 - Py) * (1 - Px)
    var_p = Ps * (1 - Ps) / n
    var_ps = ((2 * Py - 1) ** 2 * Px * (1 - Px) + (2 * Px - 1) ** 2 * Py * (1 - Py)) / n + 4 * Py * Px * (1 - Py) * (1 - Px) / n ** 2
    S = (P - Ps) / math.sqrt(var_p - var_ps)
    return P, 0.5 * math.erfc(S / math.sqrt(2))


_g12 = np.random.default_rng(212107)
_ra = _g12.normal(size=80)
_rf = 0.6 * _ra + _g12.normal(size=80)
_ra[[3, 9]] = 0.0
_fr = fc.forecast_metrics(_ra, _rf, direction="return")
_P, _pv = _pt_counts(_ra, _rf)
_lvl_a, _lvl_f, _last = 100 + _ra, 100 + _rf, np.full(80, 100.0)
_fl = fc.forecast_metrics(_lvl_a, _lvl_f, last_actual=_last)
check("v2.12.10: forecast_metrics directional accuracy and PT one-sided p equal the 2 x 2 count formula, with "
      "direction='return' and with levels minus last_actual (zeros left out)",
      abs(_fr["directional_accuracy"] - _P) < 1e-12 and abs(_fr["PT_p_value"] / _pv - 1) < 1e-10
      and abs(_fl["directional_accuracy"] - _P) < 1e-12 and abs(_fl["PT_p_value"] / _pv - 1) < 1e-10 and _pv < 0.05,
      (_fr, _P, _pv))

_yy = pd.Series(np.random.default_rng(212108).normal(5, 2, 60), index=pd.date_range("2020-01-31", periods=60, freq="ME"))
_ok, _info = True, []
for _w, _rfe, _h in ((None, 1, 1), (20, 1, 1), (None, 3, 1), (None, 1, 3), (15, 1, 2)):
    _ro = fc.rolling_origin(_yy, order=(0, 0, 0), start=40, h=_h, window=_w, refit_every=_rfe)
    _ref, _tg, _og = [], [], []
    for _i, _o in enumerate(range(40, 60 - _h + 1)):
        _lo = 0 if _w is None else max(0, _o - _w)
        _end = _o if (_rfe == 1 or _w is not None) else 40 + (_i // _rfe) * _rfe   # parameters kept between refits
        _ref.append(_yy.iloc[_lo:_end].mean())
        _tg.append(_yy.index[_o + _h - 1]); _og.append(_yy.index[_o - 1])
    _d_ = float(np.max(np.abs(_ro["forecast"].to_numpy() / np.array(_ref) - 1)))
    _ok = _ok and _d_ < 1e-8 and list(_ro.index) == _tg and list(_ro["origin"]) == _og \
        and np.array_equal(_ro["actual"].to_numpy(), _yy.loc[_tg].to_numpy())
    _info.append((_w, _rfe, _h, _d_))
check("v2.12.10: rolling_origin with the mean model: each forecast is the mean of its estimation window (expanding, "
      "window 20 and 15, refit_every 3 keeping the constant between refits, h 1, 2, 3); target date t + h - 1, origin "
      "date t - 1, actual taken at the target", _ok, _info)
# review r1 S3-2: the mean model has no state; an AR(1) does. Between refits (refit_every 3) the forecast is
# c + phi y_t with the parameters of the last refit, written here (SARIMAX trend "c": phi(L) y_t = c + e_t)
from statsmodels.tsa.statespace.sarimax import SARIMAX as _SARIMAX  # noqa: E402
_g15 = np.random.default_rng(212113)
_ya = np.zeros(80)
_ea = _g15.normal(size=80)
for _t in range(1, 80):
    _ya[_t] = 1 + 0.6 * _ya[_t - 1] + _ea[_t]
_ya = pd.Series(_ya, index=pd.date_range("2019-01-31", periods=80, freq="ME"))
_ok_ar, _par = True, {}
for _h in (1, 2):
    _ro_a = fc.rolling_origin(_ya, order=(1, 0, 0), start=60, h=_h, refit_every=3)
    for _i, _o in enumerate(range(60, 80 - _h + 1)):
        _last = 60 + (_i // 3) * 3
        if _last not in _par:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _par[_last] = _SARIMAX(_ya.iloc[:_last], order=(1, 0, 0), trend="c").fit(disp=False).params
        _fa = _ya.iloc[_o - 1]
        for _ in range(_h):
            _fa = _par[_last]["intercept"] + _par[_last]["ar.L1"] * _fa
        _ok_ar = _ok_ar and abs(_ro_a["forecast"].iloc[_i] / _fa - 1) < 1e-8
check("v2.12.10 (review r1 S3-2): rolling_origin with an AR(1) and refit_every 3: between refits the state takes the "
      "new observation and the forecast is c + phi y_t (h 2: iterated) with the last refit's parameters", _ok_ar)
_rw3 = fc.rolling_origin(_ya, order=(1, 0, 0), start=60, window=30, refit_every=3)
_rw1 = fc.rolling_origin(_ya, order=(1, 0, 0), start=60, window=30, refit_every=1)
check("v2.12.10 (review r1 S3-2): with a window every origin is re-estimated, refit_every ignored (the docstring says "
      "so)", _rw3.equals(_rw1) and not _rw3.equals(fc.rolling_origin(_ya, order=(1, 0, 0), start=60, refit_every=3)))
_xe = pd.DataFrame({"x": _g15.normal(size=80)}, index=_ya.index).shift(1)
def _ro_or_empty(*a, **k):
    """rolling_origin, or an empty frame when it raises (v2.12.19: so that a broken function fails the check that
    follows, not the file)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fc.rolling_origin(*a, **k)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


_re = _ro_or_empty(_ya, order=(1, 0, 0), start=50, exog=_xe)
_re2 = _ro_or_empty(_ya.iloc[1:], order=(1, 0, 0), start=50, exog=_xe.iloc[1:])
# a gap in the middle of exog: refused by the skill since v2.12.19 (FC-01; the block at the end of this file)
check("v2.12.10 (review r1 S3-2): rolling_origin with a lagged exog drops its first row (missing) and equals the run "
      "on the data without it (79 rows, 29 forecasts from position 50)", _re.equals(_re2) and len(_re) == 29,
      (len(_re), len(_re2)))
_ro_s = fc.rolling_origin(_yy, order=(0, 0, 0), start=0.8)
check("v2.12.10: rolling_origin with start as a share: 0.8 of 60 is the position 48 (12 forecasts)",
      len(_ro_s) == 12 and _ro_s.index[0] == _yy.index[48], (len(_ro_s), _ro_s.index[0]))

# ------------------------------------------------------------------ v2.12.19 (FC-01): a hole in the middle of exog
# Before: the rows with a missing regressor were dropped wherever they were, and with one in the middle statsmodels
# refused the forecast ("No supported index is available"). Now the skill refuses, names the dates, and still drops
# the incomplete rows at the two ends (what lag_exog leaves).


def _err_text(f, *a, **k):
    """The message of the ValueError that f raises; "" when it raises nothing; "other: ..." for another exception."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f(*a, **k)
    except ValueError as _e:
        return str(_e)
    except Exception as _e:  # noqa: BLE001
        return f"other: {type(_e).__name__}: {_e}"
    return ""


_xf = pd.DataFrame({"x": _g15.normal(size=80), "w": _g15.normal(size=80)}, index=_ya.index)
_x1 = _xf.copy()
_x1.iloc[40, 1] = np.nan
_m1 = _err_text(fc.rolling_origin, _ya, order=(1, 0, 0), start=60, exog=_x1)
check("v2.12.19 FC-01: one missing value in the middle of exog (date index): ValueError of the skill that counts the "
      "row, gives its date and says what to do; not the statsmodels message",
      _m1.startswith("rolling_origin: exog has 1 row(s) with a missing value between complete rows")
      and str(_ya.index[40]) in _m1 and "fill those values" in _m1 and "No supported index" not in _m1, _m1)
_yi = pd.Series(_ya.to_numpy().copy())     # a copy: without copy-on-write (pandas 2.2) the array is shared
_xi = pd.DataFrame(_xf.to_numpy().copy(), columns=["x", "w"])
_xi.iloc[[30, 31, 33, 35, 36, 38, 39], 0] = np.nan
_m2 = _err_text(fc.rolling_origin, _yi, order=(1, 0, 0), start=60, exog=_xi)
check("v2.12.19 FC-01: seven rows with a hole (integer index): the message counts 7, lists the first five positions "
      "(30, 31, 33, 35, 36) and then '...', and does not list the sixth (38)",
      _m2.startswith("rolling_origin: exog has 7 row(s)") and "(at 30, 31, 33, 35, 36, ...)" in _m2
      and "38" not in _m2, _m2)
_x5 = _xf.copy()
_x5.iloc[[10, 20, 30, 40, 50], 0] = np.nan
_m5 = _err_text(fc.rolling_origin, _ya, order=(1, 0, 0), start=60, exog=_x5)
check("v2.12.19 FC-01: exactly five rows with a hole: all five dates and no '...'",
      _m5.startswith("rolling_origin: exog has 5 row(s)") and all(str(_ya.index[_i]) in _m5 for _i in
                                                                  (10, 20, 30, 40, 50)) and "..." not in _m5, _m5)
# the two ends: rows 0, 1 (start) and 78, 79 (end) incomplete; the run equals the one on rows 2..77
_x2 = _xf.copy()
_x2.iloc[[0, 1], 0] = np.nan
_x2.iloc[[78, 79], 1] = np.nan
_ra = _ro_or_empty(_ya, order=(1, 0, 0), start=50, exog=_x2)
_rb = _ro_or_empty(_ya.iloc[2:78], order=(1, 0, 0), start=50, exog=_xf.iloc[2:78])
check("v2.12.19 FC-01: incomplete rows at the start (2) and at the end (2) are dropped: the run equals the one on the "
      "76 complete rows (26 forecasts from position 50, the last target is row 77)",
      len(_ra) == 26 and _ra.equals(_rb) and _ra.index[-1] == _ya.index[77], (len(_ra), len(_rb)))
# an end hole next to a middle hole: only the middle one is an error, and it is located in the original index
_x3 = _xf.copy()
_x3.iloc[0, 0] = np.nan
_x3.iloc[2, 0] = np.nan
_m3 = _err_text(fc.rolling_origin, _ya, order=(1, 0, 0), start=60, exog=_x3)
check("v2.12.19 FC-01: row 0 missing (an end) and row 2 missing (between complete rows 1 and 3): the error counts 1 "
      "row and gives the date of row 2, not of row 0",
      _m3.startswith("rolling_origin: exog has 1 row(s)") and str(_ya.index[2]) in _m3
      and str(_ya.index[0]) not in _m3, _m3)
_x4 = _xf.copy()
_x4["x"] = np.nan
_m4 = _err_text(fc.rolling_origin, _ya, order=(1, 0, 0), start=60, exog=_x4)
check("v2.12.19 FC-01: no complete row at all: a ValueError that says so",
      _m4.startswith("rolling_origin: no row of exog is complete"), _m4)
# exog on another index: after the reindex every row is missing; the same message points at the index
_x6 = pd.DataFrame(_xf.to_numpy().copy(), columns=["x", "w"])
_m6 = _err_text(fc.rolling_origin, _ya, order=(1, 0, 0), start=60, exog=_x6)
check("v2.12.19 FC-01: exog with another index (integers against dates): the message says to check that exog and y "
      "share their index", "share their index" in _m6, _m6)
_rc = _ro_or_empty(_ya, order=(1, 0, 0), start=60, exog=_xf)
check("v2.12.19 FC-01: a complete exog runs as before (20 forecasts from position 60, all finite)",
      len(_rc) == 20 and bool(np.isfinite(_rc["forecast"]).all()) and _m1 != "" and _m4 != "")

# ------------------------------------------------------------------ v2.12.19 (TS-02): auto_arima, lags and AICc note
# The residual check used min(10, n/5) lags whatever the seasonal period, so with a period of 12 it never looked at
# the seasonal lag. It now uses twice the period when that is more than 10 (still at most n/5). References: the
# statistic written here with loops, simulation with known truth (bands fixed before running from
# claude/scripts/v21219/mede_teste_ts02.log in the development repository, other seeds: with the seasonal order
# right 6.7% of 1000 rejected; with the seasonal term left out 100% of 300 with 24 lags and 32.7% with 10).
import zlib  # noqa: E402
import volatility as _vol19  # noqa: E402


def _shown19(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = f(*a, **k)
    return r, buf.getvalue()


def _sar19(seed, n, phi, Phi, s=12, burn=300):
    """(1 - phi L)(1 - Phi L^s) y = e, e iid normal."""
    e = np.random.default_rng(seed).standard_normal(n + burn)
    u, y = np.zeros(n + burn), np.zeros(n + burn)
    for t in range(s, n + burn):
        u[t] = Phi * u[t - s] + e[t]
    for t in range(1, n + burn):
        y[t] = phi * y[t - 1] + u[t]
    return pd.Series(y[burn:])


def _q_loops(v, lags):
    m = math.fsum(v) / len(v)
    q = 0.0
    for k in range(1, lags + 1):
        e = [(v[i] - m) * (v[i - k] - m) for i in range(k, len(v))]
        q += math.fsum(e) ** 2 / math.fsum(x * x for x in e)
    return q


_lag_rows = []
for _n, _s in ((400, 12), (400, 4), (400, 7), (100, 12), (55, 12), (400, None), (30, None), (60, 12)):
    (_b, _rk), _txt = _shown19(fc.auto_arima, _sar19(2121960 + _n + (_s or 0), _n, 0.0, 0.6, s=_s or 12), d=0, D=0,
                               seasonal_period=_s, max_p=0, max_q=0, max_P=1, max_Q=0)
    _P = (_rk.iloc[0]["seasonal"] or (0, 0, 0, 0))[0]
    _lag_rows.append((_n, _s, _b.residual_check["lags"], _b.residual_check["model_df"], _P,
                      "fewer than the seasonal period" in _txt, f"Ljung-Box({_b.residual_check['lags']})" in _txt))
check("v2.12.19 TS-02, lags of the residual check: twice the period when that is above 10 and n/5 allows (period 12: "
      "24 with n 400, 20 with n 100), 14 with period 7, 10 with period 4 and without a period (6 with n 30); with "
      "n 55 and period 12 they are 11 = n/5, below the period, and with n 60 they are 12, the period itself",
      [r[2] for r in _lag_rows] == [24, 10, 14, 20, 11, 10, 6, 12] and all(r[6] for r in _lag_rows), _lag_rows)
check("v2.12.19 TS-02: the seasonal P is in model_df exactly when the lags reach the period (all the cases with a "
      "period but n 55, where P = 1 was selected and model_df is 0; with n 60 the 12 lags reach the period 12), "
      "and the line 'fewer than the seasonal period' is printed in the case of n 55 alone",
      all(r[4] == 1 for r in _lag_rows[:5]) and _lag_rows[7][4] == 1
      and [r[3] for r in _lag_rows] == [1, 1, 1, 1, 0, 0, 0, 1]
      and [r[5] for r in _lag_rows] == [False, False, False, False, True, False, False, False], _lag_rows)
(_b24, _rk24), _t24 = _shown19(fc.auto_arima, _sar19(2121961, 400, 0.0, 0.6), d=0, D=0, seasonal_period=12, max_p=0,
                               max_q=0, max_P=1, max_Q=0)
_res24 = [float(x) for x in np.asarray(_b24.resid, float)]
_p24 = float(stats.chi2.sf(_q_loops(_res24, 24), 24 - 1))
check("v2.12.19 TS-02: with 24 lags robust_p is the chi2(24 - 1) tail of the statistic written with loops over the "
      "400 residuals (1e-10), and it is not the one of 10 lags",
      _b24.residual_check["lags"] == 24 and _b24.residual_check["model_df"] == 1 and len(_res24) == 400
      and abs(_b24.residual_check["robust_p"] / _p24 - 1) < 1e-10
      and abs(float(stats.chi2.sf(_q_loops(_res24, 10), 9)) / _p24 - 1) > 1e-3
      and f"robust Ljung-Box(24) on residuals p = {_b24.residual_check['robust_p']:.3f}" in _t24,
      (_b24.residual_check, _p24))
_r24 = _r10 = _n_om = 0
for _i in range(60):
    _bo, _ = fc.auto_arima(_sar19(zlib.crc32(f"v21219-omit-{_i}".encode()), 300, 0.5, 0.5), d=0, D=0,
                           seasonal_period=12, max_p=1, max_q=0, max_P=0, max_Q=0, show=False)
    _n_om += _bo.residual_check["lags"] == 24
    _r24 += _bo.residual_check["robust_p"] < 0.05
    _r10 += stats.chi2.sf(_vol19._robust_q(np.asarray(_bo.resid, float), 10)[0], 10 - _bo.residual_check["model_df"]) < 0.05
check("v2.12.19 TS-02, a seasonal AR of 0.5 at period 12 left out of the model (60 series, n = 300): the check, with "
      "24 lags, rejects in at least 54 of them; the 10 lags of before, on the same residuals, in at most 36",
      _n_om == 60 and _r24 >= 54 and _r10 <= 36, (_n_om, _r24, _r10))
print(f"     (series {_n_om}, rejected with 24 lags {_r24}, with 10 lags {_r10})")
_rej19 = _sel19 = 0
for _i in range(400):
    _bs, _rks = fc.auto_arima(_sar19(zlib.crc32(f"v21219-size-{_i}".encode()), 200, 0.0, 0.5), d=0, D=0,
                              seasonal_period=12, max_p=0, max_q=0, max_P=1, max_Q=0, show=False)
    _sel19 += _rks.iloc[0]["seasonal"][0] == 1 and _bs.residual_check["lags"] == 24 and _bs.residual_check["model_df"] == 1
    _rej19 += _bs.residual_check["robust_p"] < 0.05
check("v2.12.19 TS-02, the seasonal order right (400 series, seasonal AR 0.5 at period 12, n = 200, 24 lags, P "
      "discounted): the check rejects at 5% in at most 11% of them (44)",
      _sel19 == 400 and _rej19 <= 44, (_sel19, _rej19))
print(f"     (series with the seasonal term selected and 24 lags {_sel19}, rejected {_rej19})")
# the note on the selected order: white noise with n = 120 and p, q up to 1; seeds from claude/scripts/v21219/busca_fc.log
_wn = lambda seed: pd.Series(np.random.default_rng(seed).standard_normal(120))  # noqa: E731
(_, _rkA), _tA = _shown19(fc.auto_arima, _wn(2121931), d=0, max_p=1, max_q=1)
(_, _rkB), _tB = _shown19(fc.auto_arima, _wn(2121930), d=0, max_p=1, max_q=1)
(_, _rkC), _tC = _shown19(fc.auto_arima, _wn(2121949), d=0, max_p=1, max_q=1, ic="bic")
(_, _rkD), _tD = _shown19(fc.auto_arima, _wn(2121931), d=0, max_p=1, max_q=1, ic="aic")
(_, _rkE), _tE = _shown19(fc.auto_arima, _wn(2121949), d=0, max_p=1, max_q=1)
check("v2.12.19 TS-02, the selected order: when AICc selects an AR or MA term (white noise, seed 2121931: (1, 0, 1)) "
      "the function prints once the share of series without autocorrelation in which it does so (65% to 83% with "
      "the default grid, three or more terms in 47% to 65%, BIC 7% to 13%); not when AICc selects (0, 0, 0), not "
      "with ic='bic' even when BIC selects a term (seed 2121949: (0, 0, 1))",
      _rkA.iloc[0]["order"] == (1, 0, 1) and _tA.count(fc._AICC_RATE) == 1
      and "picked some AR or MA term in 65% to 83% of them" in fc._AICC_RATE
      and "three or more terms in 47% to 65%" in fc._AICC_RATE
      and "BIC in 7% to 13%" in fc._AICC_RATE and "AICc over p and q up to 5 (the default grid)" in fc._AICC_RATE
      and _rkB.iloc[0]["order"] == (0, 0, 0) and fc._AICC_RATE not in _tB and "Selected: ARIMA(0, 0, 0)" in _tB
      and _rkC.iloc[0]["order"] == (0, 0, 1) and fc._AICC_RATE not in _tC,
      (_rkA.iloc[0]["order"], _rkC.iloc[0]["order"]))
# review r1 (F8): the shares are those of the default grid and the note came with any grid; it now names the two
# grids that were measured, and comes with ic="aic" too (the penalty of AIC is smaller than the one of AICc: in the
# series of seed 2121931 AIC selects the same (1, 0, 1))
check("v2.12.19 TS-02 (review r1, F8): the note names the grids that were measured (p and q up to 5: 65% to 83%; up "
      "to 2: 41% to 47%), says that 4% to 9% of the series were differenced first, and is printed once with "
      "ic='aic' when AIC selects a term",
      "over p and q up to 2, AICc picked one in 41% to 47%" in fc._AICC_RATE
      and "(n = 200 and 500, iid and GARCH errors; three or more terms in 47% to 65%;" in fc._AICC_RATE
      and "4% to 9% of the series were differenced first, and all of those got a term" in fc._AICC_RATE
      and "A smaller grid does not pick a term more often, and AIC penalizes each parameter less than AICc"
      in fc._AICC_RATE and _rkD.iloc[0]["order"] == (1, 0, 1) and _tD.count(fc._AICC_RATE) == 1, _rkD.iloc[0]["order"])
# review r1 (F9): nothing is printed with show=False (the note was inside the block of show, with no check)
_q19 = [_shown19(fc.auto_arima, _wn(_sd), d=0, max_p=1, max_q=1, show=False) for _sd in (2121931, 2121949)]
check("v2.12.19 TS-02 (review r1, F9): with show=False auto_arima prints nothing, also when AICc selects a term "
      "(seeds 2121931 and 2121949), and selects the same orders",
      [_t for _, _t in _q19] == ["", ""]
      and [_r[1].iloc[0]["order"] for _r, _ in _q19] == [(1, 0, 1), (0, 0, 1)], [_t[:80] for _, _t in _q19])
_t55 = next(_txt for _txt in [_shown19(fc.auto_arima, _sar19(2121960 + 55 + 12, 55, 0.0, 0.6), d=0, D=0,
                                       seasonal_period=12, max_p=0, max_q=0, max_P=1, max_Q=0)[1]])
check("v2.12.19 TS-02 (review r1, F9): with n = 55 and period 12 the note is the whole sentence: 11 lags (n/5), "
      "fewer than the period, 'it does not test the seasonal lag', and where to look",
      "Note: the residual check has 11 lags (n/5), fewer than the seasonal period (12): it does not test the "
      "seasonal lag; look at the ACF of the residuals at the period." in " ".join(_t55.split()), _t55[-300:])
# review r1 (F6): two calls that ran before v2.12.19 and are now refused, and the advice of the message
_x7 = _xf.copy()
_x7.iloc[78, 0] = np.nan                 # the last-but-one row: it was dropped, and the last date was forecast
_m7 = _err_text(fc.rolling_origin, _ya, order=(1, 0, 0), start=60, exog=_x7)   # from a window ending two dates before
_x8 = _xf.copy()
_x8.iloc[1, 0] = np.nan                  # row 1, with a rolling window of 40 from position 60: no window has it
_m8 = _err_text(fc.rolling_origin, _ya, order=(1, 0, 0), start=60, exog=_x8, window=40, h=3)
_adv19 = ("the walk-forward needs every regressor at every date from the first complete row to the last; fill those "
          "values with what was known at the time, or start the sample after them, or end it before them (missing "
          "rows at the start or at the end, as lag_exog leaves, are dropped)")
check("v2.12.19 FC-01 (review r1, F6): a hole in the last-but-one row, and a hole in row 1 with a rolling window that "
      "never contains it, are refused with the date of the hole (both ran before v2.12.19: CHANGELOG)",
      _m7.startswith("rolling_origin: exog has 1 row(s) with a missing value between complete rows (at "
                     + str(_ya.index[78]) + ")")
      and _m8.startswith("rolling_origin: exog has 1 row(s) with a missing value between complete rows (at "
                         + str(_ya.index[1]) + ")"), (_m7[:120], _m8[:120]))
check("v2.12.19 FC-01 (review r1, F9): the message ends with the whole advice: fill with what was known at the time "
      "(no value of a later date), or start the sample after the holes, or end it before them",
      all(_m.endswith(": " + _adv19) for _m in (_m1, _m2, _m5, _m3, _m7, _m8))
      and "next date" not in _m1 and "later" not in _m1, _m1[-260:])
check("v2.12.19 TS-02, the selected order: an MA term alone counts (seed 2121949, AICc selects (0, 0, 1): the note is "
      "printed once)", _rkE.iloc[0]["order"] == (0, 0, 1) and _tE.count(fc._AICC_RATE) == 1, _rkE.iloc[0]["order"])

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
