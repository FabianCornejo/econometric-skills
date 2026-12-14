"""Tests of dependence.py functions changed from v2.12.6 on (T4: tests by module), and of the serial-dependence
warning of inference.correlation_test (v2.12.6, D5).

rank_correlations (kendall_p_hac) and mi_permutation_test (scheme="circular"). References do not reuse the code:
- R (tools/r_reference/dependence_v2126_reference.R, output committed): cor.test(method = "kendall") for tau-b and
  the i.i.d. p (exact up to n < 50), sandwich::lrvar for the long-run variance of the rank product, and the p written
  in R from the formula;
- closed form: for two independent Gaussian AR(1) series the long-run variance of a = (2U - 1)(2V - 1) is
  (1/9) [1 + 2 sum_k s_k^2], s_k = (6/pi) arcsin(phi^k / 2) the rank autocorrelation of a Gaussian AR(1);
- with independent rows (no positive dependence) kendall_p_hac must be scipy's i.i.d. p, unchanged;
- the circular test with all n - 1 shifts is an enumeration, recounted here from the definition.

Run from the repository root:  python3 tests/test_dependence.py
"""
import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import dependence as dp  # noqa: E402
import inference as inf  # noqa: E402
from estimation import _lrv_prewhitened  # noqa: E402

warnings.simplefilter("ignore")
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


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def same(mine, theirs, tol):
    """Relative difference against R's value (the helper tools/validation_diffs.py measures)."""
    return abs(float(mine) - float(theirs)) <= tol * abs(float(theirs))



def mono_warn(ws, col, way="down"):
    """v2.12.7 (decision J1; review r2, S3-1 and S3-2): one warning naming col, with the three readings (sorted
    cross-section, time index, level or count) and their actions."""
    return (len(ws) == 1 and ws[0]["level"] == "warning" and f"{col} never goes back {way} the rows" in ws[0]["message"]
            and "cross-section" in ws[0]["message"] and "then by another column" in ws[0]["message"]
            and f"{col} is a time index" in ws[0]["message"] and "test of trend" in ws[0]["message"]
            and f"{col} is a level or a cumulative count" in ws[0]["message"]
            and "kendall_p_iid" in ws[0]["action"] and "correlate changes" in ws[0]["action"]
            and "quote neither p" in ws[0]["action"]
            and "read kendall_p_hac if the other column is stationary" in ws[0]["action"]
            and "test the mean of its changes if it is a level" in ws[0]["action"]
            and "(it held 4% to 10% at 5%)" in ws[0]["action"])

def ar1(phi, n, g, burn=300):
    e = g.normal(size=n + burn)
    x = np.zeros(n + burn)
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + e[t]
    return x[burn:]


REF = json.loads((ROOT / "tools/r_reference/output/dependence_v2126_reference.json").read_text())
DAT = pd.read_csv(ROOT / "tests/data/dependence_v2126.csv")

# ============================================================ 1. kendall_p_hac against R
for s_ in ("K1", "K2", "K3", "K4"):   # K4: n = 50, the normal p as R (S2-4)
    d = DAT.loc[DAT.set == s_]
    tab = dp.rank_correlations(d[["x", "y"]], show=False)
    k = dp._kendall_hac(d.x.to_numpy(), d.y.to_numpy())
    R_ = REF[s_]
    check(f"{s_}: tau-b, i.i.d. p, LRV ratio and kendall_p_hac equal R (rel 1e-9)",
          same(tab["kendall_tau"].iloc[0], R_["tau"], 1e-9) and same(k["p_iid"], R_["p_iid"], 1e-9)
          and same(k["ratio"], R_["ratio"], 1e-9) and same(tab["kendall_p_hac"].iloc[0], R_["p"], 1e-9),
          (tab.iloc[0].to_dict(), k, R_))
check("K2 (n 40, no ties): the exact i.i.d. p of R's cor.test (scipy's 'auto' gave the normal one, 0.8888)",
      same(dp._kendall_hac(DAT.loc[DAT.set == "K2", "x"].to_numpy(), DAT.loc[DAT.set == "K2", "y"].to_numpy())["p_iid"],
           REF["K2"]["p_iid"], 1e-9))

# ============================================================ 2. closed form of the long-run variance of a
g = np.random.default_rng(2126)
phi = 0.8
s_k = (6 / np.pi) * np.arcsin(phi ** np.arange(1, 400) / 2)
truth = (1 + 2 * np.sum(s_k ** 2)) / 9
n = 200_000
x, y = ar1(phi, n, g), ar1(phi, n, g)
a = (2 * stats.rankdata(x) / (n + 1) - 1) * (2 * stats.rankdata(y) / (n + 1) - 1)
lrv, _ = _lrv_prewhitened(a)
check(f"two AR(1) 0.8: LRV of the rank product {lrv:.4f} within 5% of the closed form {truth:.4f} (band fixed before)",
      rel(lrv, truth) < 0.05)
check("i.i.d. closed form: gamma0 of the rank product near 1/9 (4/(9n) is the classical variance of tau)",
      abs(np.mean((a - a.mean()) ** 2) - 1 / 9) < 0.01)

# ============================================================ 3. the floor: no positive dependence, scipy's p unchanged
seen = 0
for seed in range(20):
    gg = np.random.default_rng(seed)
    x, y = gg.normal(size=120), gg.normal(size=120)
    k = dp._kendall_hac(x, y)
    if k["ratio"] <= 1:
        seen += 1
        if k["p"] != stats.kendalltau(x, y)[1]:
            check(f"seed {seed}: ratio <= 1 but kendall_p_hac differs from scipy's p", False, k)
check(f"independent rows: in the {seen} seeds of 20 with ratio <= 1, kendall_p_hac is scipy's p exactly", seen >= 3)
x, y = ar1(0.8, 300, g), ar1(0.8, 300, g)
k = dp._kendall_hac(x, y)
check("two AR(1) 0.8: ratio > 1 and kendall_p_hac larger than the i.i.d. p", k["ratio"] > 1 and k["p"] > k["p_iid"], k)

# ============================================================ 4. rank_correlations: columns, limits, findings
df = pd.DataFrame({"a": ar1(0.8, 300, g), "b": ar1(0.8, 300, g), "c": g.normal(size=300)})
tab = dp.rank_correlations(df, show=False)
check("rank_correlations: columns exact (kendall_p gone, D3; kendall_p_iid by name, E1), one row per pair",
      list(tab.columns) == ["pearson", "spearman", "kendall_tau", "kendall_p_hac", "kendall_p_iid", "n"] and len(tab) == 3
      and set(tab.attrs) == {"used", "warnings"} and tab.attrs["warnings"] == [], (tab, tab.attrs))
t99 = dp.rank_correlations(df.iloc[:99], show=False)
t100 = dp.rank_correlations(df.iloc[:100], show=False)
check("99 rows: a short-sample notice per pair; 100 rows: none",
      len(t99.attrs["warnings"]) == 3 and all("fewer than 100" in w["message"] for w in t99.attrs["warnings"])
      and t100.attrs["warnings"] == [], (t99.attrs, t100.attrs))
t9 = dp.rank_correlations(df.iloc[:9], show=False)
t10 = dp.rank_correlations(df.iloc[:10], show=False)
check("9 rows: kendall_p_hac NaN with the notice; 10 rows: a number",
      t9["kendall_p_hac"].isna().all() and "fewer than 10" in t9.attrs["warnings"][0]["message"]
      and t10["kendall_p_hac"].notna().all())
lv = pd.DataFrame({"p": np.cumsum(g.normal(size=400)), "q": np.cumsum(g.normal(size=400))})
wl = dp.rank_correlations(lv, show=False).attrs["warnings"]
check("two random walks (levels): the warning that trending series correlate when unrelated",
      len(wl) == 1 and wl[0]["level"] == "warning" and "correlate changes or returns" in wl[0]["action"], wl)
check("the level warning quotes estimation.LEVELS_LAG1 (0.93)", "above 0.93" in wl[0]["message"])
# review r1, S3-4: a capped rank product without levels (x alternating, y a slow wave) gets no level warning
tt_ = np.arange(300)
xa = np.where(tt_ % 2 == 0, 1.0, -1.0) * (1 + tt_ / 300)          # the reviewer's case (capped_warning.py)
ya = 1 + np.sin(tt_ / 40) + 0.001 * np.random.default_rng(5).normal(size=300)
ka = dp._kendall_hac(xa, ya)
ta = dp.rank_correlations(pd.DataFrame({"xa": xa, "ya": ya}), show=False)
check("rank product capped at -0.97 but x is not a level: no level warning (it fired before the fix)",
      ka["rho_capped"] and not ka["levels"] and not any("levels or trends" in w["message"] for w in ta.attrs["warnings"]),
      (ka, ta.attrs["warnings"]))
# E1: kendall_p_iid and the notice of sorted rows
xs_ = np.sort(g.normal(size=80))
ys_ = 0.5 * xs_ + g.normal(size=80)
ts_ = dp.rank_correlations(pd.DataFrame({"x": xs_, "y": ys_}), show=False)
check("a cross-section saved sorted by x: the warning with both readings names x and points to kendall_p_iid for a "
      "cross-section (v2.12.7, J1); kendall_p_iid is scipy's p",
      mono_warn(ts_.attrs["warnings"], "x")
      and ts_["kendall_p_iid"].iloc[0] == stats.kendalltau(xs_, ys_, method="asymptotic")[1], ts_.attrs["warnings"])
t88 = dp.rank_correlations(pd.DataFrame({"a": ar1(0.8, 300, g), "b": ar1(0.8, 300, g)}), show=False)
check("two AR(1) 0.8 series in time order: no sorted notice", t88.attrs["warnings"] == [], t88.attrs["warnings"])
# review r1, S2-4: exact p below n = 50 (R's cor.test: exact <- (n < 50)), normal at 50
for n_, meth in ((49, "exact"), (50, "asymptotic")):
    xx, yy = g.normal(size=n_), g.normal(size=n_)
    check(f"n = {n_} without ties: the i.i.d. p is scipy's {meth} one",
          dp._kendall_hac(xx, yy)["p_iid"] == stats.kendalltau(xx, yy, method=meth)[1])
# review r1, S3-10 and S3-5: a constant column and a long-run variance that cannot be estimated are said, not silent
tc_ = dp.rank_correlations(pd.DataFrame({"x": np.ones(50), "y": g.normal(size=50)}), show=False)
check("a constant column: the notice says it does not vary (not the short-sample one)",
      len(tc_.attrs["warnings"]) == 1 and "does not vary" in tc_.attrs["warnings"][0]["message"], tc_.attrs["warnings"])
tp_ = dp.rank_correlations(pd.DataFrame({"x": np.arange(30.0), "y": np.arange(30.0)}), show=False)
check("x = y = 0..29 (both columns monotone): kendall_p_hac NaN with the warning that names x and gives both "
      "readings, not a silent NaN", np.isnan(tp_["kendall_p_hac"].iloc[0]) and mono_warn(tp_.attrs["warnings"], "x"),
      tp_.attrs["warnings"])
# review r3 of v2.12.6, S3-3: the lrv-failed branch of rank_correlations is reached (x = y alternating 0, 1)
ta2 = dp.rank_correlations(pd.DataFrame({"x": np.tile([0.0, 1.0], 20), "y": np.tile([0.0, 1.0], 20)}), show=False)
check("x = y = 0, 1, 0, 1, ... (n 40): kendall_p_hac NaN and the notice that the long-run variance could not be "
      "estimated (review r3, S3-3; a mutant without the notice gave a silent NaN)",
      np.isnan(ta2["kendall_p_hac"].iloc[0]) and len(ta2.attrs["warnings"]) == 1
      and "could not be estimated" in ta2.attrs["warnings"][0]["message"], ta2.attrs["warnings"])
# review r2, S2-2 (F1): sorted rows with a strong relation (correlation 0.99) got the level warning; now the notice
xs9 = np.sort(g.normal(size=250))
ys9 = 10 * xs9 + 1.4 * g.normal(size=250)
t9_ = dp.rank_correlations(pd.DataFrame({"income": xs9, "spend": ys9}), show=False)
check(f"sorted cross-section, correlation {np.corrcoef(xs9, ys9)[0, 1]:.3f}: the warning with both readings naming "
      "income, not the plain level warning (review r2, S2-2)", mono_warn(t9_.attrs["warnings"], "income")
      and not any("both series have a lag-1" in w["message"] for w in t9_.attrs["warnings"]), t9_.attrs["warnings"])
# review r2, S3-2: sorted by y, by monotonicity and by the rank lag-1 (y nearly sorted, two neighbours swapped)
t_y = dp.rank_correlations(pd.DataFrame({"a": g.normal(size=150), "b": np.sort(g.normal(size=150))}), show=False)
yn = np.sort(g.normal(size=150))
yn[[70, 71]] = yn[[71, 70]]
t_y2 = dp.rank_correlations(pd.DataFrame({"a": g.normal(size=150), "b": yn}), show=False)
check("sorted by the second column: both findings name b (the monotone column and the rank lag-1 rule)",
      mono_warn(t_y.attrs["warnings"], "b")
      and "look sorted by b" in t_y2.attrs["warnings"][0]["message"], (t_y.attrs["warnings"], t_y2.attrs["warnings"]))
# review r2, S3-6: notices are cumulative: a nearly sorted column with 60 rows also gets the short-sample notice
yn6 = np.sort(g.normal(size=60))
yn6[[20, 21]] = yn6[[21, 20]]
t6_ = dp.rank_correlations(pd.DataFrame({"a": g.normal(size=60), "b": yn6}), show=False)
check("nearly sorted column, 60 rows: the sorted-rows notice and the short-sample notice, both",
      [("look sorted by b" in w["message"], "fewer than 100" in w["message"]) for w in t6_.attrs["warnings"]]
      == [(True, False), (False, True)], t6_.attrs["warnings"])
# review r2, S2-1: two dummies with a single 1 in the same row raised ZeroDivisionError
tz_ = dp.rank_correlations(pd.DataFrame({"x": np.r_[np.zeros(9), 1.0], "y": np.r_[np.zeros(9), 1.0]}), show=False)
check("two dummies with one 1 each in the same row: no exception, kendall_p_hac NaN or a number",
      len(tz_) == 1)
# v2.12.7 (review r3 of v2.12.6, S1-1; review r1 of v2.12.7, S2-1 and S2-2; decision J1): a monotone column gets one
# warning with both readings, whatever the other column: the designs below got a false text from one of the two rules
# tried (a level read as a cross-section, or a cross-section read as two levels)
gg = np.random.default_rng(2127)
rw = lambda n_: np.cumsum(gg.normal(size=n_))  # noqa: E731
price = 100 * np.exp(np.cumsum(0.002 + 0.0005 * gg.normal(size=250)))
xk = np.repeat(np.arange(10.0), 25)                                 # sorted by a discrete x and then by y (two keys)
yk = np.concatenate([np.sort(gg.normal(size=25)) for _ in range(10)])
xd = np.sort(gg.normal(size=250))[::-1]
xt = np.round(np.sort(gg.normal(size=200)), 1)
assert len(np.unique(xt)) < 200
xu = np.sort(gg.normal(size=250))
cases = [("a price index next to an independent random walk (S1-1 of r3)", "lvl", price, rw(250)),
         ("a cumulative count next to an independent random walk", "lvl", np.cumsum(gg.poisson(3, 250)).astype(float),
          rw(250)),
         ("a time column next to i.i.d. returns", "lvl", np.arange(250.0), gg.normal(size=250)),
         ("a price index next to a random walk with 12 rows (S2-2 of r1)", "lvl", price[:12], rw(12)),
         ("a cross-section sorted by a discrete x and then by y, no relation (S2-1 of r1)", "lvl", xk, yk),
         ("a sorted cross-section in decreasing order, correlation 0.99 (mutant mono_incr_only)", "lvl", xd,
          10 * xd + 1.4 * gg.normal(size=250)),
         ("a sorted cross-section with ties in the sorted column (mutant mono_strict)", "lvl", xt,
          2 * xt + gg.normal(size=200)),
         ("a sorted cross-section with a U-shaped relation", "lvl", xu, xu ** 2 + 0.5 * gg.normal(size=250)),
         ("a step relation (S2-1 of r1)", "lvl", xu, 2.0 * (xu > 0) + gg.normal(size=250)),
         ("two monotone columns with ties (time and a cumulative Poisson count; mutant duas_monotonas_cs)", "lvl",
          np.arange(60.0), np.cumsum(gg.poisson(0.7, 60)).astype(float))]
for lab, col, x_, y_ in cases:
    tl = dp.rank_correlations(pd.DataFrame({"lvl": x_, "oth": y_}), show=False)
    way = "up" if "decreasing order" in lab else "down"    # review r3, L2: a decreasing column never goes back up
    check(f"{lab}: one warning naming {col} (never goes back {way}) with the readings (cross-section, time index, "
          "level)", mono_warn(tl.attrs["warnings"], col, way), tl.attrs["warnings"])
check("the residual rule of G1 is gone: no MONO_RESID_LAG1, no 'mono_level' or 'resid_lag1' keys",
      not hasattr(dp, "MONO_RESID_LAG1") and set(dp._kendall_hac(price, rw(250))) == {
          "tau", "p_iid", "p", "ratio", "rho", "rho_capped", "levels", "sorted", "monotone", "lrv_failed"})

_, out = quiet(dp.rank_correlations, df.iloc[:60])
check("rank_correlations show: the table with kendall_p_hac and the notice with its action",
      "kendall_p_hac" in out and "NOTICE: a ~ b: 60 rows, fewer than 100" in out and "action: treat a significant" in out, out)

# ============================================================ 5. mi_permutation_test
# review r1, S2-2: a pair with MI > 0 whose null lies on both sides of it, so the set of shifts matters
x = g.normal(size=30)
y = x + 1.5 * g.normal(size=30)
o = dp.mi_permutation_test(x, y, n_perm=200, show=False)
obs = dp._mi(x, y)
null = np.array([dp._mi(x, np.roll(y, s)) for s in range(1, 30)])
null0 = np.array([dp._mi(x, np.roll(y, s)) for s in range(0, 29)])
p_def, p_with0 = (1 + np.sum(null >= obs)) / 30, (1 + np.sum(null0 >= obs)) / 30
check(f"circular with n - 1 <= n_perm: all 29 shifts (never 0), p {o['p']:.4f} recounted from the definition; "
      f"with shift 0 in the set it would be {p_with0:.4f}",
      o["n_perm"] == 29 and o["scheme"] == "circular" and obs > 0 and 0 < np.sum(null >= obs) < 29
      and abs(o["p"] - p_def) < 1e-15 and p_with0 != p_def, (o, obs))
seen_y = []
real_mi = dp._mi


def spy(a_, b_, k=3, seed=0):
    seen_y.append(np.asarray(b_).copy())
    return real_mi(a_, b_, k, seed)


dp._mi = spy
try:
    x2, y2 = g.normal(size=200), g.normal(size=200)
    dp.mi_permutation_test(x2, y2, n_perm=60, show=False)
finally:
    dp._mi = real_mi
check("circular with sampled shifts: the observed pairing is used once and no draw is shift 0",
      len(seen_y) == 61 and np.array_equal(seen_y[0], y2) and not any(np.array_equal(v, y2) for v in seen_y[1:]))
check("mi_permutation_test refuses n_perm that is not a whole number (it truncated 49.5 to 49)",
      bool(raises(dp.mi_permutation_test, x, y, n_perm=49.5)))
x8, y8 = ar1(0.8, 300, g), ar1(0.8, 300, g)
oi = dp.mi_permutation_test(x8, y8, n_perm=49, scheme="iid", show=False)
oc = dp.mi_permutation_test(x8, y8, n_perm=49, show=False)
check("scheme='iid' with two AR(1) 0.8: the warning, with the action to use 'circular'; 'circular': no warning",
      len(oi["warnings"]) == 1 and oi["warnings"][0]["level"] == "warning" and "scheme='circular'" in oi["warnings"][0]["action"]
      and oc["warnings"] == [], (oi["warnings"], oc["warnings"]))
oi1 = dp.mi_permutation_test(x8, g.normal(size=300), n_perm=49, scheme="iid", show=False)
check("scheme='iid' with one i.i.d. series: no warning (the permutation test holds)", oi1["warnings"] == [], oi1)
check("mi_permutation_test refuses a bad scheme, fewer than 10 pairs, n_perm below 19",
      bool(raises(dp.mi_permutation_test, x, y, scheme="blocks")) and bool(raises(dp.mi_permutation_test, x[:9], y[:9]))
      and bool(raises(dp.mi_permutation_test, x, y, n_perm=18)))
check("mi_permutation_test: NaN pairs dropped (n in used)",
      dp.mi_permutation_test(np.r_[x, np.nan], np.r_[y, 1.0], show=False)["used"]["n"] == len(x))
_, out = quiet(dp.mi_permutation_test, x8, y8, n_perm=19, scheme="iid")
check("mi_permutation_test show: MI, p, scheme and the warning with its action",
      "Mutual information" in out and "(iid, 19 draws, n = 300)" in out and "WARNING: both series are autocorrelated" in out
      and "action: use scheme='circular'" in out, out)

# ============================================================ 6. correlation_test: the serial warning (D5)
o8 = inf.correlation_test(x8, y8, show=False)
o1 = inf.correlation_test(x8, g.normal(size=300), show=False)
check("correlation_test: two AR(1) 0.8 -> the time-order warning; one i.i.d. series -> none; lag1 returned",
      any("if the rows are in time order" in w for w in o8["warnings"])
      and not any("time order" in w for w in o1["warnings"]) and len(o8["lag1"]) == 2, (o8["warnings"], o1["warnings"]))
ok8 = inf.correlation_test(x8, y8, method="kendall", show=False)
check("correlation_test(method='kendall'): the warning reads the ranks", any("time order" in w for w in ok8["warnings"]))
# both sides of the product 0.1: y is x reversed (same lag-1 coefficient), x a mix tuned to a lag-1 of sqrt(0.1) +- 0.01
base, noise = ar1(0.6, 3000, g), g.normal(size=3000)


def lag1(v):
    c = v - v.mean()
    return float(c[1:] @ c[:-1]) / float(c[:-1] @ c[:-1])


def tuned(target):
    lo_, hi_ = 0.0, 10.0
    for _ in range(80):
        mid = (lo_ + hi_) / 2
        lo_, hi_ = (mid, hi_) if lag1(base + mid * noise) > target else (lo_, mid)
    return base + lo_ * noise


for target, want in ((np.sqrt(0.1) + 0.01, True), (np.sqrt(0.1) - 0.01, False)):
    xs = tuned(target)
    oo = inf.correlation_test(xs, xs[::-1].copy(), show=False)
    got = any("time order" in w for w in oo["warnings"])
    check(f"correlation_test: lag-1 product {oo['lag1'][0] * oo['lag1'][1]:.4f} -> warning {got} (expected {want})",
          got == want and abs(oo["lag1"][0] - target) < 1e-3, oo["lag1"])
# review r2 of v2.12.7, S3-1: a time column (0, 1, 2, ...) next to a stationary series. The warning gives the
# time-index reading, and there the pair is a trend test whose kendall_p_hac holds its size while the i.i.d. p does not
# (AR(1) of 0.5, n 250, 300 samples; the reviewer measured 5.2% to 7.3% and 22% to 51% over designs)
rgt = np.random.default_rng(20271)
rej_hac = rej_iid = 0
for _ in range(300):
    yt = ar1(0.5, 250, rgt)
    tt = dp.rank_correlations(pd.DataFrame({"t": np.arange(250.0), "y": yt}), show=False)
    rej_hac += tt["kendall_p_hac"].iloc[0] < 0.05
    rej_iid += tt["kendall_p_iid"].iloc[0] < 0.05
check(f"time column next to an AR(1) of 0.5: the warning has the time-index reading; kendall_p_hac rejects "
      f"{rej_hac / 3:.1f}% at 5% (in 2% to 11%), the i.i.d. p {rej_iid / 3:.1f}% (above 15%)",
      mono_warn(tt.attrs["warnings"], "t") and 6 <= rej_hac <= 33 and rej_iid > 45, (rej_hac, rej_iid))

# ---------------------------------------------------------------------------------------------------------------
import math  # noqa: E402  (v2.12.10)
# v2.12.10 (VALIDATION.md levels D/C -> A/B): pseudo_obs, empirical_tail_dependence and distance_correlation
# against values written here (average ranks counted by hand; the tail counts; the V-statistic of Szekely, Rizzo
# and Bakirov 2007 written with loops), and mutual_information_matrix against a known truth (bivariate normal:
# Linfoot's coefficient equals |rho|; band measured before the check with another family of seeds,
# claude/scripts/v21210/mede_mi_banda.py and .log in the development notes: 2000 replications, n 500, bias +1.66 SE of
# a 200-sample lot at rho 0.8 and -0.98 at 0.5, so the band is 5 SE; the normal is built from two independent
# normals, not with multivariate_normal, whose LAPACK route changes the draws between platforms (review r1, S3-1)).
# ---------------------------------------------------------------------------------------------------------------
_u, _v = dp.pseudo_obs([1, 2, 2, 3], [4, 4, 4, 1])
check("v2.12.10: pseudo_obs gives the average rank over n + 1 with ties (1, 2, 2, 3 -> 0.2, 0.5, 0.5, 0.8; "
      "4, 4, 4, 1 -> 0.6, 0.6, 0.6, 0.2)",
      np.allclose(_u, [0.2, 0.5, 0.5, 0.8], rtol=1e-12, atol=0) and np.allclose(_v, [0.6, 0.6, 0.6, 0.2], rtol=1e-12, atol=0),
      (_u, _v))
_pdf = dp.pseudo_obs(pd.DataFrame({"a": [3.0, 1.0, 2.0], "b": [5.0, 5.0, 9.0]}))
check("v2.12.10: pseudo_obs of a DataFrame ranks each column over n + 1 (3, 1, 2 -> 0.75, 0.25, 0.5; 5, 5, 9 -> "
      "0.375, 0.375, 0.75)", np.allclose(_pdf.to_numpy(), [[0.75, 0.375], [0.25, 0.375], [0.5, 0.75]], rtol=1e-12, atol=0),
      _pdf)
_x = np.arange(100.0)
_tc = dp.empirical_tail_dependence(_x, _x, q=0.05)
_ta = dp.empirical_tail_dependence(_x, -_x, q=0.05)
check("v2.12.10: empirical_tail_dependence is 1 in both tails for a comonotone pair and 0 for an antitone one "
      "(5 of 100 pairs with both ranks/(n + 1) <= 0.05, divided by 0.05 x 100)",
      abs(_tc["lambda_L_emp"] - 1) < 1e-12 and abs(_tc["lambda_U_emp"] - 1) < 1e-12 and _ta["lambda_L_emp"] == 0
      and _ta["lambda_U_emp"] == 0 and _tc["independence_benchmark"] == 0.05, (_tc, _ta))
# by hand: ranks 1..20 of x; y swaps the pairs (1,2) and (19,20) and puts 3 at the top; q 0.1 -> u <= 0.1 means rank <= 2
_x20 = np.arange(1.0, 21.0)
_y20 = _x20.copy(); _y20[[0, 1]] = [2.0, 1.0]; _y20[2] = 25.0
_t20 = dp.empirical_tail_dependence(_x20, _y20, q=0.1)
# lower: ranks/(21) <= 0.1 -> rank <= 2.1 -> pairs 1 and 2 have both ranks <= 2: count 2 -> 2/20/0.1 = 1.0
# upper: rank/21 > 0.9 -> rank >= 19 (18.9); x ranks 19, 20 at rows 18, 19; y ranks: row 2 is 20, rows 18, 19 are 18, 19
#        -> rows with both > 0.9: row 19 only (x 20, y rank 19) -> 1/20/0.1 = 0.5
check("v2.12.10: empirical_tail_dependence counted by hand on 20 pairs (q 0.1: lower 2 pairs -> 1.0; upper 1 pair "
      "-> 0.5)", abs(_t20["lambda_L_emp"] - 1.0) < 1e-12 and abs(_t20["lambda_U_emp"] - 0.5) < 1e-12, _t20)

# the boundaries u = q and u = 1 - q hit exactly: n 19, q 0.1, so u = rank/20 is 0.1 at rank 2 and 0.9 at rank 18
_x19 = np.arange(1.0, 20.0)
_t19 = dp.empirical_tail_dependence(_x19, _x19, q=0.1)
check("v2.12.10: empirical_tail_dependence at the boundary (n 19, q 0.1): the lower tail counts u <= q (ranks 1 and "
      "2: 2/19/0.1), the upper tail u > 1 - q (rank 19 only, not 18: 1/19/0.1)",
      abs(_t19["lambda_L_emp"] - 2 / 19 / 0.1) < 1e-12 and abs(_t19["lambda_U_emp"] - 1 / 19 / 0.1) < 1e-12, _t19)
# review r1 S1-1: one NaN made every rank NaN and both tails 0; the pairs with a NaN are dropped (as fit_copulas does)
_gt = np.random.default_rng(212112)
_xt = _gt.normal(size=200)
_yt = 0.7 * _xt + _gt.normal(size=200)
_ref_t = dp.empirical_tail_dependence(np.delete(_xt, [17, 90]), np.delete(_yt, [17, 90]))
_xn, _yn = _xt.copy(), _yt.copy()
_xn[90] = np.nan
_yn[17] = np.nan
_nan_t = dp.empirical_tail_dependence(pd.Series(_xn), pd.Series(_yn))
check("v2.12.10 (review r1 S1-1): empirical_tail_dependence drops the pairs with a NaN in x or y and equals the "
      "result without them (both tails above 0; they were 0.0 and 0.0)",
      _nan_t["lambda_L_emp"] == _ref_t["lambda_L_emp"] and _nan_t["lambda_U_emp"] == _ref_t["lambda_U_emp"]
      and _ref_t["lambda_L_emp"] > 0.2 and _ref_t["lambda_U_emp"] > 0.2, (_nan_t, _ref_t))
_xi = np.arange(1.0, 20.0)
_xi[18] = np.inf
_ti = dp.empirical_tail_dependence(_xi, _xi, q=0.1)
check("v2.12.10 (review r1 S1-1): +inf is kept and ranks last (the boundary case of n 19 unchanged)",
      _ti == _t19, (_ti, _t19))
_x19n = np.r_[np.arange(1.0, 20.0), np.full(5, np.nan)]   # 5 NaN pairs: ranks over 20, not 25 (upper tail 0 if 25)
_x19m = np.arange(1.0, 20.0)
_x19m[0] = -np.inf
check("v2.12.10 (review r2 S3-1): with 5 NaN pairs added to the n 19 case the ranks are over 20 (the result is the n 19 "
      "one: 1.0526 and 0.5263), and a first pair (-inf, -inf) counts in the lower tail",
      dp.empirical_tail_dependence(_x19n, _x19n[::-1][::-1], q=0.1) == _t19
      and dp.empirical_tail_dependence(_x19m, _x19m, q=0.1) == _t19, dp.empirical_tail_dependence(_x19n, _x19n, q=0.1))
_t19_05 = dp.empirical_tail_dependence(np.arange(19.0), np.arange(19.0), q=0.05)
_t250 = dp.empirical_tail_dependence(np.arange(250.0), np.arange(250.0), q=0.05)
check("v2.12.10 (review r2 S2-1): for comonotone data the tails are floor(q(n + 1))/(nq) and (n - floor((1 - q)(n + "
      "1)))/(nq), the docstring's numbers: 1.05 and 0 with n 19 and q 0.05; 0.96 and 0.96 with n 250",
      abs(_t19_05["lambda_L_emp"] - 1 / 0.95) < 1e-12 and _t19_05["lambda_U_emp"] == 0
      and abs(_t250["lambda_L_emp"] - 12 / 12.5) < 1e-12 and abs(_t250["lambda_U_emp"] - 12 / 12.5) < 1e-12, (_t19_05, _t250))
check("v2.12.10 (review r2 S3-3): a one-column array gives the same as the vector (it worked before the S1-1 fix)",
      dp.empirical_tail_dependence(_xt.reshape(-1, 1), pd.DataFrame({"y": _yt})) == dp.empirical_tail_dependence(_xt, _yt))


def _dcor_loops(x, y):
    """Distance correlation, V-statistic, by the definition (double-centred distance matrices, loops)."""
    n = len(x)
    a = [[abs(x[i] - x[j]) for j in range(n)] for i in range(n)]
    b = [[abs(y[i] - y[j]) for j in range(n)] for i in range(n)]

    def centre(m):
        r = [sum(m[i]) / n for i in range(n)]
        c = [sum(m[i][j] for i in range(n)) / n for j in range(n)]
        g = sum(r) / n
        return [[m[i][j] - r[i] - c[j] + g for j in range(n)] for i in range(n)]
    A, B = centre(a), centre(b)

    def v2(P, Q):
        return sum(P[i][j] * Q[i][j] for i in range(n) for j in range(n)) / n ** 2
    return math.sqrt(v2(A, B) / math.sqrt(v2(A, A) * v2(B, B)))


_g = np.random.default_rng(212101)
_xd = _g.normal(size=60)
_yd = _xd ** 2 + 0.3 * _g.normal(size=60)
_dl = _dcor_loops(list(_xd), list(_yd))
check("v2.12.10: distance_correlation equals the V-statistic written with loops (y = x^2 + noise, n 60; Pearson "
      "near 0, distance correlation not)", abs(dp.distance_correlation(_xd, _yd) / _dl - 1) < 1e-10
      and _dl > 0.3 and abs(np.corrcoef(_xd, _yd)[0, 1]) < 0.3, (dp.distance_correlation(_xd, _yd), _dl))
check("v2.12.10: distance_correlation is 1 for y = 3x - 2 and does not change with the units of x or y",
      abs(dp.distance_correlation(_xd, 3 * _xd - 2) - 1) < 1e-12
      and abs(dp.distance_correlation(1e4 * _xd, _yd / 1e3) / _dl - 1) < 1e-10, dp.distance_correlation(_xd, 3 * _xd - 2))
_xb = _g.normal(size=6000)
_yb = _xb + _g.normal(size=6000)
_idx = np.random.default_rng(0).choice(6000, 5000, replace=False)
check("v2.12.10: above 5000 observations distance_correlation uses a subsample of 5000 drawn with seed 0 (the "
      "docstring says so): the value equals that of the same 5000 pairs",
      dp.distance_correlation(_xb, _yb) == dp.distance_correlation(_xb[_idx], _yb[_idx]))

_mi_mean = {}
for _rho in (0.0, 0.5, 0.8):
    _vals = []
    for _s in range(200):
        _gs = np.random.default_rng([212102, _s])
        _z1, _z2 = _gs.normal(size=500), _gs.normal(size=500)
        _Z = pd.DataFrame({"a": _z1, "b": _rho * _z1 + math.sqrt(1 - _rho ** 2) * _z2})
        _vals.append(dp.mutual_information_matrix(_Z).loc["a", "b"])
    _mi_mean[_rho] = (np.mean(_vals), np.std(_vals, ddof=1) / math.sqrt(200), np.mean(np.asarray(_vals) == 0))
check("v2.12.10: mutual_information_matrix (normalized) is near |rho| for a bivariate normal: mean of 200 samples "
      "(n 500) within 5 Monte Carlo SEs of 0.5 and of 0.8",
      all(abs(_mi_mean[r][0] - r) < 5 * _mi_mean[r][1] for r in (0.5, 0.8)), _mi_mean)
check("v2.12.10: with independent variables the coefficient is cut at 0 in about half the samples and is never "
      "negative, so its mean is above 0 (the docstring says so): share of zeros 0.33 to 0.67 (about 5 SE of 200 samples), "
      "mean 0.05 to 0.17",
      0.33 <= _mi_mean[0.0][2] <= 0.67 and 0.05 <= _mi_mean[0.0][0] <= 0.17, _mi_mean[0.0])
_M = dp.mutual_information_matrix(pd.DataFrame(np.random.default_rng(212103).normal(size=(300, 3)), columns=list("xyz")))
_Mr = dp.mutual_information_matrix(pd.DataFrame(np.random.default_rng(212103).normal(size=(300, 3)), columns=list("xyz")),
                                   normalized=False)
_Mn_src = pd.DataFrame(np.random.default_rng(212103).normal(size=(300, 3)), columns=list("xyz"))
_Mn_nan = _Mn_src.copy()
_Mn_nan.iloc[7, 1] = np.nan
check("v2.12.10 (review r1 S3-3): mutual_information_matrix drops the rows with a NaN in any column (equal to the "
      "matrix without that row)", dp.mutual_information_matrix(_Mn_nan).equals(
          dp.mutual_information_matrix(_Mn_src.drop(index=7).reset_index(drop=True))))
from sklearn.feature_selection import mutual_info_regression as _mir  # noqa: E402
_xk = _Mn_src[["x", "y"]]
_mk = [float(_mir(_xk[[a]].to_numpy(), _xk[b].to_numpy(), n_neighbors=7, random_state=0)[0]) for a, b in (("x", "y"), ("y", "x"))]
check("v2.12.10 (mutants after review r1): mutual_information_matrix passes k on (k 7: the mean of sklearn's two "
      "kNN estimates with 7 neighbours, contract check against the library it calls)",
      abs(dp.mutual_information_matrix(_xk, k=7, normalized=False).loc["x", "y"] - 0.5 * sum(_mk)) < 1e-12, _mk)
check("v2.12.10: mutual_information_matrix: NaN diagonal, symmetric, and normalized = sqrt(1 - exp(-2 MI)) of the "
      "raw MI", np.isnan(np.diag(_M.to_numpy())).all() and np.allclose(_M, _M.T, equal_nan=True)
      and np.allclose(_M.to_numpy()[~np.eye(3, dtype=bool)],
                      np.sqrt(1 - np.exp(-2 * np.maximum(_Mr.to_numpy()[~np.eye(3, dtype=bool)], 0))), rtol=1e-12, atol=0), _M)

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
