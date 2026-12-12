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
check("a cross-section saved sorted by x: the notice names x and points to kendall_p_iid; kendall_p_iid is scipy's p",
      len(ts_.attrs["warnings"]) == 1 and "the rows are sorted by x" in ts_.attrs["warnings"][0]["message"]
      and "kendall_p_iid" in ts_.attrs["warnings"][0]["action"]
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
check("x = y = 0..29 (both columns monotone, v2.12.7): kendall_p_hac NaN with the level warning naming x and saying "
      "what to read if the rows are a cross-section, not a silent NaN",
      np.isnan(tp_["kendall_p_hac"].iloc[0]) and len(tp_.attrs["warnings"]) == 1
      and tp_.attrs["warnings"][0]["level"] == "warning"
      and "x never goes back down the rows" in tp_.attrs["warnings"][0]["message"]
      and "kendall_p_iid" in tp_.attrs["warnings"][0]["action"], tp_.attrs["warnings"])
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
check(f"sorted cross-section, correlation {np.corrcoef(xs9, ys9)[0, 1]:.3f}: the sorted-rows notice naming income, "
      "no level warning", len(t9_.attrs["warnings"]) == 1 and "sorted by income" in t9_.attrs["warnings"][0]["message"]
      and t9_.attrs["warnings"][0]["level"] == "notice", t9_.attrs["warnings"])
# review r2, S3-2: sorted by y, by monotonicity and by the rank lag-1 (y nearly sorted, two neighbours swapped)
t_y = dp.rank_correlations(pd.DataFrame({"a": g.normal(size=150), "b": np.sort(g.normal(size=150))}), show=False)
yn = np.sort(g.normal(size=150))
yn[[70, 71]] = yn[[71, 70]]
t_y2 = dp.rank_correlations(pd.DataFrame({"a": g.normal(size=150), "b": yn}), show=False)
check("sorted by the second column: both notices name b (the exact rule and the rank lag-1 rule)",
      "the rows are sorted by b" in t_y.attrs["warnings"][0]["message"]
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
# v2.12.7, G1 (review r3 of v2.12.6, S1-1): a monotone level next to a persistent series is two levels, not a
# sorted cross-section. The residual lag-1 is recomputed here by statsmodels OLS on scipy ranks (not the skill's code)
import statsmodels.api as sm  # noqa: E402
gg = np.random.default_rng(2127)


def resid_lag1_ref(mono_col, other):
    n_ = len(mono_col)
    fit = sm.OLS(stats.rankdata(other) / (n_ + 1), sm.add_constant(stats.rankdata(mono_col) / (n_ + 1))).fit()
    e = fit.resid - fit.resid.mean()
    return float(e[1:] @ e[:-1] / (e[:-1] @ e[:-1]))


rw = lambda n_: np.cumsum(gg.normal(size=n_))  # noqa: E731
price = 100 * np.exp(np.cumsum(0.002 + 0.0005 * gg.normal(size=250)))
for nm_, lvl in (("a price index", price), ("a cumulative count", np.cumsum(gg.poisson(3, 250)).astype(float)),
                 ("a time column", np.arange(250.0))):
    oth = rw(250)
    tl = dp.rank_correlations(pd.DataFrame({"lvl": lvl, "rw": oth}), show=False)
    ws_ = tl.attrs["warnings"]
    check(f"{nm_} next to an independent random walk (n 250): the level warning naming lvl, not the sorted-rows notice "
          f"(it was the notice in v2.12.6, with kendall_p_iid {tl['kendall_p_iid'].iloc[0]:.2g})",
          len(ws_) == 1 and ws_[0]["level"] == "warning" and "lvl never goes back down the rows" in ws_[0]["message"]
          and "correlate changes or returns" in ws_[0]["action"], ws_)
# a level next to i.i.d. returns: the residual is not persistent, so the sorted-rows notice (kendall_p_iid is valid)
tli = dp.rank_correlations(pd.DataFrame({"lvl": np.arange(250.0), "r": gg.normal(size=250)}), show=False)
check("a time column next to i.i.d. returns: the sorted-rows notice, no level warning",
      [w["level"] for w in tli.attrs["warnings"]] == ["notice"]
      and "the rows are sorted by lvl" in tli.attrs["warnings"][0]["message"], tli.attrs["warnings"])
# mutants of the review: sorted in DECREASING order with a strong relation; ties in the sorted column
xd = np.sort(gg.normal(size=250))[::-1]
yd = 10 * xd + 1.4 * gg.normal(size=250)
td = dp.rank_correlations(pd.DataFrame({"inc": xd, "sp": yd}), show=False)
check("sorted cross-section in decreasing order, correlation 0.99: the sorted-rows notice, no level warning "
      "(mutant mono_incr_only)", [w["level"] for w in td.attrs["warnings"]] == ["notice"]
      and "the rows are sorted by inc" in td.attrs["warnings"][0]["message"], td.attrs["warnings"])
xt = np.round(np.sort(gg.normal(size=200)), 1)
assert len(np.unique(xt)) < 200
tt2 = dp.rank_correlations(pd.DataFrame({"inc": xt, "sp": 2 * xt + gg.normal(size=200)}), show=False)
check("sorted cross-section with ties in the sorted column: 'the rows are sorted by inc' (mutant mono_strict)",
      [w["level"] for w in tt2.attrs["warnings"]] == ["notice"]
      and "the rows are sorted by inc" in tt2.attrs["warnings"][0]["message"], tt2.attrs["warnings"])
# U-shaped relation in a sorted cross-section: the documented limit (level warning, whose action names the case)
xu = np.sort(gg.normal(size=250))
tu = dp.rank_correlations(pd.DataFrame({"x": xu, "y": xu ** 2 + 0.5 * gg.normal(size=250)}), show=False)
check("sorted cross-section with a U-shaped relation: the level warning (documented limit), its action says to read "
      "kendall_p_iid if the rows are a cross-section", tu.attrs["warnings"][0]["level"] == "warning"
      and "not monotone" in tu.attrs["warnings"][0]["action"], tu.attrs["warnings"])
# the threshold MONO_RESID_LAG1 = 0.3, both sides: random pairs whose reference residual lag-1 falls near it
check("dependence.MONO_RESID_LAG1 is 0.3", dp.MONO_RESID_LAG1 == 0.3)
near = []
for i_ in range(4000):
    n_ = 60
    xm = np.sort(gg.normal(size=n_))
    rho_ = gg.uniform(0, 0.9)
    e_ = np.empty(n_); e_[0] = gg.normal()
    for t_ in range(1, n_):
        e_[t_] = rho_ * e_[t_ - 1] + gg.normal()
    r1 = resid_lag1_ref(xm, e_)
    if 0.25 < r1 < 0.35:
        near.append((r1, xm, e_))
    if len([v for v in near if v[0] < 0.3]) >= 3 and len([v for v in near if v[0] > 0.3]) >= 3:
        break
lo_ = [v for v in near if v[0] < 0.3][:3]
hi_ = [v for v in near if v[0] > 0.3][:3]
ok_ = True
for r1, xm, e_ in lo_ + hi_:
    k_ = dp._kendall_hac(xm, e_)
    want_level = r1 > 0.3
    ok_ = ok_ and abs(k_["resid_lag1"] - r1) < 1e-10 and (k_["mono_level"] == "x") == want_level \
        and (k_["monotone"] == "x") == (not want_level)
check(f"residual lag-1 equals the statsmodels reference and decides at 0.3 on both sides "
      f"({len(lo_)} pairs in (0.25, 0.3), {len(hi_)} in (0.3, 0.35))", ok_ and len(lo_) == 3 and len(hi_) == 3)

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

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
