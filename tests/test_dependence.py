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
for s_ in ("K1", "K2", "K3"):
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
check("rank_correlations: columns exact (kendall_p gone, D3), one row per pair, attrs used and warnings",
      list(tab.columns) == ["pearson", "spearman", "kendall_tau", "kendall_p_hac", "n"] and len(tab) == 3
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
_, out = quiet(dp.rank_correlations, df.iloc[:60])
check("rank_correlations show: the table with kendall_p_hac and the notice with its action",
      "kendall_p_hac" in out and "NOTICE: a ~ b: 60 rows, fewer than 100" in out and "action: treat a significant" in out, out)

# ============================================================ 5. mi_permutation_test
x, y = g.normal(size=20), g.normal(size=20)
o = dp.mi_permutation_test(x, y, n_perm=200, show=False)
obs = dp._mi(x, y)
null = [dp._mi(x, np.roll(y, s)) for s in range(1, 20)]
check("circular with n - 1 <= n_perm: all 19 shifts, p recounted from the definition",
      o["n_perm"] == 19 and o["scheme"] == "circular"
      and abs(o["p"] - (1 + sum(v >= obs for v in null)) / 20) < 1e-15, (o, null))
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
      dp.mi_permutation_test(np.r_[x, np.nan], np.r_[y, 1.0], show=False)["used"]["n"] == 20)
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
