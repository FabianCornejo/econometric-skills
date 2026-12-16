"""Tests of regimes.py (T4: tests by module; v2.12.10, VALIDATION.md levels D/C -> A/B).

References do not reuse the implementation:
- regime_features: each column at one date written here from its definition, with windows taken by position;
- regime_summary: shares, annualized mean and SD, Sharpe and the mean length of the runs of each label counted by hand;
- compare_labels: the adjusted Rand index of Hubert and Arabie (1985, J. Classification 2, eq. 5) from the counts of
  the cross table, written here;
- forward_filter: P(s_t | x_1..x_t) by enumerating every path of the hidden chain (k 2 and 3, T 6 and 5);
- choose_k: a known truth (three well-separated planted groups: the silhouette is largest at k = 3) and the
  silhouette of k = 3 recomputed here from the labels (Rousseeuw 1987) on the standardized data.
Tolerance 1e-12 relative for closed forms (the silhouette: 1e-10).

Run from the repository root:  python3 tests/test_regimes.py
"""
import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import regimes as rg  # noqa: E402

results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


# regime_features ------------------------------------------------------------------------------------------------
g = np.random.default_rng(212111)
idx = pd.bdate_range("2023-01-02", periods=90)
p = pd.Series(100 * np.exp(np.cumsum(g.normal(0, 0.01, 90))), index=idx)
hi, lo = p * (1 + g.uniform(0, 0.02, 90)), p * (1 - g.uniform(0, 0.02, 90))
f = rg.regime_features(p, vol_window=20, trend_window=50, high=hi, low=lo)
lp = np.log(p.to_numpy())
r = np.r_[np.nan, np.diff(lp)]


def sd(v):
    v = list(v)
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


ok, bad = True, []
for t in (60, 75, 89):                                   # positions; the first row kept is 60 (r needs 60 returns)
    row = f.loc[idx[t]]
    ref = {"ret_1": r[t], "ret_20": lp[t] - lp[t - 20], "vol_20": sd(r[t - 19:t + 1]) * math.sqrt(252),
           "vol_ratio": sd(r[t - 4:t + 1]) / sd(r[t - 59:t + 1]), "drawdown": p.iloc[t] / p.iloc[:t + 1].max() - 1,
           "trend": p.iloc[t] / p.iloc[t - 49:t + 1].mean() - 1, "range": (hi.iloc[t] - lo.iloc[t]) / p.iloc[t]}
    for k_, v_ in ref.items():
        if not abs(row[k_] - v_) <= 1e-12 * max(abs(v_), 1e-12):
            ok = False
            bad.append((t, k_, row[k_], v_))
check("regime_features: each column at three dates equals its definition written here (log return; 20-day log "
      "return; 20-day SD x sqrt 252; SD of 5 over SD of 60 returns; drawdown from the running maximum; price over its "
      "50-day mean; (high - low)/price)", ok, bad)
check("regime_features: rows start where every window is full (position 60: 60 returns for vol_ratio) and use only "
      "data up to their date (changing a later price leaves earlier rows unchanged)",
      f.index[0] == idx[60] and len(f) == 30
      and rg.regime_features(p.where(p.index < idx[80], p * 1.5)).loc[:idx[79]].equals(
          rg.regime_features(p).loc[:idx[79]]), (f.index[0], len(f)))
f2 = rg.regime_features(p, vol_window=10)
check("regime_features: ret_20 and vol_ratio do not follow vol_window (fixed 20 and 5/60 days; the docstring says "
      "so), vol_20 does (column name kept)", np.allclose(f2["ret_20"], f["ret_20"], rtol=0, atol=0)
      and np.allclose(f2["vol_ratio"], f["vol_ratio"], rtol=0, atol=0)
      and abs(f2.loc[idx[75], "vol_20"] - sd(r[66:76]) * math.sqrt(252)) < 1e-12 and "range" not in f2.columns)

pl = pd.Series(100 * np.exp(np.cumsum(g.normal(0, 0.01, 250))), index=pd.bdate_range("2022-01-03", periods=250))
firsts = {tuple(kw.items()): pl.index.get_loc(rg.regime_features(pl, **kw).index[0]) + 1
          for kw in ({}, {"trend_window": 100}, {"vol_window": 90}, {"trend_window": 200}, {"vol_window": 30})}
check("regime_features (review r1 S2-2): the first row is the max(61, vol_window + 1, trend_window)-th price, the "
      "sentence of the docstring (61, 100, 91, 200, 61)",
      list(firsts.values()) == [61, 100, 91, 200, 61], firsts)
pz = pl.copy()
pz.iloc[150] = 0.0                                       # log(0): -inf returns
fz = rg.regime_features(pz)
check("regime_features (review r1 S3-3): rows with +-inf (a zero price) are dropped, without a warning; none left",
      np.isfinite(fz.to_numpy()).all() and pl.index[150] not in fz.index and len(fz) < len(rg.regime_features(pl)))
hm = pl * 1.01
hm.iloc[150] = -np.inf                                    # range = -inf alone
check("regime_features (review r2 S3-4): a row with -inf only in range is dropped too",
      pl.index[150] not in rg.regime_features(pl, high=hm, low=pl * 0.99).index)
hz = pl * 1.01
hz.iloc[150] = np.inf                                     # range = inf on a row whose other columns are finite
fh = rg.regime_features(pl, high=hz, low=pl * 0.99)
check("regime_features (mutants after review r1): a row with an infinite high (range = inf, the other columns finite) "
      "is dropped; every value left is finite", pl.index[150] not in fh.index and np.isfinite(fh.to_numpy()).all()
      and len(fh) == len(rg.regime_features(pl, high=pl * 1.01, low=pl * 0.99)) - 1)
# regime_summary -------------------------------------------------------------------------------------------------
rr = pd.Series([0.01, -0.02, 0.03, 0.0, 0.01, -0.01, 0.02, 0.025, -0.005, -0.03, 0.01, 0.0, 0.015, 0.04])
lab = pd.Series([0, 0, 1, 1, 1, 0, 2, 2, 2, 0, 0, 0, 0, 1])
rs = rg.regime_summary(rr, lab, periods=252)
ok = True
for s_, runs in ((0, [2, 1, 4]), (1, [3, 1]), (2, [3])):
    v = rr[lab == s_].tolist()
    m = sum(v) / len(v)
    ok = ok and abs(rs.loc[s_, "share_time"] - len(v) / 14) < 1e-12 and abs(rs.loc[s_, "ann_mean"] - 252 * m) < 1e-12 \
        and abs(rs.loc[s_, "ann_vol"] / (sd(v) * math.sqrt(252)) - 1) < 1e-12 \
        and abs(rs.loc[s_, "sharpe"] / (252 * m / (sd(v) * math.sqrt(252))) - 1) < 1e-12 \
        and rs.loc[s_, "avg_duration"] == sum(runs) / len(runs)
check("regime_summary: share of time, annualized mean and SD (ddof 1), Sharpe and the mean run length (label 0: "
      "runs 2, 1, 4; label 1: 3, 1; label 2: 3; means 7/3, 2, 3) counted by hand", ok, rs)

lab_n = lab.astype(float).copy()
lab_n.iloc[[1, 9]] = np.nan
rs_n = rg.regime_summary(rr, lab_n, periods=252)
check("regime_summary (review r1 S3-3): rows with a missing label are dropped before the shares and the runs (12 "
      "rows left: label 0 has 5 of them, in runs 1, 1, 3)", abs(rs_n.loc[0.0, "share_time"] - 5 / 12) < 1e-12
      and abs(rs_n["share_time"].sum() - 1) < 1e-12 and abs(rs_n.loc[0.0, "avg_duration"] - 5 / 3) < 1e-12, rs_n)

# compare_labels -------------------------------------------------------------------------------------------------
a = pd.Series(g.integers(0, 3, 200))
b = pd.Series(np.where(g.random(200) < 0.7, a, g.integers(0, 4, 200)))
b.iloc[[5, 6]] = np.nan                                  # rows with a missing label are dropped
ct = pd.crosstab(a[b.notna()], b.dropna()).to_numpy()
n_ = int(ct.sum())
s_ij = sum(math.comb(int(v), 2) for v in ct.ravel())
s_a = sum(math.comb(int(v), 2) for v in ct.sum(1))
s_b = sum(math.comb(int(v), 2) for v in ct.sum(0))
e_ = s_a * s_b / math.comb(n_, 2)
ari = (s_ij - e_) / (0.5 * (s_a + s_b) - e_)
cl = rg.compare_labels(a, b)
check("compare_labels: the ARI equals Hubert-Arabie written from the cross-table counts (198 rows after dropping 2 "
      "with a missing label); identical labellings give 1",
      abs(cl["ARI"] / ari - 1) < 1e-12 and int(cl["crosstab"].to_numpy().sum()) == 198
      and rg.compare_labels(a, a.map({0: 2, 1: 0, 2: 1}))["ARI"] == 1.0, (cl["ARI"], ari))

# forward_filter -------------------------------------------------------------------------------------------------
ok, worst = True, 0.0                                  # ok: every probability finite (max(0.0, nan) is 0.0 in Python)
for k, T, pi0, P in ((2, 6, np.array([0.3, 0.7]), np.array([[0.9, 0.1], [0.2, 0.8]])),
                     (3, 5, np.array([0.2, 0.5, 0.3]), np.array([[0.8, 0.15, 0.05], [0.1, 0.7, 0.2], [0.3, 0.3, 0.4]]))):
    ll = g.normal(0, 3, size=(T, k)) - 1000.0            # exp(-1000) underflows to 0: the max taken out is needed
    alpha = rg.forward_filter(ll, pi0, P)
    ok = ok and bool(np.isfinite(alpha).all())
    for t in range(T):
        tot = np.zeros(k)
        for path in itertools.product(range(k), repeat=t + 1):
            lw = math.log(pi0[path[0]]) + ll[0, path[0]]
            for s in range(1, t + 1):
                lw += math.log(P[path[s - 1], path[s]]) + ll[s, path[s]]
            tot[path[-1]] += math.exp(lw + 1000.0 * (t + 1))
        ref = tot / tot.sum()
        worst = max(worst, float(np.max(np.abs(alpha[t] - ref))))
check("forward_filter: P(s_t | x_1..x_t) equals the sum over every path of the chain (k 2, T 6; k 3, T 5), with "
      "log-likelihoods near -1000 (exp underflows to 0 without the max)", ok and worst < 1e-12, (ok, worst))

# choose_k -------------------------------------------------------------------------------------------------------
X = pd.DataFrame(np.vstack([g.normal(m, 0.3, size=(100, 2)) for m in ((0, 0), (3, 0), (0, 3))]), columns=["vol", "z"])
ck = rg.choose_k(X, ks=range(2, 6))
Z = ((X - X.mean()) / X.std(ddof=0)).to_numpy()          # StandardScaler: SD with ddof 0
lab3 = rg.kmeans_regimes(X, 3, show=False)["model"].labels_
D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
sil = []
for i in range(len(Z)):
    own = lab3 == lab3[i]
    a_i = D[i, own].sum() / (own.sum() - 1)
    b_i = min(D[i, lab3 == c].mean() for c in set(lab3) if c != lab3[i])
    sil.append((b_i - a_i) / max(a_i, b_i))
check("choose_k: with three planted groups the silhouette is largest at k = 3; the k = 3 silhouette equals Rousseeuw's "
      "written here on the standardized data; one row per k with inertia decreasing",
      list(ck.index) == [2, 3, 4, 5] and int(ck["silhouette"].idxmax()) == 3
      and abs(ck.loc[3, "silhouette"] / np.mean(sil) - 1) < 1e-10 and ck["inertia"].is_monotonic_decreasing
      and list(ck.columns) == ["silhouette", "davies_bouldin", "calinski_harabasz", "inertia"], ck)

# =========================================================================================================
# v2.12.15: numbers that cannot be (REG-01, REG-02, REG-03, BORD-01). References written here: the Sharpe of
# a regime from its mean and SD by hand; filtered probabilities by Bayes' rule written out; counts by hand.
# =========================================================================================================
import contextlib as _cl
import io as _io


def _out(f, *a, **kw):
    buf = _io.StringIO()
    with _cl.redirect_stdout(buf):
        r = f(*a, **kw)
    return r, buf.getvalue()


def _err(f, *a, **kw):
    try:
        with _cl.redirect_stdout(_io.StringIO()):
            f(*a, **kw)
    except ValueError as e:
        return str(e)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return "no error"


_i15 = pd.bdate_range("2024-01-02", periods=12)
_l15 = pd.Series([0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1], index=_i15)
_r0 = [0.01, -0.02, 0.015, -0.01, 0.02]                                  # the five returns of regime 0
for _c in (0.001, 0.5, -0.003, 0.0):
    _v = [0.01, -0.02, 0.015, _c, _c, _c, _c, -0.01, 0.02, _c, _c, _c]
    _t, _o = _out(rg.regime_summary, pd.Series(_v, index=_i15), _l15)
    _sh0 = np.mean(_r0) * 252 / (np.std(_r0, ddof=1) * math.sqrt(252))
    check(f"v2.12.15 regime_summary, regime 1 constant at {_c}: its Sharpe is NaN (it was inf, or NaN without a word at "
          "0), a warning names regime 1 and is printed; regime 0 keeps mean x 252 / (SD x sqrt(252))",
          np.isnan(_t.loc[1, "sharpe"]) and _t.loc[1, "ann_vol"] == 0 and abs(_t.loc[1, "ann_mean"] - 252 * _c) < 1e-12
          and abs(_t.loc[0, "sharpe"] / _sh0 - 1) < 1e-12 and len(_t.attrs["warnings"]) == 1
          and _t.attrs["warnings"][0]["level"] == "warning"
          and _t.attrs["warnings"][0]["message"].startswith("regime(s) 1: the returns do not vary")
          and "do not report a Sharpe ratio" in _t.attrs["warnings"][0]["action"]
          and _o.count("WARNING: regime(s) 1: the returns do not vary") == 1, (_t, _o))
_n_flat = {"log": 0, "pct": 0}
_n_case = 0
_g15 = np.random.default_rng(21215)
for _ in range(150):
    _p0, _rate, _m = 10 ** _g15.uniform(-2, 9), 10 ** _g15.uniform(-6, -1), int(_g15.integers(3, 400))
    _pr = pd.Series(_p0 * (1 + _rate) ** np.arange(_m + 1))
    _n_case += 1
    for _k, _ret in (("log", np.log(_pr).diff().dropna().to_numpy()), ("pct", _pr.pct_change().dropna().to_numpy())):
        _s = pd.Series(np.r_[np.random.default_rng(1).normal(0, 0.01, 30), _ret])
        _t, _ = _out(rg.regime_summary, _s, pd.Series(np.r_[np.zeros(30), np.ones(_m)]))
        _n_flat[_k] += bool(np.isnan(_t.loc[1.0, "sharpe"]) and len(_t.attrs["warnings"]) == 1
                            and np.isfinite(_t.loc[0.0, "sharpe"]))
check("v2.12.15 regime_summary, a constant RATE with the returns taken from prices (150 price paths, levels 0.01 to "
      "1e9, rates 1e-6 to 0.1; log and pct): every one gives NaN with the warning (before: a finite Sharpe above 1e4)",
      _n_case == 150 and _n_flat == {"log": 150, "pct": 150}, (_n_case, _n_flat))
_base = np.random.default_rng(2).normal(0, 0.01, 30)
_lab2 = pd.Series(np.r_[np.zeros(30), np.ones(250)])
_keep = {}
for _d in (1e-2, 1e-5, 1e-7):                           # one step of relative size d in a daily rate of 5e-4
    _s = pd.Series(np.r_[_base, np.full(125, 5e-4), np.full(125, 5e-4 * (1 + _d))])
    _t, _o = _out(rg.regime_summary, _s, _lab2)
    _mu, _sd = 5e-4 * (1 + _d / 2), 5e-4 * _d / 2 * math.sqrt(250 / 249)       # mean and SD (ddof 1) of the two levels
    _keep[_d] = (abs(_t.loc[1.0, "sharpe"] / (_mu * 252 / (_sd * math.sqrt(252))) - 1) < 1e-6, _t.attrs["warnings"], _o)
check("v2.12.15 regime_summary, the other side of the cut (FLAT_VOL = 1e-8): a daily rate with one step of 1e-2, 1e-5 "
      "or 1e-7 of its size (SD/|mean| 5e-3, 5e-6, 5e-8) keeps its Sharpe, equal to the closed form to 1e-6, no warning",
      rg.FLAT_VOL == 1e-8 and all(v[0] and v[1] == [] and v[2] == "" for v in _keep.values()),
      {k: (v[0], v[1]) for k, v in _keep.items()})
_s = pd.Series(np.r_[_base, np.full(125, 5e-4), np.full(125, 5e-4 * (1 + 1e-9))])           # SD/|mean| 5e-10
_t, _ = _out(rg.regime_summary, _s, _lab2)
check("v2.12.15 regime_summary: a step of 1e-9 (SD/|mean| 5e-10, below the cut) is 'no variation': NaN with the warning",
      np.isnan(_t.loc[1.0, "sharpe"]) and len(_t.attrs["warnings"]) == 1, _t)
_t, _o = _out(rg.regime_summary, np.array([0.01, 0.02, -0.01, 0.03]), [0, 0, 1, 2])
check("v2.12.15 regime_summary: arrays and lists are taken by position; regimes of one row get NaN volatility and "
      "Sharpe with a NOTICE that names them (1, 2), and regime 0 keeps its numbers",
      list(_t.index) == [0, 1, 2] and np.isnan(_t.loc[[1, 2], ["ann_vol", "sharpe"]].to_numpy()).all()
      and abs(_t.loc[0, "ann_mean"] - 0.015 * 252) < 1e-12 and len(_t.attrs["warnings"]) == 1
      and _t.attrs["warnings"][0]["level"] == "notice" and "regime(s) 1, 2: one row only" in _t.attrs["warnings"][0]["message"]
      and _o.count("NOTICE: regime(s) 1, 2: one row only") == 1, (_t, _o))
_t, _o = _out(rg.regime_summary, pd.Series([0.01, -0.02, 0.015, 0.001, 0.001, 0.001], index=_i15[:6]),
              pd.Series([0, 0, 0, 1, 1, 1], index=_i15[:6]), show=False)
check("v2.12.15 regime_summary: show=False prints nothing and keeps the finding in attrs; a table without findings "
      "prints nothing either; the columns are the documented ones",
      _o == "" and len(_t.attrs["warnings"]) == 1
      and _out(rg.regime_summary, pd.Series(_r0 + _r0), pd.Series([0] * 5 + [1] * 5))[1] == ""
      and list(_t.columns) == ["share_time", "ann_mean", "ann_vol", "sharpe", "avg_duration"] and _t.index.name == "s",
      (_o, _t.attrs))
check("v2.12.15 regime_summary refuses with its own message: no row in common, periods 0, -252, True and a text, "
      "arrays of different lengths",
      "no row in common" in _err(rg.regime_summary, pd.Series([0.1, 0.2], index=[1, 2]), pd.Series([0, 1], index=[8, 9]))
      and all("periods must be a positive number" in _err(rg.regime_summary, pd.Series([0.1, 0.2]), pd.Series([0, 1]), periods=_p)
              for _p in (0, -252, True, "252", float("nan")))
      and "must have the same length" in _err(rg.regime_summary, np.array([0.1, 0.2, 0.3]), np.array([0, 1])),
      _err(rg.regime_summary, np.array([0.1, 0.2, 0.3]), np.array([0, 1])))
check("v2.12.15 regime_summary has a docstring with the Returns block and its rule",
      "Returns a DataFrame (v2.12.15: columns exact)" in (rg.regime_summary.__doc__ or "")
      and "SD of 1e-8 of |mean| or less per period" in rg.regime_summary.__doc__)

# regime_features -------------------------------------------------------------------------------------------
_bad = {(_nm, _w): _err(rg.regime_features, p, **{_nm: _w})
        for _nm, _w in (("vol_window", 1), ("vol_window", 0), ("vol_window", -3), ("vol_window", 2.5), ("vol_window", True),
                        ("trend_window", 0), ("trend_window", -1))}
check("v2.12.15 regime_features refuses vol_window 1, 0, -3, 2.5 and True and trend_window 0 and -1 with its own "
      "message (before: an empty table, or pandas' error); vol_window 2 and trend_window 1 still work",
      all(v.startswith(f"{k[0]} must be an integer of at least {2 if k[0] == 'vol_window' else 1}") for k, v in _bad.items())
      and len(rg.regime_features(p, vol_window=2)) == 30 and len(rg.regime_features(p, trend_window=1)) == 30, _bad)

# kmeans_regimes: the printed line --------------------------------------------------------------------------
_X15 = pd.DataFrame(np.random.default_rng(3).normal(size=(120, 2)), columns=["vol_a", "b"])
_km, _o = _out(rg.kmeans_regimes, _X15, 3)
check("v2.12.15 kmeans_regimes prints the silhouette without the verdict '>0.5 strong, <0.25 weak', followed by the "
      "note with the values measured on data without groups; show=False prints nothing",
      "strong, <0.25" not in _o and "weak structure" not in _o and f"silhouette {_km['scores']['silhouette']:.3f}," in _o
      and _o.count(rg.SILHOUETTE_NOTE) == 1 and _out(rg.kmeans_regimes, _X15, 3, show=False)[1] == "", _o)
check("v2.12.15 SILHOUETTE_NOTE carries the measured values, each once",
      all(rg.SILHOUETTE_NOTE.count(w) == 1 for w in (
          "0.53 to 0.56 with one feature", "0.31 to 0.35 with two", "0.22 to 0.25 with three", "0.13 to 0.15 with five",
          "0.06 to 0.09 with ten", "0.60, 0.39 and 0.15", "no cut-off for strong structure", "WITHOUT groups")),
      rg.SILHOUETTE_NOTE)
_s1 = [rg.kmeans_regimes(pd.DataFrame({"vol": np.random.default_rng(900 + _i).normal(size=500)}), 2, seed=_i,
                         show=False)["scores"]["silhouette"] for _i in range(8)]
_s5 = [rg.kmeans_regimes(pd.DataFrame(np.random.default_rng(950 + _i).normal(size=(500, 5)),
                                      columns=["vol", "b", "c", "d", "e"]), 2, seed=_i, show=False)["scores"]["silhouette"]
       for _i in range(8)]
check("v2.12.15: on one normal cloud without groups the silhouette is above 0.5 with one feature and below 0.2 with "
      "five (8 samples each): the old cut-off called the first 'strong'",
      min(_s1) > 0.5 and max(_s1) < 0.62 and max(_s5) < 0.2 and min(_s5) > 0.1, (_s1, _s5))

# forward_filter --------------------------------------------------------------------------------------------
_ll = np.log(np.array([[0.5, 0.5], [0.2, 0.8], [0.9, 0.1]]))
_Pm = np.array([[0.9, 0.1], [0.2, 0.8]])
_a1 = np.array([0.5 * 0.5, 0.5 * 0.5]) / 0.5                                    # Bayes at t = 0 with prior (.5, .5)
_p2 = _a1 @ _Pm
_a2 = _p2 * np.array([0.2, 0.8]) / (_p2 @ np.array([0.2, 0.8]))
_ff = rg.forward_filter(_ll, np.array([0.3, 0.3]), _Pm)
check("v2.12.15 forward_filter: weights (0.3, 0.3) are normalised to (0.5, 0.5); the first two rows equal Bayes' rule "
      "written out, and a list for pi0 gives the same",
      np.allclose(_ff[0], _a1, atol=1e-15) and np.allclose(_ff[1], _a2, atol=1e-15)
      and np.allclose(_ff, rg.forward_filter(_ll, [0.5, 0.5], _Pm), atol=1e-15), _ff)
_fe = {"negative pi0": _err(rg.forward_filter, _ll, np.array([1.5, -0.5]), _Pm),
       "pi0 of zeros": _err(rg.forward_filter, _ll, np.array([0.0, 0.0]), _Pm),
       "pi0 with NaN": _err(rg.forward_filter, _ll, np.array([np.nan, 1.0]), _Pm),
       "rows of P not adding to 1": _err(rg.forward_filter, _ll, np.array([0.5, 0.5]), np.array([[0.9, 0.3], [0.2, 0.9]])),
       "negative P": _err(rg.forward_filter, _ll, np.array([0.5, 0.5]), np.array([[1.2, -0.2], [0.2, 0.8]])),
       "pi0 of another length": _err(rg.forward_filter, _ll, np.array([0.2, 0.3, 0.5]), _Pm),
       "row of -inf": _err(rg.forward_filter, np.array([[0.0, 0.0], [-np.inf, -np.inf]]), np.array([0.5, 0.5]), _Pm),
       "unreachable": _err(rg.forward_filter, np.array([[0.0, -np.inf], [-np.inf, 0.0]]), np.array([1.0, 0.0]), np.eye(2)),
       "NaN loglik": _err(rg.forward_filter, np.array([[0.0, np.nan]]), np.array([0.5, 0.5]), _Pm)}
_want = {"negative pi0": "pi0 must be weights", "pi0 of zeros": "pi0 must be weights", "pi0 with NaN": "pi0 must be weights",
         "rows of P not adding to 1": "P must be a transition matrix", "negative P": "P must be a transition matrix",
         "pi0 of another length": "pi0 must have 2 entries", "row of -inf": "observation 1 (counting from 0) has likelihood zero",
         "unreachable": "observation 1 (counting from 0) has likelihood zero", "NaN loglik": "loglik has NaN or +inf"}
check("v2.12.15 forward_filter refuses what is not a probability with its own message (9 cases: before, 'probabilities' "
      "of 5 and -4, rows of NaN, or no error)", all(_want[k] in v for k, v in _fe.items()) and len(_fe) == 9, _fe)
_ok0 = rg.forward_filter(np.array([[0.0, -np.inf], [0.0, 0.0]]), np.array([0.5, 0.5]), _Pm)
check("v2.12.15 forward_filter: an impossible value under one state only (-inf) is still filtered: (1, 0), then the "
      "first row of P", np.allclose(_ok0, [[1.0, 0.0], [0.9, 0.1]], atol=1e-15), _ok0)

# compare_labels --------------------------------------------------------------------------------------------
check("v2.12.15 compare_labels refuses series without a row in common (it gave ARI = 1.0 on zero pairs), one row in "
      "common, and indexes with repeated labels that differ; each with its own message",
      "no row in common" in _err(rg.compare_labels, pd.Series([0, 1], index=[1, 2]), pd.Series([0, 1], index=[8, 9]))
      and "needs at least two" in _err(rg.compare_labels, pd.Series([0, 1], index=[1, 2]), pd.Series([0, 1], index=[2, 9]))
      and "repeated labels" in _err(rg.compare_labels, pd.Series([0, 0, 1, 1, 2], index=[1, 1, 2, 3, 4]),
                                    pd.Series([0, 0, 1, 1, 2], index=[1, 2, 3, 4, 5])),
      _err(rg.compare_labels, pd.Series([0, 1], index=[1, 2]), pd.Series([0, 1], index=[2, 9])))
_cl2 = rg.compare_labels([0, 0, 1, 1, 2, 2], np.array([5, 5, 7, 7, 9, 9]))
_cl3 = rg.compare_labels(pd.Series([0, 0, 1, 1], index=[1, 1, 2, 2]), pd.Series([0, 1, 1, 1], index=[1, 1, 2, 2]))
check("v2.12.15 compare_labels: lists and arrays by position (a relabelling: ARI 1 on 6 rows); the same repeated "
      "index on both sides is matched by position (4 rows in the cross table)",
      abs(_cl2["ARI"] - 1) < 1e-12 and int(_cl2["crosstab"].to_numpy().sum()) == 6
      and int(_cl3["crosstab"].to_numpy().sum()) == 4, (_cl2, _cl3))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if sum(results) == len(results) else 1)
