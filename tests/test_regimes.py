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

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if sum(results) == len(results) else 1)
