"""Tests of backtest.py functions added or changed from v2.7.0 on (T4: tests by module).

walk_forward_splits(horizon=), purged_kfold_splits and label_overlap. References do not reuse the implementation:
- splits: brute force over label intervals, row by row, and sklearn's TimeSeriesSplit(gap=) / KFold(shuffle=False);
- label_overlap: the standard error ratio from the autocovariance of overlapping sums, max(h - |k|, 0), summed over
  all pairs of labels (the implementation counts concurrent labels per period), a hand-worked case, and a simulation;
- known truth: a classifier with no skill (labels are signs of future returns) scored by 1-nearest neighbour in time.
  The bands were fixed from claude/medicoes-v2.7.0.md (M2, 200 replications) before the test was written.

Run from the repository root:  python3 tests/test_backtest.py
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import backtest as bt  # noqa: E402

results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError:
        return True
    return False


def quiet(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a, **k)
    return out, buf.getvalue()


# ============================================================ 1. walk_forward_splits(horizon=)
def wf_reference(n, train_size, test_size, expanding, step, h):
    """Brute force: the windows of the original walk-forward; a training row j is kept only if every period of its
    label, j .. j + h - 1, is before the first test row."""
    step = step or test_size
    out, start = [], 0
    while start + train_size + test_size <= n:
        tr0 = 0 if expanding else start
        te = list(range(start + train_size, start + train_size + test_size))
        tr = [j for j in range(tr0, start + train_size) if all(p < te[0] for p in range(j, j + h))]
        out.append((tr, te))
        start += step
    return out


ok = True
cases = 0
for n in (30, 57, 120):
    for train_size in (10, 25):
        for test_size in (3, 7):
            for expanding in (False, True):
                for step in (None, 2):
                    for h in (1, 2, 5, 10):
                        got = [(a.tolist(), b.tolist()) for a, b in bt.walk_forward_splits(n, train_size, test_size,
                                                                                           expanding, step, horizon=h)]
                        ok &= got == wf_reference(n, train_size, test_size, expanding, step, h)
                        cases += 1
check(f"walk_forward_splits: equal to the brute-force purge in {cases} configurations", ok)

# horizon = 1 keeps the splits of earlier versions: train [start, start + train_size), test right after
got = [(a.tolist(), b.tolist()) for a, b in bt.walk_forward_splits(20, 8, 4)]
check("walk_forward_splits: default horizon gives the pre-v2.7.0 windows",
      got == [(list(range(0, 8)), list(range(8, 12))), (list(range(4, 12)), list(range(12, 16))),
              (list(range(8, 16)), list(range(16, 20)))])

# second route: sklearn TimeSeriesSplit(gap = h - 1), expanding and rolling (max_train_size)
ok = True
for h in (1, 3, 8):
    for train_size, test_size, k in ((20, 5, 6), (40, 10, 3)):
        n = train_size + k * test_size
        ours = [(a.tolist(), b.tolist()) for a, b in bt.walk_forward_splits(n, train_size, test_size, True, horizon=h)]
        sk = [(a.tolist(), b.tolist()) for a, b in TimeSeriesSplit(n_splits=k, test_size=test_size, gap=h - 1).split(np.zeros(n))]
        ok &= ours == sk
        ours = [(a.tolist(), b.tolist()) for a, b in bt.walk_forward_splits(n, train_size, test_size, False, horizon=h)]
        sk = [(a.tolist(), b.tolist()) for a, b in TimeSeriesSplit(n_splits=k, test_size=test_size, gap=h - 1,
                                                                   max_train_size=train_size - (h - 1)).split(np.zeros(n))]
        ok &= ours == sk
check("walk_forward_splits: same splits as sklearn TimeSeriesSplit(gap=horizon-1), expanding and rolling", ok)

# boundary of the training window: train_size - (h - 1) = 1 is accepted, 0 is refused; horizon 0 refused
check("walk_forward_splits: one training row left after purging is accepted",
      [a.tolist() for a, _ in bt.walk_forward_splits(12, 4, 2, horizon=4)][0] == [0])
check("walk_forward_splits: no training row left after purging is refused",
      raises(lambda: list(bt.walk_forward_splits(12, 4, 2, horizon=5))))
check("walk_forward_splits: horizon 0 is refused", raises(lambda: list(bt.walk_forward_splits(12, 4, 2, horizon=0))))
check("walk_forward_splits: the test windows do not move with the horizon",
      [b.tolist() for _, b in bt.walk_forward_splits(40, 10, 5, horizon=1)]
      == [b.tolist() for _, b in bt.walk_forward_splits(40, 10, 5, horizon=6)])


# ============================================================ 2. purged_kfold_splits
def kfold_reference(n, k, h, e):
    """Row by row: a training row j is dropped if its label [j, j+h-1] shares a period with the label of any test row
    i, [i, i+h-1], or if it starts within the e rows after the last period of the last test label."""
    out = []
    for te in np.array_split(np.arange(n), k):
        te = te.tolist()
        last = te[-1] + h - 1
        tr = []
        for j in range(n):
            if j in te:
                continue
            if any(j <= i + h - 1 and i <= j + h - 1 for i in te):
                continue
            if last < j <= last + e:
                continue
            tr.append(j)
        out.append((tr, te))
    return out


ok, cases, refused = True, 0, 0
for n in (23, 50, 101):
    for k in (2, 3, 5):
        for h in (1, 2, 4, 9):
            for e in (0, 1, 3):
                ref = kfold_reference(n, k, h, e)
                if any(not tr for tr, _ in ref):        # a fold with no training row: refused
                    ok &= bool(raises(bt.purged_kfold_splits, n, k, horizon=h, embargo=e, show=False))
                    refused += 1
                    continue
                r = bt.purged_kfold_splits(n, k, horizon=h, embargo=e, show=False)
                ok &= [(a.tolist(), b.tolist()) for a, b in r["splits"]] == ref
                t = r["table"]
                ok &= bool(((t["n_train"] + t["n_test"] + t["purged"] + t["embargoed"]) == n).all())
                cases += 1
check(f"purged_kfold_splits: equal to the row-by-row reference in {cases} configurations, table adds up to n; "
      f"refused in the {refused} where a fold keeps no training row", ok and cases > 80 and refused > 0)

ok = True
for n, k in ((20, 4), (23, 5), (101, 3)):
    ours = [(a.tolist(), b.tolist()) for a, b in bt.purged_kfold_splits(n, k, show=False)["splits"]]
    sk = [(a.tolist(), b.tolist()) for a, b in KFold(n_splits=k, shuffle=False).split(np.zeros(n))]
    ok &= ours == sk
check("purged_kfold_splits: horizon 1 and no embargo is sklearn's unshuffled KFold", ok)

r = bt.purged_kfold_splits(20, 4, horizon=3, embargo=1, show=False)
check("purged_kfold_splits: hand-worked fold (test 5..9, purge 3-4 and 10-11, embargo 12)",
      r["splits"][1][0].tolist() == [0, 1, 2] + list(range(13, 20)))
check("purged_kfold_splits: no embargo after the last block (nothing follows it)",
      int(r["table"].loc[4, "embargoed"]) == 0 and int(r["table"].loc[4, "purged"]) == 2)
check("purged_kfold_splits: used records the choices",
      r["used"]["horizon"] == 3 and r["used"]["embargo"] == 1 and r["used"]["shuffle"] is False
      and "skill_version" in r["used"])
for bad in (dict(n=10, n_splits=1), dict(n=3, n_splits=4), dict(n=10, horizon=0), dict(n=10, embargo=-1)):
    check(f"purged_kfold_splits: refuses {bad}", raises(bt.purged_kfold_splits, **bad, show=False))

check("purged_kfold_splits, walk_forward_splits, label_overlap: a fractional horizon is refused, not truncated",
      raises(bt.purged_kfold_splits, 50, 5, horizon=2.9, show=False) and raises(bt.walk_forward_splits, 50, 20, 5, horizon=2.9)
      and raises(bt.label_overlap, 2.9, 50, show=False))
check("walk_forward_splits: invalid arguments raise when called, before iterating",
      raises(bt.walk_forward_splits, 12, 4, 2, horizon=5) and raises(bt.walk_forward_splits, 12, 4, 0)
      and raises(bt.walk_forward_splits, 12, 4, 2, step=-1) and raises(bt.walk_forward_splits, 12, 4.5, 2)
      and raises(bt.walk_forward_splits, 12, 4, 2.5))
# the 'rows removed' share is the worst fold over its own rows (review r1-A N5): n = 10, 3 blocks (4, 3, 3), horizon 2,
# embargo 2 (found by search): the old share (fewest training rows over the most other rows) was 50%, no warning;
# the middle fold removes 4 of its 7 other rows, 57%
t10 = bt.purged_kfold_splits(10, 3, horizon=2, embargo=2, show=False)
old = 1 - t10["table"]["n_train"].min() / (10 - t10["table"]["n_test"].max())
worst = max(1 - t10["table"]["n_train"] / (10 - t10["table"]["n_test"]))
check(f"purged_kfold_splits: the warning uses the worst fold's own share ({worst:.0%}; the old formula gave {old:.0%})",
      abs(old - 0.5) < 1e-12 and abs(worst - 4 / 7) < 1e-12 and [w["level"] for w in t10["warnings"]] == ["warning"]
      and "57%" in t10["warnings"][0]["message"], (t10["table"], t10["warnings"]))
check("label_overlap: a single label has no neighbour, so no finding", bt.label_overlap(21, 1, show=False)["warnings"] == [])
# findings: the embargo notice appears with overlapping labels and no embargo, and only then
lv = lambda r: [w["level"] for w in r["warnings"]]  # noqa: E731
check("purged_kfold_splits: notice when labels overlap and there is no embargo",
      lv(bt.purged_kfold_splits(100, 5, horizon=5, show=False)) == ["notice"])
check("purged_kfold_splits: no notice with an embargo, nor with horizon 1",
      lv(bt.purged_kfold_splits(100, 5, horizon=5, embargo=1, show=False)) == []
      and lv(bt.purged_kfold_splits(100, 5, show=False)) == [])
# the 'too much lost' warning (middle fold of 5 blocks of 20 rows; 80 rows outside the test block): horizon 11 and
# embargo 10 remove 30 (no warning); horizon 21 without embargo removes 40, exactly 50% (no warning); horizon 21 with
# embargo 1 removes 41 (warning). One case on each side of the 50% line.
w_no = bt.purged_kfold_splits(100, 5, horizon=11, embargo=10, show=False)
w_edge = bt.purged_kfold_splits(100, 5, horizon=21, embargo=0, show=False)
w_yes = bt.purged_kfold_splits(100, 5, horizon=21, embargo=1, show=False)
check("purged_kfold_splits: middle-fold removals are 30, 40 and 41 of 80 rows",
      [int(80 - w["table"].loc[3, "n_train"]) for w in (w_no, w_edge, w_yes)] == [30, 40, 41])
check("purged_kfold_splits: no 'rows removed' warning at 30 of 80 nor at exactly 50%",
      "warning" not in lv(w_no) and "warning" not in lv(w_edge), (lv(w_no), lv(w_edge)))
check("purged_kfold_splits: 'rows removed' warning above 50% (41 of 80)", "warning" in lv(w_yes), w_yes["table"])

# ============================================================ 3. label_overlap
def se_ratio_reference(n, h):
    """Variance of the mean of n overlapping sums of h i.i.d. unit shocks: (1/n^2) * sum over pairs of
    max(h - |i - k|, 0); the naive variance is h / n."""
    d = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.sqrt(np.maximum(h - d, 0).sum() / n ** 2 / (h / n))


ok = True
for n in (1, 2, 7, 50, 333):
    for h in (1, 2, 5, 21, 60):
        o = bt.label_overlap(h, n, show=False)
        ok &= abs(o["se_ratio"] - se_ratio_reference(n, h)) <= 1e-10 * se_ratio_reference(n, h)
        ok &= o["independent_labels"] == -(-n // h)
check("label_overlap: SE ratio equal to the autocovariance formula (rel 1e-10) and ceil(n/h) labels", ok)
o = bt.label_overlap(2, 3, show=False)
check("label_overlap: hand-worked uniqueness, n = 3, h = 2 (c = 1, 2, 2, 1): 0.75, 0.5, 0.75",
      np.allclose(o["uniqueness"], [0.75, 0.5, 0.75], rtol=0, atol=1e-15) and abs(o["average_uniqueness"] - 2 / 3) < 1e-15)
o1 = bt.label_overlap(1, 40, show=False)
check("label_overlap: no overlap, no finding, uniqueness 1 and ratio 1",
      o1["warnings"] == [] and o1["average_uniqueness"] == 1.0 and abs(o1["se_ratio"] - 1) < 1e-15)
check("label_overlap: interior labels have uniqueness exactly 1/h",
      np.allclose(bt.label_overlap(5, 30, show=False)["uniqueness"][4:26], 0.2, rtol=0, atol=1e-15))
check("label_overlap: refuses horizon 0", raises(bt.label_overlap, 0, 10, show=False))

# simulation: the spread of the mean of overlapping labels across samples, against the naive SE with the true label
# SD, sqrt(h / n). Band: 4 Monte Carlo SEs of a sample SD, 4 / sqrt(2 (reps - 1)), about 6.3% with 2000 samples.
rng = np.random.default_rng(27001)
n, h, reps = 240, 21, 2000
means, sd2 = [], []
for _ in range(reps):
    s = np.convolve(rng.standard_normal(n + h - 1), np.ones(h), mode="valid")
    means.append(s.mean())
    sd2.append(s.var(ddof=1))
sim_ratio = np.std(means, ddof=1) / np.sqrt(h / n)
target = bt.label_overlap(h, n, show=False)["se_ratio"]
band = 4 / np.sqrt(2 * (reps - 1))
check(f"label_overlap: simulated SE ratio {sim_ratio:.3f} within {band:.1%} of the formula {target:.3f} ({reps} samples)",
      abs(sim_ratio / target - 1) < band)
check(f"label_overlap: the in-sample SD of overlapping labels is biased down (mean variance {np.mean(sd2) / h:.3f} of the "
      "true one), so an SE built from it is smaller still", np.mean(sd2) / h < 0.97)

# ============================================================ 4. known truth: no skill, overlapping labels
def nn_accuracy(y, splits):
    hit = tot = 0
    for tr, te in splits:
        pos = np.searchsorted(tr, te)
        left = tr[np.clip(pos - 1, 0, len(tr) - 1)]
        right = tr[np.clip(pos, 0, len(tr) - 1)]
        nb = np.where(np.abs(te - left) <= np.abs(right - te), left, right)
        hit += int((y[nb] == y[te]).sum())
        tot += len(te)
    return hit / tot


rng = np.random.default_rng(27002)
n, h, reps = 1000, 21, 200
acc = {"shuffled": [], "contiguous": [], "purged": []}
for _ in range(reps):
    y = (np.convolve(rng.standard_normal(n + h - 1), np.ones(h), mode="valid") > 0).astype(int)
    folds = np.array_split(rng.permutation(n), 5)
    acc["shuffled"].append(nn_accuracy(y, [(np.setdiff1d(np.arange(n), f), np.sort(f)) for f in folds]))
    acc["contiguous"].append(nn_accuracy(y, bt.purged_kfold_splits(n, 5, show=False)["splits"]))
    acc["purged"].append(nn_accuracy(y, bt.purged_kfold_splits(n, 5, horizon=h, embargo=h, show=False)["splits"]))
m = {k: float(np.mean(v)) for k, v in acc.items()}
se_p = float(np.std(acc["purged"], ddof=1) / np.sqrt(reps))
check(f"no skill, labels over 21 periods: shuffled K-fold accuracy {m['shuffled']:.3f} > 0.85 (M2: 0.898)",
      m["shuffled"] > 0.85)
check(f"no skill: purged K-fold accuracy {m['purged']:.4f} within 4 MC SE ({4 * se_p:.4f}) of 0.5",
      abs(m["purged"] - 0.5) < 4 * se_p)
diff = np.array(acc["contiguous"]) - np.array(acc["purged"])
check(f"no skill: contiguous blocks without purging gain {diff.mean():.4f} over purged ones (M2: 0.023; band > 0.01)",
      diff.mean() > 0.01)

# ============================================================ 5. what show prints (T3: level and action)
_, out = quiet(bt.label_overlap, 21, 240)
check("label_overlap show: level, message and action printed",
      "WARNING: labels overlap" in out and "action: split with backtest.walk_forward_splits(horizon=21)" in out
      and "about 4.52 times too small" in out, out)
_, out = quiet(bt.purged_kfold_splits, 100, 5, horizon=5)
check("purged_kfold_splits show: table and the embargo notice with its action",
      "Purged K-fold: 100 rows, 5 contiguous blocks, label horizon 5, embargo 0" in out and "NOTICE: no embargo" in out
      and "action: set embargo to a few rows" in out and "embargoed" in out, out)

# ============================================================ 6. v2.12.6: inference under serial dependence
# References, none taken from the implementation:
# - R (tools/r_reference/dependence_v2126_reference.R, output committed): sandwich::lrvar (Andrews, prewhite = TRUE,
#   adjust = FALSE, Bartlett), bwAndrews, the t and the Sharpe SE written in R from the formulas, np::b.star;
# - closed form: the long-run variance of an AR(1) with unit innovations is 1 / (1 - phi)^2;
# - the classical t, mean / s * sqrt(n), written here: it must come out unchanged when the data show no positive
#   autocorrelation (the variance ratio is floored at 1);
# - the stationary bootstrap's blocks are geometric with mean L: a new block starts with probability 1 / L.
import json  # noqa: E402

import pandas as pd  # noqa: E402

from estimation import _lrv_prewhitened  # noqa: E402

REF = json.loads((ROOT / "tools/r_reference/output/dependence_v2126_reference.json").read_text())
DAT = pd.read_csv(ROOT / "tests/data/dependence_v2126.csv")


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def same(mine, theirs, tol):
    """Relative difference against R's value (the helper tools/validation_diffs.py measures)."""
    return abs(float(mine) - float(theirs)) <= tol * abs(float(theirs))


for s_ in ("S1", "S2", "S3", "S4", "S5", "S6", "S7"):   # S6: sigma2 <= 0 (E2); S7: pins the 1.96 (S3-6)
    x = DAT.loc[DAT.set == s_, "x"].to_numpy()
    R_ = REF[s_]
    lrv, info = _lrv_prewhitened(x)
    check(f"{s_}: long-run variance, prewhitening rho and Andrews bandwidth equal R sandwich (rel 1e-9)",
          same(lrv, R_["lrv"], 1e-9) and same(info["rho"], R_["rho"], 1e-9) and same(info["bandwidth"], R_["bandwidth"], 1e-9),
          (lrv, R_["lrv"], info, R_["rho"], R_["bandwidth"]))
    perf = bt.performance(pd.Series(x))
    check(f"{s_}: Sharpe_t_HAC and Sharpe_SE_HAC equal the R formulas (rel 1e-9)",
          same(perf["Sharpe_t_HAC"], R_["t"], 1e-9) and same(perf["Sharpe_SE_HAC"], R_["se_ann"], 1e-9)
          and same(perf["Sharpe"], R_["sharpe_ann"], 1e-12), (perf["Sharpe_t_HAC"], R_["t"], perf["Sharpe_SE_HAC"], R_["se_ann"]))
    check(f"{s_}: Politis-White block equals R np::b.star (rel 1e-9)",
          same(bt._politis_white_block(x), R_["bstar_sb"], 1e-9), (bt._politis_white_block(x), R_["bstar_sb"]))
o = bt.bootstrap_sharpe_ci(pd.Series(DAT.loc[DAT.set == "S5", "x"].to_numpy()), n_boot=200, show=False)
check("bootstrap_sharpe_ci(block=None) uses the b.star block (S5: 3.475, where arch's rule returned its cap 20)",
      same(o["block"], REF["S5"]["bstar_sb"], 1e-9) and o["block_rule"] == "politis-white" and o["method"] == "stationary", o)

# closed form: AR(1) with unit innovations, LRV 1 / (1 - phi)^2 (band fixed before running: 5% at n = 200000)
g = np.random.default_rng(26)
for phi in (0.3, 0.7):
    e_ = g.normal(size=200_000)
    x = np.empty_like(e_)
    x[0] = e_[0]
    for t_ in range(1, len(e_)):
        x[t_] = phi * x[t_ - 1] + e_[t_]
    lrv, _ = _lrv_prewhitened(x)
    check(f"AR(1) {phi}: long-run variance {lrv:.3f} within 5% of 1/(1-phi)^2 = {1 / (1 - phi) ** 2:.3f}",
          rel(lrv, 1 / (1 - phi) ** 2) < 0.05)

# the floor: with no positive dependence the t is the classical one, written here
x = g.normal(size=400) * 0.01 + 0.001
x = x - 0.6 * np.r_[0.0, x[:-1] - x.mean()]               # negative lag-1 autocorrelation
perf = bt.performance(pd.Series(x))
t_classic = x.mean() / x.std(ddof=1) * np.sqrt(len(x))
check("negative autocorrelation: variance ratio below 1, so Sharpe_t_HAC is the classical t (floor)",
      perf.attrs["used"]["variance_ratio"] < 1 and rel(perf["Sharpe_t_HAC"], t_classic) < 1e-12,
      (perf.attrs["used"], perf["Sharpe_t_HAC"], t_classic))
y = 0.01 * g.normal(size=400)
y = y + 0.5 * np.r_[0.0, y[:-1]] + 0.0005
perf = bt.performance(pd.Series(y))
check("positive autocorrelation: Sharpe_t_HAC smaller in absolute value than the classical t",
      perf.attrs["used"]["variance_ratio"] > 1
      and abs(perf["Sharpe_t_HAC"]) < abs(y.mean() / y.std(ddof=1) * np.sqrt(len(y))), perf)

# equivariance: returns in other units give the same t, SE and findings
for c_ in (1e-4, 1e4):
    p1, p2 = bt.performance(pd.Series(y)), bt.performance(pd.Series(y * c_))
    check(f"returns times {c_:g}: same Sharpe_t_HAC, Sharpe_SE_HAC and warnings",
          rel(p2["Sharpe_t_HAC"], p1["Sharpe_t_HAC"]) < 1e-9 and rel(p2["Sharpe_SE_HAC"], p1["Sharpe_SE_HAC"]) < 1e-9
          and p1.attrs["warnings"] == p2.attrs["warnings"])

# the key changed meaning, so it changed name (D1); the index is the documented one
check("performance: Sharpe_t_stat is gone, Sharpe_t_HAC and Sharpe_SE_HAC are there",
      "Sharpe_t_stat" not in perf.index and {"Sharpe_t_HAC", "Sharpe_SE_HAC"} <= set(perf.index))

# limits of n, both sides of each
w9 = bt.performance(pd.Series(y[:9]))
w10 = bt.performance(pd.Series(y[:10]))
w99 = bt.performance(pd.Series(y[:99]))
w100 = bt.performance(pd.Series(y[:100]))
check("9 returns: t and SE NaN, with the notice; 10 returns: numbers and the short-sample notice",
      np.isnan(w9["Sharpe_t_HAC"]) and np.isnan(w9["Sharpe_SE_HAC"]) and "at least 10" in w9.attrs["warnings"][0]["message"]
      and np.isfinite(w10["Sharpe_t_HAC"]) and "fewer than 100" in w10.attrs["warnings"][0]["message"])
check("99 returns: the short-sample notice; 100 returns: none",
      any("fewer than 100" in w_["message"] for w_ in w99.attrs["warnings"]) and w100.attrs["warnings"] == [],
      (w99.attrs["warnings"], w100.attrs["warnings"]))
lev = pd.Series(np.cumsum(g.normal(size=500)) * 0.01 + 5)
wl = bt.performance(lev).attrs["warnings"]
check("a cumulated series (a level) passed as returns: the warning names it, level warning",
      len(wl) == 1 and wl[0]["level"] == "warning" and "not like returns" in wl[0]["message"], wl)
# both sides of LEVELS_LAG1 (0.93): a persistent AR(1) mixed with noise, tuned by bisection to a lag-1 of 0.93 -+ 0.01
from estimation import LEVELS_LAG1, PREWHITEN_RHO_MAX  # noqa: E402
base9 = np.zeros(4000)
e9 = g.normal(size=4000)
for t_ in range(1, 4000):
    base9[t_] = 0.985 * base9[t_ - 1] + e9[t_]
base9 = base9[500:]
noise9 = g.normal(size=len(base9))


def lag1_(v):
    c_ = v - v.mean()
    return float(c_[1:] @ c_[:-1]) / float(c_[:-1] @ c_[:-1])


def tuned9(target):
    lo_, hi_ = 0.0, 50.0
    for _ in range(80):
        mid = (lo_ + hi_) / 2
        lo_, hi_ = (mid, hi_) if lag1_(base9 + mid * noise9) > target else (lo_, mid)
    return base9 + lo_ * noise9


for target, want in ((LEVELS_LAG1 + 0.01, True), (LEVELS_LAG1 - 0.01, False)):
    sr_ = 0.001 * tuned9(target)
    w_ = bt.performance(pd.Series(sr_)).attrs["warnings"]
    got = any("not like returns" in x_["message"] for x_ in w_)
    check(f"lag-1 autocorrelation {lag1_(sr_):.3f}: level warning {got} (expected {want}; threshold LEVELS_LAG1 = 0.93)",
          got == want and abs(lag1_(sr_) - target) < 1e-3 and LEVELS_LAG1 == 0.93, w_)
# the prewhitening cap: an AR(1) of 0.995 is prewhitened with 0.97 exactly
ar995 = np.zeros(6000)
e995 = g.normal(size=6000)
for t_ in range(1, 6000):
    ar995[t_] = 0.995 * ar995[t_ - 1] + e995[t_]
lrv995, info995 = _lrv_prewhitened(ar995[1000:])
check("AR(1) 0.995: the prewhitening coefficient is capped at PREWHITEN_RHO_MAX = 0.97, flagged as capped",
      info995["rho"] == PREWHITEN_RHO_MAX == 0.97 and info995["rho_capped"] and np.isfinite(lrv995), info995)

# review r1, S2-1: a constant series in floating point (SD about 2e-19) does not vary; both sides of VAR_REL
const = pd.Series(np.full(300, 0.001))
pc = bt.performance(const)
check("constant 0.001: Sharpe, t and SE NaN, one WARNING that the returns do not vary, no level warning",
      np.isnan(pc["Sharpe"]) and np.isnan(pc["Sharpe_t_HAC"]) and np.isnan(pc["Sharpe_SE_HAC"])
      and len(pc.attrs["warnings"]) == 1 and "do not vary" in pc.attrs["warnings"][0]["message"], pc.attrs["warnings"])
try:
    bt.bootstrap_sharpe_ci(const, show=False)
    msg = ""
except ValueError as e:
    msg = str(e)
check("bootstrap_sharpe_ci refuses the constant 0.001 (it printed a Sharpe of 7e16 before the fix)", "do not vary" in msg, msg)
jit = np.full(300, 0.001)
jit[::2] += 0.001 * 1e-11
jit_lo = np.full(300, 0.001)
jit_lo[::2] += 0.001 * 1e-13
check("VAR_REL both sides: SD 5e-15 of the level varies, SD 5e-17 does not",
      bt._varies(jit) and not bt._varies(jit_lo) and bt.VAR_REL == 1e-12)

# review r1, S3-5: units of 1e-150 and 1e150 give the same t; a deterministic trend gives a notice, not a silent NaN
for c_ in (1e-150, 1e150):
    pa, pb = bt.performance(pd.Series(y)), bt.performance(pd.Series(y * c_))
    check(f"returns times {c_:g}: same Sharpe_t_HAC (the checks of the long-run variance are relative)",
          rel(pb["Sharpe_t_HAC"], pa["Sharpe_t_HAC"]) < 1e-9)
ramp = bt.performance(pd.Series(np.linspace(-0.01, 0.01, 200)))
check("a ramp (a trend, not returns): never silent, the level warning says the series is not of returns",
      len(ramp.attrs["warnings"]) == 1 and ramp.attrs["warnings"][0]["level"] == "warning"
      and "not like returns" in ramp.attrs["warnings"][0]["message"], ramp.attrs["warnings"])

# review r2, S2-1: constant but for the first or last value raised ZeroDivisionError in three functions
# (review r3, S3-4: inside try, so a regression gives a FAIL line, not a traceback that stops the file)
for case in (np.r_[0.02, np.full(251, 0.001)], np.r_[np.full(251, 0.001), 0.02]):
    try:
        pz = bt.performance(pd.Series(case))
        bz = bt.bootstrap_sharpe_ci(pd.Series(case), n_boot=200, show=False)
        okz, infoz = len(pz.attrs["warnings"]) >= 1 and len(bz["warnings"]) >= 1, (pz.attrs["warnings"], bz["warnings"])
    except Exception as e_:  # noqa: BLE001
        okz, infoz = False, repr(e_)
    check("constant but one value: performance and bootstrap_sharpe_ci return (no ZeroDivisionError), each with a finding",
          okz, infoz)
# review r3 of v2.12.6, S2-1 (G2): with the influence function's long-run variance not estimable the t is defined and
# reported, the SE is NaN, and the notice says exactly that (it said "the t ... is NaN" next to a t of 14.26)
c21 = np.r_[0.02, np.full(251, 0.001)]
inf21 = bt._sharpe_inference(c21)
p21 = bt.performance(pd.Series(c21))
m_ = c21.mean()
t_ref = m_ / np.sqrt(c21.var(ddof=1) / len(c21))         # i.i.d. t (the ratio of this series is below 1: floor)
w21 = [w_["message"] for w_ in p21.attrs["warnings"]]
check(f"G2: performance keeps the t ({p21['Sharpe_t_HAC']:.4g} = the i.i.d. t {t_ref:.4g}, the ratio {inf21['ratio']:.3g} "
      "floored at 1), Sharpe_SE_HAC NaN, and the notice names the SE, not the t",
      inf21["se_failed"] and not inf21["lrv_failed"] and abs(p21["Sharpe_t_HAC"] - t_ref) < 1e-9 * abs(t_ref)
      and np.isnan(p21["Sharpe_SE_HAC"]) and any("Sharpe_SE_HAC) is NaN" in w_ and "the t uses only" in w_ for w_ in w21)
      and not any("t of the Sharpe ratio under serial dependence is NaN" in w_ for w_ in w21), w21)
b21 = bt.bootstrap_sharpe_ci(pd.Series(c21), n_boot=200, show=False)
check("G2: bootstrap_sharpe_ci in the same case says the delta-method interval is NaN and to quote the bootstrap one",
      np.isnan(b21["hac_ci_low"]) and any("delta-method interval is NaN" in w_["message"] for w_ in b21["warnings"]),
      b21["warnings"])
# review r2, S2-4: the lrv-failed notice of performance, reached by returns alternating +-0.01
# (alternating +-0.01 returns reach it with numpy 2.5 and not with the newest one: the residual rho is -1 up to rounding,
# CI run 48915111239; so the branch is reached by replacing the long-run variance, and the alternating series only
# has to give a finding without an exception)
import estimation as _es
_orig_lrv = _es._lrv_prewhitened
_es._lrv_prewhitened = lambda u: (np.nan, {"rho": np.nan, "rho_capped": False, "bandwidth": np.nan})
try:
    pa_ = bt.performance(pd.Series(y[:150]))
finally:
    _es._lrv_prewhitened = _orig_lrv
check("long-run variance not estimable (replaced by NaN): Sharpe_t_HAC NaN with the notice that says so, Sharpe kept",
      np.isnan(pa_["Sharpe_t_HAC"]) and np.isfinite(pa_["Sharpe"]) and len(pa_.attrs["warnings"]) == 1
      and "could not be estimated" in pa_.attrs["warnings"][0]["message"], pa_.attrs["warnings"])
pal = bt.performance(pd.Series(np.tile([0.01, -0.01], 50)))
check("returns alternating +-0.01: no exception, and a finding (long-run variance not estimable, or negative lag-1)",
      any("could not be estimated" in w_["message"] or "negative lag-1" in w_["message"] for w_ in pal.attrs["warnings"]),
      pal.attrs["warnings"])
# review r2, F2: the notice of negative autocorrelation, both sides of -1.96/sqrt(n) (n 400: -0.098)
e_n = g.normal(size=401)


def ma_tuned(target):
    lo_, hi_ = 0.0, 1.0
    for _ in range(80):
        th = (lo_ + hi_) / 2
        v = e_n[1:] - th * e_n[:-1]
        lo_, hi_ = (th, hi_) if lag1_(v) > target else (lo_, th)
    return 0.01 * (e_n[1:] - lo_ * e_n[:-1])


for target, want in ((-1.96 / 20 - 0.01, True), (-1.96 / 20 + 0.01, False)):
    v_ = ma_tuned(target)
    got = any("negative lag-1" in w_["message"] for w_ in bt.performance(pd.Series(v_)).attrs["warnings"])
    check(f"lag-1 {lag1_(v_):.4f} with 400 returns: negative-autocorrelation notice {got} (expected {want})",
          got == want and abs(lag1_(v_) - target) < 1e-3)
gotb = bt.bootstrap_sharpe_ci(pd.Series(ma_tuned(-0.3)), n_boot=200, show=False)["warnings"]
check("bootstrap_sharpe_ci with negative autocorrelation: the same notice, worded for the interval",
      any("negative lag-1" in w_["message"] and "the interval under serial dependence is conservative" in w_["message"]
          for w_ in gotb), gotb)
# review r2, F3: an infinite return is refused by both functions; NaN rows are still dropped
inf_r = pd.Series(np.r_[y[:50], np.inf, y[50:100]])
def _msg(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError as e_:
        return str(e_)
    return ""


check("an infinite return: refused by performance and by bootstrap_sharpe_ci, both with the skill's message "
      "(review r3, S3-4: the old check never read the message)",
      "infinite value" in _msg(bt.performance, inf_r) and "infinite value" in _msg(bt.bootstrap_sharpe_ci, inf_r,
                                                                                    show=False))
try:
    bt.performance(inf_r)
    msg = ""
except ValueError as e:
    msg = str(e)
check("the message names the count and the position of the infinite return", "1 infinite value(s)" in msg and "[50]" in msg,
      msg)
check("NaN rows are dropped as before", bt.performance(pd.Series(np.r_[y[:50], np.nan, y[50:100]]))["observations"] == 100)
# review r2, S3-3 and S3-5: _varies and the long-run variance at extreme scales
check("_varies: returns at 1e-200 and 1e200 vary; zeros and a constant at 1e-200 do not",
      bt._varies(y * 1e-200) and bt._varies(y * 1e200) and not bt._varies(np.zeros(50))
      and not bt._varies(np.full(50, 1e-200)))
l0, i0 = _lrv_prewhitened(y)
l1, i1 = _lrv_prewhitened(y * 1e-160)
check("_lrv_prewhitened at 1e-160 (products in the subnormal range): same rho and bandwidth as at 1 (rescaling)",
      rel(i1["rho"], i0["rho"]) < 1e-9 and rel(i1["bandwidth"], i0["bandwidth"]) < 1e-9, (i0, i1))
# review r1, S3-7 and S3-8: both autocorrelations in used; the same freq validation in both functions
check("performance used: lag1 (not capped) and prewhite_rho (capped) both reported",
      {"lag1", "prewhite_rho"} <= set(bt.performance(pd.Series(y)).attrs["used"])
      and bt.performance(lev).attrs["used"]["prewhite_rho"] == 0.97 and bt.performance(lev).attrs["used"]["lag1"] > 0.97)
check("freq='X' refused by both functions with the same message (performance raised a TypeError before)",
      raises(bt.performance, pd.Series(y), freq="X") and raises(bt.bootstrap_sharpe_ci, pd.Series(y), freq="X", show=False)
      and np.isfinite(bt.performance(pd.Series(y), freq=365)["Sharpe"]))
cmp_ = bt.compare({"long": pd.Series(y), "short": pd.Series(y[:40])})
check("compare: the short stream's notice, with its name in front, in attrs['warnings']",
      len(cmp_.attrs["warnings"]) == 1 and cmp_.attrs["warnings"][0]["message"].startswith("short: 40 returns"),
      cmp_.attrs)

# size, a small simulation (bands fixed from claude/scripts/v2126/mede_final_t.log: 5.9% and 26.1% at 4000 replications)
g = np.random.default_rng(2612)
rej = rej_iid = 0
for _ in range(400):
    e_ = g.normal(size=750)
    x = np.empty(750)
    x[0] = e_[0]
    for t_ in range(1, 750):
        x[t_] = 0.5 * x[t_ - 1] + e_[t_]
    x = x[500:]
    pf = bt.performance(pd.Series(x))
    rej += abs(pf["Sharpe_t_HAC"]) > 1.9695
    rej_iid += abs(x.mean() / x.std(ddof=1) * np.sqrt(250)) > 1.96
check(f"AR(1) 0.5, n 250, Sharpe 0: Sharpe_t_HAC rejects {rej / 400:.3f} < 0.10 at 5%, the i.i.d. t {rej_iid / 400:.3f} > 0.18",
      rej / 400 < 0.10 and rej_iid / 400 > 0.18)

# bootstrap_sharpe_ci: limits, the old path kept, the HAC interval, the stationary draws
y300 = pd.Series(0.01 * g.normal(size=300) + 0.0004)
try:
    bt.bootstrap_sharpe_ci(y300.iloc[:19], show=False)
    msg = ""
except ValueError as e:
    msg = str(e)
check("bootstrap_sharpe_ci: 19 returns refused with the skill's message (was numpy's 'high <= 0')",
      "needs at least 20" in msg, msg)
check("bootstrap_sharpe_ci: 20 returns accepted", np.isfinite(bt.bootstrap_sharpe_ci(y300.iloc[:20], n_boot=200, show=False)["ci_low"]))
check("bootstrap_sharpe_ci: a block of n/2 accepted, n/2 + 1 refused (the zero-width interval of v2.12.5)",
      np.isfinite(bt.bootstrap_sharpe_ci(y300.iloc[:40], block=20, n_boot=200, show=False)["ci_low"])
      and raises(bt.bootstrap_sharpe_ci, y300.iloc[:40], block=21, n_boot=200, show=False))


def old_bootstrap(r, k, n_boot, block, alpha, seed):
    """bootstrap_sharpe_ci of v2.12.5 (moving blocks), for the regression check of block=20."""
    rng_ = np.random.default_rng(seed)
    n_ = len(r)
    nb = int(np.ceil(n_ / block))
    st = []
    for _ in range(n_boot):
        starts = rng_.integers(0, n_ - block + 1, nb)
        s2 = np.concatenate([r[i:i + block] for i in starts])[:n_]
        st.append(s2.mean() / s2.std(ddof=1) * np.sqrt(k))
    return np.nanpercentile(st, [100 * alpha / 2, 100 * (1 - alpha / 2)])


o = bt.bootstrap_sharpe_ci(y300, block=20, n_boot=500, seed=3, show=False)
lo_, hi_ = old_bootstrap(y300.to_numpy(), 252, 500, 20, 0.05, 3)
check("block=20 keeps the v2.12.5 draws: same interval to the last digit, method 'moving', rule 'user'",
      o["ci_low"] == lo_ and o["ci_high"] == hi_ and o["method"] == "moving" and o["block_rule"] == "user", (o, lo_, hi_))
pf = bt.performance(y300)
check("hac_se is performance's Sharpe_SE_HAC; the HAC interval is sharpe -+ 1.959964 SE",
      rel(o["hac_se"], pf["Sharpe_SE_HAC"]) < 1e-12 and abs(o["hac_ci_low"] - (o["sharpe"] - 1.959963985 * o["hac_se"])) < 1e-8
      and abs(o["hac_ci_high"] - (o["sharpe"] + 1.959963985 * o["hac_se"])) < 1e-8, o)
ar5 = np.zeros(800)
e5 = g.normal(size=800)
for t_ in range(1, 800):
    ar5[t_] = 0.6 * ar5[t_ - 1] + e5[t_]
o5 = bt.bootstrap_sharpe_ci(pd.Series(0.01 * ar5), n_boot=200, show=False)
check("strong dependence (AR 0.6): the notice that both intervals undercover",
      any("both intervals cover less" in w_["message"] for w_ in o5["warnings"]), o5["warnings"])
check("i.i.d. returns: no notice", bt.bootstrap_sharpe_ci(y300, n_boot=200, show=False)["warnings"] == [])
ob40 = bt.bootstrap_sharpe_ci(y300.iloc[:40], n_boot=200, show=False)
check("bootstrap_sharpe_ci with 40 returns: the interval's own notice (coverages), not the t's rejections",
      len(ob40["warnings"]) == 1 and "both intervals are imprecise" in ob40["warnings"][0]["message"]
      and "rejections" not in ob40["warnings"][0]["message"], ob40["warnings"])
check("bootstrap_sharpe_ci: a one-column DataFrame accepted, two columns refused, alpha as numpy float32 accepted",
      np.isfinite(bt.bootstrap_sharpe_ci(y300.to_frame(), n_boot=200, show=False)["ci_low"])
      and raises(bt.bootstrap_sharpe_ci, pd.DataFrame({"a": y300, "b": y300}), show=False)
      and np.isfinite(bt.bootstrap_sharpe_ci(y300, n_boot=200, alpha=np.float32(0.1), show=False)["ci_low"]))
# E2: with sigma2 <= 0 (MA(1) of -0.97) the block follows np::b.star, |G/sigma2|^(2/3) n^(1/3), not 1
e6_ = np.random.default_rng(1).normal(size=251)
x6_ = 0.01 * (e6_[1:] - 0.97 * e6_[:-1])
b6 = bt._politis_white_block(x6_)
check(f"MA(1) -0.97, sigma2 <= 0: the block is {b6:.2f} (np::b.star's formula), not 1, and at most the cap 48",
      5 < b6 <= 48, b6)
starts_new = []
g2 = np.random.default_rng(5)
for _ in range(300):
    ix = bt._stationary_indices(400, 4.0, g2)
    starts_new.append(np.mean(ix[1:] != (ix[:-1] + 1) % 400))
f_new = float(np.mean(starts_new))
check(f"stationary bootstrap, mean block 4: a new block starts in {f_new:.4f} of the steps, within 0.005 of 1/4",
      abs(f_new - 0.25) < 0.005 and len(ix) == 400 and ix.min() >= 0 and ix.max() < 400)
_, out = quiet(bt.bootstrap_sharpe_ci, pd.Series(0.01 * ar5), n_boot=200)
check("bootstrap_sharpe_ci show: the delta-method interval first (quote this one), the bootstrap for comparison, "
      "the notice with its action",
      out.find("delta-method 95% interval under serial dependence (quote this one)")
      < out.find("bootstrap 95% interval, for comparison (stationary blocks, mean length") and "NOTICE: lag-1 autocorrelation"
      in out and "action: quote the delta-method interval" in out, out)

# ============================================================ review r3 of v2.12.6 (corrected in v2.12.7)
# S3-4: more than 5 infinite values: the count is all of them, the positions the first five, plain numbers
inf13 = np.r_[y[:100]].copy()
inf13[[3, 7, 11, 20, 30, 40, 50, 60, 61, 62, 70, 80, 90]] = np.inf
m13 = _msg(bt.performance, inf13)
check("13 infinite values (an array): the message counts 13 and lists [3, 7, 11, 20, 30] (no np.int64 repr)",
      "13 infinite value(s)" in m13 and "[3, 7, 11, 20, 30]" in m13 and "np." not in m13, m13)
# S3-2: performance and bootstrap_sharpe_ci at 1e-200 and 1e200 give the numbers they give at 1 (no exception)
yy = y[:300]
p1 = bt.performance(pd.Series(yy))
b1 = bt.bootstrap_sharpe_ci(pd.Series(yy), n_boot=300, seed=4, show=False)
for f_ in (1e-200, 1e200):
    try:
        pf = bt.performance(pd.Series(yy * f_))
        bf = bt.bootstrap_sharpe_ci(pd.Series(yy * f_), n_boot=300, seed=4, show=False)
        okf = all(rel(pf[c_], p1[c_]) < 1e-12 for c_ in ("Sharpe", "Sharpe_t_HAC", "Sharpe_SE_HAC")) \
            and all(rel(bf[c_], b1[c_]) < 1e-12 for c_ in ("sharpe", "hac_ci_low", "hac_ci_high", "ci_low", "ci_high")) \
            and [w_["message"] for w_ in pf.attrs["warnings"]] == [w_["message"] for w_ in p1.attrs["warnings"]]
        infof = (pf[["Sharpe", "Sharpe_t_HAC"]].tolist(), bf["sharpe"])
    except Exception as e_:  # noqa: BLE001
        okf, infof = False, repr(e_)
    check(f"returns times {f_:g}: Sharpe, t, SE and both intervals as at scale 1 (they raised ZeroDivisionError below "
          "1e-160 and gave a Sharpe of 0 above 1e160 in v2.12.6)", okf, infof)
check("_pow2_scale is a power of two at or above max|r| (exact division)",
      all(np.frexp(bt._pow2_scale(v_))[0] == 0.5 and bt._pow2_scale(v_) >= np.max(np.abs(v_))
          for v_ in (yy, yy * 1e-200, yy * 1e200, np.r_[0.5, -0.25])), [bt._pow2_scale(v_) for v_ in (yy, np.r_[0.5])])
# _lrv_prewhitened returns NaN, not inf, when the long-run variance overflows (scale above 1e154)
lbig, _ = _lrv_prewhitened(y * 1e160)
check("_lrv_prewhitened at 1e160: NaN (it returned inf in v2.12.6)", np.isnan(lbig), lbig)
# S3-4: notices are cumulative in performance: MA(1) -0.9 with 60 returns gives the negative-lag notice AND the short one
em = np.random.default_rng(91).normal(size=61)
ma9 = 0.01 * (em[1:] - 0.9 * em[:-1])
wm = [w_["message"] for w_ in bt.performance(pd.Series(ma9)).attrs["warnings"]]
check("performance, MA(1) -0.9, 60 returns: the negative-autocorrelation notice, then the short-sample one",
      len(wm) == 2 and "negative lag-1" in wm[0] and "fewer than 100" in wm[1], wm)
# S3-1: the negative-autocorrelation notice no longer calls every negative lag-1 conservative
check("the negative-autocorrelation notice limits 'conservative' to mean reversion at lag 1 and gives the AR(2) numbers",
      "with dependence at longer lags it is not" in wm[0] and "AR(2)" in wm[0]
      and "7% to 11% rejections at 5%" in wm[0], wm[0])   # review r2 of v2.12.7, S3-8 (live mutant bt_7_10 in r3)
# S3-4: the printed line of the bootstrap says "with positive autocorrelation"
_, outb = quiet(bt.bootstrap_sharpe_ci, pd.Series(yy), n_boot=200)
check("bootstrap_sharpe_ci prints that the bootstrap covered less 'with positive autocorrelation'",
      "with positive autocorrelation it covered less in simulations" in outb, outb)
# S3-4: the threshold -1.96/sqrt(n) at +-0.001 (a mutant -2/sqrt(n) differs only within 0.002)
for target, want in ((-1.96 / 20 - 0.001, True), (-1.96 / 20 + 0.001, False)):
    v_ = ma_tuned(target)
    got = any("negative lag-1" in w_["message"] for w_ in bt.performance(pd.Series(v_)).attrs["warnings"])
    check(f"lag-1 {lag1_(v_):.5f} with 400 returns (limit -0.098): negative-autocorrelation notice {got} (expected {want})",
          got == want and abs(lag1_(v_) - target) < 2e-4)

# ============================================================ review r1 of v2.12.7
check("_pow2_scale at max|r| = 2^1023 (beyond, 2^1024 is inf): a finite power of two, 2^1023",
      bt._pow2_scale(np.r_[np.ldexp(1.0, 1023), 1.0]) == np.ldexp(1.0, 1023)
      and np.isfinite(bt._pow2_scale(np.r_[1.7e308, -1.0])))
pb = bt.performance(pd.Series(yy * 1e200))
check("ann_volatility at 1e200 is 1e200 times its value at 1 (it was inf without the rescaling; mutant vol_sem_escala)",
      rel(pb["ann_volatility"], p1["ann_volatility"] * 1e200) < 1e-12, (pb["ann_volatility"], p1["ann_volatility"]))

# ---------------------------------------------------------------------------------------------------------------
import math  # noqa: E402  (v2.12.10)
# v2.12.10 (VALIDATION.md levels D/C -> A): returns, signals, buy and hold and compare against values written
# here by hand (closed forms), not from the module's code. Tolerance 1e-12 relative (closed-form rule).
# ---------------------------------------------------------------------------------------------------------------
_p = pd.Series([100.0, 110.0, 99.0, 99.0, 108.9], index=pd.date_range("2024-01-01", periods=5, freq="D"))
_sr = bt.simple_returns(_p)
check("v2.12.10: simple_returns of 100, 110, 99, 99, 108.9 are 0.1, -0.1, 0, 0.1, the first date dropped",
      list(_sr.index) == list(_p.index[1:]) and len(_sr) == 4
      and np.allclose(_sr.to_numpy(), [0.1, -0.1, 0.0, 0.1], rtol=1e-12, atol=0)
      and _sr.iloc[2] == 0.0, _sr.tolist())
_lr = bt.log_returns(_p)
check("v2.12.10: log_returns are ln(1.1), ln(0.9), 0, ln(1.1), the first date dropped",
      list(_lr.index) == list(_p.index[1:]) and len(_lr) == 4
      and np.allclose(_lr.to_numpy(), [math.log(1.1), math.log(0.9), 0.0, math.log(1.1)], rtol=1e-12, atol=1e-15),
      _lr.tolist())
_pf = pd.DataFrame({"a": [10.0, 20.0, 10.0], "b": [4.0, 5.0, 6.0]})
_srf, _lrf = bt.simple_returns(_pf), bt.log_returns(_pf)
check("v2.12.10: simple_returns and log_returns of a DataFrame work column by column (1, -0.5; 0.25, 0.2)",
      _srf.shape == (2, 2) and _lrf.shape == (2, 2) and np.allclose(_srf.to_numpy(), [[1.0, 0.25], [-0.5, 0.2]], rtol=1e-12, atol=0)
      and np.allclose(_lrf.to_numpy(), [[math.log(2), math.log(1.25)], [math.log(0.5), math.log(1.2)]],
                      rtol=1e-12, atol=0) and list(_srf.columns) == ["a", "b"], (_srf.to_numpy(), _lrf.to_numpy()))
_r = pd.Series([0.01, -0.02, 0.03])
_bh = bt.buy_and_hold(_r)
_bh.iloc[0] = 99.0
check("v2.12.10: buy_and_hold returns the returns themselves, as a copy (changing it leaves the input unchanged)",
      _r.tolist() == [0.01, -0.02, 0.03] and bt.buy_and_hold(_r).tolist() == [0.01, -0.02, 0.03], _r.tolist())
_fc = pd.Series([0.2, -0.2, 0.1, -0.1, 0.0, 0.10000001, -0.10000001], index=list("abcdefg"))
_pos = bt.forecast_position(_fc, threshold=0.1)
_posl = bt.forecast_position(_fc, threshold=0.1, long_only=True)
_pos0 = bt.forecast_position(_fc)
check("v2.12.10: forecast_position is +1 above the threshold, -1 below minus the threshold, 0 at or inside it "
      "(a forecast equal to +-0.1 gives 0); long_only turns -1 into 0; the index is kept",
      _pos.tolist() == [1.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0] and _posl.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
      and list(_pos.index) == list("abcdefg") and _pos0.tolist() == [1.0, -1.0, 1.0, -1.0, 0.0, 1.0, -1.0],
      (_pos.tolist(), _posl.tolist(), _pos0.tolist()))
# compare: two streams; Sharpe = mean / sd(ddof 1) * sqrt(252), total return = prod(1 + r) - 1, written here
_g = np.random.default_rng(21210)
_ra = pd.Series(_g.normal(0.0005, 0.01, 300), index=pd.bdate_range("2020-01-01", periods=300))
_rb = pd.Series(_g.normal(0.0002, 0.02, 300), index=_ra.index)
_cmp = bt.compare({"A": _ra, "B": _rb}, freq="D")
_ok = list(_cmp.columns) == ["A", "B"]
for _k, _s in (("A", _ra), ("B", _rb)):
    _v = _s.to_numpy()
    _sh = _v.mean() / math.sqrt(((_v - _v.mean()) ** 2).sum() / (len(_v) - 1)) * math.sqrt(252)
    _tr = float(np.prod(1 + _v) - 1)
    _ok = _ok and abs(_cmp.loc["Sharpe", _k] / _sh - 1) < 1e-12 and abs(_cmp.loc["total_return", _k] / _tr - 1) < 1e-12 \
        and _cmp.loc["observations", _k] == 300 and _cmp[_k].equals(bt.performance(_s, "D"))
check("v2.12.10: compare puts each stream's performance in its column; Sharpe (mean/sd ddof 1 x sqrt 252) and "
      "total return (prod(1 + r) - 1) equal the closed forms", _ok, _cmp.loc[["Sharpe", "total_return"]])
_rm = pd.Series(_g.normal(0.01, 0.04, 60), index=pd.date_range("2015-01-31", periods=60, freq="ME"))
_cm = bt.compare({"M": _rm}, freq="M")
_vm = _rm.to_numpy()
check("v2.12.10 (review r1 S3-3): compare passes freq on: a monthly stream's Sharpe is mean/sd x sqrt(12), not sqrt(252)",
      abs(_cm.loc["Sharpe", "M"] / (_vm.mean() / _vm.std(ddof=1) * math.sqrt(12)) - 1) < 1e-12, _cm.loc["Sharpe", "M"])
_fn = bt.forecast_position(pd.Series([0.2, np.nan, -0.2]), threshold=0.1)
check("v2.12.10 (review r1 S3-3): forecast_position gives 0 (flat) for a missing forecast", _fn.tolist() == [1.0, 0.0, -1.0],
      _fn.tolist())
_rc = pd.Series(np.r_[np.full(5, 0.01), [0.02]], index=pd.bdate_range("2021-01-01", periods=6))
_cw = bt.compare({"curto": _rc, "A": _ra})
_wc = _cw.attrs.get("warnings", [])
check("v2.12.10: compare gathers each stream's findings with the stream's name in front, and none for a stream "
      "without findings", len(_wc) >= 1 and all(w["message"].startswith("curto: ") for w in _wc)
      and len(_wc) == len(bt.performance(_rc).attrs.get("warnings", [])), [w["message"][:60] for w in _wc])

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
