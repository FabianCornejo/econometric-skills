"""Tests of causal.py from v2.12.10 on (T4: tests by module; older causal tests are in test_causal_text_survival.py,
test_v2125.py and the version files).

causal.select_bandwidth with rdrobust installed: the MSE-optimal bandwidth h (mserd) against R's
rdrobust::rdbwselect, run once on the data of tests/data/rd_v21210.csv (tools/r_reference/rd_v21210_reference.R;
R 4.6.2, rdrobust 4.1.3; output in tools/r_reference/output/rd_v21210_reference.json). rdrobust is GPL-2: only its
numbers are stored. Tolerance 1e-6 relative (other software at full precision; 3e-13 measured). Without rdrobust the
comparison is skipped and the Imbens-Kalyanaraman fallback is checked by its label (test_v2501.py).

Run from the repository root:  python3 tests/test_causal.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import causal as ca  # noqa: E402

results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def same(mine, theirs, tol):
    """Relative difference against R's value (the helper tools/validation_diffs.py measures)."""
    return abs(float(mine) - float(theirs)) <= tol * abs(float(theirs))


REF = json.loads((ROOT / "tools/r_reference/output/rd_v21210_reference.json").read_text(encoding="utf-8"))
DAT = pd.read_csv(ROOT / "tests/data/rd_v21210.csv")
HAS_RD = importlib.util.find_spec("rdrobust") is not None
if not HAS_RD:
    print("SKIP select_bandwidth against R: rdrobust is not installed (optional extra 'rd')")
else:
    for s_, cut in (("R1", 0.0), ("R2", 0.5)):
        d = DAT[DAT.set == s_]
        h, how = ca.select_bandwidth(d.y.to_numpy(), d.x.to_numpy(), cutoff=cut)
        check(f"{s_}: select_bandwidth h (mserd) equals R's rdrobust::rdbwselect (n {REF[s_]['n']}"
              f"{', missing y dropped' if s_ == 'R2' else ''})",
              how == "rdrobust mserd" and same(h, REF[s_]["h"], 1e-6) and REF[s_]["cutoff"] == cut,
              (h, REF[s_]["h"], how))
    d = DAT[DAT.set == "R1"]
    h0, _ = ca.select_bandwidth(d.y.to_numpy(), d.x.to_numpy(), cutoff=0.0)
    h1, _ = ca.select_bandwidth(d.y.to_numpy() * 1000 + 7, d.x.to_numpy(), cutoff=0.0)
    h2, _ = ca.select_bandwidth(d.y.to_numpy(), d.x.to_numpy() * 10 + 3, cutoff=3.0)
    check("select_bandwidth: h does not change with the units of y and moves with x's units (x10 and shifted, "
          "cutoff shifted with it: h x 10)", abs(h1 / h0 - 1) < 1e-8 and abs(h2 / (10 * h0) - 1) < 1e-8, (h0, h1, h2))

if HAS_RD:
    d = DAT[DAT.set == "R1"].reset_index(drop=True)
    hy, how_y = ca.select_bandwidth(np.where(np.arange(len(d)) == 5, np.inf, d.y), d.x.to_numpy(), cutoff=0.0)
    xn = d.x.to_numpy().copy()
    xn[5] = np.nan
    hx, how_x = ca.select_bandwidth(d.y.to_numpy(), xn, cutoff=0.0)
    hd, _ = ca.select_bandwidth(d.y.drop(index=5).to_numpy(), d.x.drop(index=5).to_numpy(), cutoff=0.0)
    check("select_bandwidth (review r1 S3-4): a y = inf or an x = NaN drops that pair (rdrobust still used, the h of "
          "the data without it)", how_y == how_x == "rdrobust mserd" and hy == hd and hx == hd, (hy, hx, hd, how_y, how_x))

if HAS_RD:
    d = DAT[DAT.set == "R1"].reset_index(drop=True)
    xi = d.x.to_numpy().copy()
    xi[5] = np.inf
    hxi, how_xi = ca.select_bandwidth(d.y.to_numpy(), xi, cutoff=0.0)
    hd, _ = ca.select_bandwidth(d.y.drop(index=5).to_numpy(), d.x.drop(index=5).to_numpy(), cutoff=0.0)
    check("select_bandwidth (mutants after review r1): an x = inf drops that pair (rdrobust itself drops only NaN)",
          how_xi == "rdrobust mserd" and hxi == hd, (hxi, hd, how_xi))

# ============================================================================================================
# v2.12.21 (CAU-07): did_single_treated reads the robust Ljung-Box on the AR(1) residuals
# Replication: the closed form written here (loops over the two segments), not volatility._robust_q.
# Known parameter: size with a variance that changes at the break and power against an AR(2), in bands measured
# before with this generator and other seeds (development repository, claude/scripts/v21221/t_faixas.log; 3 SE).
# ============================================================================================================
import contextlib  # noqa: E402
import io  # noqa: E402

from scipy import stats as _st  # noqa: E402

import volatility as _vol  # noqa: E402


def _f1(items, start):
    """The first text that starts with `start`, or "" (a check must fail, not fall, when there is none)."""
    return next((m for m in items if m.startswith(start)), "")


def _closed_q(e, T0, lags):
    """Q of the robust statistic by its definition: centred residuals, products inside each segment only."""
    x = [float(v) - sum(map(float, e)) / len(e) for v in e]
    segs = [x[:T0 - 1], x[T0 - 1:]]
    q = 0.0
    for k in range(1, lags + 1):
        num = den = 0.0
        for sg in segs:
            for t in range(k, len(sg)):
                num += sg[t] * sg[t - k]
                den += (sg[t] * sg[t - k]) ** 2
        q += num * num / den
    return q


_e21 = np.random.default_rng(2101).standard_normal(46)
_e21[23:] *= 3.0
_q21, _p21 = ca._sts_robust_q(_e21, 24, 6)
check("v2.12.21 _sts_robust_q = the closed form written in the test (Q to 1e-12; p = chi2.sf(Q, lags - 1))",
      abs(_q21 - _closed_q(_e21, 24, 6)) <= 1e-12 * _q21 and abs(_p21 - _st.chi2.sf(_closed_q(_e21, 24, 6), 5)) <= 1e-12,
      (_q21, _closed_q(_e21, 24, 6), _p21))
_pad = np.r_[_e21[:23], np.full(6, np.nan), _e21[23:]]
check("v2.12.21 _sts_robust_q: no product joins the two segments (= volatility._robust_q with the segments 6 missing "
      "values apart; differs from it on the series joined end to end)",
      abs(_q21 - _vol._robust_q(_pad, 6, pairwise=True)[0]) <= 1e-12 * _q21
      and abs(_q21 - _vol._robust_q(_e21, 6)[0]) > 1e-3, (_q21, _vol._robust_q(_e21, 6)[0]))
check("v2.12.21 _sts_robust_q with one segment holding every residual = Q of volatility._robust_q",
      abs(ca._sts_robust_q(_e21, len(_e21) + 1, 5)[0] - _vol._robust_q(_e21, 5)[0]) <= 1e-12 * _q21)


def _rq_units(c):
    """Q in other units; nan when the function raises (the check then fails instead of stopping the file)."""
    try:
        return ca._sts_robust_q(_e21 * c, 24, 6)[0]
    except (OverflowError, FloatingPointError, ZeroDivisionError):
        return float("nan")


check("v2.12.21 _sts_robust_q does not depend on the units (residuals times 1e-150 and 1e150: same Q to 1e-12)",
      all(abs(_rq_units(c) - _q21) <= 1e-12 * _q21 for c in (1e-150, 1e150)), [_rq_units(c) for c in (1e-150, 1e150)])
_sp = np.zeros(46)
_sp[[3, 9, 15, 28, 34, 40]] = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]        # centred already; no two spikes 1 or 2 apart
check("v2.12.21 _sts_robust_q: a lag whose products are all zero gives (nan, nan); residuals that do not vary too",
      all(np.isnan(v) for v in ca._sts_robust_q(_sp, 24, 2)) and all(np.isnan(v) for v in ca._sts_robust_q(np.ones(46), 24, 2)),
      (ca._sts_robust_q(_sp, 24, 2), ca._sts_robust_q(np.ones(46), 24, 2)))


def _gaps21(seed, N, T, T0, sd_post=1.0, a1=0.0, a2=0.0):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((N, T + 50))
    z[:, 50 + T0:] *= sd_post
    x = np.zeros((N, T + 50))
    for t in range(2, T + 50):
        x[:, t] = a1 * x[:, t - 1] + a2 * x[:, t - 2] + z[:, t]
    return x[:, 50:]


def _rates21(d, T0):
    T = d.shape[1]
    lags = int(min(6, max(2, (T - 2) // 5)))
    X, w, br = ca._sts_design(T, T0)
    e = ca._sts_general(d, X, w, br)[4]
    return (float(np.mean([ca._sts_ljung_box(r, T0, lags)[1] < 0.05 for r in e])),
            float(np.mean([ca._sts_robust_q(r, T0, lags)[1] < 0.05 for r in e])))


_c3 = _rates21(_gaps21(2102, 2000, 48, 24, sd_post=3.0), 24)
check("v2.12.21 size at 5%, SD 3 times larger after the break, 48 periods, nothing beyond AR(1) (2000 gaps): the "
      "robust statistic in [0.027, 0.054] and the classical one in [0.135, 0.184] (bands measured before: 0.040 and "
      "0.160)", 0.027 <= _c3[1] <= 0.054 and 0.135 <= _c3[0] <= 0.184, _c3)
_wn = _rates21(_gaps21(2103, 2000, 24, 12), 12)
check("v2.12.21 size at 5%, white-noise gap of 24 periods (2000 gaps): the robust statistic in [0.030, 0.057] "
      "(measured before: 0.044)", 0.030 <= _wn[1] <= 0.057, _wn)
_a2 = _rates21(_gaps21(2104, 1000, 60, 30, a1=0.5, a2=0.3), 30)
check("v2.12.21 power at 5%, AR(2) (0.5, 0.3) left in a gap of 60 periods (1000 gaps): the robust statistic in "
      "[0.237, 0.323] (measured before: 0.280)", 0.237 <= _a2[1] <= 0.323, _a2)


def _panel21(g):
    T = len(g)
    return pd.DataFrame({"u": ["A"] * T + ["B"] * T, "t": list(range(1, T + 1)) * 2, "y": np.r_[g, np.zeros(T)]})


@contextlib.contextmanager
def _fake_lb(p_rob, p_cl, skew=None):
    """did_single_treated with the two statistics replaced by fixed results (each branch of the rule is reached by
    its definition, not by where a simulated series happens to fall), and optionally the skewness."""
    o_r, o_c, o_s = ca._sts_robust_q, ca._sts_ljung_box, ca.stats.skew
    ca._sts_robust_q = lambda e, T0, lags: (float("nan") if np.isnan(p_rob) else 9.9, p_rob)
    ca._sts_ljung_box = lambda e, T0, lags: (8.8, p_cl)
    if skew is not None:
        ca.stats.skew = lambda a, *args, **kw: skew
    try:
        yield
    finally:
        ca._sts_robust_q, ca._sts_ljung_box, ca.stats.skew = o_r, o_c, o_s


def _run21(g, t0, p_rob, p_cl, alpha=0.05, skew=None, show=False):
    buf = io.StringIO()
    with _fake_lb(p_rob, p_cl, skew), contextlib.redirect_stdout(buf):
        r = ca.did_single_treated(_panel21(g), "u", "t", "y", "A", t0, alpha=alpha, n_sim=399, show=show)
    return r, buf.getvalue()


_SER = "The AR(1) residuals still show serial correlation"
_gn = np.random.default_rng(2105).standard_normal(48)                   # plain gap: no caution
_g79 = np.zeros(24)
_g79[[3, 8, 14, 17, 21]] = [1.0, -1.0, 1.0, -1.0, 1.0]                  # 19 of 24 values are 0: 79%
_g75 = _g79.copy()
_g75[10] = -1.0                                                         # 18 of 24: exactly 75%, not above
r_n = ca.did_single_treated(_panel21(_gn), "u", "t", "y", "A", 25, n_sim=399, show=False)
lb = r_n["ljung_box"]
check("v2.12.21 output: ljung_box keeps q, p and lags (the classical one, = _sts_ljung_box) and gains robust_q, "
      "robust_p, df = lags - 1 and robust_caution (a bool); 'notices' is a list",
      set(lb) == {"q", "p", "lags", "robust_q", "robust_p", "df", "robust_caution"} and lb["df"] == lb["lags"] - 1
      and abs(lb["robust_p"] - _st.chi2.sf(lb["robust_q"], lb["df"])) <= 1e-12 and lb["robust_caution"] is False
      and isinstance(r_n["notices"], list), lb)
r79, _ = _run21(_g79, 13, 0.5, 0.5)
r75, _ = _run21(_g75, 13, 0.5, 0.5, skew=0.0)
check("v2.12.21 caution by repeated value: True with 79% of the gap values equal, False with exactly 75% (and no "
      "skewness)", r79["ljung_box"]["robust_caution"] is True and r75["ljung_box"]["robust_caution"] is False,
      (r79["ljung_box"], r75["ljung_box"]))
_n46 = 46                                                               # residuals of a gap of 48 periods
_sk_lo, _sk_hi = (0.1499 * _n46 ** 0.5) ** 0.5, (0.1501 * _n46 ** 0.5) ** 0.5
r_lo, _ = _run21(_gn, 25, 0.5, 0.5, skew=_sk_lo)
r_hi, _ = _run21(_gn, 25, 0.5, 0.5, skew=_sk_hi)
r_ng, _ = _run21(_gn, 25, 0.5, 0.5, skew=-_sk_hi)
check("v2.12.21 caution by skewness: skewness² / sqrt(n) of 0.1499 gives False, 0.1501 True, and a negative "
      "skewness of the same size True",
      r_lo["ljung_box"]["robust_caution"] is False and r_hi["ljung_box"]["robust_caution"] is True
      and r_ng["ljung_box"]["robust_caution"] is True)
_gx = _gn.copy()
_gx[30] = 25.0
r_x = ca.did_single_treated(_panel21(_gx), "u", "t", "y", "A", 25, n_sim=399, show=False)
check("v2.12.21 caution on real data: one extreme period in a normal gap passes the skewness limit; the plain gap "
      "does not", r_x["ljung_box"]["robust_caution"] is True and r_n["ljung_box"]["robust_caution"] is False)

ra, _ = _run21(_gn, 25, 0.010, 0.30)
check("v2.12.21 rule, no caution, the robust one rejects (the classical one does not): WARNING naming the robust "
      "p, no notice", _f1(ra["warnings"], _SER).startswith(_SER + " (robust Ljung-Box p = 0.010, 6 lags):")
      and ra["notices"] == [], (ra["warnings"], ra["notices"]))
rb, _ = _run21(_g79, 13, 0.010, 0.020)
check("v2.12.21 rule, under caution, the two reject: WARNING that says the caution, its reason and the classical p",
      "(robust Ljung-Box p = 0.010, 4 lags; the robust statistic is under caution, 79% of the gap values are the "
      "same number, and the classical one rejects too, p = 0.020):" in _f1(rb["warnings"], _SER)
      and rb["notices"] == [], (rb["warnings"], rb["notices"]))
rc, _ = _run21(_g79, 13, 0.010, 0.30)
_nc = _f1(rc["notices"], "The robust Ljung-Box")
check("v2.12.21 rule, under caution, only the robust one rejects: no WARNING of serial correlation; one NOTICE with "
      "the two p-values, the reason, the measured rates at level 5% and 'needs confirmation'",
      _f1(rc["warnings"], _SER) == "" and len(rc["notices"]) == 1
      and all(t in _nc for t in ("rejects (p = 0.010, 4 lags) and the classical one does not (p = 0.300)",
                                 "79% of the gap values are the same number", "No warning.", "Measured at level 5%",
                                 "up to 21% of series with 20 to 60 periods and up to 79% with 120 and 240",
                                 "the two statistics together in 0.4% to 8.3%", "it rejected 2.0% to 9.5%",
                                 "This rejection needs confirmation"))
      and "they were not measured" not in _nc, (rc["warnings"], rc["notices"]))
rc_s, _ = _run21(_gn, 25, 0.010, 0.30, skew=_sk_hi)
check("v2.12.21 rule, under caution by skewness only: the same NOTICE, with the skewness as the reason",
      _f1(rc_s["warnings"], _SER) == "" and "very skewed residuals for this n (skewness² / √n = 0.15 > 0.15)"
      in _f1(rc_s["notices"], "The robust Ljung-Box"), rc_s["notices"])
rd, _ = _run21(_gn, 25, 0.30, 0.010)
_nd = _f1(rd["notices"], "The classical Ljung-Box")
check("v2.12.21 rule, no caution, only the classical one rejects: no WARNING; one NOTICE with the two p-values, the "
      "measured rates at level 5%, what to look at and the measured power; nothing about a caution",
      _f1(rd["warnings"], _SER) == "" and len(rd["notices"]) == 1
      and all(t in _nd for t in ("rejects (p = 0.010, 6 lags) and the robust one does not (p = 0.300)", "No warning:",
                                 "Measured at level 5%", "up to 26% of gaps whose variance changes", "up to 23%",
                                 "where the robust one rejected 2.7% to 7.5%",
                                 "Compare the spread of the gap before and after the treatment date",
                                 "in 12% to 13% of series with 20 and 24 periods and in 15% to 28% with 36 to 60"))
      and "under caution" not in _nd and "they were not measured" not in _nd, rd["notices"])
re_, _ = _run21(_g79, 13, 0.30, 0.010)
_ne = _f1(re_["notices"], "The classical Ljung-Box")
check("v2.12.21 rule, under caution, only the classical one rejects: the same NOTICE plus the sentence that the "
      "robust one is under caution, with the reason and the measured rate of the classical one",
      _f1(re_["warnings"], _SER) == "" and len(re_["notices"]) == 1
      and "The robust statistic is under caution here (79% of the gap values are the same number), so its not "
          "rejecting settles less" in _ne and "the classical one rejected 2.0% to 8.9% (20 to 240 periods)" in _ne,
      re_["notices"])
rf, _ = _run21(_gn, 25, 0.30, 0.30)
rf2, _ = _run21(_g79, 13, 0.30, 0.30)
check("v2.12.21 rule, neither rejects (with and without caution): no WARNING of serial correlation, no notice",
      _f1(rf["warnings"], _SER) == "" and rf["notices"] == [] and _f1(rf2["warnings"], _SER) == ""
      and rf2["notices"] == [])
rg, out_g = _run21(_g79, 13, float("nan"), 0.010, show=True)
rg2, _ = _run21(_gn, 25, float("nan"), 0.30)
check("v2.12.21 rule, the robust one cannot be computed: the classical one decides (also under the limits of the "
      "caution), the WARNING says so, and the printed line says 'not computed' instead of 'p = nan'",
      "(classical Ljung-Box, the robust one could not be computed p = 0.010, 4 lags):" in _f1(rg["warnings"], _SER)
      and rg["notices"] == [] and _f1(rg2["warnings"], _SER) == "" and rg2["notices"] == []
      and "robust Ljung-Box not computed" in out_g and "p = nan" not in out_g, (rg["warnings"], out_g[-600:]))
rh5, _ = _run21(_gn, 25, 0.070, 0.30, alpha=0.05)
rh10, _ = _run21(_gn, 25, 0.070, 0.30, alpha=0.10)
rh10c, _ = _run21(_gn, 25, 0.30, 0.070, alpha=0.10)
rh5c, _ = _run21(_gn, 25, 0.30, 0.070, alpha=0.05)
rh10k, _ = _run21(_g79, 13, 0.070, 0.30, alpha=0.10)
check("v2.12.21 rule at the caller's alpha: p = 0.07 warns at alpha 0.10 and not at 0.05 (each statistic); at 0.10 "
      "the two notices say that the rates were measured at 5% and not at 0.1",
      _f1(rh5["warnings"], _SER) == "" and _f1(rh10["warnings"], _SER) != "" and rh5c["notices"] == []
      and " These rates were measured at level 5%; at alpha = 0.1 they were not measured."
      in _f1(rh10c["notices"], "The classical Ljung-Box")
      and " These rates were measured at level 5%; at alpha = 0.1 they were not measured."
      in _f1(rh10k["notices"], "The robust Ljung-Box"), (rh10c["notices"], rh10k["notices"]))
_, out_d = _run21(_gn, 25, 0.30, 0.010, show=True)
_, out_c = _run21(_g79, 13, 0.010, 0.30, show=True)
check("v2.12.21 printed: one line with the two p-values ('under caution' only when it holds), the notice under "
      "'NOTICE:' and never under 'WARNING:'",
      "  AR(1) residuals, 6 lags: robust Ljung-Box p = 0.300; classical Ljung-Box p = 0.010 (it assumes one variance)"
      in out_d and "  NOTICE: The classical Ljung-Box" in out_d and "WARNING: The classical" not in out_d
      and "robust Ljung-Box p = 0.010 (under caution); classical Ljung-Box p = 0.300" in out_c
      and "  NOTICE: The robust Ljung-Box" in out_c and "WARNING: The robust" not in out_c, out_d[-900:])
_g3 = np.random.default_rng(2106).standard_normal(48)
_g3[24:] *= 3.0
r1 = ca.did_single_treated(_panel21(_g3), "u", "t", "y", "A", 25, n_sim=399, show=False)
r1s = [ca.did_single_treated(_panel21(_g3 * c), "u", "t", "y", "A", 25, n_sim=399, show=False) for c in (1e-6, 1e6)]
check("v2.12.21 units: the gap times 1e-6 and 1e6 gives the same two p-values (1e-9), the same caution and the same "
      "number of warnings and notices",
      all(abs(r["ljung_box"]["robust_p"] - r1["ljung_box"]["robust_p"]) <= 1e-9
          and abs(r["ljung_box"]["p"] - r1["ljung_box"]["p"]) <= 1e-9
          and r["ljung_box"]["robust_caution"] == r1["ljung_box"]["robust_caution"]
          and len(r["warnings"]) == len(r1["warnings"]) and len(r["notices"]) == len(r1["notices"]) for r in r1s),
      [(r["ljung_box"], len(r["warnings"])) for r in r1s])
_e2e = [ca.did_single_treated(_panel21(g), "u", "t", "y", "A", 25, n_sim=199, show=False)
        for g in _gaps21(2107, 400, 48, 24, sd_post=3.0)]
_e2e_w = float(np.mean([_f1(r["warnings"], _SER) != "" for r in _e2e]))
_e2e_n = float(np.mean([_f1(r["notices"], "The classical Ljung-Box") != "" for r in _e2e]))
_e2e_c = float(np.mean([r["ljung_box"]["p"] < 0.05 for r in _e2e]))
check("v2.12.21 the function itself on 400 gaps with the SD 3 times larger after the break and nothing beyond "
      "AR(1): the WARNING in at most 8% of them (it follows the robust statistic, measured 4%), where the classical "
      "p rejects in more than 10% (measured 16%) and the classical-only NOTICE comes in more than 7%",
      _e2e_w <= 0.08 and _e2e_c > 0.10 and _e2e_n > 0.07, (_e2e_w, _e2e_c, _e2e_n))
_one = _panel21(_gn).assign(g=lambda x: np.where(x.u == "A", 25, 0))
buf = io.StringIO()
with _fake_lb(0.30, 0.010), contextlib.redirect_stdout(buf):
    fa21 = ca.did_falsification(_one, "u", "t", "y", "g", show=True)
with _fake_lb(0.010, 0.30):
    fa21w = ca.did_falsification(_one, "u", "t", "y", "g", show=False)
check("v2.12.21 did_falsification (gap-series branch) passes the notice on in 'notices' and prints it under "
      "'NOTICE:'; a WARNING of serial correlation stays in 'warnings', with no notice",
      len(fa21["notices"]) == 1 and fa21["notices"][0].startswith("The classical Ljung-Box")
      and _f1(fa21["warnings"], _SER) == "" and "  NOTICE: The classical Ljung-Box" in buf.getvalue()
      and _f1(fa21w["warnings"], _SER) != "" and fa21w["notices"] == [], (fa21["notices"], fa21w["warnings"]))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if sum(results) == len(results) else 1)
