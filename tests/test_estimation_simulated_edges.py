"""
estimation.py: estimation by simulation (v2.12.0), the edges that the first review found untested or wrong:
serially correlated scores and contributions (the wide-band check), simulated sets of different sizes, what
indirect_inference accepts as the covariance of the statistics, starting values that disagree, and both sides of
every cut-off of emm and indirect_inference.

References, none of them the implementation:
  - closed forms written here: the variance of a mean with AR(1) errors, sigma^2 / (1 - phi)^2 (1/n + 1/N); the
    variance of a mean matched by the plain average of H simulated means of sizes n_h, sigma^2 (1/n + sum 1/n_h / H^2);
    the quasi-t-ratio of Gallant and Tauchen from the HAC variance and the Jacobian; the HAC double sum;
  - designs measured by the reviewers (claude/revisao-v2.12.0-r1-A.md and -r1-B.md in the development repository);
    the seeds found by search are copied from the output of the search scripts.

Run from the repository root:  python3 tests/test_estimation_simulated_edges.py
Needs: numpy, pandas, scipy.
"""
import contextlib
import io
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import numpy as np
from scipy import signal, stats

import _console  # noqa: E402,F401  (Windows-safe console output)
import estimation as est
from reporting import _finding

ok = []
LOG2PI = np.log(2 * np.pi)


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **kw)


def raises(f, *a, text=None, **kw):
    try:
        quiet(f, *a, **kw)
    except ValueError as e:
        return text is None or text in str(e)
    return False


def has(fit, text, level=None):
    return any(text in w["message"] and (level is None or w["level"] == level) for w in fit["warnings"])


def sim_ar1(r, eps):
    rho, sig = r
    y0 = sig * eps[0] / np.sqrt(1 - rho ** 2)
    yy, _ = signal.lfilter([sig], [1.0, -rho], eps[1:], zi=np.array([rho * y0]))
    return np.concatenate([[y0], yy])


def ll_ar2(th, y):
    u = y[2:] - th[0] * y[1:-1] - th[1] * y[:-2]
    return -0.5 * LOG2PI - np.log(th[2]) - 0.5 * u ** 2 / th[2] ** 2


def ols_ar2(y):
    X = np.column_stack([y[1:-1], y[:-2]])
    b = np.linalg.lstsq(X, y[2:], rcond=None)[0]
    return np.array([b[0], b[1], np.sqrt(np.mean((y[2:] - X @ b) ** 2))])


def ll_ar1(th, y):
    u = y[1:] - th[0] * y[:-1]
    return -0.5 * LOG2PI - np.log(th[1]) - 0.5 * u ** 2 / th[1] ** 2


def ols_ar1(y):
    b = y[:-1] @ y[1:] / (y[:-1] @ y[:-1])
    return np.array([b, np.sqrt(np.mean((y[1:] - b * y[:-1]) ** 2))])


def ll_norm(th, y):                                    # N(a, v), independent: the auxiliary model of a mean
    return -0.5 * LOG2PI - 0.5 * np.log(th[1]) - 0.5 * (y - th[0]) ** 2 / th[1]


def ar1_noise(phi, e, burn=200):
    return signal.lfilter([1.0], [1.0, -phi], e)[burn:]


B_AR = [(-0.999, 0.999), (1e-6, None)]

# =========================================================================================================
# 1. emm: serially correlated scores. y_t = mu + s u_t, u an AR(1) with coefficient phi and unit innovations;
#    the auxiliary model is N(a, v) with independent observations, so its score for a is autocorrelated like u.
#    Closed form: Var(mu-hat) = s^2 / (1 - phi)^2 (1/n + 1/N).
# =========================================================================================================
PHI, n_a, N_a = 0.6, 1000, 10000
rng = np.random.default_rng(601)
u_d, u_s = ar1_noise(PHI, rng.standard_normal(n_a + 200)), ar1_noise(PHI, rng.standard_normal(N_a + 200))
y_a = 1.0 + 2.0 * u_d
sim_loc = lambda r, u: r[0] + r[1] * u                                             # noqa: E731
th_a = [y_a.mean(), y_a.var()]
se_ref = 2.0 / (1 - PHI) * np.sqrt(1 / n_a + 1 / N_a)
kw_a = dict(theta=th_a, names=["mu", "s"], aux_names=["a", "v"], bounds=[(None, None), (1e-6, None)], starts=[])
fa0 = quiet(est.emm, sim_loc, u_s, y_a, ll_norm, [0.5, 1.5], **kw_a)
fa00 = quiet(est.emm, sim_loc, u_s, y_a, ll_norm, [0.5, 1.5], hac_lags=0, **kw_a)
faA = quiet(est.emm, sim_loc, u_s, y_a, ll_norm, [0.5, 1.5], hac_lags="auto", **kw_a)
check("emm, scores autocorrelated (phi = 0.6, n = 1000): the warning with the outer product, with hac_lags=0 (the "
      "same weight) and with hac_lags='auto' (2 lags), which corrects little: its SE of mu is under 0.80 of the "
      "closed form and the outer product's under 0.60",
      has(fa0, "serially correlated", "warning") and has(fa00, "serially correlated", "warning")
      and has(faA, "serially correlated", "warning") and faA["used"]["hac_lags"] == 2
      and has(faA, "times the Parzen variance with 2 lags") and has(fa0, "times the outer product")
      and faA["table"]["se"].iloc[0] / se_ref < 0.80 and fa0["table"]["se"].iloc[0] / se_ref < 0.60
      and fa00["table"]["se"].iloc[0] == fa0["table"]["se"].iloc[0],
      (fa0["table"]["se"].iloc[0] / se_ref, faA["table"]["se"].iloc[0] / se_ref, [w["message"] for w in faA["warnings"]]))


def follow(fit, **kw):
    """Do what the warning says (pass the hac_lags it names) until it stops; (fit, list of lags tried)."""
    tried = []
    while has(fit, "serially correlated") and len(tried) < 5:
        act = next(w["action"] for w in fit["warnings"] if "serially correlated" in w["message"])
        tried.append(int(re.search(r"hac_lags=(\d+)", act).group(1)))
        fit = quiet(est.emm, sim_loc, u_s, y_a, ll_norm, [0.5, 1.5], hac_lags=tried[-1], **kw)
    return fit, tried


faF, tried_a = follow(faA, **kw_a)
check("emm: following the action of the warning (the lags it names, again until it stops) ends in at most 3 calls "
      "with an SE of mu within 25% of the closed form, and the first number is the wide band 4 [n^(1/5)] - 1 = 11",
      1 <= len(tried_a) <= 3 and tried_a[0] == 11 and not has(faF, "serially correlated")
      and abs(faF["table"]["se"].iloc[0] / se_ref - 1) < 0.25, (tried_a, faF["table"]["se"].iloc[0] / se_ref))
rng = np.random.default_rng(602)
u0_d, u0_s = rng.standard_normal(n_a), rng.standard_normal(N_a)
y_0 = 1.0 + 2.0 * u0_d
kw_0 = dict(kw_a, theta=[y_0.mean(), y_0.var()])
fc0 = quiet(est.emm, sim_loc, u0_s, y_0, ll_norm, [0.5, 1.5], **kw_0)
fcA = quiet(est.emm, sim_loc, u0_s, y_0, ll_norm, [0.5, 1.5], hac_lags="auto", **kw_0)
check("emm, the same design without autocorrelation: no warning with the outer product nor with 'auto' (only the "
      "notice that m = k), and the SE of mu within 10% of s sqrt(1/n + 1/N)",
      not any(w["level"] == "warning" for w in fc0["warnings"] + fcA["warnings"]) and not has(fc0, "serially")
      and not has(fcA, "serially")
      and abs(fc0["table"]["se"].iloc[0] / (2.0 * np.sqrt(1 / n_a + 1 / N_a)) - 1) < 0.10,
      (fc0["warnings"], fcA["warnings"], fc0["table"]["se"].iloc[0]))

# the check itself, both sides of each of its two cuts, and its ratio against the double sum written here
parzen = lambda x: 1 - 6 * x ** 2 + 6 * x ** 3 if x <= 0.5 else 2 * (1 - x) ** 3   # noqa: E731


def lrv_ref(x, L, center):
    v = x - x.mean() if center else x
    return sum(parzen(abs(t - s) / (L + 1.0)) * v[t] * v[s] for t in range(len(v)) for s in range(len(v))
               if abs(t - s) <= L) / len(v)


x300 = ar1_noise(0.5, np.random.default_rng(603).standard_normal(500))[:300, None]
b_flag, b_col, b_ratio, b_L = est._hac_band(x300, None, "parzen", True)
b2 = est._hac_band(x300, 2, "bartlett", True)
bart2 = sum((1 - abs(t - s) / 3.0) * (x300[t, 0] - x300.mean()) * (x300[s, 0] - x300.mean())
            for t in range(300) for s in range(300) if abs(t - s) <= 2) / 300
check("_hac_band: the band is max(4 [n^(1/5)], 2 (lags + 1)) - 1 lags (11 for n = 300; 2 (lags + 1) - 1 = 39 once "
      "lags = 19), and the ratio is the Parzen double sum over the variance used (plain, or Bartlett with 2 lags), "
      "written here (rel <= 1e-10)",
      b_L == 11 and est._hac_band(x300, 19, "parzen", True)[3] == 39
      and abs(b_ratio / (lrv_ref(x300[:, 0], 11, True) / x300.var()) - 1) < 1e-10
      and abs(b2[2] / (lrv_ref(x300[:, 0], 11, True) / bart2) - 1) < 1e-10, (b_L, b_ratio, b2))
big = np.random.default_rng(604).standard_normal(20200)
lo_side = est._hac_band(ar1_noise(0.05, big)[:, None], None, "parzen", True)
hi_side = est._hac_band(ar1_noise(0.20, big)[:, None], None, "parzen", True)
check("_hac_band, the cut of 1.25 with n = 20000 (where the noise is far below it): an AR(1) with phi = 0.05 "
      "(long-run ratio 1.105) is not flagged, one with phi = 0.20 (1.5) is",
      not lo_side[0] and 1.02 < lo_side[2] < 1.25 and hi_side[0] and 1.25 < hi_side[2] < 1.6, (lo_side, hi_side))
# seed copied from the search in claude/scripts/v2120/r1fix/busca_banda.py (development repository)
# (development repository): seed 22 gives a ratio of 1.4939
noisy = est._hac_band(np.random.default_rng(22).standard_normal(200)[:, None], None, "parzen", True)
check("_hac_band, the noise cut with n = 200: an independent series whose wide-band ratio is 1.49 by chance (above "
      "1.25, under 3 standard deviations of the difference) is not flagged",
      not noisy[0] and abs(noisy[2] - 1.4939) < 1e-3, noisy)

# the noise cut with one column and with ten (seeds copied from claude/scripts/v2120/r2fix/busca_z.log): one column
# 3.2 standard deviations above the variance used is flagged; a column at 3.4 among ten independent ones is not,
# because with m columns the cut is the normal quantile of the same tail probability divided by m (3.64 for ten)
z1 = est._hac_band(ar1_noise(0.15, np.random.default_rng(3).standard_normal(500))[:, None], None, "parzen", True)
z10 = est._hac_band(np.random.default_rng(67).standard_normal((300, 10)), None, "parzen", True)
check("_hac_band, the noise cut on both sides and by the number of columns: one column with an excess of 58% at "
      "3.2 standard deviations is flagged; among ten columns, one with an excess of 63% at 3.4 is not",
      z1[0] and abs(z1[2] - 1.5774) < 1e-3 and not z10[0] and z10[1] == 5 and abs(z10[2] - 1.6292) < 1e-3
      and abs(stats.norm.isf(stats.norm.sf(est.HAC_BAND_Z) / 10) - 3.6425) < 1e-3, (z1, z10))
x36 = np.random.default_rng(6).standard_normal((36, 2))
x11 = np.random.default_rng(7).standard_normal((11, 2))
check("_hac_band, the edge of n/4: with n = 36 and 4 lags used the band is 9 lags = 36 // 4 and it compares; with "
      "n = 11 and no lags the band of 3 is over 11 // 4 = 2: no comparison (and with n = 12 there is one)",
      est._hac_band(x36, 4, "parzen", True)[3] == 9 and np.isfinite(est._hac_band(x36, 4, "parzen", True)[2])
      and np.isnan(est._hac_band(x11, None, "parzen", True)[2])
      and np.isfinite(est._hac_band(np.random.default_rng(7).standard_normal((12, 2)), None, "parzen", True)[2]))
x40 = np.random.default_rng(5).standard_normal((40, 2))
_r28 = np.random.default_rng(28)                       # seed copied from claude/scripts/v2120/r2fix/busca_z2.log
X28 = _r28.standard_normal((300, 10))
X28[:, 0] = ar1_noise(0.2, _r28.standard_normal(500))
z28 = est._hac_band(X28, None, "parzen", True)
check("_hac_band with ten columns, above the cut: a column at 3.87 standard deviations (over 3.64; a cut that "
      "grew with the square of the number of columns would be 4.1) is flagged, with its ratio (1.74)",
      z28[0] and z28[1] == 0 and abs(z28[2] - 1.7380) < 1e-3, z28)
qtr, qtr4 = est._hac_band(x40, 5, "parzen", True), est._hac_band(x40, 4, "parzen", True)
check("_hac_band does not compare beyond n/4 lags: with n = 40 and 5 lags used the band would be 11 lags (over 10): "
      "no flag and a NaN ratio; with 4 lags used (band 9) it compares",
      not qtr[0] and np.isnan(qtr[2]) and qtr[3] == 11 and qtr4[3] == 9 and np.isfinite(qtr4[2]), (qtr, qtr4))
# seeds copied from claude/scripts/v2120/r1fix/busca_banda2.log and busca_banda3.log
x17 = ar1_noise(0.5, np.random.default_rng(17).standard_normal(400))[:, None]
b17 = est._hac_band(x17, 5, "bartlett", True)
check("_hac_band with lags in the variance used (Bartlett, 5): the noise cut uses the difference of the two sets of "
      "weights, so an excess of 27% is flagged here (with the wide band's weights alone it would not be)",
      b17[0] and abs(b17[2] - 1.2732) < 1e-3 and b17[3] == 11, b17)
y_o = 1.0 + 2.0 * ar1_noise(0.3, np.random.default_rng(7027).standard_normal(700))
f_o = quiet(est.emm, sim_loc, u_s[:5000], y_o, ll_norm, [0.5, 1.5], **dict(kw_a, theta=[y_o.mean(), y_o.var()]))
f_o0 = quiet(est.emm, sim_loc, u_s[:5000], y_o, ll_norm, [0.5, 1.5], hac_lags=0, **dict(kw_a, theta=[y_o.mean(), y_o.var()]))
act_o = [w["action"] for w in f_o["warnings"] if "serially" in w["message"]]
check("emm, mild autocorrelation (phi = 0.3, n = 500) that the wide band does not flag (its ratio is under the noise "
      "cut) and the short one does: the warning quotes Parzen with [n^(1/5)] - 1 = 2 lags at 1.29 times the outer "
      "product, also with hac_lags=0, and the action names the wide band (11 lags), not the 2 lags of 'auto' "
      "(v2.12.1: after hac_lags='andrews' and the lags it picks)",
      has(f_o, "Parzen HAC variance with 2 lags is 1.29 times the outer product", "warning")
      and has(f_o0, "Parzen HAC variance with 2 lags is 1.29 times the outer product", "warning")
      and abs(f_o["used"]["score_var_ratio"] - 1.2895) < 1e-3 and len(act_o) == 1 and "or hac_lags=11 " in act_o[0]
      and "pass hac_lags='andrews'" in act_o[0] and "hac_lags=2 " not in act_o[0],
      [w["message"][:120] for w in f_o["warnings"]] + act_o)
faB = quiet(est.emm, sim_loc, u_s, y_a, ll_norm, [0.5, 1.5], hac_lags=3, kernel="bartlett", **kw_a)
S_a = np.column_stack([(y_a - th_a[0]) / th_a[1], -0.5 / th_a[1] + 0.5 * (y_a - th_a[0]) ** 2 / th_a[1] ** 2])
r_aB = float((est._gmm_S(S_a, 11, "parzen", False)[0, 0]) / est._gmm_S(S_a, 3, "bartlett", False)[0, 0])
r_aP = float((est._gmm_S(S_a, 11, "parzen", False)[0, 0]) / est._gmm_S(S_a, 3, "parzen", False)[0, 0])
check("emm with kernel='bartlett' and 3 lags on the autocorrelated design: the warning compares the wide band with "
      "the Bartlett variance used (ratio from the analytic scores, written here), which differs from the ratio "
      "against a Parzen variance with the same lags",
      has(faB, f"11 lags is {r_aB:.2f} times the Bartlett variance with 3 lags", "warning") and abs(r_aB - r_aP) > 0.02,
      (r_aB, r_aP, [w["message"][:150] for w in faB["warnings"]]))
faH = quiet(est.emm, sim_loc, u_s, y_a, ll_norm, [0.5, 1.5], hac_lags=130, **kw_a)
rng = np.random.default_rng(8)
y_8 = 1.0 + 2.0 * rng.standard_normal(10)
f_8 = quiet(est.emm, sim_loc, rng.standard_normal(2000), y_8, ll_norm, [0.5, 1.5], **dict(kw_a, theta=[y_8.mean(), y_8.var()]))
check("emm with n = 10 and no lags: the wide band cannot be compared and nothing says so (the notice is only for "
      "lags that were passed)", not has(f_8, "no room to check"), [w["message"][:80] for w in f_8["warnings"]])
act_e = lambda f: " ".join(w["action"] for w in f["warnings"] if "serially correlated" in w["message"])     # noqa: E731
y_2 = 1.0 + 2.0 * ar1_noise(0.9, np.random.default_rng(10).standard_normal(400))   # seeds 10 and 71: r3fix/busca_acao.log
u_2 = ar1_noise(0.9, np.random.default_rng(11).standard_normal(2200))
kw_2 = dict(kw_a, theta=[y_2.mean(), y_2.var()])
fe0 = quiet(est.emm, sim_loc, u_2, y_2, ll_norm, [0.5, 1.5], **kw_2)
fe15 = quiet(est.emm, sim_loc, u_2, y_2, ll_norm, [0.5, 1.5], hac_lags=15, **kw_2)
check("emm, the action of the warning with n = 200 and strong persistence: without lags it names 7 and says to "
      "raise them; with 15 used it names 31 as the last step n allows and warns that no warning afterwards does "
      "not mean the correlation is dealt with",
      "hac_lags=7 and raise the lags" in act_e(fe0) and "hac_lags=31, the last step that n = 200 allows" in act_e(fe15)
      and "raise the lags" not in act_e(fe15) and "does not mean the correlation is dealt with" in act_e(fe15),
      (act_e(fe0)[:150], act_e(fe15)[:260]))
check("emm: hac_lags over n/8 (130 of 1000) cannot be checked against a wider band: a notice says so and advises a "
      "richer auxiliary model; no 'serially correlated' warning",
      has(faH, "with hac_lags=130 and n = 1000 there is no room to check", "notice") and not has(faH, "serially correlated"),
      [w["message"][:90] for w in faH["warnings"]])

# =========================================================================================================
# 2. emm: quasi-t with a HAC weight, alpha, the simulation notice and warning, bounds, m = k
# =========================================================================================================
rng = np.random.default_rng(0)
y1 = sim_ar1([0.8, 1.0], rng.standard_normal(1000))
eps1 = rng.standard_normal(20000)
th1 = ols_ar2(y1)
f1 = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[])
f1h = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[], hac_lags=6)
Sd1 = np.column_stack([(ll_ar2(th1 + h, y1) - ll_ar2(th1 - h, y1)) / 2e-6 for h in 1e-6 * np.eye(3)])
I_h = est._gmm_S(Sd1, 6, "parzen", False)
M_h = f1h["jacobian"]
P_h = I_h - M_h @ np.linalg.inv(M_h.T @ np.linalg.inv(I_h) @ M_h) @ M_h.T
Sm = np.column_stack([(ll_ar2(th1 + h, sim_ar1(f1h["params"].to_numpy(), eps1))
                       - ll_ar2(th1 - h, sim_ar1(f1h["params"].to_numpy(), eps1))) / 2e-6 for h in 1e-6 * np.eye(3)])
qt_ref = np.sqrt(998) * Sm.mean(0) / np.sqrt(f1h["sim_factor"] * np.diag(P_h))
I_o = est._gmm_S(Sd1, None, "parzen", False)
with np.errstate(invalid="ignore"):
    qt_op = np.sqrt(998) * Sm.mean(0) / np.sqrt(f1h["sim_factor"] * np.diag(
        I_o - M_h @ np.linalg.inv(M_h.T @ np.linalg.inv(I_h) @ M_h) @ M_h.T))
check("emm with a HAC weight: the quasi-t-ratios use the HAC variance of the scores (Gallant and Tauchen's formula "
      "written here from the Parzen variance with 6 lags and the Jacobian, rel <= 1e-3), not the outer product "
      "(which is more than 1% away here)",
      np.allclose(f1h["quasi_t"].to_numpy(), qt_ref, rtol=1e-3)
      and np.nanmax(np.abs(qt_op / qt_ref - 1)) > 0.01, (f1h["quasi_t"].to_numpy(), qt_ref, qt_op))
f1a = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[], alpha=0.10)
half = (f1a["table"]["ci_high"] - f1a["table"]["ci_low"]).to_numpy() / 2
check("emm with alpha = 0.10: the intervals are estimate +- 1.645 SE (not 1.96), same estimates, SEs and rank test",
      np.allclose(half, stats.norm.ppf(0.95) * f1a["table"]["se"].to_numpy(), rtol=1e-10)
      and np.allclose(f1a["table"]["se"], f1["table"]["se"], rtol=1e-12) and f1a["rank_p"] == f1["rank_p"], half)
st3 = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR)["starts"]
check("emm: the default starting values are rho0, 0.75 rho0 and 1.25 rho0",
      len(st3) == 3 and np.allclose(np.array(st3["start"].tolist()), [[0.5, 1.5], [0.375, 1.125], [0.625, 1.875]], rtol=1e-12),
      st3["start"].tolist())
# n = 998 score rows; the simulated score has 2 rows fewer than the simulated series
f_n10 = quiet(est.emm, sim_ar1, eps1[:9982], y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[])
f_n11 = quiet(est.emm, sim_ar1, eps1[:9981], y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[])
check("emm, the simulation notice on both sides of n/N = 0.1: none with N = 9980 (exactly 0.1), one with N = 9979",
      f_n10["N"] == 9980 and not has(f_n10, "simulation error") and f_n11["N"] == 9979 and has(f_n11, "simulation error", "notice"),
      (f_n10["N"], f_n11["N"]))
f_s0 = quiet(est.emm, sim_ar1, eps1[:1002], y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[])
f_s1 = quiet(est.emm, sim_ar1, eps1[:1001], y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[])
check("emm, the short-simulation warning on both sides of N = 1000 rows: none with 1000, a warning with 999 that "
      "says the factor is first order and how many rows to simulate (20 n)",
      f_s0["N"] == 1000 and not has(f_s0, "short simulation") and f_s1["N"] == 999
      and has(f_s1, "short simulation (N = 999 rows)", "warning") and has(f_s1, "first-order")
      and any("at least 19960 rows" in w["action"] for w in f_s1["warnings"]), [w["message"][:60] for w in f_s1["warnings"]])
r_hat, s_hat = f1["params"].to_numpy(), f1["table"]["se"].to_numpy()
f_b05 = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, starts=[],
              bounds=[(-0.999, r_hat[0] + 0.5 * s_hat[0]), (1e-6, None)])
f_b15 = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, starts=[],
              bounds=[(-0.999, r_hat[0] + 1.5 * s_hat[0]), (1e-6, None)])
check("emm, the bound warning on both sides of one SE: an upper bound 0.5 SE above the estimate is flagged, one 1.5 "
      "SE above is not (v2.12.1: it has the notice that the interval passes the bound instead, and 0.5 SE has only "
      "the warning); the estimate does not move",
      has(f_b05, "within one SE of its upper bound", "warning") and not has(f_b15, "within one SE")
      and has(f_b15, "passes its upper bound", "notice") and not has(f_b05, "passes its")
      and np.allclose(f_b05["params"], r_hat, rtol=1e-6) and np.allclose(f_b15["params"], r_hat, rtol=1e-6),
      [w["message"][:60] for w in f_b05["warnings"] + f_b15["warnings"]])
# m = k: the AR(1) through its own score. A bound a fraction of an SE below the estimate leaves a criterion of about
# that fraction squared, in J units: 3e-4 SE gives 1e-7 (under the cut of 1e-6), 3e-3 SE gives 1e-5 (over it)
tk = ols_ar1(y1)
fk = quiet(est.emm, sim_ar1, eps1, y1, ll_ar1, [0.5, 1.5], theta=tk, bounds=B_AR, starts=[])
rk, sk = fk["params"].to_numpy(), fk["table"]["se"].to_numpy()
fk_lo = quiet(est.emm, sim_ar1, eps1, y1, ll_ar1, [0.5, 1.5], theta=tk, starts=[],
              bounds=[(-0.999, rk[0] - 3e-4 * sk[0]), (1e-6, None)])
fk_hi = quiet(est.emm, sim_ar1, eps1, y1, ll_ar1, [0.5, 1.5], theta=tk, starts=[],
              bounds=[(-0.999, rk[0] - 3e-3 * sk[0]), (1e-6, None)])
check("emm with m = k, both sides of the cut on the criterion (1e-6 in J units): J under 1e-12 without a bound; a "
      "bound 3e-4 SE below the estimate leaves J between 1e-8 and 1e-6 and finite SEs; one 3e-3 SE below leaves J "
      "between 1e-6 and 1e-4, the warning and NaN",
      fk["j"] < 1e-12 and fk["j_df"] == 0 and 1e-8 < fk_lo["j"] < 1e-6 and bool(np.isfinite(fk_lo["table"]["se"]).all())
      and not has(fk_lo, "should be set to zero exactly") and 1e-6 < fk_hi["j"] < 1e-4
      and has(fk_hi, "should be set to zero exactly", "warning") and bool(fk_hi["table"]["se"].isna().all()),
      (fk["j"], fk_lo["j"], fk_hi["j"]))

# =========================================================================================================
# 3. emm: the rank test at a fixed 5% level, on both sides. An ARMA(1,1) whose roots nearly cancel (phi = 0.5,
#    psi = -0.45) through a Gaussian AR(3), n = 500, N = 1000; seeds copied from the output of
#    claude/scripts/v2120/r1fix/busca_posto.py: seed 14 has a statistic of 6.655 (p = 0.036 with m - k + 1 = 2 df;
#    0.084 with 3), seed 19 has 2.037 (p = 0.361)
# =========================================================================================================
def sim_arma(r, e):
    return signal.lfilter([r[2], r[2] * r[1]], [1.0, -r[0]], e)[200:]


def ll_ar3(th, y):
    u = y[3:] - th[0] * y[2:-1] - th[1] * y[1:-2] - th[2] * y[:-3]
    return -0.5 * LOG2PI - np.log(th[3]) - 0.5 * u ** 2 / th[3] ** 2


def ols_ar3(y):
    X = np.column_stack([y[2:-1], y[1:-2], y[:-3]])
    b = np.linalg.lstsq(X, y[3:], rcond=None)[0]
    return np.append(b, np.sqrt(np.mean((y[3:] - X @ b) ** 2)))


def weak(seed, **kw):
    r = np.random.default_rng(seed)
    y = sim_arma([0.5, -0.45, 1.0], r.standard_normal(700))
    e = r.standard_normal(1200)
    return quiet(est.emm, sim_arma, e, y, ll_ar3, [0.5, -0.45, 1.0], theta=ols_ar3(y),
                 bounds=[(-0.98, 0.98), (-0.98, 0.98), (1e-6, None)], starts=[], **kw)


w14, w19 = weak(14), weak(19)
check("emm, the rank test at 5% with m - k + 1 = 2 degrees of freedom: a statistic of 6.65 (p = 0.036; it would be "
      "0.084 with 3 df) keeps the standard errors; one of 2.04 (p = 0.36) gives the warning and NaN",
      abs(w14["rank_stat"] - 6.655) < 0.01 and abs(w14["rank_p"] - stats.chi2.sf(w14["rank_stat"], 2)) < 1e-12
      and 0.03 < w14["rank_p"] < 0.05 and bool(np.isfinite(w14["table"]["se"]).all()) and not has(w14, "may not be identified")
      and abs(w19["rank_stat"] - 2.037) < 0.01 and 0.3 < w19["rank_p"] < 0.4 and bool(w19["table"]["se"].isna().all())
      and has(w19, "may not be identified", "warning") and np.isnan(w19["j_p"]),
      (w14["rank_stat"], w14["rank_p"], w19["rank_stat"], w19["rank_p"]))
w14a, w19a = weak(14, alpha=0.01), weak(19, alpha=0.50)
check("emm: alpha sets the confidence level, not the level of the rank test: with alpha = 0.01 the fit with "
      "p = 0.036 keeps its standard errors, and with alpha = 0.50 the fit with p = 0.36 still has none",
      bool(np.isfinite(w14a["table"]["se"]).all()) and np.allclose(w14a["table"]["se"], w14["table"]["se"], rtol=1e-12)
      and bool(w19a["table"]["se"].isna().all()), (w14a["table"]["se"].to_numpy(), w19a["table"]["se"].to_numpy()))

# =========================================================================================================
# 4. starting values: the same minimum, the criterion gap, two answers that fit equally, failures, zeros
# =========================================================================================================
one = np.array([1.0])
check("_same_minimum, both sides: 0.09 SE apart is the same point and 0.11 SE is not; without standard errors, "
      "0.9e-4 of the parameter is and 1.2e-4 is not",
      est._same_minimum(one, one * 1.09, one) and not est._same_minimum(one, one * 1.11, one)
      and est._same_minimum(one, one * 1.00009, one * np.nan) and not est._same_minimum(one, one * 1.00012, one * np.nan))


def two_rows(gap, conv2=True):
    return [(one, one, 1.0, True), (2 * one, 2 * one, 1.0 + gap, conv2)]


g95 = float(stats.chi2.ppf(0.95, 1))
sf_lo, flat_lo = est._starts_findings(two_rows(3.8), 0, 0.1 * one, g95, _finding, "x")
sf_hi, flat_hi = est._starts_findings(two_rows(3.9), 0, 0.1 * one, g95, _finding, "x")
sf_e, _ = est._starts_findings(two_rows(9.0), 0, 0.1 * one, g95, _finding, "x", ["boom at rho = 5"], True)
check("_starts_findings, both sides of the criterion gap (3.84): another answer 3.8 above the best is 'as low' (a "
      "warning, flat); 3.9 above is a local minimum (a notice, not flat); failed starts and a zero in rho0 get "
      "their notices with the first error",
      flat_lo and sf_lo[0]["level"] == "warning" and "statistically as low" in sf_lo[0]["message"]
      and not flat_hi and sf_hi[0]["level"] == "notice" and "local minimum" in sf_hi[0]["message"]
      and any("1 starting value(s) failed" in w["message"] and "boom at rho = 5" in w["message"] for w in sf_e)
      and any("equal to 0" in w["message"] for w in sf_e), (sf_lo, sf_hi, sf_e))

# two answers that fit equally: an MA(1) with bounds that admit the non-invertible twin (psi, sigma) -> (1/psi,
# sigma psi); a Gaussian AR(3) score cannot tell them apart (design of the reviewer, seed 17)
rng = np.random.default_rng(17)
sim_ma = lambda r, e: r[1] * (e[1:] + r[0] * e[:-1])                              # noqa: E731
y_m = sim_ma([0.5, 1.0], rng.standard_normal(1001))
e_m = rng.standard_normal(20001)
f_tw = quiet(est.emm, sim_ma, e_m, y_m, ll_ar3, [0.4, 1.1], theta0=[0.4, -0.2, 0.1, 1.0], names=["psi", "sigma"],
             bounds=[(-5, 5), (1e-6, None)], starts=[[2.5, 0.4], [0.3, 1.0]])
f_ok = quiet(est.emm, sim_ma, e_m, y_m, ll_ar3, [0.4, 1.1], theta0=[0.4, -0.2, 0.1, 1.0], names=["psi", "sigma"],
             bounds=[(-0.99, 0.99), (1e-6, None)], starts=[[0.3, 1.0]])
est_tw = np.array(f_tw["starts"]["estimate"].tolist())
check("emm, starts that end at different parameters with the same criterion (psi near 0.5 and near 2, J equal "
      "within 0.01): the warning, and no standard error, interval, p-value of J or quasi-t; with bounds that keep "
      "the invertible answer the same data give finite ones and the truth inside the 95% interval",
      has(f_tw, "ended at different parameters", "warning") and bool(f_tw["table"]["se"].isna().all())
      and bool(f_tw["table"]["ci_low"].isna().all()) and bool(f_tw["cov"].isna().all().all())
      and np.isnan(f_tw["j_p"]) and bool(f_tw["quasi_t"].isna().all())
      and est_tw[:, 0].min() < 0.6 and est_tw[:, 0].max() > 1.8 and np.ptp(f_tw["starts"]["j"].to_numpy()) < 0.01
      and not any(w["level"] == "warning" for w in f_ok["warnings"])
      and bool(((f_ok["table"]["ci_low"] < [0.5, 1.0]) & (f_ok["table"]["ci_high"] > [0.5, 1.0])).all()),
      (f_tw["starts"], f_tw["table"], f_ok["table"]))

# a start that fails (the AR(1) cannot be simulated at rho1 = 5) is reported and the others go on
f_fl = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, starts=[[5.0, 1.0]])
check("emm: a starting value where the model cannot be simulated is left out with a notice that quotes the error; "
      "the estimate is the one of the start that worked",
      has(f_fl, "1 starting value(s) failed", "notice") and has(f_fl, "NaN or inf at the starting value")
      and len(f_fl["starts"]) == 1 and np.allclose(f_fl["params"], f1["params"], rtol=1e-6), [w["message"] for w in f_fl["warnings"]])
check("emm: a rho0 where the model cannot be simulated is refused before any search",
      raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [5.0, 1.0], theta=th1, starts=[[0.5, 1.0]], text="NaN or inf at rho0"))
# rho0 with a zero: the default starts move it by 0.25 either way, with a notice
rng = np.random.default_rng(31)
y_z = sim_ar1([1e-9, 1.0], rng.standard_normal(1500))
e_z = rng.standard_normal(30000)
f_z = quiet(est.emm, sim_ar1, e_z, y_z, ll_ar2, [0.0, 1.0], theta=ols_ar2(y_z), bounds=B_AR)
f_zs = quiet(est.emm, sim_ar1, e_z, y_z, ll_ar2, [0.0, 1.0], theta=ols_ar2(y_z), bounds=B_AR, starts=[[0.1, 0.9]])
check("emm with a zero in rho0: three default starts (0, -0.25 and 0.25 for that component; 0.75 and 1.25 of the "
      "other) and a notice; none when starts= is passed",
      np.allclose(np.array(f_z["starts"]["start"].tolist()), [[0.0, 1.0], [-0.25, 0.75], [0.25, 1.25]], atol=1e-12)
      and has(f_z, "equal to 0", "notice") and not has(f_zs, "equal to 0"), (f_z["starts"]["start"].tolist(), f_z["warnings"]))

# the search that does not converge, through the search helper itself (wrapped here; the reporting is what is
# tested): one start not converged with the lowest criterion is not the answer; all not converged is a warning
_fit = est._md_fit


def fake(pattern, lower_first=False):
    calls = {"i": 0}

    def wrapped(rows, start, W, lo, hi, th0, scale):
        x, c, D, h, q = _fit(rows, start, W, lo, hi, th0, scale)
        i = calls["i"]
        calls["i"] += 1
        return (x + (0.05 if lower_first and i == 0 else 0.0), pattern[i % len(pattern)], D, h,
                q * (0.5 if lower_first and i == 0 else 1.0))
    return wrapped


def with_fit(pattern, f, *a, lower_first=False, **kw):
    est._md_fit = fake(pattern, lower_first)
    try:
        return quiet(f, *a, **kw)
    finally:
        est._md_fit = _fit


e_nc = with_fit([False], est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR)
e_mx = with_fit([False, True, True], est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, lower_first=True)
check("emm: when no search converges the result says so (converged False, a warning 'did not converge from any "
      "starting value' whose action is not to report the numbers)",
      e_nc["converged"] is False and has(e_nc, "did not converge from any starting value", "warning")
      and any("do not report these numbers" in w["action"] for w in e_nc["warnings"]), e_nc["warnings"])
check("emm: a start that did not converge is not the answer even with the lowest criterion: the estimate is the one "
      "of the converged starts, with a notice that one was left out",
      e_mx["converged"] is True and np.allclose(e_mx["params"], f1["params"], rtol=1e-6)
      and has(e_mx, "1 of 3 starting values did not converge", "notice")
      and e_mx["starts"]["j"].iloc[0] < e_mx["starts"]["j"].iloc[1], (e_mx["params"], e_mx["starts"]))

# =========================================================================================================
# 5. indirect_inference: simulated sets of different sizes. y iid N(rho, 1), the statistic is the mean, the
#    simulator rho + z: the estimate is ybar - mean_h(zbar_h) and its variance 1/n + sum_h (1/n_h) / H^2
# =========================================================================================================
rng = np.random.default_rng(51)
n_u = 200
y_u = 0.7 + rng.standard_normal(n_u)
sh_u = [rng.standard_normal(200), rng.standard_normal(20000)]
sim_mean = lambda r, z: r[0] + z                                                   # noqa: E731
mean_stat = lambda v: np.array([v.mean()])                                         # noqa: E731
f_u = quiet(est.indirect_inference, sim_mean, sh_u, y_u, mean_stat, [0.0], cov=[[1.0 / n_u]], starts=[[0.1]])
f_e = quiet(est.indirect_inference, sim_mean, [sh_u[1][:200], sh_u[1][200:400]], y_u, mean_stat, [0.0],
            cov=[[1.0 / n_u]], starts=[[0.1]])
check("indirect_inference with simulated sets of 200 and 20000 rows for n = 200: the estimate is ybar minus the "
      "plain mean of the two simulated means, the factor is 1 + n mean(1/n_h) / H = 1.2525 (not 1 + n/N = 1.0099) "
      "and the SE is sqrt(1.2525 / n), with the simulation notice (the factor is over 1.1 although n/N is 0.0099); "
      "with two sets of 200 the factor is exactly 1.5",
      abs(f_u["params"].iloc[0] - (y_u.mean() - (sh_u[0].mean() + sh_u[1].mean()) / 2)) < 1e-8
      and abs(f_u["sim_factor"] - 1.2525) < 1e-12 and abs(f_u["table"]["se"].iloc[0] - np.sqrt(1.2525 / n_u)) < 1e-9
      and f_u["N"] == 20200 and f_e["sim_factor"] == 1.5 and abs(f_e["table"]["se"].iloc[0] - np.sqrt(1.5 / n_u)) < 1e-9
      and has(f_u, "multiply the variance by 1.25 (sets of 200 to 20000 rows", "notice"),
      (f_u["params"].iloc[0], f_u["sim_factor"], f_u["table"]["se"].iloc[0], f_e["sim_factor"]))

# =========================================================================================================
# 6. indirect_inference: what it accepts as the covariance of the statistics
# =========================================================================================================
def sim_ma1(r, e):
    return r[1] * (e[1:] + r[0] * e[:-1])


def ar3(y):
    return ols_ar3(y)


def ar3_influence(y):
    X = np.column_stack([y[2:-1], y[1:-2], y[:-3]])
    b = np.linalg.lstsq(X, y[3:], rcond=None)[0]
    u = y[3:] - X @ b
    s = np.sqrt(np.mean(u ** 2))
    return np.column_stack([(X * u[:, None]) @ np.linalg.inv(X.T @ X / len(u)), (u ** 2 - s ** 2) / (2 * s)])


B_MA = [(-0.99, 0.99), (1e-6, None)]
rng = np.random.default_rng(3)
n6 = 1000
y6 = sim_ma1([0.5, 1.0], rng.standard_normal(n6 + 1))
sh6 = [rng.standard_normal(n6 + 1) for _ in range(10)]
F6 = ar3_influence(y6)
V6 = est._gmm_S(F6, None, "parzen", True) / (n6 - 3)
ii = lambda **kw: quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], bounds=B_MA, starts=[], **kw)  # noqa: E731
f6 = ii(influence=F6)
Vneg = np.diag([0.02, -0.01, 0.02, 0.02])
Vnan = V6.copy()
Vnan[0, 0] = np.nan
Vasym = V6.copy()
Vasym[0, 1] *= 1.5
bad_cov = lambda V, text, **kw: raises(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V,   # noqa: E731
                                       bounds=B_MA, starts=[], text=text, **kw)
check("indirect_inference refuses a cov that is not a covariance, with weight= as without it: a negative variance "
      "(not positive definite; with weight=, not positive semidefinite), a NaN and an asymmetric matrix (finite "
      "symmetric)",
      bad_cov(Vneg, "not positive definite") and bad_cov(Vneg, "not positive semidefinite", weight=np.eye(4))
      and bad_cov(Vnan, "finite symmetric") and bad_cov(Vnan, "finite symmetric", weight=np.eye(4))
      and bad_cov(Vasym, "finite symmetric", weight=np.eye(4)))
# a covariance of short rank is a covariance: the sandwich with weight= does not invert it (the efficient weight does)
_ev, _Q = np.linalg.eigh(V6)
V_sing = (_Q[:, 1:] * _ev[1:]) @ _Q[:, 1:].T
f_sg = ii(cov=V_sing, weight=np.eye(4))
D_s = -f_sg["jacobian"]
A_s = np.linalg.inv(D_s.T @ D_s)
se_sg = np.sqrt(np.diag(A_s @ D_s.T @ (f_sg["sim_factor"] * V_sing) @ D_s @ A_s))
check("indirect_inference with weight= accepts a covariance of rank 3 for 4 statistics and gives the sandwich "
      "standard errors (the formula written here with its Jacobian, rel <= 1e-8); without weight= the same matrix "
      "is refused, since the efficient weight is its inverse",
      np.linalg.matrix_rank(V_sing, tol=1e-12) == 3 and np.allclose(f_sg["table"]["se"].to_numpy(), se_sg, rtol=1e-8)
      and bad_cov(V_sing, "not positive definite"), (f_sg["table"]["se"].to_numpy(), se_sg))
psd = lambda e3: quiet(est.indirect_inference, sim_mean3, sh_3, y_3, lambda v: v.mean(0), [0.0],        # noqa: E731
                       cov=np.diag([1.0, 1.0, e3]) / 300, weight=np.eye(3), starts=[[0.1]])
sim_mean3 = lambda r, z: r[0] + z                                                  # noqa: E731
rng = np.random.default_rng(65)
y_3 = 0.5 + rng.standard_normal((300, 3))
sh_3 = [rng.standard_normal((300, 3)) for _ in range(4)]
check("indirect_inference with weight=, both sides of the tolerance of the covariance check (1e-10 of the largest "
      "eigenvalue): an eigenvalue of -0.9e-10 of it is accepted, -1.1e-10 is refused, and so is a matrix of zeros "
      "(with a message that gives the smallest and largest eigenvalues)",
      bool(np.isfinite(psd(-0.9e-10)["table"]["se"]).all()) and raises(psd, -1.1e-10, text="not positive semidefinite")
      and raises(est.indirect_inference, sim_mean3, sh_3, y_3, lambda v: v.mean(0), [0.0], cov=np.zeros((3, 3)),
                 weight=np.eye(3), starts=[[0.1]], text="smallest eigenvalue 0, largest 0"))
y_10 = 0.5 + np.random.default_rng(67).standard_normal(10)
f_10 = quiet(est.indirect_inference, sim_mean, [np.random.default_rng(68).standard_normal(10) for _ in range(5)], y_10,
             mean_stat, [0.0], influence=y_10, starts=[[0.1]])
check("indirect_inference with 10 rows in influence and no lags: the wide band cannot be compared and nothing says "
      "so (the notice is only for lags that were passed)",
      not has(f_10, "no room to check") and not has(f_10, "serially correlated"), [w["message"][:80] for w in f_10["warnings"]])
# cov_shocks with as many sets as statistics allow: the factor (B - 1) / (B - m - 2) needs B > m + 2
big_stat = lambda v: np.concatenate([v.mean(0), (v ** 2).mean(0)])                 # noqa: E731
y_18 = 0.5 + np.random.default_rng(66).standard_normal((300, 9))
sh_18 = [np.random.default_rng(6600 + i).standard_normal((300, 9)) for i in range(3)]
cs_18 = [np.random.default_rng(6700 + i).standard_normal((300, 9)) for i in range(21)]
sim_ls = lambda r, z: r[0] + r[1] * z                                              # noqa: E731
f_b20 = quiet(est.indirect_inference, sim_ls, sh_18, y_18, big_stat, [0.3, 1.2], cov_shocks=cs_18[:20], starts=[])
f_b21 = quiet(est.indirect_inference, sim_ls, sh_18, y_18, big_stat, [0.3, 1.2], cov_shocks=cs_18, starts=[])
check("indirect_inference, cov_shocks with 18 statistics: with 20 sets (B = m + 2) the warning says the standard "
      "errors and J cannot be trusted at all and nothing is corrected; with 21 it names the factor (B - 1) / "
      "(B - m - 2) = 20 that J is divided by and the variance multiplied by (v2.12.1)",
      has(f_b20, "and J cannot be trusted at all", "warning") and not has(f_b20, "J is divided")
      and f_b20["used"]["cov_shocks_factor"] == 1.0
      and has(f_b21, "(20 here). J is divided by that factor") and f_b21["used"]["cov_shocks_factor"] == 20.0,
      [w["message"][:200] for w in f_b20["warnings"] + f_b21["warnings"] if "cov_shocks" in w["message"]])
long_y = sim_ma1([0.5, 1.0], np.random.default_rng(61).standard_normal(4 * n6 + 1))
f6s = ii(influence=F6[:800])
f6e, f6f = ii(influence=F6[:900]), ii(influence=F6[:899])
check("indirect_inference: influence with more rows than the data is refused (the contributions of a simulated "
      "series would divide by its length); with under 0.9 n rows it warns (899 of 1000), with exactly 0.9 n it does "
      "not, nor with the n - 3 rows of an AR(3)",
      raises(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], influence=ar3_influence(long_y), bounds=B_MA,
             starts=[], text="one row per observation")
      and has(f6s, "influence has 800 rows for n = 1000", "warning") and not has(f6, "rows for n")
      and not has(f6e, "rows for n") and has(f6f, "influence has 899 rows", "warning"),
      [w["message"][:70] for w in f6s["warnings"]])
check("indirect_inference: hac_lags must be None, 'auto', 'andrews' or a whole number of lags: True, 'abc', 2.5 and -1 are "
      "refused with that message, like inf, NaN, a numpy bool, 'AUTO' and the number of rows itself; 2.0, a numpy "
      "integer and rows - 1 are accepted",
      all(raises(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], influence=F6, hac_lags=v, bounds=B_MA,
                 starts=[], text="hac_lags must be None, 'auto', 'andrews' or a non-negative integer")
          for v in (True, "abc", 2.5, -1, float("inf"), float("nan"), np.True_, "AUTO", len(F6), 1j))
      and est._lags_arg(2.0, 100) == 2 and est._lags_arg(np.int64(3), 100) == 3 and est._lags_arg(99, 100) == 99
      and est._lags_arg("auto", 31) == 0 and est._lags_arg("auto", 32) == 1 and est._lags_arg(None, 100) is None
      and raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, hac_lags="abc", text="hac_lags must be None"))

# contributions that are serially correlated: the variance and two autocovariances of an AR(1) with rho = 0.9
# (design of the reviewer: coverage 0.85 and a J that never rejects without lags, 0.92 with 'auto')
acv = lambda v: np.array([np.mean(v * v), np.mean(v[1:] * v[:-1]), np.mean(v[2:] * v[:-2])])   # noqa: E731
rng = np.random.default_rng(62)
y_r = sim_ar1([0.9, 1.0], rng.standard_normal(1000))
sh_r = [rng.standard_normal(1000) for _ in range(5)]
cs_r = [np.random.default_rng(6200 + i).standard_normal(1000) for i in range(60)]
F_r = np.column_stack([y_r * y_r, np.r_[y_r[1:] * y_r[:-1], 0.0], np.r_[y_r[2:] * y_r[:-2], 0.0, 0.0]])
iir = lambda **kw: quiet(est.indirect_inference, sim_ar1, sh_r, y_r, acv, [0.5, 1.5], bounds=B_AR, starts=[],  # noqa: E731
                         stat_names=["var", "acov1", "acov2"], **kw)
fr0, frA, frC = iir(influence=F_r), iir(influence=F_r, hac_lags="auto"), iir(cov_shocks=cs_r)
check("indirect_inference with moments of a persistent series through influence=: a warning that the contributions "
      "are serially correlated, without lags and with 'auto' (2 lags), whose action names cov_shocks; none with "
      "cov_shocks, nor with the influence functions of the AR(3) of an MA(1)",
      has(fr0, "serially correlated beyond the variance used", "warning") and has(frA, "serially correlated", "warning")
      and frA["used"]["hac_lags"] == 2 and all("cov_shocks=" in w["action"] for w in fr0["warnings"] if "serially" in w["message"])
      and not has(frC, "serially correlated") and not has(f6, "serially correlated"),
      [w["message"][:80] for w in fr0["warnings"] + frC["warnings"]])
frB = iir(influence=F_r, hac_lags=4, kernel="bartlett")
V_B4 = est._gmm_S(F_r, 4, "bartlett", True)
V_P11 = est._gmm_S(F_r, 11, "parzen", True)
r_B = float(np.max(np.diag(V_P11) / np.diag(V_B4)))
check("indirect_inference with influence= and a Bartlett variance with 4 lags: the warning compares the wide band "
      "(11 lags) with THAT variance and quotes its ratio (the largest over the statistics here, computed from the "
      "two variances) and the kernel and lags used",
      has(frB, f"11 lags is {r_B:.2f} times the Bartlett variance with 4 lags", "warning") and r_B > 1.25, (r_B, [w["message"][:150] for w in frB["warnings"]]))
frH = iir(influence=F_r, hac_lags=200)
check("indirect_inference: hac_lags over an eighth of the rows (200 of 1000) cannot be checked against a wider band "
      "(it would pass a quarter of the rows): a notice that says so and points to cov_shocks, no 'serially "
      "correlated' warning",
      has(frH, "with hac_lags=200 and 1000 rows there is no room to check", "notice") and not has(frH, "serially correlated")
      and any("cov_shocks=" in w["action"] for w in frH["warnings"] if "no room to check" in w["message"]), [w["message"][:90] for w in frH["warnings"]])
check("indirect_inference, the same data: the SE of rho from the plain variance of the contributions is under 0.8 of "
      "the one from cov_shocks (60 sets)",
      fr0["table"]["se"].iloc[0] / frC["table"]["se"].iloc[0] < 0.8, (fr0["table"]["se"].to_numpy(), frC["table"]["se"].to_numpy()))

# contributions with a mean that is not zero and no autocorrelation (y independent; mean of y^2 and of |y|): the
# comparison is on centred contributions, so there is no warning
rng = np.random.default_rng(63)
y_i = 2.0 * rng.standard_normal(600)
sh_i = [rng.standard_normal(600) for _ in range(5)]
f_i0 = quiet(est.indirect_inference, lambda r, z: r[0] * z, sh_i, y_i, lambda v: np.array([np.mean(v * v), np.mean(np.abs(v))]),
             [1.0], influence=np.column_stack([y_i * y_i, np.abs(y_i)]), starts=[[1.5]])
check("indirect_inference, contributions with a non-zero mean and no autocorrelation (y^2 and |y| of independent "
      "data): no 'serially correlated' warning, and the truth (2) inside the 95% interval",
      not has(f_i0, "serially correlated") and f_i0["table"]["ci_low"].iloc[0] < 2.0 < f_i0["table"]["ci_high"].iloc[0],
      (f_i0["table"], [w["message"][:80] for w in f_i0["warnings"]]))

sh7_ = [np.random.default_rng(700 + i).standard_normal(1000) for i in range(10)]
cs7_ = [np.random.default_rng(7700 + i).standard_normal(1000) for i in range(60)]
# the warning's action when the lags it names are the last the sample lets it check (n = 200, 15 lags used: it
# names 31, and with 31 the comparison would need 63 lags, over n/4 = 50)
rng = np.random.default_rng(71)
y_s = sim_ar1([0.9, 1.0], rng.standard_normal(200))
sh_s = [rng.standard_normal(200) for _ in range(5)]
F_s = np.column_stack([y_s * y_s, np.r_[y_s[1:] * y_s[:-1], 0.0], np.r_[y_s[2:] * y_s[:-2], 0.0, 0.0]])
iis = lambda L: quiet(est.indirect_inference, sim_ar1, sh_s, y_s, acv, [0.5, 1.5], bounds=B_AR, starts=[],   # noqa: E731
                      influence=F_s, hac_lags=L)
act = lambda f: " ".join(w["action"] for w in f["warnings"] if "serially correlated" in w["message"])       # noqa: E731
fs0, fs15, fs31 = iis(None), iis(15), iis(31)
check("indirect_inference, the action of the autocorrelation warning with n = 200: without lags it names 7 and says "
      "to raise them; with 15 lags used it names 31 as the last step the rows allow and does not say 'raise'; with "
      "31 there is the notice that no check is possible, not a warning",
      "hac_lags=7 and raise the lags" in act(fs0) and "hac_lags=31, the last step these rows allow" in act(fs15)
      and "raise the lags" not in act(fs15) and act(fs31) == "" and has(fs31, "no room to check", "notice"),
      (act(fs0)[:120], act(fs15)[:200], [w["message"][:80] for w in fs31["warnings"]]))

# cov_shocks: every set has the size of the data; under 60 sets a warning
cs6 = [np.random.default_rng(100 + i).standard_normal(n6 + 1) for i in range(80)]
f_c79, f_c80, f_c79w = ii(cov_shocks=cs6[:79]), ii(cov_shocks=cs6), ii(cov_shocks=cs6[:79], weight=np.eye(4))
f_c80w = ii(cov_shocks=cs6, weight=np.eye(4))
f_c20 = ii(cov_shocks=cs6[:20])
check("indirect_inference: cov_shocks needs the larger of 60 sets and 20 per statistic: with 4 statistics, 79 sets "
      "warn and 80 do not; the warning names the factor (B - 1) / (B - m - 2) of an inverse estimated covariance, "
      "written here (78/73 with 79 sets, 19/14 with 20), which J and the variance are corrected by (v2.12.1). With weight= the "
      "covariance is not inverted: only a notice that the sandwich standard errors are noisier, none with 80",
      has(f_c79, "cov_shocks has 79 data sets for 4 statistics", "warning") and not has(f_c80, "cov_shocks has")
      and has(f_c79w, "cov_shocks has 79 data sets", "notice") and has(f_c79w, "does not invert it")
      and not has(f_c79w, "too small") and not any(w["level"] == "warning" and "cov_shocks" in w["message"] for w in f_c79w["warnings"])
      and not has(f_c80w, "cov_shocks has")
      and has(f_c79, f"({78 / 73:.3g} here). J is divided by that factor") and has(f_c79, "(1.07 here)")
      and has(f_c20, f"({19 / 14:.3g} here). J is divided by that factor")
      and np.isclose(f_c79["used"]["cov_shocks_factor"], 78 / 73) and np.isclose(f_c20["used"]["cov_shocks_factor"], 19 / 14)
      and np.isclose(f_c80["used"]["cov_shocks_factor"], 79 / 74) and f_c79w["used"]["cov_shocks_factor"] == 1.0
      and any("at least 80 entries" in w["action"] for w in f_c79["warnings"]),
      [w["message"][:230] for w in f_c79["warnings"] + f_c20["warnings"]])
f_c2 = quiet(est.indirect_inference, sim_ar1, sh7_, y1, ols_ar1, [0.5, 1.5], bounds=B_AR, starts=[], cov_shocks=cs7_[:59])
f_c2b = quiet(est.indirect_inference, sim_ar1, sh7_, y1, ols_ar1, [0.5, 1.5], bounds=B_AR, starts=[], cov_shocks=cs7_)
check("indirect_inference: with 2 statistics the cut is 60 sets: 59 warn and name 60, 60 do not",
      has(f_c2, "cov_shocks has 59 data sets for 2 statistics", "warning")
      and any("at least 60 entries" in w["action"] for w in f_c2["warnings"]) and not has(f_c2b, "cov_shocks has"),
      [w["message"][:80] for w in f_c2["warnings"] + f_c2b["warnings"]])
check("indirect_inference refuses cov_shocks in which any set has another size than the data (the first right, the "
      "rest ten times longer)",
      raises(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], bounds=B_MA, starts=[], text="depends on the sample size",
             cov_shocks=[cs6[0]] + [np.random.default_rng(i).standard_normal(10 * n6 + 1) for i in range(19)]))

# =========================================================================================================
# 7. indirect_inference: messages, the distance cuts, starting values, distance_t
# =========================================================================================================
f_w = ii(weight=np.diag([1.0, 100.0, 1.0, 1.0]))
f_i = ii()
check("indirect_inference without a covariance: the warning says 'the weight is the identity' only when it is; with "
      "weight= it only says there are no standard errors",
      has(f_i, "the weight is the identity", "warning") and has(f_w, "no standard errors", "warning")
      and not has(f_w, "the weight is the identity"), [w["message"] for w in f_w["warnings"]])


def ar1_stat(y):
    return ols_ar1(y)


def ar1_infl(y):
    b, s = ols_ar1(y)
    u = y[1:] - b * y[:-1]
    return np.column_stack([y[:-1] * u / np.mean(y[:-1] ** 2), (u ** 2 - s ** 2) / (2 * s)])


sh7 = [np.random.default_rng(700 + i).standard_normal(1000) for i in range(10)]
V7 = est._gmm_S(ar1_infl(y1), None, "parzen", True) / 999
f7 = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], cov=V7, bounds=B_AR, starts=[])
r7, s7 = f7["params"].to_numpy(), f7["table"]["se"].to_numpy()
i7 = lambda c, **kw: quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], starts=[],       # noqa: E731
                           bounds=[(-0.999, r7[0] - c * s7[0]), (1e-6, None)], **kw)
f7lo, f7hi = i7(3e-4, cov=V7), i7(3e-3, cov=V7)
check("indirect_inference with m = k and the efficient weight, both sides of the cut on the distance (1e-6 in J "
      "units): a bound 3e-4 SE below the estimate keeps the standard errors; one 3e-3 SE below gives the warning "
      "'a distance remains', which names a noisy statistic and the tolerance of an optimizer among the causes, and NaN",
      bool(np.isfinite(f7lo["table"]["se"]).all()) and not has(f7lo, "a distance remains")
      and has(f7hi, "a distance remains", "warning") and has(f7hi, "loose tolerance") and bool(f7hi["table"]["se"].isna().all())
      and any("tighten the tolerance" in w["action"] for w in f7hi["warnings"]), [w["message"][:60] for w in f7lo["warnings"] + f7hi["warnings"]])
# without a covariance the cut is relative, 1e-10 of statistic' W statistic: the distance left by a bound d below
# the estimate is about d^2 (slope of the binding function near 1), against 0.64 + 0.96: d = 1e-6 and d = 1e-4
i7n = lambda d: quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], starts=[],            # noqa: E731
                      bounds=[(-0.999, r7[0] - d), (1e-6, None)])
f7n_lo, f7n_hi = i7n(1e-6), i7n(1e-4)
check("indirect_inference with m = k and no covariance, both sides of the relative cut (1e-10 of the size of the "
      "statistics): a bound 1e-6 below the estimate leaves no 'distance' warning (objective under 1e-11); one "
      "1e-4 below does (objective over 1e-9)",
      f7n_lo["objective"] < 1e-11 and not has(f7n_lo, "a distance remains") and f7n_hi["objective"] > 1e-9
      and has(f7n_hi, "a distance remains", "warning"), (f7n_lo["objective"], f7n_hi["objective"]))

# a flat criterion without the efficient weight: only the product of two parameters enters the simulator
rng = np.random.default_rng(71)
y_p = 2.0 * rng.standard_normal(500)
sh_p = [rng.standard_normal(500) for _ in range(5)]
st_p = lambda v: np.array([v.mean(), v.std(), ((v - v.mean()) ** 4).mean() / v.var() ** 2])   # noqa: E731
f_p = quiet(est.indirect_inference, lambda r, s: r[0] * r[1] * s, sh_p, y_p, st_p, [1.0, 1.0])
cr = f_p["starts"]["criterion"].to_numpy()
check("indirect_inference with the identity weight and a simulator in which only a product enters: the three starts "
      "end at different parameters with the same criterion (rel <= 1e-6), reported as a flat valley (warning), "
      "never as 'a local minimum with a higher criterion'; no standard errors",
      np.ptp(cr) <= 1e-6 * cr.min() and has(f_p, "ended at different parameters", "warning")
      and not has(f_p, "local minimum with a higher criterion") and bool(f_p["table"]["se"].isna().all()),
      (cr, [w["message"][:60] for w in f_p["warnings"]]))
# two answers with a Jacobian of full rank: the MA(1) and its non-invertible twin through the variance and two
# autocovariances (bounds that admit both; one start near each)
y_t = sim_ma1([0.5, 1.0], np.random.default_rng(73).standard_normal(1001))
sh_t = [np.random.default_rng(7300 + i).standard_normal(1001) for i in range(10)]
cs_t = [np.random.default_rng(7400 + i).standard_normal(1001) for i in range(100)]
f_t = quiet(est.indirect_inference, sim_ma1, sh_t, y_t, acv, [0.4, 1.0], cov_shocks=cs_t, names=["psi", "sigma"],
            bounds=[(-5, 5), (1e-6, None)], starts=[[2.2, 0.45]])
est_t = np.array(f_t["starts"]["estimate"].tolist())
check("indirect_inference, starts that end at different parameters with criteria within 3.84 (psi near 0.5 and "
      "near 2) and a Jacobian of full rank: the warning, and no standard error or p-value of J",
      est_t[:, 0].min() < 0.7 and est_t[:, 0].max() > 1.5 and np.ptp(f_t["starts"]["criterion"].to_numpy()) < 3.84
      and has(f_t, "ended at different parameters", "warning") and not has(f_t, "deficient rank")
      and np.linalg.matrix_rank(f_t["jacobian"], tol=1e-6) == 2 and bool(f_t["table"]["se"].isna().all())
      and np.isnan(f_t["j_p"]) and bool(f_t["distance_t"].isna().all()),
      (f_t["starts"], f_t["table"], [w["message"][:60] for w in f_t["warnings"]]))
f_pz = quiet(est.indirect_inference, sim_mean, sh_u, y_u, mean_stat, [0.0], cov=[[1.0 / n_u]])
f_pzs = quiet(est.indirect_inference, sim_mean, sh_u, y_u, mean_stat, [0.0], cov=[[1.0 / n_u]], starts=[[0.3]])
f_pzb = quiet(est.indirect_inference, sim_mean, sh_u, y_u, mean_stat, [0.0], cov=[[1.0 / n_u]], bounds=[(-0.1, None)])
check("indirect_inference with rho0 = 0: three default starts (0, -0.25, 0.25) and the notice, which says a nearer "
      "bound takes its place (with a lower bound of -0.1 the starts are 0, -0.1 and 0.25); no notice with starts=",
      np.allclose(np.array(f_pz["starts"]["start"].tolist()).ravel(), [0.0, -0.25, 0.25]) and has(f_pz, "equal to 0", "notice")
      and has(f_pz, "or to a bound that is nearer") and not has(f_pzs, "equal to 0")
      and np.allclose(np.array(f_pzb["starts"]["start"].tolist()).ravel(), [0.0, -0.1, 0.25], atol=1e-12),
      f_pz["starts"]["start"].tolist())

# the gap that separates "as low" from "a local minimum" is chi2(1) at 5% whatever alpha: read where it is used
_sf = est._starts_findings
gaps = []


def spy(rows, best, se, crit_gap, *a, **kw):
    gaps.append(crit_gap)
    return _sf(rows, best, se, crit_gap, *a, **kw)


est._starts_findings = spy
try:
    quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[], alpha=0.01)
    quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], cov=V7, bounds=B_AR, starts=[], alpha=0.01)
    # identity weight: a scale model that cannot match sd and mean |y| of a mixture at once (criterion not zero)
    y_mix = np.concatenate([y_p[:250], 5 * y_p[250:]])
    g_fit1 = quiet(est.indirect_inference, lambda r, s: r[0] * s, sh_p, y_mix,
                   lambda v: np.array([v.std(), np.abs(v).mean()]), [1.0], starts=[])
    g_fit2 = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], bounds=B_AR, starts=[])
finally:
    est._starts_findings = _sf
check("emm and indirect_inference (efficient weight) with alpha = 0.01: the criterion gap passed to the comparison "
      "of the starts is 3.8415, chi2(1) at 5%",
      len(gaps) == 4 and all(abs(g_ - 3.841458820694124) < 1e-12 for g_ in gaps[:2]), gaps)
check("indirect_inference without the efficient weight: the gap is 1e-6 of the best criterion when that is not "
      "zero (a model that cannot match: criterion 0.0277 and gap 2.77e-8), and 1e-10 of statistic'statistic when "
      "the criterion is zero (m = k: 1.6e-10 for statistics 0.80 and 0.98)",
      abs(gaps[2] / (1e-6 * g_fit1["objective"]) - 1) < 1e-9 and g_fit1["objective"] > 1e-3
      and abs(gaps[3] / (1e-10 * float(g_fit2["statistic"] @ g_fit2["statistic"])) - 1) < 1e-9
      and g_fit2["objective"] < 1e-12, (gaps[2:], g_fit1["objective"], g_fit2["objective"]))

# the search that does not converge (the rule "no number from an estimator that did not converge" rests on this)
i_nc = with_fit([False], est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V6, bounds=B_MA)
i_mx = with_fit([False, True, True], est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V6, bounds=B_MA,
                lower_first=True)
f6c = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V6, bounds=B_MA)
check("indirect_inference: when no search converges the result says so (converged False, the warning 'did not "
      "converge from any starting value', action not to report the numbers)",
      i_nc["converged"] is False and has(i_nc, "did not converge from any starting value", "warning")
      and any("do not report these numbers" in w["action"] for w in i_nc["warnings"]), i_nc["warnings"])
check("indirect_inference: a start that did not converge is not the answer even with the lowest criterion",
      i_mx["converged"] is True and np.allclose(i_mx["params"], f6c["params"], rtol=1e-6)
      and has(i_mx, "1 of 3 starting values did not converge", "notice")
      and i_mx["starts"]["criterion"].iloc[0] < i_mx["starts"]["criterion"].iloc[1], (i_mx["params"], i_mx["starts"]))

# distance_t when a statistic is matched exactly: y iid N(rho, 1); mean, variance and mean |y - mean| with a
# diagonal covariance; only the mean depends on rho, so its fitted distance has variance zero
rng = np.random.default_rng(72)
y_d = 0.3 + rng.standard_normal(400)
sh_d = [rng.standard_normal(400) for _ in range(4)]
st_d = lambda v: np.array([v.mean(), v.var(), np.abs(v - v.mean()).mean()])        # noqa: E731
f_d = quiet(est.indirect_inference, sim_mean, sh_d, y_d, st_d, [0.1], cov=np.diag([1 / 400, 2 / 400, 0.36 / 400]), starts=[[0.2]])
dt = f_d["distance_t"].to_numpy()
V_d = np.diag([2 / 400, 0.36 / 400]) * f_d["sim_factor"]
check("indirect_inference: distance_t is NaN for a statistic the estimate matches exactly (its distance has "
      "variance zero) and (data - simulated) / sqrt(variance x factor) for the two that do not depend on rho",
      np.isnan(dt[0]) and np.allclose(dt[1:], (f_d["statistic"] - f_d["simulated"]).to_numpy()[1:] / np.sqrt(np.diag(V_d)), rtol=1e-6)
      and abs(f_d["j"] - np.sum(dt[1:] ** 2)) < 1e-6, (dt, f_d["j"]))

# ============================================================================================ v2.12.18 (EST-02)
# emm that really did not converge, with m - k = 1: the optimizer itself is stopped early (scipy's least_squares
# with max_nfev = 2: a real state, not a relabelled result), and the printed line under the quasi-t is read.
def _shown18(f, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = f(*a, **kw)
    return r, buf.getvalue()


_ls18 = est.optimize.least_squares
_calls18 = []


def _ls_short18(fun, x0, **kw):
    kw["max_nfev"] = 2
    r = _ls18(fun, x0, **kw)
    _calls18.append(int(r.status))
    return r


est.optimize.least_squares = _ls_short18
try:
    e_s18, txt_s18 = _shown18(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.3, 2.0], theta=th1, bounds=B_AR, starts=[],
                              show=True)
finally:
    est.optimize.least_squares = _ls18
e_c18, txt_c18 = _shown18(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.3, 2.0], theta=th1, bounds=B_AR, starts=[], show=True)
_l_s18 = [ln for ln in txt_s18.splitlines() if ln.startswith("  m - k = 1")]
_l_c18 = [ln for ln in txt_c18.splitlines() if ln.startswith("  m - k = 1")]
_q_s18, _q_c18 = np.abs(e_s18["quasi_t"].to_numpy()), np.abs(e_c18["quasi_t"].to_numpy())
check("v2.12.18 emm stopped by the optimizer's own limit (least_squares with max_nfev = 2, status 0 in every call): "
      "converged False and the warning 'did not converge from any starting value'",
      len(_calls18) >= 1 and all(s == 0 for s in _calls18) and e_s18["converged"] is False
      and has(e_s18, "did not converge from any starting value", "warning"), (_calls18, e_s18["warnings"]))
check("v2.12.18 the same fit, m - k = 1, away from the optimum: the quasi-t are finite and differ (spread over 10% of "
      "the largest), and the one printed line says they differ and to read them with J, not 'every |t| is'",
      e_s18["j_df"] == 1 and bool(np.all(np.isfinite(_q_s18))) and np.ptp(_q_s18) > 0.1 * _q_s18.max()
      and len(_l_s18) == 1 and "but the |t| differ (a bound, no convergence, or a weight estimated at another point"
      in _l_s18[0] and "read them with J, not one by one" in _l_s18[0] and "every |t| is" not in txt_s18,
      (_q_s18, _l_s18))
check("v2.12.18 the same call left to converge: the estimates moved away from the stopped ones, every |quasi-t| is "
      "sqrt(J) (relative 1e-3) and the line gives that one size",
      e_c18["converged"] is True and float(np.max(np.abs(e_c18["params"].to_numpy() - e_s18["params"].to_numpy()))) > 1e-3
      and float(np.max(np.abs(_q_c18 - np.sqrt(e_c18["j"])))) <= 1e-3 * np.sqrt(e_c18["j"])
      and len(_l_c18) == 1 and f"every |t| is {np.mean(_q_c18):.2f} (one size" in _l_c18[0],
      (e_c18["params"].tolist(), e_s18["params"].tolist(), _q_c18, _l_c18))

# v2.12.18 (TST-07): the z of the wide-band check with m columns is the normal quantile whose tail is that of
# HAC_BAND_Z divided by m (3.585 with 8 columns). Two matrices found by a saved search (development repository,
# claude/scripts/v21218/busca_zm.py: seven iid columns and one AR(1) with 0.10, n 1500; seeds copied from its log)
# sit on each side: the first is flagged with that z and would not be with the tail divided by m^1.1 (z 3.639), the
# second is not flagged and would be with m^0.9. A mutant that changes the exponent lived since v2.12.0.
def _band_x18(seed):
    g = np.random.default_rng([2718, 10, seed])
    X = g.standard_normal((1500, 8))
    e = g.standard_normal(1500)
    for i in range(1, 1500):
        e[i] = 0.10 * e[i - 1] + np.sqrt(1 - 0.10 ** 2) * e[i]
    X[:, 3] = e
    return X


_bz_a18 = est._hac_band(_band_x18(162), None, "parzen", False)
_bz_b18 = est._hac_band(_band_x18(16), None, "parzen", False)
check("v2.12.18 _hac_band with 8 columns, the z of the family (tail of HAC_BAND_Z over m): a column whose excess is "
      "between the z of m and the z of m^1.1 is flagged (column 3, ratio 1.366, 15 lags), and one between the z of "
      "m^0.9 and the z of m is not",
      _bz_a18[0] is True and _bz_a18[1] == 3 and abs(_bz_a18[2] - 1.3661) < 5e-4 and _bz_a18[3] == 15
      and _bz_b18[0] is False, (_bz_a18, _bz_b18))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
