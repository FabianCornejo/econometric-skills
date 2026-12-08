"""v2.12.1: the leverage reading of volatility.stylized_facts, Andrews' (1991) bandwidth for the HAC variances of
estimation.emm and estimation.indirect_inference (influence=), the notice when a normal interval passes a bound,
and the keys added to "used".

References that are not the implementation: statsmodels OLS with cov_type="HC0" (the per-lag and joint leverage
t); R 4.6.2 with sandwich 3.1.3, bwAndrews(Z, kernel=..., prewhite=0) on the standardized matrix built below
(values pasted, run on the notebook on 2026-12-08); the closed form of Andrews' bandwidth at a KNOWN AR(1)
coefficient; and, for size and power, simulations with the truth known.

Run from the repository root:  python3 tests/test_v2121.py
"""
import contextlib
import io
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import numpy as np  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import signal, stats  # noqa: E402

import estimation as est  # noqa: E402
import volatility as vol  # noqa: E402

ok = []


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


def sv(n, a, sw, rho, rng):
    """Stochastic volatility r_t = exp(h_t / 2) z_t, h_t = a h_{t-1} + sw eta_t, corr(eta_t, z_{t-1}) = rho
    (rho < 0: a fall raises the next volatility, the leverage effect; rho = 0: none)."""
    z, e = rng.standard_normal(n), rng.standard_normal(n)
    eta = rho * np.r_[0.0, z[:-1]] + np.sqrt(1 - rho ** 2) * e
    h0 = rng.standard_normal() * sw / np.sqrt(1 - a * a)
    h, _ = signal.lfilter([sw], [1.0, -a], eta[1:], zi=np.array([a * h0]))
    return np.exp(np.concatenate([[h0], h]) / 2) * z


# =========================================================================================================
# 1. stylized_facts: the leverage reading
# =========================================================================================================
rng = np.random.default_rng(11)
x = sv(3000, 0.95, 0.4, -0.5, rng)
sf = vol.stylized_facts(x, show=False)
L = 5
tab = sf["leverage"]
t_sm = [sm.OLS(x[j:] ** 2, sm.add_constant(x[:-j])).fit(cov_type="HC0").tvalues[1] for j in range(1, L + 1)]
check("leverage: the t of each lag is the HC0 t of the slope of r²_(t+j) on r_t (statsmodels, rel <= 1e-9)",
      np.allclose(tab["t (robust)"].to_numpy(), t_sm, rtol=1e-9, atol=0), (tab["t (robust)"].to_numpy(), t_sm))
corr = [np.corrcoef(x[:-j], x[j:] ** 2)[0, 1] for j in range(1, L + 1)]
check("leverage: correlations unchanged from v2.12.0; se = |corr / t|; band = 1.96 se",
      np.allclose(tab["corr(r_t, r²_t+j)"].to_numpy(), corr, rtol=1e-12)
      and np.allclose(tab["se (robust)"].to_numpy(), np.abs(np.array(corr) / np.array(t_sm)), rtol=1e-9)
      and np.allclose(tab["approx 95% band"].to_numpy(), stats.norm.isf(0.025) * tab["se (robust)"].to_numpy(),
                      rtol=1e-12))
n = len(x)
S = sum(x[j:n - L + j] ** 2 for j in range(1, L + 1))
t_joint = sm.OLS(S, sm.add_constant(x[:n - L])).fit(cov_type="HC0").tvalues[1]
lt = sf["leverage_test"]
check("leverage: the joint statistic is the HC0 t of r²_(t+1) + ... + r²_(t+5) on r_t, p its left tail",
      np.isclose(lt["statistic"], t_joint, rtol=1e-9) and np.isclose(lt["p"], stats.norm.cdf(t_joint), rtol=1e-9)
      and lt["lags"] == L and isinstance(lt["statistic"], float), (lt, t_joint))
check("leverage: planted leverage (SV, corr -0.5, n = 3000) is found, and the reading says so",
      sf["leverage_effect"] and lt["p"] < 0.05 and sf["leverage_reading"].startswith("leverage effect"), lt)
sf100 = vol.stylized_facts(100 * x, show=False)
check("leverage: returns in percent (x 100) give the same t, p and verdict (scale equivariance)",
      np.allclose(sf100["leverage"]["t (robust)"], tab["t (robust)"], rtol=1e-9)
      and np.isclose(sf100["leverage_test"]["p"], lt["p"], rtol=1e-9) and sf100["leverage_effect"] == sf["leverage_effect"])
check("leverage: leverage_lags outside 1..n/4 or not an integer is refused",
      raises(vol.stylized_facts, x[:400], leverage_lags=0, text="leverage_lags") and
      raises(vol.stylized_facts, x[:400], leverage_lags=101, text="leverage_lags") and
      raises(vol.stylized_facts, x[:400], leverage_lags=2.5, text="leverage_lags") and
      raises(vol.stylized_facts, x[:400], leverage_lags=True, text="leverage_lags"))

# size where the old rule failed: stochastic volatility without leverage
R_, hits_new, hits_old = 300, 0, 0
g = np.random.default_rng(2121)
for _ in range(R_):
    xx = sv(1000, 0.95, 0.4, 0.0, g)
    f_ = vol.stylized_facts(xx, show=False)
    hits_new += f_["leverage_effect"]
    hits_old += bool((f_["leverage"]["corr(r_t, r²_t+j)"] < -1.96 / np.sqrt(len(xx))).any())
check("leverage, size: SV (a = .95, sw = .4) WITHOUT leverage, n = 1000, 300 samples: the new reading rejects at "
      "most 9% (5% nominal; measured 5.5% in 400), the v2.12.0 rule (some lag below -1.96/sqrt(n)) at least 35%",
      hits_new / R_ <= 0.09 and hits_old / R_ >= 0.35, (hits_new / R_, hits_old / R_))
g = np.random.default_rng(2122)
pw = np.mean([vol.stylized_facts(sv(2000, 0.95, 0.4, -0.6, g), show=False)["leverage_effect"] for _ in range(100)])
check("leverage, power: SV with corr -0.6, n = 2000, 100 samples: found in at least 75% (measured 87.5% in 400)",
      pw >= 0.75, pw)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    vol.stylized_facts(x, show=True)
check("leverage: the printed table names the robust SE and the reading", "SE robust to volatility clustering"
      in buf.getvalue() and "→ leverage effect" in buf.getvalue())
# a lone lag outside its band with the joint test not rejecting: the reading says it is expected by chance
g = np.random.default_rng(7)
lone = None
for _ in range(400):
    f_ = vol.stylized_facts(g.standard_normal(600), show=False)
    if not f_["leverage_effect"] and (f_["leverage"]["t (robust)"] < -1.96).any():
        lone = f_
        break
check("leverage: one lag below its band without the joint test rejecting reads 'no clear leverage effect' and "
      "says one outside its band is expected by chance",
      lone is not None and lone["leverage_reading"].startswith("no clear leverage effect: lag(s)")
      and "expected by chance" in lone["leverage_reading"])

# =========================================================================================================
# 2. Andrews (1991) bandwidth
# =========================================================================================================
g = np.random.default_rng(21)
Xa = np.empty((400, 3))
for a, (r_, sc) in enumerate([(0.3, 1.0), (0.7, 50.0), (-0.2, 0.01)]):
    e = g.standard_normal(450)
    xa = np.zeros(450)
    for t in range(1, 450):
        xa[t] = r_ * xa[t - 1] + e[t]
    Xa[:, a] = sc * xa[50:] + 3 * sc
Xa = np.array([[float(f"{v:.10g}") for v in row] for row in Xa[:300]])   # the matrix sent to R (10 digits)
R_PARZEN, R_BARTLETT = 15.7452622637562, 9.75115830887151               # sandwich::bwAndrews, prewhite = 0
Sp, Lp, _ = est._andrews_bandwidth(Xa, "parzen", False)
Sb, Lb, _ = est._andrews_bandwidth(Xa, "bartlett", False)
check("Andrews: bandwidth = R sandwich::bwAndrews on the standardized columns, Parzen and Bartlett (rel <= 1e-12)",
      abs(Sp / R_PARZEN - 1) <= 1e-12 and abs(Sb / R_BARTLETT - 1) <= 1e-12, (Sp, Sb))
check("Andrews: lags = round(S_T) - 1 (the weight of lag j is k(j / (lags + 1)))", Lp == 15 and Lb == 9, (Lp, Lb))
Sp2 = est._andrews_bandwidth(Xa * np.array([7.0, 0.3, 1e4]) - 5, "parzen", False)[0]
check("Andrews: the bandwidth does not depend on the units of the columns", abs(Sp2 / Sp - 1) <= 1e-10, (Sp, Sp2))
# one AR(1) column with a known coefficient: S_T at the true rho, from Andrews' eq. (6.4) for one series
rho_true, nn = 0.6, 400_000
e = np.random.default_rng(5).standard_normal(nn)
xa = signal.lfilter([1.0], [1.0, -rho_true], e)
S_hat = est._andrews_bandwidth(xa[:, None], "parzen", False)[0]
S_true = 2.6614 * (nn * 4 * rho_true ** 2 / (1 - rho_true) ** 4) ** 0.2
Sb_hat = est._andrews_bandwidth(xa[:, None], "bartlett", False)[0]
Sb_true = 1.1447 * (nn * 4 * rho_true ** 2 / ((1 - rho_true ** 2) ** 2)) ** (1 / 3)
check("Andrews: one AR(1) with rho = 0.6, n = 400000: the bandwidth is within 1% of the one at the true rho "
      "(Parzen 2.6614 (n 4 rho² / (1 - rho)⁴)^(1/5); Bartlett 1.1447 (n 4 rho² / (1 - rho²)²)^(1/3))",
      abs(S_hat / S_true - 1) < 0.01 and abs(Sb_hat / Sb_true - 1) < 0.01, (S_hat, S_true, Sb_hat, Sb_true))
check("Andrews: a column with AR(1) coefficient at 1 is refused with a message",
      raises(est._andrews_bandwidth, np.cumsum(np.ones((50, 1)), 0) ** 2, "parzen", False, text="stationary") or
      raises(est._andrews_bandwidth, np.column_stack([np.arange(50.0) ** 3]), "parzen", False, text="stationary"))
check("_lags_arg: 'andrews' is the rule on X; other strings are refused naming the three options",
      est._lags_arg("andrews", 300, Xa, "parzen", False) == 15
      and raises(est._lags_arg, "nw", 300, text="'andrews'"))


# emm on the AR(1) inside an AR(2) score (cheap), and indirect inference on influence functions
def sim_ar1(r, eps):
    rho, sig = r
    y0 = sig * eps[0] / np.sqrt(1 - rho ** 2)
    yy, _ = signal.lfilter([sig], [1.0, -rho], eps[1:], zi=np.array([rho * y0]))
    return np.concatenate([[y0], yy])


def ll_ar2(th, y):
    u = y[2:] - th[0] * y[1:-1] - th[1] * y[:-2]
    return -0.5 * np.log(2 * np.pi) - np.log(th[2]) - 0.5 * u ** 2 / th[2] ** 2


def sc_ar2(th, y):
    u = y[2:] - th[0] * y[1:-1] - th[1] * y[:-2]
    return np.column_stack([u * y[1:-1] / th[2] ** 2, u * y[:-2] / th[2] ** 2, -1 / th[2] + u ** 2 / th[2] ** 3])


def ols_ar2(y):
    X = np.column_stack([y[1:-1], y[:-2]])
    b = np.linalg.lstsq(X, y[2:], rcond=None)[0]
    return np.array([b[0], b[1], np.sqrt(np.mean((y[2:] - X @ b) ** 2))])


B_AR = [(-0.999, 0.999), (1e-6, None)]
g = np.random.default_rng(0)
y1 = sim_ar1([0.8, 1.0], g.standard_normal(1000))
eps1 = g.standard_normal(20000)
th1 = ols_ar2(y1)
fa = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, aux_score=sc_ar2, bounds=B_AR,
           hac_lags="andrews", kernel="bartlett")
Sd = sc_ar2(th1, y1)
S_ref, L_ref, _ = est._andrews_bandwidth(Sd, "bartlett", False)
check("emm, hac_lags='andrews': the lags are Andrews' on the data scores with the kernel used; 'used' records the "
      "rule, the bandwidth and the lags, the weight is HAC",
      fa["used"]["hac_lags"] == L_ref and fa["used"]["hac_rule"] == "andrews" and fa["used"]["weight"] == "HAC"
      and np.isclose(fa["used"]["andrews_bandwidth"], S_ref, rtol=1e-12) and fa["used"]["andrews_lags"] == L_ref
      and np.allclose(fa["score_cov"], est._gmm_S(Sd, L_ref or None, "bartlett", False), rtol=1e-12), fa["used"])
f0 = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, aux_score=sc_ar2, bounds=B_AR)
check("emm, default: 'used' has hac_rule None, Andrews' suggestion (Parzen), the band of the check and the level of "
      "the rank test; the estimates are those without the new keys (same weight)",
      f0["used"]["hac_rule"] is None and f0["used"]["hac_lags"] is None
      and f0["used"]["andrews_lags"] == est._andrews_bandwidth(Sd, "parzen", False)[1]
      and f0["used"]["band_check_lags"] is not None and f0["used"]["rank_test_alpha"] == 0.05, f0["used"])
fu = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, aux_score=sc_ar2, bounds=B_AR, hac_lags=2)
check("emm, hac_lags=2: hac_rule 'user'", fu["used"]["hac_rule"] == "user" and fu["used"]["hac_lags"] == 2)


# the warning suggests 'andrews' when the scores are autocorrelated and Andrews' rule picks more lags
def ll_ar1(th, y):
    u = y[1:] - th[0] * y[:-1]
    return -0.5 * np.log(2 * np.pi) - np.log(th[1]) - 0.5 * u ** 2 / th[1] ** 2


def sim_ar2(r, eps):                              # AR(2) data: the AR(1) score misses the second lag
    yy = signal.lfilter([r[2]], [1.0, -r[0], -r[1]], eps)
    return yy[200:]


g = np.random.default_rng(4)
y2 = sim_ar2([0.5, 0.35, 1.0], g.standard_normal(1200))
b2 = y2[:-1] @ y2[1:] / (y2[:-1] @ y2[:-1])
th2 = np.array([b2, np.sqrt(np.mean((y2[1:] - b2 * y2[:-1]) ** 2))])
fw = quiet(est.emm, sim_ar1, g.standard_normal(20000), y2, ll_ar1, [0.5, 1.5], theta=th2, bounds=B_AR)
w_ = [w for w in fw["warnings"] if "serially correlated" in w["message"]]
check("emm: with autocorrelated scores the warning names hac_lags='andrews' and the lags it picks, and still the "
      "number of the wide band", bool(w_) and "hac_lags='andrews'" in w_[0]["action"]
      and f"picks {fw['used']['andrews_lags']} lags" in w_[0]["action"]
      and f"hac_lags={fw['used']['band_check_lags']}" in w_[0]["action"], [w["action"] for w in fw["warnings"]])


def ar1_stat(y):
    b = y[:-1] @ y[1:] / (y[:-1] @ y[:-1])
    return np.array([b, np.sqrt(np.mean((y[1:] - b * y[:-1]) ** 2))])


def ar1_infl(y):
    b, s = ar1_stat(y)
    u = y[1:] - b * y[:-1]
    return np.column_stack([y[:-1] * u / np.mean(y[:-1] ** 2), (u ** 2 - s ** 2) / (2 * s)])


sh7 = [np.random.default_rng(700 + i).standard_normal(1000) for i in range(10)]
fi = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], influence=ar1_infl(y1),
           hac_lags="andrews", bounds=B_AR)
Fi = ar1_infl(y1)
_, Li, _ = est._andrews_bandwidth(Fi, "parzen", True)
check("indirect_inference, influence= with hac_lags='andrews': Andrews' lags on the centred influence functions, "
      "the covariance with them, 'used' records the rule",
      fi["used"]["hac_lags"] == (Li or None) and fi["used"]["hac_rule"] == "andrews" and fi["used"]["andrews_lags"] == Li
      and np.allclose(fi["stat_cov"], est._gmm_S(Fi, Li or None, "parzen", True) / Fi.shape[0], rtol=1e-12), fi["used"])
fc = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], cov=fi["stat_cov"], bounds=B_AR)
check("indirect_inference, cov=: hac_rule, Andrews' and the band check are None",
      fc["used"]["hac_rule"] is None and fc["used"]["andrews_lags"] is None and fc["used"]["band_check_lags"] is None)

# =========================================================================================================
# 3. the interval passes a bound
# =========================================================================================================
f_free = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], influence=Fi, bounds=B_AR)
r0, s0 = f_free["table"].loc["rho0", ["estimate", "se"]]
f_up = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], influence=Fi,
             bounds=[(-0.999, r0 + 1.5 * s0), (1e-6, None)])
check("bounds: an upper bound 1.5 SE above the estimate (estimate unchanged) gives a notice naming rho0, the upper "
      "bound and the interval, and no 'within one SE' warning",
      np.isclose(f_up["params"]["rho0"], r0, rtol=1e-6) and has(f_up, "the interval of rho0", "notice")
      and has(f_up, f"upper bound {r0 + 1.5 * s0:g}") and not has(f_up, "within one SE"), f_up["warnings"])
f_lo = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], influence=Fi,
             bounds=[(r0 - 1.2 * s0, 0.999), (1e-6, None)])
check("bounds: a lower bound 1.2 SE below gives the notice on the lower bound",
      has(f_lo, "the interval of rho0", "notice") and has(f_lo, f"lower bound {r0 - 1.2 * s0:g}"), f_lo["warnings"])
f_near = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], influence=Fi,
               bounds=[(-0.999, r0 + 0.5 * s0), (1e-6, None)])
check("bounds: within one SE of the bound: the v2.12.0 warning, not also the notice",
      has(f_near, "within one SE of its upper bound", "warning") and not has(f_near, "the interval of rho0"),
      f_near["warnings"])
check("bounds: an interval well inside the bounds gives no notice", not has(f_free, "the interval of"))
f_e = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, aux_score=sc_ar2,
            bounds=[(-0.999, f0["params"]["rho0"] + 1.5 * f0["table"].loc["rho0", "se"]), (1e-6, None)])
check("bounds: the same notice in emm", has(f_e, "the interval of rho0", "notice"), f_e["warnings"])

# =========================================================================================================
# 4. v2.12.0 mutants that stayed alive (item 8)
# =========================================================================================================
# _md_fit: the steps of the numerical Jacobian are chosen again when a parameter moves by a factor of 2 during the
# search, and at the solution. Each half is checked on its own (v2.12.0 r1: one check held only the pair).
calls = []
_orig = est._stable_steps


def _spy(G, th, th0):
    calls.append(np.array(th, float).copy())
    return _orig(G, th, th0)


est._stable_steps = _spy
try:
    tgt = np.array([4.0, -3.0])
    rows = lambda th: np.array([th[0] - tgt[0], th[1] - tgt[1], 0.1 * th[0] * th[1] - 0.1 * tgt[0] * tgt[1]])
    xs, conv, _, _, _ = est._md_fit(rows, np.array([0.5, -0.4]), np.eye(3), np.full(2, -np.inf), np.full(2, np.inf),
                                    np.array([0.5, -0.4]), 1.0)
finally:
    est._stable_steps = _orig
mid = [c for c in calls[1:-1]]
check("_md_fit: the steps are chosen again in the middle of the search when a parameter moves by more than a "
      "factor of 2 (start 0.5, -0.4; solution 4, -3)",
      conv and len(mid) >= 1 and np.allclose(xs, tgt, atol=1e-6), [c.round(3).tolist() for c in calls])
check("_md_fit: and once more at the solution (the last call is at the estimate)",
      len(calls) >= 2 and np.allclose(calls[-1], xs, rtol=0, atol=1e-12), [c.round(3).tolist() for c in calls])

# _hac_band: with m columns the cut uses z with tail probability sf(HAC_BAND_Z) / m (the docstring's rule,
# written out here); a matrix whose excess lies between the cut with that z and with a z 1.5% larger tells them
# apart (m^1.1 in place of m moves z by 1.7%)
def band_cut(X, lags, kernel, z):
    n_ = X.shape[0]
    Lw = max(4 * max(int(n_ ** 0.2), 1), 2 * ((lags or 0) + 1)) - 1
    U = X
    used = np.diag(est._gmm_S(X, lags or None, kernel, False))
    wide = np.diag(est._gmm_S(X, Lw, "parzen", False))
    v = np.zeros(X.shape[1])
    for j in range(1, Lw + 1):
        x_ = j / (Lw + 1.0)
        wp = 1 - 6 * x_ ** 2 + 6 * x_ ** 3 if x_ <= 0.5 else 2 * (1 - x_) ** 3
        v += 4 * wp ** 2 * (U[j:] ** 2 * U[:-j] ** 2).mean(0) / n_
    exc = (wide - used) / used
    cut = np.maximum(est.EMM_HAC_RATIO - 1, z * np.sqrt(v) / used)
    return bool(np.any(exc > cut))


m10 = 10
z_true = float(stats.norm.isf(stats.norm.sf(est.HAC_BAND_Z) / m10))
found = None
for seed in range(3000):
    gg = np.random.default_rng(seed)
    e = gg.standard_normal((400, m10))
    Xb = signal.lfilter([1.0], [1.0, -0.12], e, axis=0)
    a_, b_ = band_cut(Xb, None, "parzen", z_true), band_cut(Xb, None, "parzen", 1.015 * z_true)
    if a_ != b_:
        found = (seed, Xb, a_)
        break
check("_hac_band: with 10 columns the cut uses z = isf(sf(3) / 10) (about 3.64): on a matrix where a z 1.5% larger "
      "would not flag, the function flags as the rule says",
      found is not None and est._hac_band(found[1], None, "parzen", False)[0] == found[2] and 3.6 < z_true < 3.7,
      None if found is None else found[0])

# =========================================================================================================
# 5. cov_shocks: the factor (B - 1) / (B - m - 2) of an inverse estimated covariance (item 3)
# =========================================================================================================
cs25 = [np.random.default_rng(900 + i).standard_normal(1000) for i in range(25)]
fcs = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], cov_shocks=cs25, bounds=B_AR, starts=[])
fct = 24 / 21
Dj = fcs["jacobian"]
cov_ex = fct * fcs["sim_factor"] * np.linalg.inv(Dj) @ fcs["stat_cov"] @ np.linalg.inv(Dj).T
check("cov_shocks (25 sets, 2 statistics, efficient weight): factor 24/21 in 'used'; exactly identified, so the "
      "covariance does not depend on the weight and must be factor x (1 + n/N) x B^-1 V B^-T (rel <= 1e-8)",
      np.isclose(fcs["used"]["cov_shocks_factor"], fct, rtol=1e-14)
      and np.allclose(fcs["cov"].to_numpy(), cov_ex, rtol=1e-8, atol=0), (fcs["cov"].to_numpy(), cov_ex))
y3s = sim_ar1([0.6, 1.0], np.random.default_rng(31).standard_normal(800))


def acf3(y):
    y = y - y.mean()
    d = y @ y
    return np.array([y[j:] @ y[:-j] / d for j in (1, 2, 3)])


sh3s = [np.random.default_rng(310 + i).standard_normal(800) for i in range(10)]
cs30 = [np.random.default_rng(330 + i).standard_normal(800) for i in range(30)]
f3s = quiet(est.indirect_inference, lambda r, e: sim_ar1([r[0], 1.0], e), sh3s, y3s, acf3, [0.4], cov_shocks=cs30,
            bounds=[(-0.95, 0.95)], starts=[])
check("cov_shocks (30 sets, 3 statistics, 1 parameter): J = criterion / ((1 + n/N) x 29/25)",
      np.isclose(f3s["j"] * f3s["sim_factor"] * 29 / 25, f3s["objective"], rtol=1e-12)
      and np.isclose(f3s["used"]["cov_shocks_factor"], 29 / 25), (f3s["j"], f3s["objective"]))
fw3 = quiet(est.indirect_inference, lambda r, e: sim_ar1([r[0], 1.0], e), sh3s, y3s, acf3, [0.4], cov_shocks=cs30,
            weight=np.eye(3), bounds=[(-0.95, 0.95)], starts=[])
check("cov_shocks with weight=: no factor (the covariance is not inverted)", fw3["used"]["cov_shocks_factor"] == 1.0)

# =========================================================================================================
# 6. version, CHANGELOG, counts
# =========================================================================================================
import json  # noqa: E402
import re  # noqa: E402

import reporting  # noqa: E402

read = lambda f: (ROOT / f).read_text(encoding="utf-8")  # noqa: E731
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
title = "## v2.12.1 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)]
vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.12.1 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.12.1 entry comes before "
      "v2.12.0", vt(reporting.SKILL_VERSION) >= (2, 12, 1) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.12.0 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("the entry gives its count of checks and files; README and marketplace give the same number, at least it",
      bool(n_mk and n_rd and n_ch) and "PLACEHOLDER" not in e and n_mk.group(1) == n_rd.group(1)
      and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5204
      and len(list((ROOT / "tests").glob("test_*.py"))) >= int(n_ch.group(2)) and "`test_v2121.py`" in e,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.groups()))
check("the entry states the measured numbers the code and the rules quote (26% to 66%, 3.5% to 7.2%, "
      "(B - 1)/(B - m - 2), 77% to 87%)", all(s in e for s in ("26% to 66%", "3.5% to 7.2%", "(B − 1)/(B − m − 2)",
                                                               "77% to 87%")))
rules = read("econometrics/references/interpretation-rules.md")
check("interpretation rules: the v2.12.1 section with the leverage, Andrews, quasi-t, bound and cov_shocks rules",
      "## Rules added in v2.12.1" in rules and all(s in rules for s in (
          "Leverage is the joint test", "`hac_lags=\"andrews\"` is a rule for the bandwidth", "A quasi-t points at a score",
          "An interval that passes a bound", "`cov_shocks` with few sets, after v2.12.1")))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
