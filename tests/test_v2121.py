"""v2.12.1: the leverage reading of volatility.stylized_facts, Andrews' (1991) bandwidth for the HAC variances of
estimation.emm and estimation.indirect_inference (influence=), the notice when a normal interval passes a bound,
and the keys added to "used".

References that are not the implementation: statsmodels OLS with cov_type="HC3" (the per-lag and joint t of the
return-volatility correlations); R 4.6.2 with sandwich 3.1.3, bwAndrews(Z, kernel=..., prewhite=0) on the two
standardized matrices built below (values pasted, run on the notebook on 2026-12-08); the closed form of Andrews' bandwidth at a KNOWN AR(1)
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
    except Exception:                                  # any other exception is not the refusal being checked
        return False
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
x = sv(3000, 0.95, 0.4, -0.5, rng) + 0.05
sf = vol.stylized_facts(x, show=False)
L = 5
tab = sf["leverage"]
s2 = (x - x.mean()) ** 2
t_sm = [sm.OLS(s2[j:], sm.add_constant(x[:-j])).fit(cov_type="HC3").tvalues[1] for j in range(1, L + 1)]
check("leverage: the t of each lag is the HC3 t of the slope of (r - mean)²_(t+j) on r_t (statsmodels, rel <= 1e-9)",
      np.allclose(tab["t (robust)"].to_numpy(), t_sm, rtol=1e-9, atol=0), (tab["t (robust)"].to_numpy(), t_sm))
corr = [np.corrcoef(x[:-j], s2[j:])[0, 1] for j in range(1, L + 1)]
check("leverage: the correlations are those of r_t with (r - mean)²_(t+j); se = |corr / t|; band = 1.96 se",
      np.allclose(tab["corr(r_t, r²_t+j)"].to_numpy(), corr, rtol=1e-12)
      and np.allclose(tab["se (robust)"].to_numpy(), np.abs(np.array(corr) / np.array(t_sm)), rtol=1e-9)
      and np.allclose(tab["approx 95% band"].to_numpy(), stats.norm.isf(0.025) * tab["se (robust)"].to_numpy(),
                      rtol=1e-12))
n = len(x)
S = sum(s2[j:n - L + j] for j in range(1, L + 1))
t_joint = sm.OLS(S, sm.add_constant(x[:n - L])).fit(cov_type="HC3").tvalues[1]
lt = sf["leverage_test"]
check("leverage: the joint statistic is the HC3 t of (r - mean)²_(t+1) + ... + (r - mean)²_(t+5) on r_t, p its left "
      "tail", np.isclose(lt["statistic"], t_joint, rtol=1e-9) and np.isclose(lt["p"], stats.norm.cdf(t_joint), rtol=1e-9)
      and lt["lags"] == L and isinstance(lt["statistic"], float) and "HC3" in lt["method"], (lt, t_joint))
check("leverage: planted leverage (SV, corr -0.5, n = 3000) is found; the reading says what was tested (returns "
      "negatively correlated with later squared returns) and that skewed returns with GARCH dynamics give the same "
      "without an asymmetric response, naming sign_bias_test and asymmetry_lr",
      sf["leverage_effect"] and lt["p"] < 0.05
      and sf["leverage_reading"].startswith("returns are negatively correlated with later squared returns")
      and all(s in sf["leverage_reading"] for s in ("skewed returns with GARCH dynamics", "sign_bias_test",
                                                    "asymmetry_lr")), sf["leverage_reading"])
sf100 = vol.stylized_facts(100 * x, show=False)
check("leverage: returns in percent (x 100) give the same t, p and verdict (scale equivariance)",
      np.allclose(sf100["leverage"]["t (robust)"], tab["t (robust)"], rtol=1e-9)
      and np.isclose(sf100["leverage_test"]["p"], lt["p"], rtol=1e-9) and sf100["leverage_effect"] == sf["leverage_effect"])
sf_sh = vol.stylized_facts(x + 3.0, show=False)
check("leverage: adding a constant to the returns changes nothing (squares of r minus its mean; review r1: with r² a "
      "mean and autocorrelation read as leverage)",
      np.allclose(sf_sh["leverage"]["t (robust)"], tab["t (robust)"], rtol=1e-8)
      and np.allclose(sf_sh["leverage"]["corr(r_t, r²_t+j)"], corr, rtol=1e-8)
      and np.isclose(sf_sh["leverage_test"]["statistic"], lt["statistic"], rtol=1e-8))
check("leverage: leverage_lags outside 1..n/4 or not an integer is refused",
      raises(vol.stylized_facts, x[:400], leverage_lags=0, text="leverage_lags") and
      raises(vol.stylized_facts, x[:400], leverage_lags=101, text="leverage_lags") and
      raises(vol.stylized_facts, x[:400], leverage_lags=2.5, text="leverage_lags") and
      raises(vol.stylized_facts, x[:400], leverage_lags=True, text="leverage_lags"))
x_a = np.random.default_rng(12).standard_normal(800)
p_a = vol.stylized_facts(x_a, show=False)["leverage_test"]["p"]
check("leverage: the verdict uses alpha: the same sample (p between 0.02 and 0.98) is 'yes' with alpha just above "
      "its p and 'no' with alpha just below",
      0.02 < p_a < 0.98 and vol.stylized_facts(x_a, alpha=p_a + 0.01, show=False)["leverage_effect"]
      and not vol.stylized_facts(x_a, alpha=p_a - 0.01, show=False)["leverage_effect"], p_a)

# size where the old rule failed: stochastic volatility without leverage
R_, hits_new, hits_old = 300, 0, 0
g = np.random.default_rng(2121)
for _ in range(R_):
    xx = sv(1000, 0.95, 0.4, 0.0, g)
    f_ = vol.stylized_facts(xx, show=False)
    hits_new += f_["leverage_effect"]
    hits_old += any(np.corrcoef(xx[:-j], xx[j:] ** 2)[0, 1] < -1.96 / np.sqrt(len(xx)) for j in range(1, 6))
check("leverage, size: SV (a = .95, sw = .4) WITHOUT leverage, n = 1000, 300 samples: the new test rejects at most "
      "8.5% (5% nominal), the v2.12.0 rule (some corr(r_t, r²_(t+j)) below -1.96/sqrt(n)) at least 35%",
      hits_new / R_ <= 0.085 and hits_old / R_ >= 0.35, (hits_new / R_, hits_old / R_))
g = np.random.default_rng(2122)
pw = np.mean([vol.stylized_facts(sv(2000, 0.95, 0.4, -0.6, g), show=False)["leverage_effect"] for _ in range(100)])
check("leverage, power: SV with corr -0.6, n = 2000, 100 samples: found in at least 75%", pw >= 0.75, pw)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    vol.stylized_facts(x, show=True)
check("leverage: the printed table names the robust SE and the reading", "SE robust to volatility clustering"
      in buf.getvalue() and "→ returns are negatively correlated with later squared returns" in buf.getvalue())
# a lone lag outside its band with the joint test not rejecting; and a lag ABOVE its band is not a lone lag
g = np.random.default_rng(7)
lone = above = None
for _ in range(600):
    f_ = vol.stylized_facts(g.standard_normal(600), show=False)
    tt = f_["leverage"]["t (robust)"]
    if lone is None and not f_["leverage_effect"] and (tt < -1.96).any():
        lone = f_
    if above is None and not f_["leverage_effect"] and (tt > 1.96).any() and not (tt < -1.96).any():
        above = f_
    if lone is not None and above is not None:
        break
check("leverage: one lag below its band without the joint test rejecting reads 'no clear negative correlation ...: "
      "lag(s)' and gives the chance of that with no correlation (12% with 5 lags = 1 - 0.975^5)",
      lone is not None and lone["leverage_reading"].startswith("no clear negative correlation between returns and "
                                                               "later squared returns: lag(s)")
      and "in about 12% of samples" in lone["leverage_reading"], None if lone is None else lone["leverage_reading"])
check("leverage: a lag ABOVE its band (positive) is not named as a lag below it",
      above is not None and "lag(s)" not in above["leverage_reading"], None if above is None else above["leverage_reading"])
g = np.random.default_rng(8)
x_ar = signal.lfilter([1.0], [1.0, -0.3], g.standard_normal(2000))
check("leverage: when Ljung-Box on r rejects (AR(1) returns, phi = 0.3) the reading says the level of the test does "
      "not hold and to model the mean first; with iid returns it does not say so; the note follows alpha (none with "
      "alpha = 1e-60, below that sample's Ljung-Box p)",
      "Ljung-Box on r rejects" in vol.stylized_facts(x_ar, show=False)["leverage_reading"]
      and "Ljung-Box" not in vol.stylized_facts(x_a, show=False)["leverage_reading"]
      and "Ljung-Box" not in vol.stylized_facts(x_ar, alpha=1e-60, show=False)["leverage_reading"])
x_cl = None
for seed_ in range(300):                # volatility clustering, Ljung-Box on r not rejecting, on r² rejecting
    xx = sv(500, 0.95, 0.4, 0.0, np.random.default_rng(9000 + seed_))
    f_ = vol.stylized_facts(xx, show=False)
    pf = f_["facts"].set_index("fact")["p"]
    if pf.filter(like="Ljung-Box on r (").iloc[0] > 0.3 and pf.filter(like="Ljung-Box on r² (").iloc[0] < 0.001:
        x_cl = f_
        break
check("leverage: the note is about Ljung-Box on r, not on r²: a sample with clustering (r² rejects) whose returns "
      "pass Ljung-Box has no note", x_cl is not None and "Ljung-Box" not in x_cl["leverage_reading"])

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
Sp, Lp, _, _ = est._andrews_bandwidth(Xa, "parzen")
Sb, Lb, _, _ = est._andrews_bandwidth(Xa, "bartlett")
check("Andrews: bandwidth = R sandwich::bwAndrews on the standardized columns, Parzen and Bartlett (rel <= 1e-12)",
      abs(Sp / R_PARZEN - 1) <= 1e-12 and abs(Sb / R_BARTLETT - 1) <= 1e-12, (Sp, Sb))
check("Andrews: lags = round(S_T) - 1 (the weight of lag j is k(j / (lags + 1)))", Lp == 15 and Lb == 9, (Lp, Lb))
Sp2 = est._andrews_bandwidth(Xa * np.array([7.0, 0.3, 1e4]) - 5, "parzen")[0]
check("Andrews: the bandwidth does not depend on the units of the columns", abs(Sp2 / Sp - 1) <= 1e-10, (Sp, Sp2))
# one AR(1) column with a known coefficient: S_T at the true rho, from Andrews' eq. (6.4) for one series
rho_true, nn = 0.6, 400_000
e = np.random.default_rng(5).standard_normal(nn)
xa = signal.lfilter([1.0], [1.0, -rho_true], e)
S_hat = est._andrews_bandwidth(xa[:, None], "parzen")[0]
S_true = 2.6614 * (nn * 4 * rho_true ** 2 / (1 - rho_true) ** 4) ** 0.2
Sb_hat = est._andrews_bandwidth(xa[:, None], "bartlett")[0]
Sb_true = 1.1447 * (nn * 4 * rho_true ** 2 / ((1 - rho_true ** 2) ** 2)) ** (1 / 3)
check("Andrews: one AR(1) with rho = 0.6, n = 400000: the bandwidth is within 1% of the one at the true rho "
      "(Parzen 2.6614 (n 4 rho² / (1 - rho)⁴)^(1/5); Bartlett 1.1447 (n 4 rho² / (1 - rho²)²)^(1/3))",
      abs(S_hat / S_true - 1) < 0.01 and abs(Sb_hat / Sb_true - 1) < 0.01, (S_hat, S_true, Sb_hat, Sb_true))
check("Andrews: a column with AR(1) coefficient at or beyond 1 is refused naming stationarity; a constant column, "
      "naming that it does not vary",
      raises(est._andrews_bandwidth, np.exp(np.arange(50.0) / 10)[:, None], "parzen", text="stationary")
      and raises(est._andrews_bandwidth, np.column_stack([xa[:50], np.ones(50)]), "parzen", text="does not vary"))
check("_lags_arg: 'andrews' is the rule on X; without X it is refused with a message; other strings are refused "
      "naming the three options",
      est._lags_arg("andrews", 300, Xa, "parzen") == 15 and raises(est._lags_arg, "andrews", 300, text="needs the columns")
      and raises(est._lags_arg, "nw", 300, text="'andrews'"))
# a second design against R (review r1): a deterministic matrix both languages build (sines, four AR recursions)
tt = np.arange(1, 241, dtype=float)
Xd = np.empty((240, 4))
for a_, (r_, sc) in enumerate([(0.5, 1.0), (-0.3, 100.0), (0.85, 0.01), (0.1, 5.0)]):
    e_ = np.sin(tt * (0.7 + 0.31 * (a_ + 1))) + np.cos(tt * tt * 0.013 * (a_ + 1))
    xd, prev = np.empty(240), 0.0
    for i_ in range(240):
        prev = r_ * prev + e_[i_]
        xd[i_] = prev
    Xd[:, a_] = sc * xd + 3 * sc
check("Andrews: a second design, four columns: R sandwich::bwAndrews gives 21.5252053329192 (Parzen) and "
      "12.430998871605 (Bartlett) (rel <= 1e-11)",
      abs(est._andrews_bandwidth(Xd, "parzen")[0] / 21.5252053329192 - 1) <= 1e-11
      and abs(est._andrews_bandwidth(Xd, "bartlett")[0] / 12.430998871605 - 1) <= 1e-11,
      (est._andrews_bandwidth(Xd, "parzen")[0], est._andrews_bandwidth(Xd, "bartlett")[0]))
# the lags stop at n/4 and at 0 (review r1)
x99 = signal.lfilter([1.0], [1.0, -0.99], np.random.default_rng(5).standard_normal(500))
S99, L99, r99, raw99 = est._andrews_bandwidth(x99[:, None], "parzen")
x0 = np.tile([1.0, 1.0, -1.0, -1.0], 100)[:397]                       # lag-1 autocorrelation exactly 0: S_T = 0
S0, L0, _, raw0 = est._andrews_bandwidth(x0[:, None], "parzen")
check("Andrews: with an AR(1) coefficient near 0.99 and n = 500 the rule asks for hundreds of lags and the lags "
      "stop at n/4 = 125; with a column of zero autocorrelation S_T is 0 and the lags are 0, not -1",
      raw99 > 400 and L99 == 125 and r99[0] > 0.98 and S99 > 400 and S0 < 0.5 and L0 == 0 and raw0 == 0,
      (S99, L99, raw99, S0, L0))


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
S_ref, L_ref, rho_ref, _ = est._andrews_bandwidth(Sd, "bartlett")
check("emm, hac_lags='andrews': the lags are Andrews' on the data scores with the kernel used; 'used' records the "
      "rule, the bandwidth and the lags, the weight is HAC",
      fa["used"]["hac_lags"] == L_ref and fa["used"]["hac_rule"] == "andrews" and fa["used"]["weight"] == "HAC"
      and np.isclose(fa["used"]["andrews_bandwidth"], S_ref, rtol=1e-12) and fa["used"]["andrews_lags"] == L_ref
      and np.allclose(fa["used"]["andrews_rho"], rho_ref, rtol=1e-12) and len(fa["used"]["andrews_rho"]) == 3
      and np.allclose(fa["score_cov"], est._gmm_S(Sd, L_ref or None, "bartlett", False), rtol=1e-12), fa["used"])
f0 = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, aux_score=sc_ar2, bounds=B_AR)
check("emm, default: 'used' has hac_rule None, Andrews' suggestion (Parzen), the band of the check and the level of "
      "the rank test; the estimates are those without the new keys (same weight)",
      f0["used"]["hac_rule"] is None and f0["used"]["hac_lags"] is None
      and f0["used"]["andrews_lags"] == est._andrews_bandwidth(Sd, "parzen")[1]
      and f0["used"]["band_check_lags"] is not None and f0["used"]["rank_test_alpha"] == 0.05, f0["used"])
fu = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, aux_score=sc_ar2, bounds=B_AR, hac_lags=2)
fau = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, aux_score=sc_ar2, bounds=B_AR, hac_lags="auto")
fhi = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, aux_score=sc_ar2, bounds=B_AR, hac_lags=200)
check("emm: hac_rule is 'user' with hac_lags=2 and 'auto' with hac_lags='auto'; with 200 lags and n = 998 the "
      "wide-band check is not made and band_check_lags is None",
      fu["used"]["hac_rule"] == "user" and fu["used"]["hac_lags"] == 2 and fau["used"]["hac_rule"] == "auto"
      and fhi["used"]["band_check_lags"] is None and fu["used"]["band_check_lags"] is not None,
      (fu["used"], fau["used"]["hac_rule"], fhi["used"]["band_check_lags"]))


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


A_w = fw["used"]["andrews_lags"]
acts = lambda f: [w["action"] for w in f["warnings"] if "serially correlated" in w["message"]]  # noqa: E731
f_eq = quiet(est.emm, sim_ar1, np.random.default_rng(40).standard_normal(20000), y2, ll_ar1, [0.5, 1.5], theta=th2,
             bounds=B_AR, hac_lags=A_w)
f_lt = quiet(est.emm, sim_ar1, np.random.default_rng(40).standard_normal(20000), y2, ll_ar1, [0.5, 1.5], theta=th2,
             bounds=B_AR, hac_lags=A_w - 1)
check("emm: the warning names 'andrews' only when Andrews' rule picks MORE lags than those used: with one lag fewer "
      "than Andrews' it does, with exactly Andrews' lags (the warning is still there) it does not",
      A_w >= 2 and len(acts(f_lt)) == 1 and "hac_lags='andrews'" in acts(f_lt)[0]
      and len(acts(f_eq)) == 1 and "andrews" not in acts(f_eq)[0], (A_w, acts(f_lt), acts(f_eq)))

# Andrews asks for more than n/4 lags (review r1): its own warning, and the other warning does not recommend it
sim_loc = lambda r, e: r[0] + r[1] * e                                              # noqa: E731
ll_n = lambda th, d: -0.5 * np.log(2 * np.pi) - np.log(th[1]) - 0.5 * (d - th[0]) ** 2 / th[1] ** 2   # noqa: E731
kw99 = dict(theta0=[5.0, 3.0], bounds=[None, (1e-6, None)])
eps99 = np.random.default_rng(6).standard_normal(10000)
f99 = quiet(est.emm, sim_loc, eps99, 5 + x99, ll_n, [4.0, 2.0], **kw99)
f99a = quiet(est.emm, sim_loc, eps99, 5 + x99, ll_n, [4.0, 2.0], hac_lags="andrews", **kw99)
check("emm, a score with AR(1) near 0.99, n = 500: hac_lags='andrews' uses n/4 = 125 lags and warns that the rule "
      "asked for more (naming the score, its coefficient and that no bandwidth settles it); 'used' keeps the "
      "bandwidth before the cap; without lags, the serial-correlation warning does not recommend 'andrews' and a "
      "notice says why; a fit within the cap has neither",
      f99a["used"]["hac_lags"] == 125 and f99a["used"]["andrews_lags"] == 125 and f99a["used"]["andrews_bandwidth"] > 400
      and has(f99a, "Andrews' rule asks for", "warning") and has(f99a, "more than n/4 = 125")
      and has(f99a, "125 lags were used") and any("no bandwidth settles" in w["action"] for w in f99a["warnings"])
      and len(acts(f99)) == 1 and "andrews" not in acts(f99)[0] and not has(f99, "Andrews' rule asks for", "warning")
      and has(f99, "Andrews' rule asks for", "notice") and has(f99, "would stop at 125 lags")
      and has(f99, "it is not suggested here") and not has(fa, "Andrews' rule asks for"),
      [w["message"][:90] for w in f99a["warnings"]] + acts(f99))
# a score that is not stationary (AR(1) coefficient above 1): nothing from Andrews in 'used', and 'andrews' refused
trend = lambda m_: (lambda v: v - v.mean())(np.exp(np.arange(m_) / (m_ / 13)))      # noqa: E731
sc_tr = lambda th, d: np.column_stack([d - th[0], trend(len(d))])                    # noqa: E731
y_tr = 2 + np.random.default_rng(1).standard_normal(400)
kw_tr = dict(theta=[y_tr.mean(), 0.0], aux_score=sc_tr)
f_tr = quiet(est.emm, lambda r, e: r[0] + e, np.random.default_rng(2).standard_normal(8000), y_tr,
             lambda th, d: -0.5 * (d - th[0]) ** 2, [1.5], **kw_tr)
check("emm, a score with AR(1) coefficient above 1: andrews_lags None, andrews_bandwidth and andrews_rho NaN, and "
      "hac_lags='andrews' is refused naming stationarity",
      f_tr["used"]["andrews_lags"] is None and np.isnan(f_tr["used"]["andrews_bandwidth"])
      and len(f_tr["used"]["andrews_rho"]) == 2 and all(np.isnan(v) for v in f_tr["used"]["andrews_rho"])
      and raises(est.emm, lambda r, e: r[0] + e, np.random.default_rng(2).standard_normal(8000), y_tr,
                 lambda th, d: -0.5 * (d - th[0]) ** 2, [1.5], hac_lags="andrews", text="stationary", **kw_tr),
      f_tr["used"])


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
_, Li, _, _ = est._andrews_bandwidth(Fi, "parzen")
check("indirect_inference, influence= with hac_lags='andrews': Andrews' lags on the centred influence functions, "
      "the covariance with them, 'used' records the rule",
      fi["used"]["hac_lags"] == (Li or None) and fi["used"]["hac_rule"] == "andrews" and fi["used"]["andrews_lags"] == Li
      and np.allclose(fi["stat_cov"], est._gmm_S(Fi, Li or None, "parzen", True) / Fi.shape[0], rtol=1e-12), fi["used"])
fc = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], cov=fi["stat_cov"], bounds=B_AR)
check("indirect_inference, cov=: hac_rule, Andrews' and the band check are None",
      fc["used"]["hac_rule"] is None and fc["used"]["andrews_lags"] is None and fc["used"]["band_check_lags"] is None
      and fc["used"]["andrews_rho"] is None and isinstance(fi["used"]["andrews_rho"], list)
      and len(fi["used"]["andrews_rho"]) == 2)
y99 = sim_ar1([0.99, 1.0], np.random.default_rng(77).standard_normal(600))
m_stat = lambda y: np.array([y.mean()])                                            # noqa: E731
sh99 = [np.random.default_rng(770 + i).standard_normal(600) for i in range(5)]
fi99 = quiet(est.indirect_inference, lambda r, e: r[0] + sim_ar1([0.99, 1.0], e), sh99, y99, m_stat, [0.0],
             influence=y99, hac_lags="andrews", starts=[])
fi99n = quiet(est.indirect_inference, lambda r, e: r[0] + sim_ar1([0.99, 1.0], e), sh99, y99, m_stat, [0.0],
              influence=y99, starts=[])
check("indirect_inference, influence= with a contribution of AR(1) near 0.99: hac_lags='andrews' uses n/4 = 150 lags "
      "and warns that the rule asked for more and that 150 were used; without lags the serial-correlation warning "
      "does not recommend 'andrews' and a notice says why; an ordinary fit with 'andrews' has neither",
      fi99["used"]["hac_lags"] == 150 and has(fi99, "Andrews' rule asks for", "warning")
      and has(fi99, "the contribution of stat0") and has(fi99, "150 lags were used")
      and len(acts(fi99n)) == 1 and "andrews" not in acts(fi99n)[0] and has(fi99n, "Andrews' rule asks for", "notice")
      and not has(fi99n, "Andrews' rule asks for", "warning") and has(fi99n, "it is not suggested here")
      and not has(fi, "Andrews' rule asks for"), [w["message"][:90] for w in fi99["warnings"] + fi99n["warnings"]])
# the rules of the suggestion, of hac_rule and of 'used', in indirect_inference (review r2: tested only in emm)
ar_ = lambda phi, n_, seed: signal.lfilter([1.0], [1.0, -phi], np.random.default_rng(seed).standard_normal(n_ + 200))[200:]  # noqa: E731,E501
sh_m = [np.random.default_rng(500 + i).standard_normal(1200) for i in range(5)]
ii_m = lambda y_, **kw: quiet(est.indirect_inference, lambda r, e: r[0] + e[200:], sh_m, y_, m_stat, [0.0],  # noqa: E731
                              influence=y_, starts=[], **kw)
y_p, y_n = ar_(0.6, 1000, 50), ar_(-0.5, 1000, 51)
y_s = signal.lfilter([1.0], [1.0, 0, 0, 0, -0.8], np.random.default_rng(52).standard_normal(1200))[200:]   # seasonal
f_p, f_pa, f_n, f_s = ii_m(y_p), ii_m(y_p, hac_lags="auto"), ii_m(y_n), ii_m(y_s)
A_s = f_s["used"]["andrews_lags"]
f_s_eq = ii_m(y_s, hac_lags=A_s) if A_s else f_s
check("indirect_inference: the serial-correlation warning names 'andrews' when Andrews' rule picks more lags than "
      "those used (AR(1) contributions, without lags and with 'auto'), and not when it picks the same (a seasonal "
      "series whose lag-1 autocorrelation is small: Andrews asks for few lags, the wide band still warns)",
      len(acts(f_p)) == 1 and "hac_lags='andrews'" in acts(f_p)[0] and f"picks {f_p['used']['andrews_lags']} lags" in acts(f_p)[0]
      and len(acts(f_pa)) == 1 and "hac_lags='andrews'" in acts(f_pa)[0]
      and 1 <= A_s <= 6 and len(acts(f_s_eq)) == 1 and "andrews" not in acts(f_s_eq)[0],
      (A_s, acts(f_p), acts(f_s_eq)))
check("indirect_inference: hac_rule is 'auto' with hac_lags='auto', 'user' with a number, None without; andrews_rho "
      "is the AR(1) coefficient of each contribution with its sign (negative for an AR(1) of -0.5)",
      f_pa["used"]["hac_rule"] == "auto" and f_p["used"]["hac_rule"] is None
      and ii_m(y_p, hac_lags=3)["used"]["hac_rule"] == "user"
      and np.allclose(f_n["used"]["andrews_rho"], est._andrews_bandwidth(y_n[:, None], "parzen")[2], rtol=1e-12)
      and -0.6 < f_n["used"]["andrews_rho"][0] < -0.4, (f_pa["used"], f_n["used"]["andrews_rho"]))
tr_i = (lambda v: v - v.mean())(np.exp(np.arange(1000) / (1000 / 13)))
kw_ns = dict(influence=np.column_stack([y_p, tr_i]), starts=[])
f_ns = quiet(est.indirect_inference, lambda r, e: r[0] + e[200:], sh_m, y_p, lambda v: np.array([v.mean(), v.var()]),
             [0.0], **kw_ns)
check("indirect_inference, a contribution with AR(1) coefficient above 1: andrews_lags None, bandwidth and rho NaN, "
      "and hac_lags='andrews' is refused naming stationarity",
      f_ns["used"]["andrews_lags"] is None and np.isnan(f_ns["used"]["andrews_bandwidth"])
      and isinstance(f_ns["used"]["andrews_rho"], list) and len(f_ns["used"]["andrews_rho"]) == 2
      and all(np.isnan(v) for v in f_ns["used"]["andrews_rho"])
      and raises(est.indirect_inference, lambda r, e: r[0] + e[200:], sh_m, y_p, lambda v: np.array([v.mean(), v.var()]),
                 [0.0], hac_lags="andrews", text="stationary", **kw_ns), f_ns["used"])
# the capped finding names the column that asks for the lags, not the largest |rho| (review r2)
X2 = np.column_stack([ar_(0.97, 400, 3), ar_(-0.985, 400, 4)])
S2_, L2_, rho2_, raw2_ = est._andrews_bandwidth(X2, "parzen")
only_pos, only_neg = est._andrews_bandwidth(X2[:, :1], "parzen")[3], est._andrews_bandwidth(X2[:, 1:], "parzen")[3]
fnd = lambda lv, msg, act: {"level": lv, "message": msg, "action": act}              # noqa: E731
msg_p = est._andrews_capped(["POS", "NEG"], rho2_, raw2_, L2_, True, "parzen", fnd)
msg_b = est._andrews_capped(["POS", "NEG"], rho2_, raw2_, L2_, False, "bartlett", fnd)
check("Andrews, two columns with AR(1) coefficients near 0.96 and -0.99 (n = 400): alone the positive one asks for "
      "over 100 lags and the negative one for under 15; the finding names the positive one with either kernel, as "
      "a warning when the lags were used and a notice otherwise",
      abs(rho2_[1]) > abs(rho2_[0]) and only_pos > 100 and only_neg < 15 and raw2_ > L2_ == 100
      and "(POS has an AR(1) coefficient of 0.9" in msg_p["message"] and msg_p["level"] == "warning"
      and "(POS has" in msg_b["message"] and msg_b["level"] == "notice", (rho2_, only_pos, only_neg, msg_p["message"]))
# which column weighs most depends on the kernel: the term of alpha is rho²/(1 - rho)⁴ for Bartlett and that times
# ((1 + rho)/(1 - rho))² for Parzen (innovation variance 1 - rho²); with rho = 0.1 and -0.5 they disagree
t_b = lambda r: r ** 2 / (1 - r) ** 4                                              # noqa: E731
t_p = lambda r: t_b(r) * ((1 + r) / (1 - r)) ** 2                                  # noqa: E731
check("Andrews, the column named follows the kernel's term of alpha: with rho = (0.1, -0.5) Parzen names the first "
      "column and Bartlett the second (terms written here)",
      t_p(0.1) > t_p(-0.5) and t_b(-0.5) > t_b(0.1)
      and "(A has" in est._andrews_capped(["A", "B"], [0.1, -0.5], 9, 5, True, "parzen", fnd)["message"]
      and "(B has" in est._andrews_capped(["A", "B"], [0.1, -0.5], 9, 5, True, "bartlett", fnd)["message"])
check("Andrews: fewer than 8 rows, a NaN, or a column constant up to rounding are refused with a message",
      raises(est._andrews_bandwidth, np.arange(7.0)[:, None] ** 2, "parzen", text="at least 8 rows")
      and raises(est._andrews_bandwidth, np.r_[np.nan, xa[:50]][:, None], "parzen", text="finite")
      and raises(est._andrews_bandwidth, (1 + 1e-17 * np.arange(200.0))[:, None], "parzen", text="does not vary"))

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
check("_hac_band, only the adjustment for the number of columns (the rest of the rule is rewritten here from the "
      "code, so this check does not validate it): with 10 columns the cut uses z = isf(sf(3) / 10), about 3.64; on a "
      "matrix where a z 1.5% larger would not flag, the function flags",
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
doc_sf = " ".join(vol.stylized_facts.__doc__.split())
doc_emm = " ".join(est.emm.__doc__.split())
check("the entry, the docstrings and the rules state the same measured numbers (3.2% to 6.6%; 9% to 92% for the "
      "skewed symmetric GARCH; (B - 1)/(B - m - 2); 77% to 87%; 67% to 80% and 90% to 97% with n = 20000)",
      all(s in e for s in ("3.2% to 6.6%", "9% (n = 100) to 92% (n = 5000)", "(B − 1)/(B − m − 2)", "77% to 87%",
                           "67% to 80%", "90% to 97%"))
      and all(s in doc_sf for s in ("3.2% to 6.6%", "9% of samples with n = 100", "92% with 5000"))
      and all(s in doc_emm for s in ("77% to 87%", "67% to 80%", "90% to 97%", "was not established")))
rules = read("econometrics/references/interpretation-rules.md")
check("interpretation rules: the v2.12.1 section with the leverage, Andrews, quasi-t, bound and cov_shocks rules",
      "## Rules added in v2.12.1" in rules and all(s in rules for s in (
          "A negative correlation between returns and later volatility is not yet a leverage effect",
          "`hac_lags=\"andrews\"` is a rule for the bandwidth", "A quasi-t points at a score",
          "An interval that passes a bound", "`cov_shocks` with few sets, after v2.12.1")))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
