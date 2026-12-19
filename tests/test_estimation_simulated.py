"""
estimation.py: estimation by simulation (v2.12.0): emm (Gallant and Tauchen 1996) and indirect_inference
(Gourieroux, Monfort and Renault 1993; Smith 1993; with chosen moments, Duffie and Singleton 1993).

References, none of them the implementation:
  - the numbers printed in the QuantEcon lecture "Which Moments to Match?" (QuantEcon/lecture-python.myst, commit
    cc3b8563583c26f2385cdfc0db878d575ad628ca, lectures/gallant_tauchen.md; page read on 2026-12-06): an AR(1) inside
    an AR(2), a stochastic volatility model with a GARCH(1,1) score generator, the constant-volatility null with its
    quasi-t-ratios, and the exercise with serially correlated scores (outer product and Parzen weights). The
    lecture states no licence: nothing of its code is here. Simulators, likelihoods and scores below are ours; the
    design (seeds, sizes, parameters, order of the draws, starting values) is the lecture's;
  - closed forms written here: the expectation of the AR(2) score under an AR(1) from its autocovariances, the
    maximum likelihood standard errors of the AR(1), the Yule-Walker binding function of an MA(1) in an AR(3), the
    HAC double sum with Parzen weights;
  - known truth: coverage of the confidence intervals and the size of J over simulated samples, with bands fixed
    before running; invariance to the parametrization of the auxiliary model and to the units of the data.

Run from the repository root:  python3 tests/test_estimation_simulated.py
Needs: numpy, pandas, scipy.
"""
import contextlib
import io
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import numpy as np
from scipy import optimize, signal, stats

import _console  # noqa: E402,F401  (Windows-safe console output)
import estimation as est

ok = []
LOG2PI = np.log(2 * np.pi)


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def near(a, b, tol):
    """|a - b| <= tol, element by element: the comparisons with published numbers go through this helper, which
    tools/validation_diffs.py wraps to record the largest difference."""
    return bool(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= tol)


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


# ---------------------------------------------------------------------------------------------------------
# simulators and auxiliary models (ours)
# ---------------------------------------------------------------------------------------------------------
def sim_ar1(r, eps):
    """y_t = rho y_{t-1} + sigma eps_t, started from the stationary distribution."""
    rho, sig = r
    y0 = sig * eps[0] / np.sqrt(1 - rho ** 2)
    yy, _ = signal.lfilter([sig], [1.0, -rho], eps[1:], zi=np.array([rho * y0]))
    return np.concatenate([[y0], yy])


def ll_ar2(th, y):
    u = y[2:] - th[0] * y[1:-1] - th[1] * y[:-2]
    return -0.5 * LOG2PI - np.log(th[2]) - 0.5 * u ** 2 / th[2] ** 2


def sc_ar2(th, y):
    u = y[2:] - th[0] * y[1:-1] - th[1] * y[:-2]
    return np.column_stack([u * y[1:-1] / th[2] ** 2, u * y[:-2] / th[2] ** 2, -1 / th[2] + u ** 2 / th[2] ** 3])


def ols_ar2(y):
    X = np.column_stack([y[1:-1], y[:-2]])
    b = np.linalg.lstsq(X, y[2:], rcond=None)[0]
    return np.array([b[0], b[1], np.sqrt(np.mean((y[2:] - X @ b) ** 2))])


def sim_sv(r, sh):
    """y_t = exp(w_t) r_y z_t, w_t = a w_{t-1} + r_w eta_t; sh = (z, eta)."""
    a, rw, ry = r
    z, eta = sh
    w0 = rw * eta[0] / np.sqrt(1 - a * a)
    w, _ = signal.lfilter([rw], [1.0, -a], eta[1:], zi=np.array([a * w0]))
    return np.exp(np.concatenate([[w0], w])) * ry * z


def garch_par(t):
    return t[0], np.exp(t[1]), 1 / (1 + np.exp(-t[2])), 1 / (1 + np.exp(-t[3]))


def ll_garch(t, y):
    """Gaussian GARCH(1,1) in (mu, log omega, logit alpha, logit beta), variance started at omega / (1 - a - b)."""
    mu, om, al, be = garch_par(t)
    u2 = (y - mu) ** 2
    s0 = om / max(1e-8, 1.0 - al - be)
    s2, _ = signal.lfilter([1.0], [1.0, -be], om + al * u2[:-1], zi=np.array([be * s0]))
    s2 = np.concatenate([[s0], s2])
    return -0.5 * (LOG2PI + np.log(s2) + u2 / s2)


B_AR = [(-0.999, 0.999), (1e-6, None)]
B_SV = [(0.0, 0.999), (1e-6, None), (1e-6, None)]
G0 = [0.0, np.log(0.05), -2.0, 1.5]

# =========================================================================================================
# 1. emm: the lecture's AR(1) inside an AR(2) (seed 0, T = 1000, N = 20000)
# =========================================================================================================
rng = np.random.default_rng(0)
T1, N1 = 1000, 20000
y1 = sim_ar1([0.8, 1.0], rng.standard_normal(T1))
eps1 = rng.standard_normal(N1)
x_ = y1[:-1]
r_ml = x_ @ y1[1:] / (x_ @ x_)
s_ml = np.sqrt(np.mean((y1[1:] - r_ml * x_) ** 2))
check("design: our simulator with the lecture's seed gives its data (ML 0.8022, 0.9784 to half the last digit)",
      near([r_ml, s_ml], [0.8022, 0.9784], 5e-5), (r_ml, s_ml))
f1 = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta0=[0.5, 0.0, 1.0], names=["rho1", "sigma"],
           aux_names=["th1", "th2", "vs"], bounds=B_AR)
check("emm, lecture AR(1) in AR(2): auxiliary estimate 0.8083, -0.0075, 0.9789 (<= 5e-5)",
      near(f1["theta"].to_numpy(), [0.8083, -0.0075, 0.9789], 5e-5), f1["theta"].to_numpy())
check("emm, lecture AR(1) in AR(2): estimates 0.8009 and 0.9830 (<= 5e-5)",
      near(f1["params"].to_numpy(), [0.8009, 0.9830], 5e-5), f1["params"].to_numpy())
# Convention: the lecture divides by T = 1000 and N = 20000, the lengths of the series; the AR(2) score has two rows
# fewer, and emm counts the rows it uses (n = 998, N = 19998). The printed numbers are compared after converting
# to the lecture's counts: the criterion q is the same, J = n q / (1 + n/N) and the variance is proportional to
# (1 + n/N) / n. Unconverted, the SE of rho1 is 0.018855 against a printed 0.0188 (5.5e-5 away) and J is 0.1324.
conv = (T1 / (1 + T1 / N1)) / (f1["n"] / f1["sim_factor"])
check("emm, lecture AR(1) in AR(2): standard errors 0.0188 and 0.0241 (<= 5e-5, in the lecture's counts T and N)",
      near(f1["table"]["se"].to_numpy() / np.sqrt(conv), [0.0188, 0.0241], 5e-5),
      f1["table"]["se"].to_numpy() / np.sqrt(conv))
check("emm, lecture AR(1) in AR(2): J = 0.133 with 1 df (<= 5e-4, in the lecture's counts), right-tail p, simulation "
      "factor 1 + n/N with the rows actually used (998 and 19998)",
      near(f1["j"] * conv, 0.133, 5e-4) and f1["j_df"] == 1 and abs(f1["j_p"] - stats.chi2.sf(f1["j"], 1)) < 1e-12
      and abs(f1["sim_factor"] - (1 + f1["n"] / f1["N"])) < 1e-15 and (f1["n"], f1["N"]) == (998, 19998)
      and abs(f1["j"] - f1["n"] * f1["objective"] / f1["sim_factor"]) < 1e-12,
      (f1["j"] * conv, f1["j_p"], f1["n"], f1["N"]))
# v2.12.20: every emm fit with standard errors now has the notice on asymptotic intervals (EMM-01); the check
# asks for that notice alone, where it asked for no finding at all
def only_asym(ws):
    return len(ws) == 1 and ws[0]["level"] == "notice" and ws[0]["message"] == est._EMM_ASYM_TEXT


check("emm: no warning in the identified, well-specified case (only the v2.12.20 notice); every start ends at the same point",
      only_asym(f1["warnings"]) and f1["converged"] and len(f1["starts"]) == 3 and bool(f1["starts"]["converged"].all())
      and np.ptp(np.vstack(f1["starts"]["estimate"].to_numpy()), axis=0).max() < 1e-6, f1["warnings"])

# the engine equals gmm's one-step search on the same moments, and the inference is NOT gmm's
th1 = f1["theta"].to_numpy()
W1 = np.linalg.inv(f1["score_cov"])
g1 = quiet(est.gmm, lambda r: est._obs_scores(lambda th: ll_ar2(th, sim_ar1(r, eps1)), th1, ()), [0.5, 1.5],
           steps="one-step", weight=W1, bounds=B_AR, show=False)
check("emm: the estimate equals gmm(steps='one-step', weight=W) on the simulated scores (<= 1e-7)",
      np.max(np.abs(g1["params"].to_numpy() - f1["params"].to_numpy())) <= 1e-7,
      g1["params"].to_numpy() - f1["params"].to_numpy())
ratio_gmm = g1["table"]["se"].to_numpy() / f1["table"]["se"].to_numpy()
check("emm: gmm's own standard errors on simulated moments are about sqrt(n/N) of the right ones (the trap the "
      "function exists for): ratio in [0.15, 0.30]", np.all((ratio_gmm > 0.15) & (ratio_gmm < 0.30)), ratio_gmm)


# two more designs tie the search to gmm's (condition of the user's decision of 2026-12-06 to keep emm's own search
# helper, _md_fit, instead of calling gmm): the stochastic volatility model with a short simulation, and a badly
# scaled one (y in units of 1e4, so sigma is 1e4 times rho1, started far from the estimate)
def tie(sim, shocks, y, ll, start, th0, bounds):
    fe = quiet(est.emm, sim, shocks, y, ll, start, theta0=th0, bounds=bounds, starts=[])
    tha, Wt = fe["theta"].to_numpy(), np.linalg.inv(fe["score_cov"])
    h = est._stable_steps(lambda th: ll(th, y)[:, None], tha, np.asarray(th0, float))
    fg = quiet(est.gmm, lambda r: est._obs_scores(lambda th: ll(th, sim(r, shocks)), tha, (), h), start,
               steps="one-step", weight=Wt, bounds=bounds, show=False)
    return fe, fg


_rs = np.random.default_rng(5)
_ysv = sim_sv([0.80, 0.20, 0.65], (_rs.standard_normal(2000), _rs.standard_normal(2000)))
_shs = (_rs.standard_normal(6000), _rs.standard_normal(6000))
te, tg = tie(sim_sv, _shs, _ysv, ll_garch, [0.6, 0.3, 0.5], [0.0, np.log(0.05), -2.0, 1.5],
             [(0.0, 0.999), (1e-6, None), (1e-6, None)])
check("emm = gmm one-step on the same simulated scores, stochastic volatility with N = 6000: estimates (rel <= 1e-6), "
      "Jacobian (rel <= 1e-5), criterion (rel <= 1e-6), and the same rank statistic (rel <= 1e-4)",
      te["converged"] and tg["converged"] and np.allclose(te["params"], tg["params"], rtol=1e-6)
      and np.allclose(te["jacobian"], tg["jacobian"], rtol=1e-5, atol=1e-8)
      and abs(te["objective"] / tg["objective"] - 1) < 1e-6 and abs(te["rank_stat"] / tg["rank_stat"] - 1) < 1e-4,
      (te["params"].to_numpy(), tg["params"].to_numpy(), te["objective"], tg["objective"], te["rank_stat"], tg["rank_stat"]))
te2, tg2 = tie(sim_ar1, eps1, 1e4 * y1, ll_ar2, [0.1, 300.0], [0.1, 0.1, 3e4], [(-0.999, 0.999), (1e-6, None)])
check("emm = gmm one-step, badly scaled (y x 1e4, started at rho1 0.1 and sigma 300): estimates (rel <= 1e-6), and "
      "they are the well-scaled estimates with sigma x 1e4 (rel <= 1e-5)",
      te2["converged"] and tg2["converged"] and np.allclose(te2["params"], tg2["params"], rtol=1e-6)
      and np.allclose(te2["params"].to_numpy(), f1["params"].to_numpy() * [1, 1e4], rtol=1e-5),
      (te2["params"].to_numpy(), tg2["params"].to_numpy(), f1["params"].to_numpy()))

# closed form by another route: the exact expectation of the AR(2) score under the AR(1)
def m_pop(r, th):
    g0 = r[1] ** 2 / (1 - r[0] ** 2)
    g1_, g2_ = r[0] * g0, r[0] ** 2 * g0
    eu2 = g0 * (1 + th[0] ** 2 + th[1] ** 2) - 2 * th[0] * g1_ - 2 * th[1] * g2_ + 2 * th[0] * th[1] * g1_
    return np.array([(g1_ - th[0] * g0 - th[1] * g1_) / th[2] ** 2, (g2_ - th[0] * g1_ - th[1] * g0) / th[2] ** 2,
                     -1 / th[2] + eu2 / th[2] ** 3])


def exact_emm(th, W, n):
    L = np.linalg.cholesky(W)
    r = optimize.least_squares(lambda v: L.T @ m_pop(v, th), [0.7, 1.1], bounds=([-0.999, 1e-6], [0.999, np.inf]),
                               xtol=1e-14, ftol=1e-15, gtol=1e-14).x
    M = np.column_stack([(m_pop(r + e, th) - m_pop(r - e, th)) / 2e-6 for e in 1e-6 * np.eye(2)])
    return r, np.sqrt(np.diag(np.linalg.inv(M.T @ W @ M) / n))


r_ex, se_ex = exact_emm(th1, W1, f1["n"])
big = np.random.default_rng(77).standard_normal(400_000)
f1b = quiet(est.emm, sim_ar1, big, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[])
z_big = (f1b["params"].to_numpy() - r_ex) / (se_ex * np.sqrt(f1["n"] / 400_000))
check("emm with N = 400000: within 4 simulation standard errors (SE sqrt(n/N)) of the estimate from the exact "
      "population moments (closed form by autocovariances)", np.all(np.abs(z_big) < 4), z_big)
check("emm with N = 400000: standard errors equal those of the exact moments times sqrt(1 + n/N) (<= 1%)",
      np.all(np.abs(f1b["table"]["se"].to_numpy() / (se_ex * np.sqrt(f1b["sim_factor"])) - 1) < 0.01),
      f1b["table"]["se"].to_numpy() / se_ex)
check("emm: theta= (an estimate passed by the user) gives 'aux' None and theta_source 'user'; starts=[] one search",
      f1b["aux"] is None and f1b["used"]["theta_source"] == "user" and len(f1b["starts"]) == 1
      and f1["used"]["theta_source"] == "mle" and f1["aux"]["converged"])

# an analytic score gives the same answer as the numerical one
f1s = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=ols_ar2(y1), aux_score=sc_ar2, bounds=B_AR)
check("emm: analytic auxiliary scores and the closed-form auxiliary estimate (OLS) give the same estimates, SEs "
      "and J as mle with numerical scores (<= 1e-5 relative)",
      np.allclose(f1s["params"], f1["params"], rtol=1e-5) and np.allclose(f1s["table"]["se"], f1["table"]["se"], rtol=1e-5)
      and abs(f1s["j"] - f1["j"]) < 1e-5, (f1s["params"].to_numpy(), f1s["j"]))


# invariance: another parametrization of the auxiliary model, other units of the data
def ll_ar2_log(th, y):
    return ll_ar2([th[0] + 2 * th[1], th[1], np.exp(th[2])], y)        # an invertible map of (th1, th2, vs)


f1r = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2_log, [0.5, 1.5], theta0=[0.5, 0.0, 0.0], bounds=B_AR)
check("emm: reparametrizing the auxiliary model (th1 + 2 th2, th2, log vs) leaves the estimates, their SEs and J "
      "unchanged (<= 1e-5 relative, 1e-5 on J)",
      np.allclose(f1r["params"], f1["params"], rtol=1e-5) and np.allclose(f1r["table"]["se"], f1["table"]["se"], rtol=1e-5)
      and abs(f1r["j"] - f1["j"]) < 1e-5, (f1r["params"].to_numpy(), f1r["table"]["se"].to_numpy(), f1r["j"]))
f1u = quiet(est.emm, sim_ar1, eps1, 100 * y1, ll_ar2, [0.5, 150.0], theta0=[0.5, 0.0, 100.0], bounds=B_AR)
check("emm: data in other units (y x 100): rho1 and its SE unchanged, sigma and its SE x 100, J unchanged",
      np.allclose(f1u["params"].to_numpy(), f1["params"].to_numpy() * [1, 100], rtol=1e-5)
      and np.allclose(f1u["table"]["se"].to_numpy(), f1["table"]["se"].to_numpy() * [1, 100], rtol=1e-4)
      and abs(f1u["j"] - f1["j"]) < 1e-4, (f1u["params"].to_numpy(), f1u["table"]["se"].to_numpy(), f1u["j"]))
f1v = quiet(est.emm, sim_ar1, eps1, 1e-4 * y1, ll_ar2, [0.5, 1.5e-4], theta=th1 * [1, 1, 1e-4], bounds=B_AR, starts=[])
check("emm: data in small units (y x 1e-4, sigma about 1e-4, where a step with an absolute floor is 6% of the "
      "parameter): rho1 and its SE unchanged, sigma and its SE x 1e-4 (rel <= 1e-4), J unchanged",
      np.allclose(f1v["params"].to_numpy(), f1["params"].to_numpy() * [1, 1e-4], rtol=1e-5)
      and np.allclose(f1v["table"]["se"].to_numpy(), f1["table"]["se"].to_numpy() * [1, 1e-4], rtol=1e-4)
      and abs(f1v["j"] - f1["j"]) < 1e-4, (f1v["params"].to_numpy(), f1v["table"]["se"].to_numpy(), f1v["j"]))
f1w = quiet(est.emm, sim_ar1, eps1, 1e-4 * y1, ll_ar2, [0.5, 1.5], theta=th1 * [1, 1, 1e-4], bounds=B_AR, starts=[])
check("emm: the same data started with sigma four orders of magnitude away (1.5 for 1e-4): the same estimates and "
      "SEs (rel <= 1e-4): the derivative steps do not stay those of the start (they are chosen again when a parameter "
      "moves by a factor of 2 and at the solution; either of the two is enough for this check)",
      f1w["converged"] and np.allclose(f1w["params"].to_numpy(), f1v["params"].to_numpy(), rtol=1e-5)
      and np.allclose(f1w["table"]["se"].to_numpy(), f1v["table"]["se"].to_numpy(), rtol=1e-4),
      (f1w["params"].to_numpy(), f1w["table"]["se"].to_numpy(), f1v["table"]["se"].to_numpy()))

# a parameter of order 1e-5 that enters through an exponential: rho1 = exp(-lam * DT). A step with an absolute
# floor (eps^(1/3) max(|lam|, 1) = 6e-6) is 60% of lam and its central difference is 0.3% off; the reference is the
# delta method on the fit in rho1, written here
DT = 22314.0
f1l = quiet(est.emm, lambda r, e: sim_ar1([np.exp(-r[0] * DT), r[1]], e), eps1, y1, ll_ar2, [3e-5, 1.5], theta=th1,
            bounds=[(1e-9, None), (1e-6, None)], starts=[])
lam_ref = -np.log(f1["params"].iloc[0]) / DT
se_ref = f1["table"]["se"].iloc[0] / (DT * f1["params"].iloc[0])
check("emm with a rate of 1e-5 inside an exponential (rho1 = exp(-lam DT)): lam = -log(rho1)/DT and its SE is the "
      "delta-method SE(rho1)/(DT rho1) of the fit in rho1 (rel <= 1e-4); sigma and J unchanged",
      abs(f1l["params"].iloc[0] / lam_ref - 1) < 1e-5 and abs(f1l["table"]["se"].iloc[0] / se_ref - 1) < 1e-4
      and abs(f1l["table"]["se"].iloc[1] / f1["table"]["se"].iloc[1] - 1) < 1e-4 and abs(f1l["j"] - f1["j"]) < 1e-5,
      (f1l["params"].to_numpy(), lam_ref, f1l["table"]["se"].to_numpy(), se_ref))

# show: the text the user reads
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    est.emm(sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, names=["rho1", "sigma"], aux_names=["th1", "th2", "vs"],
            bounds=B_AR, starts=[])
txt = buf.getvalue()
check("emm show: method, n and N with the variance factor, the auxiliary estimate labelled as having no structural "
      "meaning, the table, J with 'p (right tail)', the quasi-t by auxiliary name, the searches and the rank test",
      "EMM (score of a 3-parameter auxiliary model, outer-product weight)" in txt and "n = 998 data rows" in txt
      and "N = 19998 simulated rows (variance x 1.05)" in txt and "no structural meaning" in txt and "th2 = " in txt
      and "rho1" in txt and "J = 0.13" in txt and "df = 1, p (right tail) = 0.71" in txt and "Quasi-t" in txt
      and "vs -0.36" in txt and "Searches: 1 starting values, 1 converged" in txt and "rank test" in txt, txt)
check("emm: 'used' records what was applied", f1["used"]["weight"] == "outer product" and f1["used"]["hac_lags"] is None
      and f1["used"]["kernel"] is None and f1["used"]["starts"] == 3 and f1["used"]["n"] == 998
      and f1["used"]["N"] == 19998 and f1["used"]["bounds"] == [(-0.999, 0.999), (1e-6, None)]
      and isinstance(f1["used"]["skill_version"], str) and 0.8 < f1["used"]["score_var_ratio"] < 1.25, f1["used"])

# =========================================================================================================
# 2. emm: the lecture's stochastic volatility model with a GARCH(1,1) score (seed 5, T = 2000, N = 50000)
# =========================================================================================================
rng = np.random.default_rng(5)
T2, N2 = 2000, 50000
y2 = sim_sv([0.80, 0.20, 0.65], (rng.standard_normal(T2), rng.standard_normal(T2)))
sh2 = (rng.standard_normal(N2), rng.standard_normal(N2))
kurt = ((y2 - y2.mean()) ** 4).mean() / y2.var() ** 2
check("design: the lecture's stochastic volatility data (sd 0.738, kurtosis 3.93)",
      near(y2.std(), 0.738, 5e-4) and near(kurt, 3.93, 5e-3), (y2.std(), kurt))
f2 = quiet(est.emm, sim_sv, sh2, y2, ll_garch, [0.6, 0.3, 0.5], theta0=G0, names=["a", "r_w", "r_y"],
           aux_names=["mu", "log_omega", "logit_alpha", "logit_beta"], bounds=B_SV)
check("emm, lecture SV: GARCH auxiliary estimate mu 0.0150, omega 0.0922, alpha 0.1209, beta 0.7127 (<= 5e-5)",
      near(np.array(garch_par(f2["theta"].to_numpy())), [0.0150, 0.0922, 0.1209, 0.7127], 5e-5),
      garch_par(f2["theta"].to_numpy()))
check("emm, lecture SV: estimates 0.8447, 0.1794, 0.6700 (<= 5e-5)",
      near(f2["params"].to_numpy(), [0.8447, 0.1794, 0.6700], 5e-5), f2["params"].to_numpy())
check("emm, lecture SV: standard errors 0.0404, 0.0372, 0.0244 (<= 5e-5)",
      near(f2["table"]["se"].to_numpy(), [0.0404, 0.0372, 0.0244], 5e-5), f2["table"]["se"].to_numpy())
check("emm, lecture SV: J = 0.606 with 1 df (<= 5e-4); the scores are not flagged as autocorrelated; no warning "
      "(only the v2.12.20 notice)",
      near(f2["j"], 0.606, 5e-4) and f2["j_df"] == 1 and only_asym(f2["warnings"]) and f2["used"]["score_var_ratio"] < 1.25,
      (f2["j"], f2["warnings"], f2["used"]["score_var_ratio"]))
check("emm, lecture SV: identified: the rank test rejects (p < 1e-10) and the three starts agree",
      f2["rank_p"] < 1e-10 and np.ptp(np.vstack(f2["starts"]["estimate"].to_numpy()), axis=0).max() < 1e-5,
      (f2["rank_p"], f2["starts"]))

# the constant-volatility null (r_w = 0): J = 21.0 with 3 df and the quasi-t-ratios
f2c = quiet(est.emm, lambda r, s: sim_sv([0.5, 1e-8, r[0]], s), sh2, y2, ll_garch, [1.0], theta=f2["theta"].to_numpy(),
            names=["r_y"], aux_names=["mu", "omega", "alpha", "beta"], bounds=[(1e-6, None)])
check("emm, lecture constant-volatility model: J = 21.0 with 3 df (<= 0.05) and it rejects at 1%",
      near(f2c["j"], 21.0, 0.05) and f2c["j_df"] == 3 and f2c["j_p"] < 0.01, (f2c["j"], f2c["j_p"]))
check("emm, lecture constant-volatility model: quasi-t -0.75, -3.04, -3.95, -2.79 (<= 0.005)",
      near(f2c["quasi_t"].to_numpy(), [-0.75, -3.04, -3.95, -2.79], 0.005), f2c["quasi_t"].to_numpy())

# identification: the order condition holds (3 >= 3) but a Gaussian AR(2) score only identifies the variance of y
f2n = quiet(est.emm, sim_sv, sh2, y2, ll_ar2, [0.6, 0.3, 0.5], theta0=[0.0, 0.0, 0.7], names=["a", "r_w", "r_y"],
            bounds=[(0.0, 0.98), (1e-6, 1.0), (1e-6, 5.0)], starts=[[0.3, 0.15, 0.5], [0.9, 0.15, 0.5], [0.9, 0.3, 0.6]])
est_n = np.vstack(f2n["starts"]["estimate"].to_numpy())
check("emm, Gaussian AR(2) score for the SV model: the starts end at different parameters (a differs by > 0.5)",
      np.ptp(est_n[:, 0]) > 0.5 and bool(f2n["starts"]["converged"].all()), est_n)
check("emm, not identified: every standard error, the covariance and the CI are NaN (the plain Theorem 1 formula "
      "with a pseudo-inverse printed 0.041, 0.007, 0.039 there)",
      bool(f2n["table"]["se"].isna().all()) and bool(f2n["cov"].isna().all().all()) and bool(f2n["table"]["ci_low"].isna().all()),
      f2n["table"])
check("emm, not identified: warnings say the score cannot be matched with m = k, and that starts disagree; the rank "
      "test does not reject",
      has(f2n, "the auxiliary score cannot be matched", "warning") and has(f2n, "ended at different parameters", "warning")
      and not f2n["rank_p"] < 0.05 and f2n["j_p"] is None and has(f2n, "exactly identified", "notice"),
      [w["message"][:60] for w in f2n["warnings"]])
check("emm, not identified: the estimate reported is the start with the lowest criterion, not the first or the highest",
      np.array_equal(f2n["params"].to_numpy(), est_n[int(np.argmin(f2n["starts"]["j"].to_numpy()))])
      and np.ptp(f2n["starts"]["j"].to_numpy()) > 1 and abs(f2n["j"] - f2n["starts"]["j"].min()) < 1e-12,
      (f2n["params"].to_numpy(), f2n["starts"]))
check("emm, not identified: quasi_t is NaN and no start is reported as a mere local minimum",
      bool(f2n["quasi_t"].isna().all()) and not has(f2n, "local minimum"))



# overidentified and still not identified (4 >= 3): a Gaussian AR(3) score. Every start ends at the SAME point and the
# criterion is not required to be zero, so only the rank test of the Jacobian can see it
def ll_ar3(th, y):
    u = y[3:] - th[0] * y[2:-1] - th[1] * y[1:-2] - th[2] * y[:-3]
    return -0.5 * LOG2PI - np.log(th[3]) - 0.5 * u ** 2 / th[3] ** 2


_ro = np.random.default_rng(5)
_ro.standard_normal(2 * T2)                       # the draws of the data
sh2s = (_ro.standard_normal(20000), _ro.standard_normal(20000))
f2o = quiet(est.emm, sim_sv, sh2s, y2, ll_ar3, [0.6, 0.3, 0.5], theta0=[0.0, 0.0, 0.0, 0.7],
            bounds=[(0.0, 0.98), (1e-6, 1.0), (1e-6, 5.0)], starts=[[0.3, 0.15, 0.5], [0.9, 0.15, 0.5]])
est_o = np.vstack(f2o["starts"]["estimate"].to_numpy())
check("emm, Gaussian AR(3) score for the SV model (m = 4 > k = 3): the three starts agree (<= 1e-4) and converge, the "
      "rank test does not reject (p > 0.5), and that alone gives NaN standard errors, a NaN p for J, NaN quasi-t and "
      "the 'may not be identified' warning with the statistic",
      np.ptp(est_o, axis=0).max() <= 1e-4 and bool(f2o["starts"]["converged"].all()) and f2o["rank_p"] > 0.5
      and bool(f2o["table"]["se"].isna().all()) and f2o["j_df"] == 1 and np.isnan(f2o["j_p"])
      and bool(f2o["quasi_t"].isna().all()) and has(f2o, "may not be identified by this auxiliary model: the rank test", "warning")
      and not has(f2o, "ended at different parameters") and not has(f2o, "cannot be matched"),
      (est_o, f2o["rank_p"], f2o["table"]["se"].to_numpy(), f2o["j_p"], [w["message"][:60] for w in f2o["warnings"]]))

# =========================================================================================================
# 3. emm: serially correlated scores (the lecture's exercise with a = 0.95): outer product and Parzen
# =========================================================================================================
rng = np.random.default_rng(5)
y3 = sim_sv([0.95, 0.20, 0.65], (rng.standard_normal(T2), rng.standard_normal(T2)))
sh3 = (rng.standard_normal(N2), rng.standard_normal(N2))
f3 = quiet(est.emm, sim_sv, sh3, y3, ll_garch, [0.6, 0.3, 0.5], theta0=G0, bounds=B_SV)
f3p = quiet(est.emm, sim_sv, sh3, y3, ll_garch, [0.6, 0.3, 0.5], theta=f3["theta"].to_numpy(), bounds=B_SV, hac_lags="auto")
check("emm, lecture a = 0.95, outer product: diagonal of the score variance 3.059, 0.045, 1.182, 1.701 (<= 5e-4)",
      near(np.diag(f3["score_cov"]), [3.059, 0.045, 1.182, 1.701], 5e-4), np.diag(f3["score_cov"]))
check("emm, lecture a = 0.95, outer product: estimates 0.9453, 0.1946, 0.5791 and SEs 0.0225, 0.0264, 0.0938 (<= 5e-5)",
      near(f3["params"].to_numpy(), [0.9453, 0.1946, 0.5791], 5e-5)
      and near(f3["table"]["se"].to_numpy(), [0.0225, 0.0264, 0.0938], 5e-5),
      (f3["params"].to_numpy(), f3["table"]["se"].to_numpy()))
check("emm, lecture a = 0.95, Parzen with [n^(1/5)] = 4 (hac_lags 'auto' = 3 lags with weight): diagonal 3.100, "
      "0.051, 1.855, 2.437 (<= 5e-4)",
      f3p["used"]["hac_lags"] == 3 and f3p["used"]["kernel"] == "parzen" and f3p["used"]["weight"] == "HAC"
      and near(np.diag(f3p["score_cov"]), [3.100, 0.051, 1.855, 2.437], 5e-4), np.diag(f3p["score_cov"]))
check("emm, lecture a = 0.95, Parzen: estimates 0.9452, 0.1947, 0.5785 and SEs 0.0276, 0.0282, 0.1136 (<= 5e-5)",
      near(f3p["params"].to_numpy(), [0.9452, 0.1947, 0.5785], 5e-5)
      and near(f3p["table"]["se"].to_numpy(), [0.0276, 0.0282, 0.1136], 5e-5),
      (f3p["params"].to_numpy(), f3p["table"]["se"].to_numpy()))
check("emm: the autocorrelated scores get a warning with the outer product (Parzen with [n^(1/5)] - 1 lags over it: "
      "1.57 in 'used'; the wide band of 15 lags: 1.71 times) and ALSO with hac_lags='auto', which corrects little "
      "(15 lags are 1.49 times its variance); the action names the lags to pass",
      has(f3, "serially correlated", "warning") and has(f3, "15 lags is 1.71 times the outer product")
      and abs(f3["used"]["score_var_ratio"] - 1.57) < 0.005 and has(f3p, "serially correlated", "warning")
      and has(f3p, "15 lags is 1.49 times the Parzen variance with 3 lags")
      and all("hac_lags=15" in w["action"] for w in f3["warnings"] + f3p["warnings"] if "serially" in w["message"])
      and "Parzen HAC weight with 3 lags" in f3p["method"], [w["message"] for w in f3["warnings"] + f3p["warnings"]])
# with the lags the warning names: the reference is the reviewer's, the long-run variance of the score from 400
# independent simulated series at the estimate (claude/revisao-v2.12.0-r1-A.md, S1-1): sandwich SEs 0.0336, 0.0290,
# 0.1379; against it the outer product gave 0.67, 0.91, 0.68 and 'auto' 0.82, 0.98, 0.83
f3q = quiet(est.emm, sim_sv, sh3, y3, ll_garch, [0.6, 0.3, 0.5], theta=f3["theta"].to_numpy(), bounds=B_SV, hac_lags=15,
            starts=[])
check("emm with the 15 lags the warning names (the lecture's design with a = 0.95): SEs within 15% of the reference by simulated "
      "series (0.0336, 0.0290, 0.1379); with 'auto' the SEs of a and r_y are under 0.85 of it",
      np.all(np.abs(f3q["table"]["se"].to_numpy() / [0.0336, 0.0290, 0.1379] - 1) < 0.15)
      and np.all(f3p["table"]["se"].to_numpy()[[0, 2]] / np.array([0.0336, 0.1379]) < 0.85),
      (f3q["table"]["se"].to_numpy(), f3p["table"]["se"].to_numpy()))

# the Parzen kernel in the HAC covariance, against the double sum written here; Bartlett unchanged
U = np.random.default_rng(4).standard_normal((60, 3)).cumsum(0) * 0.1 + np.random.default_rng(5).standard_normal((60, 3))


def hac_ref(U_, L, wfun, center):
    V_ = U_ - U_.mean(0) if center else U_
    n_ = len(V_)
    S = np.zeros((V_.shape[1],) * 2)
    for t in range(n_):
        for s in range(n_):
            d = abs(t - s)
            if d <= L:
                S += wfun(d / (L + 1.0)) * np.outer(V_[t], V_[s])
    return S / n_


parzen = lambda x: 1 - 6 * x ** 2 + 6 * x ** 3 if x <= 0.5 else 2 * (1 - x) ** 3
for L in (1, 3, 6):
    for cen in (True, False):
        check(f"_gmm_S: Parzen HAC with {L} lags, center={cen}, equals the double sum over pairs (rel <= 1e-12)",
              np.allclose(est._gmm_S(U, L, "parzen", cen), hac_ref(U, L, parzen, cen), rtol=1e-12, atol=1e-14))
check("_gmm_S: Bartlett weights unchanged (double sum with 1 - d/(L + 1), rel <= 1e-12) and Parzen differs from it",
      np.allclose(est._gmm_S(U, 3, "bartlett", True), hac_ref(U, 3, lambda x: 1 - x, True), rtol=1e-12)
      and not np.allclose(est._gmm_S(U, 3, "parzen", True), est._gmm_S(U, 3, "bartlett", True), rtol=1e-3))
check("_hac_weight: Parzen at x = 1/4, 1/2, 3/4 is 0.71875, 0.25, 0.03125 (the lecture's 0.72, 0.25, 0.03) and "
      "the two branches meet at 1/2",
      [est._hac_weight("parzen", j, 3) for j in (1, 2, 3)] == [0.71875, 0.25, 0.03125]
      and abs((1 - 6 * 0.25 + 6 * 0.125) - 2 * 0.5 ** 3) < 1e-15)
Zg = np.random.default_rng(8).standard_normal((300, 3))
xg = Zg @ [1.0, 0.5, 0.2] + np.random.default_rng(9).standard_normal(300)
yg = 1.5 * xg + np.random.default_rng(10).standard_normal(300)
gp = quiet(est.gmm, lambda th: (yg - th[0] * xg)[:, None] * Zg, [1.0], hac_lags=3, kernel="parzen", show=False)
check("gmm accepts kernel='parzen' and says so in the method; S at the estimate equals the Parzen double sum",
      gp["method"] == "GMM (two-step, Parzen HAC with 3 lags)"
      and np.allclose(gp["S"], hac_ref((yg - gp["params"].iloc[0] * xg)[:, None] * Zg, 3, parzen, True), rtol=1e-10),
      gp["method"])
check("gmm still refuses an unknown kernel; emm refuses the truncated one (it can be indefinite)",
      raises(est.gmm, lambda th: (yg - th[0] * xg)[:, None] * Zg, [1.0], kernel="tukey", show=False)
      and raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, kernel="truncated", text="kernel must be"))

# =========================================================================================================
# 4. emm: what it refuses and what it flags
# =========================================================================================================
state = {"k": 0}


def sim_fresh(r, _):
    state["k"] += 1
    return sim_ar1(r, np.random.default_rng(state["k"]).standard_normal(500))


check("emm refuses a simulator that draws its own numbers (two calls at rho0 differ), naming common random numbers",
      raises(est.emm, sim_fresh, None, y1, ll_ar2, [0.5, 1.5], theta=th1, text="common random numbers"))
check("emm refuses a theta that is not the maximizer (mean data score 0.05 SE away or more), and accepts the maximizer",
      raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1 + [0.01, 0, 0], text="is not zero at theta")
      and raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1 * [1, 1, 1.01], text="not the maximizer"))
t_edge = np.sqrt(998) * sc_ar2(th1 + [0.0008, 0, 0], y1).mean(0) / sc_ar2(th1 + [0.0008, 0, 0], y1).std(0)
t_over = np.sqrt(998) * sc_ar2(th1 + [0.0012, 0, 0], y1).mean(0) / sc_ar2(th1 + [0.0012, 0, 0], y1).std(0)
check("emm: the limit is on both sides: a theta whose mean score is 0.03-0.05 SE off passes, one at 0.05-0.08 stops",
      0.03 < np.max(np.abs(t_edge)) < 0.05 < np.max(np.abs(t_over)) < 0.08
      and not raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1 + [0.0008, 0, 0], bounds=B_AR, starts=[])
      and raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1 + [0.0012, 0, 0], bounds=B_AR, starts=[]),
      (t_edge, t_over))
check("emm refuses theta and theta0 together, or neither; fewer auxiliary than structural parameters; NaN in y",
      raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, theta0=th1, text="one of the two")
      and raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], text="one of the two")
      and raises(est.emm, sim_sv, sh2, y2, lambda th, y: -0.5 * LOG2PI - np.log(th[0]) - 0.5 * y ** 2 / th[0] ** 2,
                 [0.6, 0.3, 0.5], theta0=[0.7], text="order condition")
      and raises(est.emm, sim_ar1, eps1, np.append(y1, np.nan), ll_ar2, [0.5, 1.5], theta=th1, text="NaN or inf"))
check("emm refuses an auxiliary model that does not converge (a start outside its domain) and says to pass theta=",
      raises(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta0=[5.0, 5.0, 1e3], text="pass theta="))


def ll_redundant(th, y):                         # th[2] and th[3] enter only through their product
    return ll_ar2([th[0], th[1], th[2] * th[3]], y)


check("emm refuses an auxiliary model with redundant parameters (singular score variance)",
      raises(est.emm, sim_ar1, eps1, y1, ll_redundant, [0.5, 1.5], theta=[th1[0], th1[1], th1[2], 1.0], text="redundant"))

# simulation error that is not small: a notice with the factor; the SE grows as the formula says
short = np.random.default_rng(21).standard_normal(2000)
f4 = quiet(est.emm, sim_ar1, short, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=B_AR, starts=[])
check("emm with N = 2n: notice with the factor 1.5 and the SE share (22.5%); none with N = 20n",
      has(f4, "multiply the variance by 1.5 ", "notice") and has(f4, "22.5% larger") and not has(f1, "simulation error")
      and abs(f4["sim_factor"] - (1 + 998 / 1998)) < 1e-12, [w["message"] for w in f4["warnings"]])

# a parameter on its bound
f4b = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta=th1, bounds=[(-0.999, 0.7), (1e-6, None)], starts=[])
check("emm: an estimate on its bound gets the boundary warning (Andrews 1999) and J rejects the restricted model",
      has(f4b, "upper bound 0.7", "warning") and abs(f4b["params"].iloc[0] - 0.7) < 1e-9 and f4b["j"] > 10,
      (f4b["params"].to_numpy(), f4b["j"], [w["message"] for w in f4b["warnings"]]))


# a simulator in steps (a discrete choice): derivative exactly zero in one parameter
def sim_steps(r, e):
    return sim_ar1([np.round(r[0], 1), r[1]], e)


f4s = quiet(est.emm, sim_steps, eps1, y1, ll_ar2, [0.52, 1.5], theta=th1, names=["rho1", "sigma"], bounds=B_AR, starts=[])
check("emm with a simulator in steps: warning that the score does not change with rho1, and every SE NaN",
      has(f4s, "does not change with ['rho1']", "warning") and bool(f4s["table"]["se"].isna().all()),
      [w["message"][:80] for w in f4s["warnings"]])

# estimates near zero and a start at exactly zero (the units lesson of v2.11.3)
rng = np.random.default_rng(31)
y0 = sim_ar1([1e-9, 1.0], rng.standard_normal(1500))                       # white noise: rho1 = 0
e0 = rng.standard_normal(30000)
f40 = quiet(est.emm, sim_ar1, e0, y0, ll_ar2, [0.0, 1.0], theta=ols_ar2(y0), aux_score=sc_ar2, bounds=B_AR)
x0 = y0[:-1]
b0 = x0 @ y0[1:] / (x0 @ x0)
r0_ex, se0_ex = exact_emm(ols_ar2(y0), np.linalg.inv(f40["score_cov"]), f40["n"])
check("emm with a true rho1 of 0, started at exactly 0: converged, no warning (a notice on the default starts), estimate within 0.5 SE of OLS and of "
      "the exact-moment estimate, SEs within 2% of the exact-moment ones times sqrt(1 + n/N)",
      f40["converged"] and not any(w["level"] == "warning" for w in f40["warnings"]) and abs(f40["params"].iloc[0] - b0) < 0.5 * f40["table"]["se"].iloc[0]
      and np.all(np.abs(f40["params"].to_numpy() - r0_ex) < 0.5 * f40["table"]["se"].to_numpy())
      and np.all(np.abs(f40["table"]["se"].to_numpy() / (se0_ex * np.sqrt(f40["sim_factor"])) - 1) < 0.02),
      (f40["params"].to_numpy(), b0, r0_ex, f40["table"]["se"].to_numpy(), se0_ex, f40["warnings"]))

# =========================================================================================================
# 5. emm: known truth. 400 samples of n = 500 from the AR(1), fresh simulation shocks per sample, N = 2n
#    (factor 1.5, so the Monte Carlo spread sees the simulation error). Bands fixed before running.
# =========================================================================================================
R_MC, n_mc, N_mc = 400, 500, 1000
rng = np.random.default_rng(2026)
E = np.empty((R_MC, 2)); SE = np.empty((R_MC, 2)); JJ = np.empty(R_MC); ML = np.empty((R_MC, 2))
for i in range(R_MC):
    yi = sim_ar1([0.8, 1.0], rng.standard_normal(n_mc))
    ei = rng.standard_normal(N_mc)
    fi = quiet(est.emm, sim_ar1, ei, yi, ll_ar2, [0.7, 1.1], theta=ols_ar2(yi), aux_score=sc_ar2, bounds=B_AR, starts=[])
    E[i], SE[i], JJ[i] = fi["params"].to_numpy(), fi["table"]["se"].to_numpy(), fi["j"]
    xi = yi[:-1]
    bi = xi @ yi[1:] / (xi @ xi)
    ML[i] = bi, np.sqrt(np.mean((yi[1:] - bi * xi) ** 2))
cover = (np.abs(E - [0.8, 1.0]) <= stats.norm.ppf(0.975) * SE).mean(0)
size_j = float((JJ > stats.chi2.ppf(0.95, 1)).mean())
spread = E.std(0) / SE.mean(0)
check(f"emm Monte Carlo ({R_MC} x {n_mc}, N = 2n): 95% CI coverage of rho1 and sigma in [0.92, 0.98]",
      np.all((cover >= 0.92) & (cover <= 0.98)), cover)
check("emm Monte Carlo: J rejects at 5% in [0.02, 0.085] of the samples (size)", 0.02 <= size_j <= 0.085, size_j)
check("emm Monte Carlo: the spread of the estimates is the mean standard error (ratio in [0.90, 1.10]); without the "
      "factor 1 + n/N = 1.5 the ratio would be about 1.22",
      np.all((spread >= 0.90) & (spread <= 1.10)), spread)
check("emm Monte Carlo (Theorem 2, the AR(2) nests the AR(1)): the spread is that of maximum likelihood times "
      "sqrt(1 + n/N) (ratio in [0.90, 1.10])",
      np.all(np.abs(E.std(0) / (ML.std(0) * np.sqrt(1.5)) - 1) <= 0.10), E.std(0) / (ML.std(0) * np.sqrt(1.5)))


# =========================================================================================================
# 6. indirect_inference: an MA(1) through an AR(3) fitted by least squares (the example of Gourieroux, Monfort
#    and Renault); the binding function in closed form (Yule-Walker)
# =========================================================================================================
def sim_ma1(r, e):
    return r[1] * (e[1:] + r[0] * e[:-1])


def ar3(y):
    X = np.column_stack([y[2:-1], y[1:-2], y[:-3]])
    b = np.linalg.lstsq(X, y[3:], rcond=None)[0]
    return np.append(b, np.sqrt(np.mean((y[3:] - X @ b) ** 2)))


def ar3_influence(y):
    """Influence functions of the AR(3) least-squares coefficients and of the residual sd."""
    X = np.column_stack([y[2:-1], y[1:-2], y[:-3]])
    b = np.linalg.lstsq(X, y[3:], rcond=None)[0]
    u = y[3:] - X @ b
    s = np.sqrt(np.mean(u ** 2))
    return np.column_stack([(X * u[:, None]) @ np.linalg.inv(X.T @ X / len(u)), (u ** 2 - s ** 2) / (2 * s)])


def binding(r):
    """Pseudo-true AR(3) of an MA(1): Yule-Walker with gamma0 = s^2 (1 + psi^2), gamma1 = s^2 psi, 0 beyond."""
    g0, g1_ = r[1] ** 2 * (1 + r[0] ** 2), r[1] ** 2 * r[0]
    G = np.array([[g0, g1_, 0], [g1_, g0, g1_], [0, g1_, g0]])
    b = np.linalg.solve(G, [g1_, 0, 0])
    return np.append(b, np.sqrt(g0 - b[0] * g1_))


B_MA = [(-0.99, 0.99), (1e-6, None)]
rng = np.random.default_rng(3)
n6 = 1000
y6 = sim_ma1([0.5, 1.0], rng.standard_normal(n6 + 1))
sh6 = [rng.standard_normal(n6 + 1) for _ in range(10)]
V6 = est._gmm_S(ar3_influence(y6), None, "parzen", True) / (n6 - 3)
f6 = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], influence=ar3_influence(y6), names=["psi", "sigma"],
           stat_names=["b1", "b2", "b3", "s"], bounds=B_MA)
# classical minimum distance on the closed-form binding function, written here
Li = np.linalg.cholesky(np.linalg.inv(V6))
cmd = optimize.least_squares(lambda r: Li.T @ (ar3(y6) - binding(r)), [0.3, 0.8], bounds=([-0.99, 1e-6], [0.99, np.inf]),
                             xtol=1e-14, ftol=1e-15, gtol=1e-14)
Bc = np.column_stack([(binding(cmd.x + e) - binding(cmd.x - e)) / 2e-6 for e in 1e-6 * np.eye(2)])
se_cmd = np.sqrt(np.diag(np.linalg.inv(Bc.T @ np.linalg.inv(V6) @ Bc)))
long6 = [np.random.default_rng(66).standard_normal(400_001)]
f6L = quiet(est.indirect_inference, sim_ma1, long6, y6, ar3, [0.3, 0.8], cov=V6, bounds=B_MA, starts=[])
check("indirect_inference, MA(1) in AR(3), one simulated set of 400000 rows: within 0.25 SE of classical minimum "
      "distance on the closed-form (Yule-Walker) binding function",
      np.all(np.abs(f6L["params"].to_numpy() - cmd.x) < 0.25 * se_cmd), (f6L["params"].to_numpy(), cmd.x, se_cmd))
check("indirect_inference, long simulation: SEs equal the minimum-distance ones times sqrt(1 + n/N) (<= 2%), J "
      "close to the minimum-distance criterion (<= 0.3), Jacobian close to the closed-form one (<= 0.02)",
      np.all(np.abs(f6L["table"]["se"].to_numpy() / (se_cmd * np.sqrt(f6L["sim_factor"])) - 1) < 0.02)
      and abs(f6L["j"] - 2 * cmd.cost) < 0.3 and np.max(np.abs(f6L["jacobian"] - Bc)) < 0.02,
      (f6L["table"]["se"].to_numpy(), se_cmd, f6L["j"], 2 * cmd.cost))
check("indirect_inference with 10 simulated sets of the size of the data: H, N, the factor 1 + n/N = 1.1, J with "
      "m - k = 2 df and its right-tail p, no warning, truth (0.5, 1) inside the 95% CI",
      (f6["H"], f6["n"], f6["N"], f6["m"], f6["k"], f6["j_df"]) == (10, 1000, 10000, 4, 2, 2)
      and abs(f6["sim_factor"] - 1.1) < 1e-12 and abs(f6["j_p"] - stats.chi2.sf(f6["j"], 2)) < 1e-12 and not f6["warnings"]
      and bool(((f6["table"]["ci_low"] < [0.5, 1.0]) & (f6["table"]["ci_high"] > [0.5, 1.0])).all()),
      (f6["table"], f6["warnings"]))
d6 = f6["statistic"].to_numpy() - f6["simulated"].to_numpy()
check("indirect_inference: 'simulated' is the mean statistic over the simulated sets at the estimate, J = d'V^-1 d / "
      "(1 + n/N), and cov is the efficient formula with the function's own Jacobian (rel <= 1e-8)",
      np.allclose(f6["simulated"].to_numpy(), np.mean([ar3(sim_ma1(f6["params"].to_numpy(), s)) for s in sh6], axis=0), rtol=1e-12)
      and abs(f6["j"] - d6 @ np.linalg.inv(V6) @ d6 / 1.1) < 1e-10
      and np.allclose(f6["cov"].to_numpy(), 1.1 * np.linalg.inv(f6["jacobian"].T @ np.linalg.inv(V6) @ f6["jacobian"]), rtol=1e-8),
      f6["j"])
_B6 = f6["jacobian"]
_Vd6 = 1.1 * (V6 - _B6 @ np.linalg.inv(_B6.T @ np.linalg.inv(V6) @ _B6) @ _B6.T)
check("indirect_inference: distance_t is (data - simulated) over the square root of the diagonal of "
      "(1 + n/N)(V - B (B'V^-1 B)^-1 B'), written here (rel <= 1e-6); its sum of squares is not J (m - k = 2 df)",
      np.allclose(f6["distance_t"].to_numpy(), d6 / np.sqrt(np.diag(_Vd6)), rtol=1e-6)
      and bool(np.all(np.abs(f6["distance_t"].to_numpy()) < 1)), (f6["distance_t"].to_numpy(), d6 / np.sqrt(np.diag(_Vd6))))
check("indirect_inference: cov= with the same matrix gives the same result as influence=",
      np.allclose(quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V6, bounds=B_MA)["table"].to_numpy(),
                  f6["table"].to_numpy(), rtol=1e-10))
# units of the statistics: nothing changes
scale = np.array([1.0, 100.0, 1e-3, 7.0])
f6u = quiet(est.indirect_inference, sim_ma1, sh6, y6, lambda y: scale * ar3(y), [0.3, 0.8], cov=V6 * np.outer(scale, scale),
            bounds=B_MA)
check("indirect_inference: statistics in other units (with their covariance): same estimates, SEs and J (<= 1e-6)",
      np.allclose(f6u["params"], f6["params"], rtol=1e-6) and np.allclose(f6u["table"]["se"], f6["table"]["se"], rtol=1e-6)
      and abs(f6u["j"] - f6["j"]) < 1e-6, (f6u["params"].to_numpy(), f6u["j"]))
# covariance by simulated data sets, in two steps
cs6 = [np.random.default_rng(100 + i).standard_normal(n6 + 1) for i in range(300)]
f6c = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov_shocks=cs6, bounds=B_MA)
check("indirect_inference with cov_shocks (300 simulated sets): estimates within 0.5 SE of those with the influence "
      "functions, SEs within 20%, cov_source recorded",
      np.all(np.abs(f6c["params"].to_numpy() - f6["params"].to_numpy()) < 0.5 * f6["table"]["se"].to_numpy())
      and np.all(np.abs(f6c["table"]["se"].to_numpy() / f6["table"]["se"].to_numpy() - 1) < 0.20)
      and f6c["used"]["cov_source"] == "cov_shocks" and f6["used"]["cov_source"] == "influence" and f6c["j_p"] is not None,
      (f6c["params"].to_numpy(), f6c["table"]["se"].to_numpy(), f6["table"]["se"].to_numpy()))
# the two steps of cov_shocks by another route: the covariance across the simulated sets computed here, at the
# starting value, at the first estimate and at the second, each passed through cov=
_cov_at = lambda r: np.cov(np.array([ar3(sim_ma1(r, s)) for s in cs6]).T)          # noqa: E731
_s1 = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=_cov_at(np.array([0.3, 0.8])), bounds=B_MA)
_s2 = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=_cov_at(_s1["params"].to_numpy()), bounds=B_MA)
check("indirect_inference with cov_shocks: the estimate is that of the weight from the covariance at the first-step "
      "estimate (rel <= 1e-6), which differs from the first step in the 4th digit or earlier; the covariance "
      "reported is the one simulated at the final estimate (rel <= 1e-8)",
      np.allclose(f6c["params"].to_numpy(), _s2["params"].to_numpy(), rtol=1e-6)
      and np.max(np.abs(_s2["params"].to_numpy() - _s1["params"].to_numpy())) > 1e-5
      and np.allclose(f6c["stat_cov"], _cov_at(f6c["params"].to_numpy()), rtol=1e-8),
      (f6c["params"].to_numpy(), _s2["params"].to_numpy(), _s1["params"].to_numpy()))
# no covariance: estimates only
f6n = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], bounds=B_MA)
check("indirect_inference without a covariance: estimates, NaN standard errors, no J, and a warning that says what "
      "to pass", bool(f6n["table"]["se"].isna().all()) and f6n["j"] is None and f6n["j_p"] is None and f6n["stat_cov"] is None
      and has(f6n, "no covariance of the data statistics", "warning") and f6n["used"]["weight"] == "identity"
      and np.all(np.abs(f6n["params"].to_numpy() - f6["params"].to_numpy()) < 0.05), f6n["table"])
# another weight: sandwich, no J
f6w = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V6, weight=np.eye(4), bounds=B_MA)
Bw = f6w["jacobian"]
Aw = np.linalg.inv(Bw.T @ Bw)
check("indirect_inference with weight=I: sandwich (B'B)^-1 B'VB (B'B)^-1 (1 + n/N) (rel <= 1e-8), no J, a notice, and "
      "SEs not smaller than the efficient ones",
      np.allclose(f6w["cov"].to_numpy(), 1.1 * Aw @ Bw.T @ V6 @ Bw @ Aw, rtol=1e-8) and f6w["j"] is None
      and has(f6w, "sandwich", "notice") and np.all(f6w["table"]["se"].to_numpy() >= f6["table"]["se"].to_numpy() * 0.999),
      (f6w["table"]["se"].to_numpy(), f6["table"]["se"].to_numpy()))


# exactly identified, the auxiliary model is the structural one: AR(1) by least squares
def ar1_stat(y):
    b = y[:-1] @ y[1:] / (y[:-1] @ y[:-1])
    return np.array([b, np.sqrt(np.mean((y[1:] - b * y[:-1]) ** 2))])


def ar1_infl(y):
    b, s = ar1_stat(y)
    u = y[1:] - b * y[:-1]
    return np.column_stack([y[:-1] * u / np.mean(y[:-1] ** 2), (u ** 2 - s ** 2) / (2 * s)])


sh7 = [np.random.default_rng(700 + i).standard_normal(T1) for i in range(10)]
V7 = est._gmm_S(ar1_infl(y1), None, "parzen", True) / (T1 - 1)
f7 = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], cov=V7, names=["rho1", "sigma"], bounds=B_AR)
check("indirect_inference, exactly identified (AR(1) through its own least squares): simulated statistics equal the "
      "data's (<= 1e-8), J = 0 by construction with p None and the notice, no identification warning",
      np.max(np.abs(f7["simulated"].to_numpy() - f7["statistic"].to_numpy())) <= 1e-8 and f7["j_df"] == 0 and f7["j_p"] is None
      and has(f7, "exactly identified", "notice") and not any(w["level"] == "warning" for w in f7["warnings"])
      and bool(f7["distance_t"].isna().all()), (f7["simulated"].to_numpy(), f7["warnings"]))
check("indirect_inference, exactly identified: SEs are those of the statistic times sqrt(1 + 1/H) up to the slope of "
      "the binding function, which is near 1 here (<= 5%)",
      np.all(np.abs(f7["table"]["se"].to_numpy() / (np.sqrt(np.diag(V7)) * np.sqrt(1.1)) - 1) < 0.05),
      f7["table"]["se"].to_numpy() / np.sqrt(np.diag(V7)))

# chosen moments (simulated method of moments) and identification
mom = lambda y: np.array([np.var(y), np.mean(y[1:] * y[:-1]), np.mean(y[2:] * y[:-2])])
cs8 = [np.random.default_rng(800 + i).standard_normal(n6 + 1) for i in range(200)]
f8 = quiet(est.indirect_inference, sim_ma1, sh6, y6, mom, [0.3, 0.8], cov_shocks=cs8, names=["psi", "sigma"],
           stat_names=["var", "acov1", "acov2"], bounds=B_MA)
check("indirect_inference with chosen moments (variance and two autocovariances of an MA(1)): truth inside the 95% "
      "CI, J with 1 df does not reject, no warning",
      bool(((f8["table"]["ci_low"] < [0.5, 1.0]) & (f8["table"]["ci_high"] > [0.5, 1.0])).all()) and f8["j_df"] == 1
      and f8["j_p"] > 0.05 and not f8["warnings"], (f8["table"], f8["j_p"], f8["warnings"]))
f8n = quiet(est.indirect_inference, sim_ma1, sh6, y6, lambda y: np.array([np.var(y), np.mean(y ** 4)]), [0.3, 0.8],
            cov_shocks=cs8, names=["psi", "sigma"], bounds=B_MA, starts=[[0.6, 0.9], [-0.4, 1.0], [0.1, 1.1]])
check("indirect_inference, not identified (variance and fourth moment of a Gaussian MA(1) depend on the parameters "
      "only through the variance): a warning, and no standard error reported as valid",
      any(w["level"] == "warning" for w in f8n["warnings"])
      and (bool(f8n["table"]["se"].isna().all()) or has(f8n, "ended at different parameters")),
      (f8n["table"], [w["message"][:70] for w in f8n["warnings"]]))
sim_prod = lambda r, e: r[0] * r[1] * e                                            # noqa: E731  only the product enters
mom3 = lambda y: np.array([np.std(y), np.mean(np.abs(y)), np.mean(y ** 2) ** 0.5 * 1.5])   # noqa: E731
y9 = 2.0 * np.random.default_rng(90).standard_normal(500)
sh9 = [np.random.default_rng(900 + i).standard_normal(500) for i in range(5)]
cs9 = [np.random.default_rng(950 + i).standard_normal(500) for i in range(60)]
f9 = quiet(est.indirect_inference, sim_prod, sh9, y9, lambda y: mom3(y)[:2], [1.0, 1.5], cov_shocks=cs9, starts=[])
check("indirect_inference, a simulator in which only the product of two parameters enters (2 statistics, 2 "
      "parameters): the Jacobian has rank 1, every SE is NaN and the warning says 'deficient rank'; the distance "
      "is not zero and J has no p-value",
      bool(f9["table"]["se"].isna().all()) and (has(f9, "deficient rank", "warning") or has(f9, "a distance remains", "warning"))
      and f9["j_p"] is None and np.linalg.matrix_rank(f9["jacobian"], tol=1e-8) == 1,
      (f9["table"], [w["message"][:80] for w in f9["warnings"]]))
f9r = quiet(est.indirect_inference, sim_prod, sh9, y9, lambda y: np.array([np.std(y), np.mean(np.abs(y)), np.mean(y ** 4) ** 0.25]),
            [1.0, 1.5], cov_shocks=cs9, starts=[])
check("indirect_inference, the same simulator with three statistics (m > k, so a remaining distance is allowed): only "
      "the rank of the Jacobian shows it: SEs NaN, the 'deficient rank' warning, J's p-value NaN",
      bool(f9r["table"]["se"].isna().all()) and has(f9r, "deficient rank", "warning") and f9r["j_df"] == 1
      and np.isnan(f9r["j_p"]) and not has(f9r, "a distance remains"), (f9r["table"], [w["message"][:80] for w in f9r["warnings"]]))
f7b = quiet(est.indirect_inference, sim_ar1, sh7, y1, ar1_stat, [0.5, 1.5], cov=V7, names=["rho1", "sigma"],
            bounds=[(-0.999, 0.7), (1e-6, None)], starts=[])
check("indirect_inference, exactly identified with a full-rank Jacobian but a bound in the way (rho1 <= 0.7 for an "
      "estimate of 0.80): the distance cannot be closed: SEs NaN, the 'a distance remains' warning and the bound "
      "warning, no 'deficient rank'",
      bool(f7b["table"]["se"].isna().all()) and has(f7b, "a distance remains", "warning") and has(f7b, "upper bound 0.7", "warning")
      and not has(f7b, "deficient rank") and abs(f7b["params"].iloc[0] - 0.7) < 1e-9
      and np.linalg.matrix_rank(f7b["jacobian"], tol=1e-6) == 2, (f7b["table"], [w["message"][:80] for w in f7b["warnings"]]))
y9b = np.concatenate([y9[:250], 5 * y9[250:]])                 # no normal scale reproduces sd and mean |y| at once
f9b = quiet(est.indirect_inference, lambda r, e: r[0] * e + 0 * r[1], sh9, y9b, lambda y: mom3(y)[:2], [1.0, 1.5],
            cov_shocks=cs9, starts=[])
check("indirect_inference, as many statistics as parameters and a model that cannot reproduce them (a normal scale "
      "for a mixture's sd and mean |y|; the second parameter enters nothing): SEs NaN and a warning",
      bool(f9b["table"]["se"].isna().all()) and any(w["level"] == "warning" for w in f9b["warnings"]),
      (f9b["table"], [w["message"][:80] for w in f9b["warnings"]]))
f8s = quiet(est.indirect_inference, sim_ma1, sh6, y6, lambda y: np.round(ar3(y), 1), [0.3, 0.8], bounds=B_MA, starts=[])
check("indirect_inference with a statistic in steps (rounded): warning that the statistics do not change",
      has(f8s, "do not change with", "warning"), [w["message"][:70] for w in f8s["warnings"]])

# refusals
check("indirect_inference refuses shocks that are not a list, a simulator with its own draws, two covariance "
      "sources, fewer statistics than parameters",
      raises(est.indirect_inference, sim_ma1, sh6[0], y6, ar3, [0.3, 0.8], text="must be a list")
      and raises(est.indirect_inference, sim_fresh, [None], y6, ar3, [0.3, 0.8], text="common random numbers")
      and raises(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V6, cov_shocks=cs6, text="at most one")
      and raises(est.indirect_inference, sim_ma1, sh6, y6, lambda y: np.array([np.var(y)]), [0.3, 0.8], text="order condition"))
check("indirect_inference refuses fewer than 20 cov_shocks, cov_shocks of another sample size, a covariance that is "
      "not positive definite (a repeated statistic), hac_lags without influence",
      raises(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov_shocks=cs6[:10], text="at least 20")
      and raises(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8],
                 cov_shocks=[c[:500] for c in cs6[:30]], text="depends on the sample size")
      and raises(est.indirect_inference, sim_ma1, sh6, y6, lambda y: np.append(ar3(y), ar3(y)[0]), [0.3, 0.8],
                 cov_shocks=cs6[:60], text="not positive definite")
      and raises(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V6, hac_lags=2, text="applies to influence"))
f6h = quiet(est.indirect_inference, sim_ma1, sh6[:1], y6, ar3, [0.3, 0.8], cov=V6, bounds=B_MA, starts=[])
check("indirect_inference with one simulated set of the size of the data: factor 2, a notice, SEs sqrt(2/1.1) of "
      "those with ten sets up to the change in the Jacobian (<= 10%)",
      abs(f6h["sim_factor"] - 2.0) < 1e-12 and has(f6h, "multiply the variance by 2 ", "notice")
      and np.all(np.abs(f6h["table"]["se"].to_numpy() / (f6["table"]["se"].to_numpy() * np.sqrt(2 / 1.1)) - 1) < 0.10),
      (f6h["table"]["se"].to_numpy(), f6["table"]["se"].to_numpy()))
f6a = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], influence=ar3_influence(y6), hac_lags="auto",
            kernel="bartlett", bounds=B_MA, starts=[])
check("indirect_inference: hac_lags='auto' on the influence functions is [n^(1/5)] - 1 = 2 lags, kernel recorded, and "
      "the covariance is the HAC one divided by n",
      f6a["used"]["hac_lags"] == 2 and f6a["used"]["kernel"] == "bartlett"
      and np.allclose(f6a["stat_cov"], est._gmm_S(ar3_influence(y6), 2, "bartlett", True) / (n6 - 3), rtol=1e-12), f6a["used"])

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    est.indirect_inference(sim_ma1, sh6, y6, ar3, [0.3, 0.8], cov=V6, names=["psi", "sigma"],
                           stat_names=["b1", "b2", "b3", "s"], bounds=B_MA, starts=[])
txt = buf.getvalue()
check("indirect_inference show: method, n and N with the factor, data and simulated statistics side by side with "
      "their t, the table, J with 'p (right tail)', the searches",
      "Indirect inference (4 statistics, 10 simulated data sets, efficient weight)" in txt
      and "n = 1000, N = 10000 simulated rows (variance x 1.1)" in txt and "simulated" in txt and "b3" in txt
      and "psi" in txt and "df = 2, p (right tail) = " in txt and "Searches: 1 starting values, 1 converged" in txt, txt)

# known truth: 300 samples of n = 400, H = 5; bands fixed before running
R7, n7 = 300, 400
rng = np.random.default_rng(909)
E7 = np.empty((R7, 2)); S7 = np.empty((R7, 2)); J7 = np.empty(R7)
for i in range(R7):
    yi = sim_ma1([0.5, 1.0], rng.standard_normal(n7 + 1))
    si = [rng.standard_normal(n7 + 1) for _ in range(5)]
    fi = quiet(est.indirect_inference, sim_ma1, si, yi, ar3, [0.4, 0.9], influence=ar3_influence(yi), bounds=B_MA, starts=[])
    E7[i], S7[i], J7[i] = fi["params"].to_numpy(), fi["table"]["se"].to_numpy(), fi["j"]
cov7 = (np.abs(E7 - [0.5, 1.0]) <= stats.norm.ppf(0.975) * S7).mean(0)
size7 = float((J7 > stats.chi2.ppf(0.95, 2)).mean())
check(f"indirect_inference Monte Carlo ({R7} x {n7}, H = 5): 95% CI coverage of psi and sigma in [0.91, 0.98]",
      np.all((cov7 >= 0.91) & (cov7 <= 0.98)), cov7)
check("indirect_inference Monte Carlo: J rejects at 5% in [0.02, 0.09] of the samples (size)", 0.02 <= size7 <= 0.09, size7)
check("indirect_inference Monte Carlo: the spread of the estimates is the mean standard error (ratio in [0.88, 1.12]); "
      "without the factor 1 + 1/H = 1.2 it would be about 1.10 times larger",
      np.all((E7.std(0) / S7.mean(0) >= 0.88) & (E7.std(0) / S7.mean(0) <= 1.12)), E7.std(0) / S7.mean(0))

# =========================================================================================================
# v2.12.15: a variance that is zero or negative reaches emm and indirect_inference as a NaN row with a finding
# (estimation._table; the variance is made negative here, since no simple input of theirs gives one)
# =========================================================================================================
_orig_table = est._table


def _neg_first(e, c, *a, **k):
    c = np.array(c, float)
    if np.isfinite(c[0, 0]):
        c[0, 0] = -abs(c[0, 0]) * 1e-20
    return _orig_table(e, c, *a, **k)


est._table = _neg_first
try:
    f6n = quiet(est.indirect_inference, sim_ma1, sh6, y6, ar3, [0.3, 0.8], influence=ar3_influence(y6),
                names=["psi", "sigma"], stat_names=["b1", "b2", "b3", "s"], bounds=B_MA)
    f1n = quiet(est.emm, sim_ar1, eps1, y1, ll_ar2, [0.5, 1.5], theta0=[0.5, 0.0, 1.0], names=["rho1", "sigma"],
                bounds=B_AR)
finally:
    est._table = _orig_table
for _lab, _fn, _f0, _first in (("indirect_inference", f6n, f6, "psi"), ("emm", f1n, f1, "rho1")):
    _zn = [w for w in _fn["warnings"] if "zero or negative" in w["message"]]
    check(f"v2.12.15 {_lab} with the variance of its first parameter made negative: that row has NaN se, z, p and "
          "interval, the second keeps the standard error of the untouched fit, and one finding of level warning names it",
          _fn["table"].loc[_first, ["se", "z", "p", "ci_low", "ci_high"]].isna().all()
          and abs(_fn["table"]["se"].iloc[1] / _f0["table"]["se"].iloc[1] - 1) < 1e-12
          and len(_zn) == 1 and _zn[0]["level"] == "warning" and f"variance of {_first} is zero or negative" in _zn[0]["message"]
          and "do not report a p-value" in _zn[0]["action"], (_fn["table"], _zn))
    check(f"v2.12.15 {_lab} untouched: no such finding, attrs['no_se'] empty",
          not any("zero or negative" in w["message"] for w in _f0["warnings"]) and _f0["table"].attrs["no_se"] == [],
          _f0["warnings"])

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
