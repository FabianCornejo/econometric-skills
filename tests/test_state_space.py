"""Tests for the general state-space functions of state_space.py (v2.9.0, proposal E4): unobserved_components,
kalman_steady_state, kalman_filter, and the old kalman_regression checked against kalman_filter.

References, all by another route than the function:
- closed forms written here: the positive root of the scalar Riccati equation of a hidden AR(1) with noise
  (QuantEcon lecture-python.myst 3437219, "The Kalman Filter and Its Implied VAR", exercise kf_ex1, which prints
  Sigma = 0.530899 and K = 0.312110 for rho = 0.9, sigma_w = 0.5, sigma_v = 1) and the steady state of the local
  level model, P = s2e (q + sqrt(q^2 + 4q)) / 2 (Harvey 1989);
- published values: Durbin and Koopman (2012), Nile local level, s2e = 15099 and s2n = 1469.1 (also used as "the
  maximum likelihood values" in Estima's "State Space Methods in RATS");
- recursions written here: the Kalman filter with skipped updates for missing values, the Rauch-Tung-Striebel
  smoother, the Riccati difference equation, and population projections of y on its own lags from the state-space
  autocovariances (the implied VAR coefficients);
- simulation with known truth: local level variances (coverage), latent AR plus noise (identification warning).
Measurements that fixed the thresholds: claude/medicoes-v2.9.0.md (development repository), M4 to M7.

Run from the repository root:  python3 tests/test_state_space.py
"""
import contextlib
import io
import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm

import _console  # noqa: F401  (v2.12.19: the checks of the caution print ² and √)
import estimation as est
import state_space as ss

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def close(a, b, rtol=1e-8, atol=0.0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))


def near(a, b, tol):
    """Absolute comparison with a published value (tools/validation_diffs.py measures it through this helper)."""
    return bool(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))) <= tol)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


NILE = sm.datasets.nile.load_pandas().data["volume"].astype(float)

# ------------------------------------------------------------------ R1: scalar Riccati, closed form and the lecture
rho, sw, sv = 0.9, 0.5, 1.0
b = sv ** 2 * (1 - rho ** 2) - sw ** 2
S_closed = (-b + np.sqrt(b * b + 4 * sv ** 2 * sw ** 2)) / 2          # positive root of the quadratic
K_closed = rho * S_closed / (S_closed + sv ** 2)
r = quiet(ss.kalman_steady_state, rho, sw, 1.0, sv)
check("R1: Sigma equals the positive root of the scalar Riccati quadratic (1e-10)",
      close(r["Sigma"][0, 0], S_closed, 1e-10), (r["Sigma"], S_closed))
check("R1: K equals rho Sigma / (Sigma + sigma_v^2) (1e-10)", close(r["K"][0, 0], K_closed, 1e-10), r["K"])
check("R1: Sigma and K match the lecture's printed 0.530899 and 0.312110 (half a unit of the 6th decimal)",
      near([r["Sigma"][0, 0], r["K"][0, 0]], [0.530899, 0.312110], 5e-7), (r["Sigma"], r["K"]))
check("R1: innovation variance = Sigma + sigma_v^2; filtered covariance = Sigma - Sigma^2/(Sigma + sigma_v^2)",
      close(r["innovation_cov"][0, 0], S_closed + 1.0, 1e-10)
      and close(r["Sigma_filtered"][0, 0], S_closed - S_closed ** 2 / (S_closed + 1), 1e-10))
check("R1: filter root = rho - K (a scalar A - K G)", close(r["filter_root"], rho - K_closed, 1e-10))
check("R1: detectable and stabilizable, no warning, used records the DARE",
      r["detectable"] and r["stabilizable"] and r["warnings"] == [] and "Riccati" in r["used"]["method"])

# ------------------------------------------------------------------ R2: local level steady state (Harvey)
for s2e, s2n in ((15099.0, 1469.1), (1.0, 0.01), (2.5e-6, 4e-4)):
    q = s2n / s2e
    P_closed = s2e * (q + np.sqrt(q * q + 4 * q)) / 2
    rr = quiet(ss.kalman_steady_state, 1.0, np.sqrt(s2n), 1.0, np.sqrt(s2e))
    check(f"R2: local level (s2e = {s2e:g}, s2n = {s2n:g}): Sigma = s2e (q + sqrt(q^2 + 4q))/2 (1e-9)",
          close(rr["Sigma"][0, 0], P_closed, 1e-9), (rr["Sigma"], P_closed))

# ------------------------------------------------------------------ R1b: matrix system, Riccati iterated here
A2 = np.array([[0.8, 0.3], [0.0, 0.5]])
C2 = np.array([[0.6, 0.0], [0.2, 0.4]])
G2 = np.array([[1.0, 0.0]])
H2 = np.array([[0.7]])
S = np.eye(2)
for _ in range(5000):
    F_ = G2 @ S @ G2.T + H2 @ H2.T
    S = A2 @ S @ A2.T + C2 @ C2.T - A2 @ S @ G2.T @ np.linalg.inv(F_) @ G2 @ S @ A2.T
r2 = quiet(ss.kalman_steady_state, A2, C2, G2, H2, var_lags=40)
check("R1b: 2-state system: Sigma equals 5000 iterations of the Riccati difference equation (1e-10)",
      close(r2["Sigma"], S, 1e-10), (r2["Sigma"], S))
# implied VAR coefficients against population projections from the autocovariances
Sx = np.linalg.solve(np.eye(4) - np.kron(A2, A2), (C2 @ C2.T).ravel()).reshape(2, 2)   # stationary Var(x)
R2_ = (H2 @ H2.T)[0, 0]


def gam(h):
    return (G2 @ np.linalg.matrix_power(A2, h) @ Sx @ G2.T)[0, 0] + (R2_ if h == 0 else 0.0)


J = 60
Gm = np.array([[gam(abs(i - j)) for j in range(J)] for i in range(J)])
g = np.array([gam(h) for h in range(1, J + 1)])
proj = np.linalg.solve(Gm, g)
Bj = np.array([b_[0, 0] for b_ in r2["var_coefficients"]])
check("R1b: implied VAR coefficients B_j = G(A - KG)^(j-1)K equal the population projection of y on 60 own lags, "
      "first 10 lags (1e-8)", close(Bj[:10], proj[:10], atol=1e-8), (Bj[:5], proj[:5]))
check("R1b: var_lags_to_1pct is the first lag below 1% of lag 1",
      r2["var_lags_to_1pct"] == next(j + 1 for j, v in enumerate(np.abs(Bj)) if v < 0.01 * abs(Bj[0])))
r3 = quiet(ss.kalman_steady_state, A2, C2, G2, H2, var_lags=3)
check("R1b: with too few var_lags, a notice that the implied VAR is truncated",
      r3["var_lags_to_1pct"] is None and any(w["level"] == "notice" and "1%" in w["message"] for w in r3["warnings"]))
r0 = quiet(ss.kalman_steady_state, A2, C2, G2, H2)
check("R1b: without var_lags the VAR keys are absent", "var_coefficients" not in r0 and "var_lags_to_1pct" not in r0)
# a mode the observations cannot see: A = diag(1, 0.5), G sees only the stable one
rnd = quiet(ss.kalman_steady_state, np.diag([1.0, 0.5]), np.eye(2), np.array([[0.0, 1.0]]), np.array([[1.0]]))
check("R1b: an unstable mode outside G: not detectable, with a warning",
      (not rnd["detectable"]) and any(w["level"] == "warning" and "detectable" in w["message"]
                                     for w in rnd["warnings"]))

# ------------------------------------------------------------------ R4: filter with missing values, recursion here
y4 = NILE.to_numpy().copy()
y4[20:40] = np.nan
y4[60:80] = np.nan
s2e, s2n = 15099.0, 1469.1
a, P, ll, pred, filt = 1000.0, 1e6, 0.0, [], []
for t in range(len(y4)):
    pred.append(a)
    if not np.isnan(y4[t]):
        F_ = P + s2e
        e = y4[t] - a
        ll += -0.5 * (np.log(2 * np.pi * F_) + e * e / F_)
        a, P = a + P / F_ * e, P - P * P / F_
    filt.append(a)
    P = P + s2n
kf = quiet(ss.kalman_filter, y4, 1.0, np.sqrt(s2n), 1.0, np.sqrt(s2e), x0=[1000.0], P0=[[1e6]])
check("R4: Nile with 21-40 and 61-80 missing: predicted and filtered levels equal the recursion written here (1e-9)",
      close(kf["predicted"]["x1"], pred, 1e-9) and close(kf["filtered"]["x1"], filt, 1e-9))
check("R4: log-likelihood sums only the observed values and equals the recursion (1e-9)",
      close(kf["loglik"], ll, 1e-9) and kf["n"] == 60, (kf["loglik"], ll, kf["n"]))
check("R4: innovations NaN at the missing dates; a notice counts the 40 missing values",
      kf["innovations"].iloc[20:40].isna().all().all() and kf["innovations"].iloc[:20].notna().all().all()
      and any("40 missing" in w["message"] for w in kf["warnings"]))
check("R4: at a missing date the filtered state equals the predicted one and its SE grows",
      close(kf["filtered"]["x1"].iloc[25], kf["predicted"]["x1"].iloc[25])
      and kf["filtered_se"]["x1"].iloc[39] > kf["filtered_se"]["x1"].iloc[20])

# ------------------------------------------------------------------ R5: 2 states, 2 observables, RTS smoother here
rng = np.random.default_rng(29001)
A5 = np.array([[0.9, 0.1], [0.0, 0.7]])
C5 = np.array([[0.5, 0.0], [0.1, 0.3]])
G5 = np.array([[1.0, 0.0], [0.5, 1.0]])
H5 = np.array([[0.8, 0.0], [0.0, 0.4]])
T5 = 80
x = np.zeros(2)
Y5 = np.zeros((T5, 2))
for t in range(T5):
    Y5[t] = G5 @ x + H5 @ rng.normal(size=2)
    x = A5 @ x + C5 @ rng.normal(size=2)
Y5[10, 0] = np.nan
Y5[30:33, :] = np.nan
x0, P0 = np.array([0.2, -0.1]), np.eye(2) * 2.0
Q5, R5 = C5 @ C5.T, H5 @ H5.T
a, P = x0.copy(), P0.copy()
ap, Pp, af, Pf, ll5 = [], [], [], [], 0.0
for t in range(T5):
    ap.append(a.copy())
    Pp.append(P.copy())
    o = ~np.isnan(Y5[t])
    if o.any():
        Gt, Rt = G5[o], R5[np.ix_(o, o)]
        F_ = Gt @ P @ Gt.T + Rt
        e = Y5[t, o] - Gt @ a
        Kf = P @ Gt.T @ np.linalg.inv(F_)
        ll5 += -0.5 * (o.sum() * np.log(2 * np.pi) + np.log(np.linalg.det(F_)) + e @ np.linalg.solve(F_, e))
        a, P = a + Kf @ e, P - Kf @ Gt @ P
    af.append(a.copy())
    Pf.append(P.copy())
    a, P = A5 @ a, A5 @ P @ A5.T + Q5
xs = [None] * T5
xs[-1] = af[-1]
for t in range(T5 - 2, -1, -1):
    Jt = Pf[t] @ A5.T @ np.linalg.inv(Pp[t + 1])
    xs[t] = af[t] + Jt @ (xs[t + 1] - ap[t + 1])
kf5 = quiet(ss.kalman_filter, Y5, A5, C5, G5, H5, x0=x0, P0=P0, state_names=["a", "b"])
# statsmodels stops updating P once it has converged, which leaves differences of ~5e-10 (claude/medicoes-v2.9.0.md, M1)
check("R5: 2x2 system with a partly missing date and a missing block: filtered states equal the recursion (1e-8)",
      close(kf5["filtered"].to_numpy(), np.array(af), 0, 1e-8), np.abs(kf5["filtered"].to_numpy() - np.array(af)).max())
check("R5: smoothed states equal the Rauch-Tung-Striebel smoother written here (1e-8)",
      close(kf5["smoothed"].to_numpy(), np.array(xs), 0, 1e-8), np.abs(kf5["smoothed"].to_numpy() - np.array(xs)).max())
check("R5: log-likelihood equals the recursion (1e-9); n counts the 154 observed values",
      close(kf5["loglik"], ll5, 1e-9) and kf5["n"] == 2 * T5 - 7, (kf5["loglik"], ll5, kf5["n"]))
check("R5: state_names label the columns", list(kf5["filtered"].columns) == ["a", "b"])
kf5s = quiet(ss.kalman_filter, Y5, A5, C5, G5, H5)
Pst = np.linalg.solve(np.eye(4) - np.kron(A5, A5), Q5.ravel()).reshape(2, 2)
check("R5: with no P0 and a stable A, the first predicted SE is the stationary one (Lyapunov solved here)",
      close(kf5s["predicted_se"].iloc[0].to_numpy(), np.sqrt(np.diag(Pst)), 1e-9))
try:
    quiet(ss.kalman_filter, NILE, 1.0, 1.0, 1.0, 1.0)
    check("R5: a unit root with no P0 is refused", False)
except ValueError as e_:
    check("R5: a unit root with no P0 is refused, and the message names P0=\"diffuse\"", "diffuse" in str(e_))

# ------------------------------------------------------------------ R3: Nile, published MLE
uc = quiet(ss.unobserved_components, NILE)
tb = uc["table"]
check("R3: Nile local level: s2e and s2n within 0.01% (relative) of Durbin and Koopman's 15099 and 1469.1",
      near([tb.loc["sigma2.irregular", "estimate"] / 15099, tb.loc["sigma2.level", "estimate"] / 1469.1], [1, 1],
           1e-4), tb)
ll_dk = quiet(ss.kalman_filter, NILE, 1.0, np.sqrt(1469.1), 1.0, np.sqrt(15099.0), P0="diffuse")["loglik"]
ll_own = quiet(ss.kalman_filter, NILE, 1.0, np.sqrt(tb.loc["sigma2.level", "estimate"]), 1.0,
               np.sqrt(tb.loc["sigma2.irregular", "estimate"]), P0="diffuse")["loglik"]
check("R3: the log-likelihood at the published point and at the estimate differ by less than 0.01 (flat surface)",
      abs(ll_dk - ll_own) < 0.01 and ll_own >= ll_dk - 1e-6, (ll_dk, ll_own))
check("R3: the reported log-likelihood (fitted on y / scale) equals the raw-scale filter at the estimate (1e-8)",
      close(uc["loglik"], ll_own, 1e-8), (uc["loglik"], ll_own))
check("R3: n = 99 (100 values, 1 diffuse state), k = 2, converged",
      uc["n"] == 99 and uc["k"] == 2 and uc["converged"] and uc["used"]["n_diffuse"] == 1)
check("R3: signal-to-noise = s2n / s2e", close(uc["signal_to_noise"]["level"],
                                                 tb.loc["sigma2.level", "estimate"] / tb.loc["sigma2.irregular",
                                                                                             "estimate"], 1e-12))
check("R3: variances carry no p-value and a log-scale CI around the estimate",
      tb.loc[["sigma2.irregular", "sigma2.level"], "p"].isna().all()
      and (tb["ci_low"] < tb["estimate"]).all() and (tb["estimate"] < tb["ci_high"]).all())
sm_level = quiet(ss.kalman_filter, NILE, 1.0, np.sqrt(tb.loc["sigma2.level", "estimate"]), 1.0,
                 np.sqrt(tb.loc["sigma2.irregular", "estimate"]), P0="diffuse")
check("R3: filtered and smoothed levels equal the raw-scale filter at the estimate (1e-7)",
      close(uc["states"]["level_filtered"], sm_level["filtered"]["x1"], 1e-7)
      and close(uc["states"]["level_smoothed"], sm_level["smoothed"]["x1"], 1e-7))
check("R3: smoothed and filtered levels differ inside the sample and agree at the last date",
      abs(uc["states"]["level_smoothed"].iloc[10] - uc["states"]["level_filtered"].iloc[10]) > 1
      and close(uc["states"]["level_smoothed"].iloc[-1], uc["states"]["level_filtered"].iloc[-1], 1e-10))

# ------------------------------------------------------------------ equivariance (lesson of v2.5.2; M4)
base = tb["estimate"]
same = True
for sc, off in ((1e-6, 0.0), (1e6, 0.0), (1.0, 1e9), (1e3, -5e5)):
    u_ = quiet(ss.unobserved_components, NILE * sc + off)
    same &= close(u_["table"]["estimate"] / np.where(u_["table"].index.str.startswith("sigma2."), sc ** 2, sc),
                  base, 1e-4)
    same &= [w["level"] for w in u_["warnings"]] == [w["level"] for w in uc["warnings"]]
    same &= close(u_["loglik"] + u_["n"] * np.log(sc), uc["loglik"], rtol=1e-6)
check("equivariance: Nile x 1e-6, x 1e6, + 1e9 and x 1e3 - 5e5: the same variances in units of y (1e-4), the same "
      "findings and the log-likelihood shifted by n log(scale)", same)
lt = quiet(ss.unobserved_components, NILE, trend="local linear trend")
lt6 = quiet(ss.unobserved_components, NILE * 1e6, trend="local linear trend")
check("equivariance: local linear trend on the Nile flags the slope variance at zero at both scales "
      "(statsmodels' defaults gave a slope variance of 9801 x scale^2 at x 1000)",
      any("sigma2.trend is estimated at zero" in w["message"] for w in lt["warnings"])
      and any("sigma2.trend is estimated at zero" in w["message"] for w in lt6["warnings"]))

# ------------------------------------------------------------------ likelihood comparisons through estimation.lr_test
try:
    quiet(est.lr_test, lt, uc)
    check("lr_test refuses local linear trend against local level (n 98 against 99: different diffuse states)", False)
except ValueError:
    check("lr_test refuses local linear trend against local level (n 98 against 99: different diffuse states)", True)
const = quiet(ss.unobserved_components, NILE, trend="constant")
lr = quiet(est.lr_test, uc, const, boundary=True)
check("lr_test accepts local level against constant (same n = 99) with the boundary mixture: LR = 2 (ll1 - ll0)",
      const["n"] == 99 and close(lr["statistic"], 2 * (uc["loglik"] - const["loglik"]), 1e-12) and lr["p"] < 1e-6,
      lr)

# ------------------------------------------------------------------ B2: boundary finding, both sides of 1e-6
check("B2: the boundary cut is 1e-6 of the largest variance", ss._BOUNDARY == 1e-6)


def ll_sim(seed, T=200, q=0.001):
    rg = np.random.default_rng(seed)
    return np.cumsum(rg.normal(scale=np.sqrt(q), size=T)) + rg.normal(size=T)


z1 = quiet(ss.unobserved_components, ll_sim(1))
z14 = quiet(ss.unobserved_components, ll_sim(14))
rat1 = z1["table"].loc["sigma2.level", "estimate"] / z1["table"]["estimate"].max()
rat14 = z14["table"].loc["sigma2.level", "estimate"] / z14["table"]["estimate"].max()
check(f"B2: seed 1 (ratio {rat1:.1e} < 1e-6): warning, CI NaN",
      rat1 < 1e-6 and any("sigma2.level is estimated at zero" in w["message"] and w["level"] == "warning"
                          for w in z1["warnings"]) and np.isnan(z1["table"].loc["sigma2.level", "ci_low"]))
check(f"B2: seed 14 (ratio {rat14:.1e}, between 1e-6 and 1e-4): no boundary warning",
      1e-6 < rat14 < 1e-4 and not any("estimated at zero" in w["message"] for w in z14["warnings"]))
t14 = z14["table"].loc["sigma2.level"]
check("B2: seed 14: its SE exceeds the estimate, so no interval and an 'imprecise' notice (review r1 of v2.9.0)",
      t14.se > t14.estimate and np.isnan(t14.ci_low)
      and any(w["level"] == "notice" and "sigma2.level is imprecise" in w["message"] for w in z14["warnings"]))

# ------------------------------------------------------------------ B1: coverage of the irregular variance CI
R = 100
cov_e = 0
for rep in range(R):
    rg = np.random.default_rng(88100 + rep)
    yy = np.cumsum(rg.normal(scale=np.sqrt(0.1), size=100)) + rg.normal(size=100)
    t_ = quiet(ss.unobserved_components, yy * 37 + 1000)["table"].loc["sigma2.irregular"]
    cov_e += t_.ci_low <= 37 ** 2 <= t_.ci_high
check(f"B1: local level, T = 100, q = 0.1, {R} samples: the 95% CI of the measurement-error variance covers the "
      "truth in 0.90 to 0.99 of them (0.95 in 200 samples, M7b)", 0.90 <= cov_e / R <= 0.99, cov_e / R)


# ------------------------------------------------------------------ B3: latent AR(1) + noise (kf_ex3) and weak ID
def ar_noise(seed, T, rho_):
    rg = np.random.default_rng(seed)
    x_ = np.zeros(T + 200)
    for t in range(1, T + 200):
        x_[t] = rho_ * x_[t - 1] + 0.5 * rg.normal()
    return x_[200:] + rg.normal(size=T)


f9 = f2 = 0
R3_ = 40
for rep in range(R3_):
    u9 = quiet(ss.unobserved_components, ar_noise(97000 + rep, 300, 0.9), trend="constant", ar=1)
    u2 = quiet(ss.unobserved_components, ar_noise(96000 + rep, 300, 0.2), trend="constant", ar=1)
    f9 += any("almost confounded" in w["message"] for w in u9["warnings"])
    f2 += any("almost confounded" in w["message"] for w in u2["warnings"])
    if rep == 0:
        rho0 = u9["table"].loc["ar.L1", "estimate"]
check(f"B3: kf_ex3 design (T = 300, rho = 0.9): rho estimated within 0.15 of 0.9 ({rho0:.3f})", abs(rho0 - 0.9) < 0.15)
check(f"B3: weak-identification warning in at most 10% of samples with rho = 0.9 ({f9}/{R3_}; 0.00 in 200, M7a) and "
      f"in at least 80% with rho = 0.2 ({f2}/{R3_}; 0.96 in 200)", f9 / R3_ <= 0.10 and f2 / R3_ >= 0.80, (f9, f2))
check("B3: the weak-identification cut is 0.9", ss._CORR_WEAK == 0.9)

# ------------------------------------------------------------------ B4: the old kalman_regression against kalman_filter
rg = np.random.default_rng(4040)
T4 = 300
xr = np.cumsum(rg.normal(size=T4)) + 50
bt = 1.0 + np.cumsum(rg.normal(scale=0.01, size=T4))
yr = 0.5 + bt * xr + rg.normal(scale=0.5, size=T4)
init, delta = 20, 1e-4
kr = ss.kalman_regression(yr, xr, delta=delta, init=init)
Xi = np.column_stack([np.ones(init), xr[:init]])
th, *_ = np.linalg.lstsq(Xi, yr[:init], rcond=None)
Rv = kr.attrs["R"]
qv = delta / (1 - delta)
Gt = np.zeros((1, 2, T4 - init))
Gt[0, 0, :] = 1.0
Gt[0, 1, :] = xr[init:]
kf4 = quiet(ss.kalman_filter, yr[init:], np.eye(2), np.sqrt(qv) * np.eye(2), Gt, np.sqrt(Rv), x0=th,
            P0=np.eye(2) * max(Rv, 1e-12) + qv * np.eye(2), state_names=["a", "b"])
check("B4: kalman_regression's predicted a and b equal kalman_filter with a time-varying G (1e-8)",
      close(kr["a_pred"].iloc[init:], kf4["predicted"]["a"], 1e-8)
      and close(kr["b_pred"].iloc[init:], kf4["predicted"]["b"], 1e-8))
check("B4: filtered coefficients, innovations and log-likelihood agree (1e-8)",
      close(kr["b_filt"].iloc[init:], kf4["filtered"]["b"], 1e-8)
      and close(kr["e"].iloc[init:], kf4["innovations"].iloc[:, 0], 1e-8, atol=1e-9)
      and close(kr.attrs["loglik"], kf4["loglik"], 1e-9), (kr.attrs["loglik"], kf4["loglik"]))
check("B4: used records the time-varying design", kf4["used"]["time_varying_G"] is True)

# ------------------------------------------------------------------ missing values in unobserved_components
y_m = NILE.copy()
y_m.iloc[20:40] = np.nan
um = quiet(ss.unobserved_components, y_m)
check("missing: n = 80 - 1 diffuse, positions are the index labels, a notice, innovations NaN there",
      um["n"] == 79 and um["missing"]["n_missing"] == 20 and um["missing"]["positions"] == list(range(20, 40))
      and any(w["level"] == "notice" and "20 missing" in w["message"] for w in um["warnings"])
      and um["innovations"].iloc[20:40].isna().all())
check("missing: the filtered level is flat across the gap and its SE grows",
      close(um["states"]["level_filtered"].iloc[20:40].to_numpy(), np.repeat(um["states"]["level_filtered"].iloc[19],
                                                                             20), 1e-9)
      and um["states"]["level_filtered_se"].iloc[39] > 2 * um["states"]["level_filtered_se"].iloc[19])

# ------------------------------------------------------------------ seasonal, exog and misspecification findings
rg = np.random.default_rng(5150)
Tm = 144
seas = np.tile(np.array([3, 1, 0, -1, -2, -1, 0, 1, 2, 3, 1, -7.0]), Tm // 12)
dum = (np.arange(Tm) == 80).astype(float)
ym = 100 + np.cumsum(rg.normal(scale=0.3, size=Tm)) + seas + 15 * dum + rg.normal(scale=0.5, size=Tm)
us = quiet(ss.unobserved_components, ym, seasonal=12, exog=pd.DataFrame({"strike": dum}))
check("exog: the intervention coefficient is near 15 and named after the column",
      "beta.strike" in us["table"].index and abs(us["table"].loc["beta.strike", "estimate"] - 15) < 3, us["table"])
check("seasonal: the seasonal state is in the states table", "seasonal_filtered" in us["states"]
      and us["used"]["seasonal"] == 12)
un = quiet(ss.unobserved_components, ym)
check("misspecification: a local level on a seasonal series flags autocorrelated innovations (warning)",
      any(w["level"] == "warning" and "autocorrelated" in w["message"] for w in un["warnings"]))

# ------------------------------------------------------------------ review r1 of v2.9.0: fixes, each with its check
y0 = NILE.copy()
y0.iloc[0] = np.nan
u0 = quiet(ss.unobserved_components, y0)
k0 = quiet(ss.kalman_filter, y0, 1.0, np.sqrt(u0["table"].loc["sigma2.level", "estimate"]), 1.0,
           np.sqrt(u0["table"].loc["sigma2.irregular", "estimate"]), P0="diffuse")
check("r1 S2-1: first value missing: n = 99 observed - 1 diffuse state = 98, and loglik equals the raw-scale filter "
      "(1e-8; it was log(scale) = 5.1 too high)", u0["n"] == 98 and close(u0["loglik"], k0["loglik"], 1e-8)
      and k0["n"] == 98, (u0["n"], u0["loglik"], k0["loglik"], k0["n"]))
y02 = NILE.copy()
y02.iloc[[0, 2]] = np.nan
check("r1 S2-1: local linear trend with y[0] and y[2] missing: n = 98 - 2 = 96",
      quiet(ss.unobserved_components, y02, trend="local linear trend")["n"] == 96)
Yd = np.cumsum(np.random.default_rng(0).normal(size=(60, 2)), axis=0)
check("r1 S2-1: kalman_filter, 2 states, P0 diffuse, 120 values: n = 118",
      quiet(ss.kalman_filter, Yd, np.eye(2), np.eye(2), np.eye(2), np.eye(2), P0="diffuse")["n"] == 118)
# S2-2: exog on any scale
xr_ = np.random.default_rng(31).normal(size=100)
yx = NILE.to_numpy() + 120 * xr_
bx = quiet(ss.unobserved_components, yx, exog=pd.DataFrame({"x": xr_}))
good = True
for c_ in (1e-6, 1e6):
    bc = quiet(ss.unobserved_components, yx, exog=pd.DataFrame({"x": xr_ * c_}))
    good &= bc["converged"] and close(bc["table"].loc["beta.x", "estimate"] * c_, bx["table"].loc["beta.x", "estimate"],
                                      1e-5) and close(bc["table"].loc["beta.x", "se"] * c_,
                                                      bx["table"].loc["beta.x", "se"], 1e-4) \
        and close(bc["table"].loc["beta.x", "p"], bx["table"].loc["beta.x", "p"], 1e-4, 1e-12) \
        and [w["level"] for w in bc["warnings"]] == [w["level"] for w in bx["warnings"]]
check("r1 S2-2: a regressor x 1e-6 or x 1e6: converged, the same coefficient in its units, SE and p (before: SE 4.6e-10 "
      "and p = 0, or converged False)", good and abs(bx["table"].loc["beta.x", "estimate"] - 120) < 40)
# S2-3: y as a DataFrame
dates = pd.period_range("1871", periods=100, freq="Y")
ud = quiet(ss.unobserved_components, pd.DataFrame({"nile": NILE.to_numpy()}, index=dates))
check("r1 S2-3: a one-column DataFrame keeps its date index", ud["states"].index.equals(dates))
try:
    quiet(ss.unobserved_components, pd.DataFrame({"a": NILE.to_numpy(), "b": NILE.to_numpy()}))
    check("r1 S2-3: a two-column DataFrame is refused (it was raveled into 200 values)", False)
except ValueError:
    check("r1 S2-3: a two-column DataFrame is refused (it was raveled into 200 values)", True)
# S2-4: every unit conversion against an independent route
check("r1 S2-4: filtered and smoothed level SEs equal the raw-scale filter at the estimate (1e-7)",
      close(uc["states"]["level_filtered_se"].iloc[1:], sm_level["filtered_se"]["x1"].iloc[1:], 1e-7)
      and close(uc["states"]["level_smoothed_se"], sm_level["smoothed_se"]["x1"], 1e-7))
check("r1 S2-4: innovations are NaN in the diffuse period (the first date of a local level) and finite after",
      np.isnan(uc["innovations"].iloc[0]) and uc["innovations"].iloc[1:].notna().all())
zq = 1.959963984540054
check("r1 S2-4: the variance interval is est x exp(-/+ z se/est) (log scale), not est -/+ z se",
      close(tb.loc["sigma2.irregular", ["ci_low", "ci_high"]].to_numpy(float),
            tb.loc["sigma2.irregular", "estimate"] * np.exp(np.array([-zq, zq]) * tb.loc["sigma2.irregular", "se"]
                                                           / tb.loc["sigma2.irregular", "estimate"]), 1e-10))
eq_all = True
rgq = np.random.default_rng(2024)
yq = pd.Series(100 + np.cumsum(rgq.normal(scale=0.5, size=120)) + np.tile(np.r_[3, 1, 0, -1, -2, -1, 0, 1, 2, 3, 1, -7.0],
                                                                          10) + rgq.normal(size=120))
yq.iloc[30:34] = np.nan
xq = pd.DataFrame({"promo": (rgq.random(120) < 0.2).astype(float)})
ya = pd.Series(ar_noise(97000, 300, 0.9) * 3 + 50)
ya.iloc[100:104] = np.nan
# (constant + AR on the trending yq is misspecified: a flat likelihood, the optimizer stops at different points
#  with the same log-likelihood to 1e-6; the AR case uses an AR plus noise series)
for yy0, kw in ((yq, dict(trend="local linear trend")), (ya, dict(trend="constant", ar=1)), (yq, dict(seasonal=12)),
                (yq, dict(exog=xq)), (yq, dict(trend="local level with drift", seasonal=4))):
    a1 = quiet(ss.unobserved_components, yy0, **kw)
    for c_ in (1e-4, 1e5):
        a2 = quiet(ss.unobserved_components, yy0 * c_, **kw)
        fac_ = np.where(a1["table"].index.str.startswith("sigma2."), c_ ** 2,
                        np.where(a1["table"].index.str.startswith("ar."), 1.0, c_))
        eq_all &= close(a2["table"]["estimate"] / fac_, a1["table"]["estimate"], 1e-3, 1e-12)
        eq_all &= close(a2["states"] / c_, a1["states"], 1e-3, 1e-6 * np.abs(a1["states"].to_numpy()).max())
        eq_all &= [w["level"] for w in a2["warnings"]] == [w["level"] for w in a1["warnings"]]
        eq_all &= close(a2["loglik"] + a2["n"] * np.log(c_), a1["loglik"], 1e-6)
check("r1 S2-4: equivariance for local linear trend, constant + AR(1), seasonal, a regressor and drift + seasonal, "
      "with missing values: parameters, every state and SE column, findings and log-likelihood", eq_all)
uf = quiet(ss.unobserved_components, NILE, maxiter=1)
check("r1 S2-4: with maxiter = 1 the fallback runs and keeps the better fit (the full fit's log-likelihood)",
      uf["used"]["fallbacks"] != [] and abs(uf["loglik"] - uc["loglik"]) < 1e-3, (uf["loglik"], uc["loglik"]))
# S2-5: why the LR across diffuse states means nothing: it moves with the units of y
lrs = [quiet(ss.unobserved_components, NILE * c_, trend="local linear trend")["loglik"]
       - quiet(ss.unobserved_components, NILE * c_)["loglik"] for c_ in (1e-3, 1.0, 1e3)]
lrs = [2 * v_ for v_ in lrs]
check("r1 S2-5: the LR local linear trend vs local level is 3.5 in the Nile's units and moves by 2 log(1000) = 13.8 "
      "with the units (-10.3 and 17.3), as the rule says", abs(lrs[1] - 3.51) < 0.01
      and close(lrs[2] - lrs[1], 2 * np.log(1e3), 1e-6) and close(lrs[1] - lrs[0], 2 * np.log(1e3), 1e-6), lrs)
pz = 0
for rep in range(200):
    rg_ = np.random.default_rng(88000 + 50 * 10 + 10 * 1000 + rep)
    yy_ = np.cumsum(rg_.normal(scale=0.1, size=50)) + rg_.normal(size=50)
    pz += any("sigma2.level is estimated at zero" in w["message"]
              for w in quiet(ss.unobserved_components, yy_ * 37 + 1000)["warnings"])
check(f"r1 S2-5: pile-up as the rule says: q = 0.01, T = 50, 200 samples: the level variance at zero in about a third "
      f"of them ({pz}/200 in 0.24-0.44; 0.34 to 0.36 in three other sets of the r2 review)", 0.24 <= pz / 200 <= 0.44,
      pz)
# S2-8: the action names a nested model with the same n, and those pairs exist
pairs_ok = True
for big, small in ((dict(), dict(trend="constant")),
                   (dict(trend="local linear trend"), dict(trend="local level with drift")),
                   (dict(trend="local linear trend"), dict(trend="smooth trend")),
                   (dict(seasonal=12), dict(seasonal=12, stochastic_seasonal=False))):
    nb = quiet(ss.unobserved_components, yq, **big)["n"]
    ns = quiet(ss.unobserved_components, yq, **small)["n"]
    pairs_ok &= nb == ns
check("r1 S2-8: the nested models the actions name have the same n (level/constant, slope/drift, level/smooth "
      "trend, seasonal/fixed seasonal)", pairs_ok)
w_lt = next(w for w in lt["warnings"] if "sigma2.trend is estimated at zero" in w["message"])
lr_lt = quiet(est.lr_test, lt, quiet(ss.unobserved_components, NILE, trend="local level with drift"), boundary=True)
check("r1 S2-8: the slope at zero in a local linear trend points to 'local level with drift', and that LR runs",
      'trend="local level with drift"' in w_lt["action"] and np.isfinite(lr_lt["statistic"]), w_lt["action"])
# S3
rw = pd.Series(np.cumsum(np.random.default_rng(0).normal(size=150)) * 5 + 100)   # a noiseless random walk (seed 0)
urw = quiet(ss.unobserved_components, rw)
check("r1 S3-1: a noiseless random walk: the irregular is flagged at zero (with its own action) and signal-to-noise "
      "is NaN, not a huge finite number",
      any("sigma2.irregular is estimated at zero" in w["message"] and "smoothed, interpolated" in w["action"]
          for w in urw["warnings"]) and np.isnan(urw["signal_to_noise"]["level"]), urw["table"])
ya2 = ar_noise(5, 300, 0.2)
ua2 = quiet(ss.unobserved_components, ya2, trend="constant", ar=2)
check("r1 S3-2: with ar = 2 the weak-identification message says ARMA(2,2), not ARMA(1,1)",
      all("ARMA(1,1)" not in w["message"] for w in ua2["warnings"])
      and ("ARMA(2,2)" in " ".join(w["message"] for w in ua2["warnings"])
           or not any("confounded" in w["message"] for w in ua2["warnings"])))
try:
    quiet(ss.kalman_filter, NILE, 1.0, 38.0, 1.0, 123.0, x0=[1000.0], P0="diffuse")
    check("r1 S3-3: x0 with P0='diffuse' is refused (it was silently ignored)", False)
except ValueError:
    check("r1 S3-3: x0 with P0='diffuse' is refused (it was silently ignored)", True)
kd = quiet(ss.kalman_filter, NILE, 1.0, 38.0, 1.0, 123.0, P0="diffuse")
check("r1 S3-3: diffuse period: innovation and its variance NaN; x0 recorded as None",
      np.isnan(kd["innovations"].iloc[0, 0]) and np.isnan(kd["innovation_var"].iloc[0, 0])
      and np.isfinite(kd["innovations"].iloc[1, 0]) and kd["used"]["x0"] is None)
Cw = np.array([[0.5, 0.2, 0.1]])
kw_ = quiet(ss.kalman_filter, NILE.to_numpy() - 900, 0.9, Cw, 1.0, 100.0)
kq_ = quiet(ss.kalman_filter, NILE.to_numpy() - 900, 0.9, np.sqrt(Cw @ Cw.T), 1.0, 100.0)
check("r1 S3-4: kalman_filter accepts C with more columns than rows (Q = C C'), same result as its square root",
      close(kw_["loglik"], kq_["loglik"], 1e-10) and close(kw_["filtered"], kq_["filtered"], 1e-10))
ys_ = pd.Series(yx)
xs_ = pd.Series(xr_, name="price")
check("r1 S3-5: an exog Series keeps its name", "beta.price" in quiet(ss.unobserved_components, ys_,
                                                                       exog=xs_)["table"].index)
try:
    quiet(ss.unobserved_components, ys_, exog=xs_.iloc[::-1])
    check("r1 S3-5: an exog with another index (rows reversed) is refused instead of used by position", False)
except ValueError:
    check("r1 S3-5: an exog with another index (rows reversed) is refused instead of used by position", True)
try:
    quiet(ss.unobserved_components, pd.Series(["1.0", "2,5"] + list(NILE.astype(str))[2:]))
    check("r1 S3-6: non-numeric strings in y are refused (they were counted as missing)", False)
except ValueError as e_:
    check("r1 S3-6: non-numeric strings in y are refused (they were counted as missing)", "non-numeric" in str(e_))

# ------------------------------------------------------------------ review r2 of v2.9.0: fixes and the mutants it found
import statsmodels.api as _sm  # noqa: E402
ua = quiet(ss.unobserved_components, ya, trend="constant", ar=1)
raw = _sm.tsa.UnobservedComponents(ya.to_numpy(), level=True, stochastic_level=False, irregular=True, autoregressive=1,
                                   use_exact_diffuse=True)
pr = [ua["table"].loc[nm_, "estimate"] for nm_ in raw.param_names]
check("r2 mutant A: constant + AR(1) with 4 missing values: n = 296 observed - 1 diffuse (the AR state is not diffuse) "
      "and loglik equals statsmodels' exact-diffuse loglike on the original scale (1e-8)",
      ua["n"] == 295 and close(ua["loglik"], raw.loglike(pr), 1e-8), (ua["n"], ua["loglik"], raw.loglike(pr)))


def zero_action(y_, comp, **kw):
    r_ = quiet(ss.unobserved_components, y_, **kw)
    return next((w["action"] for w in r_["warnings"] if f"sigma2.{comp} is estimated at zero" in w["message"]), "")


g0 = np.random.default_rng(0)
a_ll = zero_action(10 + g0.normal(size=100), "level")
g0 = np.random.default_rng(0)
a_llt = zero_action(10 + np.cumsum(0.1 * np.cumsum(g0.normal(size=100))) + g0.normal(size=100), "level",
                    trend="local linear trend")
g0 = np.random.default_rng(0)
a_se = zero_action(10 + np.cumsum(0.3 * g0.normal(size=100)) + np.tile([1.0, -0.5, 0.3, -0.8], 25)
                   + g0.normal(size=100), "seasonal", seasonal=4)
g0 = np.random.default_rng(0)
a_st = zero_action(10 + np.cumsum(0.2 + 0 * g0.normal(size=100)) + g0.normal(size=100), "trend", trend="smooth trend")
check("r2 mutants B, C, D, J: each 'at zero' action names its own nested model with the same n (level of a local "
      "level -> constant; level of a local linear trend -> smooth trend; seasonal -> stochastic_seasonal=False; the "
      "slope of a smooth trend -> none offered) and the bootstrap, not the 50:50 mixture",
      'refit with trend="constant"' in a_ll and 'refit with trend="smooth trend"' in a_llt
      and "refit with stochastic_seasonal=False" in a_se and "no nested model with the same n" in a_st
      and all("parametric bootstrap" in a_ and "not accurate" in a_ for a_ in (a_ll, a_llt, a_se)),
      (a_ll[-90:], a_llt[-90:], a_se[-90:], a_st[-90:]))
rg3 = np.random.default_rng(3)
z3 = quiet(ss.unobserved_components, np.cumsum(rg3.normal(scale=np.sqrt(0.001), size=200)) + rg3.normal(size=200))
t3 = z3["table"].loc["sigma2.level"]
check(f"r2 mutant E: seed 3, SE = {t3.se / t3.estimate:.2f} x the estimate (between 1 and 3): no interval, 'imprecise'; "
      "the Nile level (SE < estimate) keeps its interval",
      1 < t3.se / t3.estimate < 3 and np.isnan(t3.ci_low) and np.isfinite(tb.loc["sigma2.level", "ci_low"])
      and tb.loc["sigma2.level", "se"] < tb.loc["sigma2.level", "estimate"])
for name_, call, word in (("r2 mutant F: a 2 x 50 matrix as y", lambda: ss.unobserved_components(np.ones((2, 50)) + np.arange(50),
                                                                                         show=False), "matrix"),
                    ("r2 mutant G: a constant exog column",
                     lambda: ss.unobserved_components(NILE, exog=np.ones(100), show=False), "constant"),
                    ("r2 S2-4: an exog array with the regressors in rows (2 x 100)",
                     lambda: ss.unobserved_components(NILE, exog=np.random.default_rng(1).normal(size=(2, 100)),
                                                      show=False), "transpose"),
                    ("r2 S2-5: two identical exog columns",
                     lambda: ss.unobserved_components(NILE, exog=np.column_stack([xr_, xr_]), show=False),
                     "collinear"),
                    ("r2 S2-5: exog columns collinear to 1e-9",
                     lambda: ss.unobserved_components(NILE, exog=np.column_stack([xr_, xr_ * (1 + 1e-9) + 1e-9]),
                                                      show=False), "collinear"),
                    ("r2 S2-6: kalman_filter with comma decimals ('1,5') in y",
                     lambda: ss.kalman_filter(np.array(["1,5"] * 50), 0.9, 1.0, 1.0, 1.0, show=False), "non-numeric"),
                    ("r2 S3: dates as y", lambda: ss.unobserved_components(pd.Series(pd.date_range("2000", periods=60)),
                                                                           show=False), "real"),
                    ("r2 S3: a date column in exog",
                     lambda: ss.unobserved_components(pd.Series(NILE.to_numpy()), exog=pd.DataFrame(
                         {"d": pd.date_range("2000", periods=100)}), show=False), "real number")):
    try:
        call()
        check(f"{name_} is refused", False)
    except ValueError as e_:
        check(f"{name_} is refused, and the message says why ('{word}')", word in str(e_), str(e_)[:120])
Yh = np.cumsum(np.random.default_rng(5).normal(size=(80, 1)), axis=0)
kh = quiet(ss.kalman_filter, Yh, np.eye(2), np.eye(2), np.array([[1.0, 1.0]]), np.eye(1), P0="diffuse")
check("r2 mutant H: kalman_filter with 2 diffuse states and 1 observed series: n = 80 - 2 = 78", kh["n"] == 78, kh["n"])
ufx = quiet(ss.unobserved_components, yq, seasonal=12, stochastic_seasonal=False)
ust = quiet(ss.unobserved_components, yq, seasonal=12)
check("r2 mutant I: stochastic_seasonal=False removes the seasonal variance (k one lower, same n)",
      "sigma2.seasonal" not in ufx["table"].index and "sigma2.seasonal" in ust["table"].index
      and ufx["k"] == ust["k"] - 1 and ufx["n"] == ust["n"] and ufx["used"]["stochastic_seasonal"] is False)
# S2-3: local optimum of the local linear trend (the three samples of the r2 reviewer's design that stopped below the
# drift model with converged = True, LR -11.8, -1.7 and -0.09)
rg_n = np.random.default_rng(2026)
worst = 0.0
for rep in range(395):
    e_ = rg_n.normal(size=100)
    yn = 10 + np.cumsum(0.2 + 0.5 * rg_n.normal(size=100)) + e_
    if rep in (164, 340, 394):
        lr_ = 2 * (quiet(ss.unobserved_components, yn, trend="local linear trend")["loglik"]
                   - quiet(ss.unobserved_components, yn, trend="local level with drift")["loglik"])
        worst = min(worst, lr_)
check(f"r2 S2-3: with the extra starts, the local linear trend is not far below the drift model it contains in the "
      f"three samples where it was (worst LR {worst:.3f}, was -11.8; 1 of 400 samples still below -0.01)", worst > -0.1,
      worst)

# ------------------------------------------------------------------ errors
for name_, call in (("constant y", lambda: ss.unobserved_components(np.ones(50), show=False)),
                    ("infinite y", lambda: ss.unobserved_components(np.r_[np.ones(49), np.inf], show=False)),
                    ("unknown trend", lambda: ss.unobserved_components(NILE, trend="hp", show=False)),
                    ("too few values", lambda: ss.unobserved_components(NILE.iloc[:5], show=False)),
                    ("exog with NaN", lambda: ss.unobserved_components(NILE, exog=np.r_[np.nan, np.zeros(99)],
                                                                       show=False)),
                    ("G with wrong columns", lambda: ss.kalman_steady_state(A2, C2, np.ones((1, 3)), H2, show=False)),
                    ("y with wrong columns", lambda: ss.kalman_filter(Y5[:, :1], A5, C5, G5, H5, show=False))):
    try:
        call()
        check(f"error: {name_} raises ValueError", False)
    except ValueError:
        check(f"error: {name_} raises ValueError", True)

# ------------------------------------------------------------------ show: findings with level and action, the rule
y_t = NILE.copy()
y_t.iloc[50:55] = np.nan
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ut = ss.unobserved_components(y_t, trend="local linear trend")
txt = buf.getvalue()
check("show: prints WARNING and NOTICE with their action lines (one per finding), and the filtered/smoothed rule",
      "WARNING: sigma2.trend is estimated at zero" in txt and "NOTICE: 5 missing values" in txt
      and txt.count("action:") == len(ut["warnings"]) and "never trade or forecast with them" in txt, txt[-800:])
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ss.kalman_steady_state(A2, C2, G2, H2, var_lags=3)
txt = buf.getvalue()
check("show: kalman_steady_state prints Sigma, K, the filter root, the VAR norms and the notice with its action",
      "Sigma" in txt and "K (predictive gain)" in txt and "Filter root" in txt and "Implied VAR" in txt
      and "NOTICE" in txt and "action:" in txt)

# ------------------------------------------------------------------ the Returns blocks are the real keys, both ways
import inspect  # noqa: E402
import re  # noqa: E402


def block_keys(f):
    src_ = inspect.getsource(f)
    doc = src_.split('"""', 2)[1].splitlines()     # the source keeps the indentation (3.13 dedents __doc__)
    i = next(i for i, l_ in enumerate(doc) if l_.strip().startswith("Returns"))
    keys, only = [], []
    for l_ in doc[i + 1:]:
        if not l_.strip():
            break
        if l_.startswith("      \""):
            head = l_.strip()
            names_ = re.findall(r'^"([^"]+)"(?:, "([^"]+)")?(?:, "([^"]+)")?', head)
            for g_ in names_[0] if names_ else []:
                if g_:
                    keys.append(g_)
                    if "only with" in head:
                        only.append(g_)
    return keys, only


for f, results in ((ss.unobserved_components, [uc, um, us]),
                   (ss.kalman_steady_state, [r, r2, r3, r0]),
                   (ss.kalman_filter, [kf, kf5, kf4])):
    keys, only = block_keys(f)
    good = all(set(res) - set(keys) == set() and set(keys) - set(only) <= set(res) for res in results)
    seen_only = all(any(k_ in res for res in results) and any(k_ not in res for res in results) for k_ in only)
    lines = inspect.getsource(f).splitlines()
    first_ret = next(i for i, l_ in enumerate(lines) if l_.strip().startswith("Returns"))
    check(f"Returns block of {f.__name__}: the keys are the result's keys, all and only; the 'only with' ones seen "
          f"absent and present; the block starts within 12 lines of the def",
          good and seen_only and first_ret <= 12, (keys, only, [sorted(res) for res in results]))
w_keys = all(set(w) == {"level", "message", "action"} for res in (uc, um, us, lt, r3, rnd, kf) for w in res["warnings"])
check("warnings are dicts with level, message and action (T3)", w_keys)
check("used holds the documented keys",
      set(uc["used"]) == {"trend", "ar", "seasonal", "stochastic_seasonal", "exog", "scale", "exog_scale",
                          "initialization", "level_interval", "n_obs", "n_missing", "n_diffuse", "optimizer", "fallbacks", "alpha",
                          "skill_version"}
      and set(r2["used"]) == {"n_states", "n_obs_vars", "method", "var_lags", "skill_version"}
      and set(kf["used"]) == {"n_states", "n_obs_vars", "T", "n_missing", "x0", "P0", "time_varying_G",
                              "skill_version"})
check("diagnostics keys (v2.12.19: ljung_box_robust_p and ljung_box_robust_caution added)",
      set(uc["diagnostics"]) == {"ljung_box_p", "ljung_box_robust_p", "ljung_box_robust_caution", "ljung_box_lags",
                                 "normality_p", "heteroskedasticity_p"}
      and uc["diagnostics"]["ljung_box_robust_caution"] is False)
check("Example lines of the Returns blocks run",
      np.isfinite(uc["states"]["level_filtered"].iloc[-1]) and np.isfinite(uc["table"].loc["sigma2.level", "estimate"])
      and np.isfinite(r["Sigma"][0, 0]) and np.isfinite(kf["loglik"]) and len(kf["filtered"].iloc[-1]) == 1)

# ------------------------------------------------------------------ v2.12.19 (SS-01): autocorrelation of the innovations
# The warning "the standardized innovations are autocorrelated" was decided by the classical Ljung-Box, which gives
# each autocorrelation the variance 1/n of innovations with a constant variance. It is now decided by the robust
# statistic of volatility._robust_q on the innovations, with only the pairs of observed dates at each lag.
# References by another route: the statistic written here with explicit loops over the pairs of dates (no array
# products, no zero filling), and simulation with known truth (no autocorrelation; measurement error iid or GARCH).
# Seeds of the single-series checks: claude/scripts/v21219/busca_ss.py and .log (development repository).
import volatility as _vol  # noqa: E402
from scipy import stats as _st  # noqa: E402


def _garch19(rng, n, a=0.10, b=0.85):
    z = rng.standard_t(6, n + 200) / np.sqrt(1.5)
    h, e = 1.0, np.empty(n + 200)
    for t in range(n + 200):
        if t:
            h = (1 - a - b) + a * e[t - 1] ** 2 + b * h
        e[t] = np.sqrt(h) * z[t]
    return e[200:]


def _ll19(seed, n, kind):
    """Local level (signal-to-noise 0.1) with a measurement error that is iid normal or GARCH(1,1)-t(6): no
    autocorrelation is left in the innovations of the local level model."""
    rng = np.random.default_rng(seed)
    eps = _garch19(rng, n) if kind == "garch" else rng.standard_normal(n)
    return np.cumsum(np.sqrt(0.1) * rng.standard_normal(n)) + eps


def _q_by_hand(v, lags):
    """Sum over the lags of (sum of products)^2 / (sum of squared products), the products being those of two
    observed values k positions apart, centred at the mean of the observed values. Returns (Q, pairs at lag 1)."""
    seen = [i for i in range(len(v)) if np.isfinite(v[i])]
    m = math.fsum(v[i] for i in seen) / len(seen)
    q, pairs1 = 0.0, 0
    for k in range(1, lags + 1):
        num, den = [], []
        for i in seen:
            if i - k >= 0 and np.isfinite(v[i - k]):
                e = (v[i] - m) * (v[i - k] - m)
                num.append(e)
                den.append(e * e)
        if k == 1:
            pairs1 = len(num)
        q += math.fsum(num) ** 2 / math.fsum(den)
    return q, pairs1


import math  # noqa: E402

# (1) the number: gaps in the middle (dates 50-54 and 120 missing in y, so 6 innovations are NaN besides the first)
_y19 = _ll19(2121900, 300, "garch")
_y19[50:55] = np.nan
_y19[120] = np.nan
_u19 = quiet(ss.unobserved_components, _y19)
_v19 = _u19["innovations"].to_numpy()
_L19 = _u19["diagnostics"]["ljung_box_lags"]
_qh, _pairs1 = _q_by_hand(_v19, _L19)
_p_hand = float(_st.chi2.sf(_qh, _L19))
_p_fun = _u19["diagnostics"]["ljung_box_robust_p"]
_p_compact = _vol._robust_q(_v19[np.isfinite(_v19)], _L19)[1]
check("v2.12.19 SS-01: ljung_box_robust_p is chi2(lags).sf of the statistic written with loops over the pairs of "
      "observed dates (7 innovations missing of 300: 293 - 1 - 2 = 290 pairs at lag 1), to 1e-10; it is NOT the "
      "statistic of the innovations with the gaps closed up (that one joins dates that are not k apart)",
      int(np.isnan(_v19).sum()) == 7 and _pairs1 == 290 and _L19 == 24 and close(_p_fun, _p_hand, 1e-10)
      and abs(_p_compact - _p_fun) > 1e-6 * _p_fun, (_p_fun, _p_hand, _p_compact, _pairs1, _L19))
# (2) without a gap after the diffuse period: the same number as _robust_q on the observed innovations, exactly
_u19b = quiet(ss.unobserved_components, _ll19(2121900, 300, "garch"))
_v19b = _u19b["innovations"].to_numpy()
_q0 = _vol._robust_q(_v19b[1:], 24)
check("v2.12.19 SS-01: with no missing date only the first innovation (diffuse) is NaN, and the robust p is "
      "volatility._robust_q of the other 299 to 1e-12 (a NaN at an end closes no gap; the sums run in another "
      "order, so the last digits differ)",
      int(np.isnan(_v19b).sum()) == 1 and np.isnan(_v19b[0])
      and close(_u19b["diagnostics"]["ljung_box_robust_p"], _q0[1], 1e-12)
      and close(_vol._robust_q(_v19b, 24, pairwise=True)[0], _q0[0], 1e-12),
      (_u19b["diagnostics"]["ljung_box_robust_p"], _q0[1]))
# (3) _robust_q with missing values: what each argument does
_x19 = np.random.default_rng(2121901).standard_normal(120)
_xg = _x19.copy()
_xg[[30, 31, 77]] = np.nan
_xinf = _x19.copy()
_xinf[[30, 31, 77]] = [np.inf, -np.inf, np.inf]
_a19, _b19 = _vol._robust_q(_x19, 10), _vol._robust_q(_x19, 10, pairwise=True)
_g19 = _vol._robust_q(_xg, 10, pairwise=True)
check("v2.12.19 _robust_q: without a missing value pairwise changes nothing (the same Q, p and t, exactly); with "
      "missing values and pairwise=False the result is NaN as before; with pairwise=True it is the hand-written "
      "statistic (1e-10), and an infinite value counts as missing",
      _a19[0] == _b19[0] and _a19[1] == _b19[1] and np.array_equal(_a19[2], _b19[2])
      and np.isnan(_vol._robust_q(_xg, 10)[0]) and np.isnan(_vol._robust_q(_xinf, 10)[0])
      and close(_g19[0], _q_by_hand(_xg, 10)[0], 1e-10) and _g19[0] == _vol._robust_q(_xinf, 10, pairwise=True)[0]
      and abs(_g19[0] - _a19[0]) > 1e-6, (_a19[:2], _g19[:2]))
def _nan_not_error(z):
    try:
        return bool(np.isnan(_vol._robust_q(z, 5, pairwise=True)[0]))
    except Exception:  # noqa: BLE001  (an exception fails the check, not the file)
        return False


_c19 = np.full(40, 0.3)
_c19[[3, 9]] = np.nan
_one = np.full(40, np.nan)
_one[5] = 1.0
check("v2.12.19 _robust_q, pairwise: observed values that are all the same (0.3 with two gaps), a single observed "
      "value and no observed value give NaN, not a number or an exception",
      all(_nan_not_error(_z) for _z in (_c19, _one, np.full(40, np.nan))))
# (4) known truth: 1000 local levels with GARCH measurement error, n = 300, no autocorrelation. Bands fixed before
# running (measurement M1 of v2.12.19, 1000 other series of this cell: robust 5.1%, classical 18.8%): the robust
# test at 5% rejects in at most 8% (a level of 10% would pass in about 2% of such runs) and the classical one in at
# least 12%. The first run had 500 series and gave 37 robust rejections against the limit of 40, with 7 p-values
# within 0.005 of 0.05 (what another platform's optimizer can flip): the number of series was doubled, the bands
# were not moved (57 and 183 of 1000 in the development container)
_rej_r = _rej_c = _n19 = 0
for _i in range(1000):
    _d = ss.unobserved_components(_ll19(2121000 + _i, 300, "garch"), show=False)["diagnostics"]
    if np.isfinite(_d["ljung_box_p"]) and np.isfinite(_d["ljung_box_robust_p"]):
        _n19 += 1
        _rej_r += _d["ljung_box_robust_p"] < 0.05
        _rej_c += _d["ljung_box_p"] < 0.05
check("v2.12.19 SS-01, 1000 local levels with GARCH measurement error and no autocorrelation (n = 300, 24 lags): the "
      "robust Ljung-Box of the innovations rejects at 5% in at most 8% of them and the classical one in at least 12%",
      _n19 == 1000 and _rej_r <= 80 and _rej_c >= 120, (_n19, _rej_r, _rej_c))
print(f"     (series tested {_n19}, robust rejections {_rej_r}, classical rejections {_rej_c})")
# (5) the decision. Series A (seed 2121906): classical p 0.0008, robust p 0.0604
_yA = _ll19(2121906, 600, "garch")
_bufA = io.StringIO()
with contextlib.redirect_stdout(_bufA):
    _uA = ss.unobserved_components(_yA)
_txtA = _bufA.getvalue()
_dA = _uA["diagnostics"]
_auto = lambda u: [w for w in u["warnings"] if "innovations are autocorrelated" in w["message"]]  # noqa: E731
_cls = lambda u: [w for w in u["warnings"] if "classical Ljung-Box on the innovations rejects" in w["message"]]  # noqa: E731
check("v2.12.19 SS-01, series A (classical p < 0.05 <= robust p < 0.10): no warning of autocorrelated innovations; "
      "one NOTICE that gives the two p-values and the lags and sends to the robust one; the printed line has both",
      _dA["ljung_box_p"] < 0.05 <= _dA["ljung_box_robust_p"] < 0.10 and not _auto(_uA) and len(_cls(_uA)) == 1
      and _cls(_uA)[0]["level"] == "notice"
      and f"(p = {_dA['ljung_box_p']:.3g}) and the robust one does not (p = {_dA['ljung_box_robust_p']:.3g}, 24 lags)"
      in _cls(_uA)[0]["message"] and "read the robust one" in _cls(_uA)[0]["action"]
      and f"Innovations: robust Ljung-Box p = {_dA['ljung_box_robust_p']:.3g} (24 lags; classical p = "
          f"{_dA['ljung_box_p']:.3g}, valid only with a constant variance)" in _txtA
      and "NOTICE: the classical Ljung-Box on the innovations rejects" in _txtA, (_dA, _uA["warnings"]))
_uA10 = quiet(ss.unobserved_components, _yA, alpha=0.10)
check("v2.12.19 SS-01, series A with alpha = 0.10: the robust p (0.06) is below alpha, so the WARNING of "
      "autocorrelated innovations comes, names the robust Ljung-Box and its p, and the NOTICE does not",
      len(_auto(_uA10)) == 1 and _auto(_uA10)[0]["level"] == "warning"
      and f"(robust Ljung-Box p = {_dA['ljung_box_robust_p']:.3g}, 24 lags)" in _auto(_uA10)[0]["message"]
      and not _cls(_uA10), _uA10["warnings"])
# series E (seed 2121900): neither rejects; series D (seed 2121951): both reject
_uE = quiet(ss.unobserved_components, _ll19(2121900, 600, "garch"))
_uD = quiet(ss.unobserved_components, _ll19(2121951, 600, "garch"))
check("v2.12.19 SS-01: when neither p is below alpha (series E) there is no warning and no notice about the "
      "innovations' autocorrelation; when both are (series D) there is the WARNING alone, with the robust p",
      min(_uE["diagnostics"]["ljung_box_p"], _uE["diagnostics"]["ljung_box_robust_p"]) >= 0.10
      and not _auto(_uE) and not _cls(_uE)
      and max(_uD["diagnostics"]["ljung_box_p"], _uD["diagnostics"]["ljung_box_robust_p"]) < 0.05
      and len(_auto(_uD)) == 1 and not _cls(_uD)
      and f"robust Ljung-Box p = {_uD['diagnostics']['ljung_box_robust_p']:.3g}" in _auto(_uD)[0]["message"],
      (_uE["diagnostics"], _uD["diagnostics"]))
# series N (seed 2121947): classical p 0.096, robust p 0.147: between the two levels
_yN = _ll19(2121947, 600, "garch")
_uN05, _uN10 = quiet(ss.unobserved_components, _yN), quiet(ss.unobserved_components, _yN, alpha=0.10)
check("v2.12.19 SS-01, series N (0.05 <= classical p < 0.10 <= robust p): nothing at alpha = 0.05; at alpha = 0.10 the "
      "NOTICE that only the classical statistic rejects, and no warning",
      0.05 <= _uN05["diagnostics"]["ljung_box_p"] < 0.10 <= _uN05["diagnostics"]["ljung_box_robust_p"]
      and not _auto(_uN05) and not _cls(_uN05) and not _auto(_uN10) and len(_cls(_uN10)) == 1, _uN05["diagnostics"])
check("v2.12.19 SS-01: the omitted seasonal of the misspecification check above is still a WARNING, now by the "
      "robust statistic (robust p < 0.05), and the classical p is still in ljung_box_p",
      len(_auto(un)) == 1 and "(robust Ljung-Box p = " in _auto(un)[0]["message"]
      and un["diagnostics"]["ljung_box_robust_p"] < 0.05 and un["diagnostics"]["ljung_box_p"] < 0.05)
# (6) the robust statistic could not be computed: the classical one decides and the message says so. The real
# function is replaced by one that returns NaN, and by one that raises the ValueError of a bad number of lags
_real_q = _vol._robust_q
try:
    _vol._robust_q = lambda x, lags, pairwise=False: (float("nan"), float("nan"), None)
    _uF = quiet(ss.unobserved_components, _yA)
    _uG = quiet(ss.unobserved_components, _ll19(2121900, 600, "garch"))

    def _boom(x, lags, pairwise=False):
        raise ValueError("lags must be an integer from 1 to n - 2")
    _vol._robust_q = _boom
    try:
        _uH = quiet(ss.unobserved_components, _yA)
    except ValueError:                 # a mutant that lets the error through fails the check below, not the file
        _uH = {"diagnostics": {"ljung_box_robust_p": 0.0}, "warnings": []}
finally:
    _vol._robust_q = _real_q
check("v2.12.19 SS-01, robust statistic not computed (NaN or ValueError): ljung_box_robust_p is NaN, and series A, "
      "whose classical p is below alpha, gets the WARNING with 'classical Ljung-Box, the robust one could not be "
      "computed' and no notice; series E, whose classical p is not, gets neither",
      all(np.isnan(_u["diagnostics"]["ljung_box_robust_p"]) and len(_auto(_u)) == 1 and not _cls(_u)
          and f"(classical Ljung-Box, the robust one could not be computed p = {_dA['ljung_box_p']:.3g}, 24 lags)"
          in _auto(_u)[0]["message"] for _u in (_uF, _uH))
      and np.isnan(_uG["diagnostics"]["ljung_box_robust_p"]) and not _auto(_uG) and not _cls(_uG),
      (_uF["warnings"], _uG["warnings"]))

# ------------------------------------------------------------------ v2.12.19, review r1 (F1, F4, F5, F9)
# F1: on a series that is mostly one value (a count with a rare event, an indicator, intermittent demand) the robust
# statistic rejects without any autocorrelation. The function now has the two caution limits of
# volatility.stylized_facts (skewness² / sqrt(n) of the innovations above 0.15; more than 75% of the observed y equal
# to one number): under caution the WARNING needs the classical statistic to reject too, and the robust one alone
# gives a NOTICE. Known truth: independent Poisson(0.05) counts have no autocorrelation; a local level with an
# AR(1) error of 0.5 has one. Bands from claude/scripts/v21219/tri1/mede_teste_f1.log in the development
# repository (the two generators of this file, 1000 other series each, n = 300. Poisson(0.05): robust p below 0.05
# in 94.3%, caution in 100%, WARNING in 6.8%, NOTICE in 87.5%. AR(1) error of 0.5 with lognormal shocks: caution
# in 82.4%, WARNING in 33.1%, and 7.1% if the caution alone silenced it). The second check first ran with 200
# series and a band of 22% taken from another generator (t1_agregado.txt there: 33.8%) and gave 49 against 44; the
# generator of this file was then measured, and the check runs 400 series with the band at 20%: 5 standard errors
# below 33.1%, and far above 7.1%. Seeds of the single series: tri1/busca_tri1.log there.
import zlib as _zl  # noqa: E402


def _ln_ar19(seed, n=300):
    """Local level (signal-to-noise 0.1) plus an AR(1) error of 0.5 whose shocks are lognormal, centred, variance 1."""
    rng = np.random.default_rng(seed)
    e = (np.exp(rng.standard_normal(n)) - np.exp(0.5)) / np.sqrt((np.e - 1) * np.e)
    u = e.copy()
    for t in range(1, n):
        u[t] = 0.5 * u[t - 1] + e[t]
    return np.cumsum(np.sqrt(0.1) * rng.standard_normal(n)) + u


# the first finding of a list, or an empty one: a check that reads a missing notice fails, it does not stop the file
_f1 = lambda ws: ws[0] if ws else {"level": "", "message": "", "action": ""}  # noqa: E731
_cau = lambda u: [w for w in u["warnings"] if "the robust one is under caution" in w["message"]  # noqa: E731
                  and w["level"] == "notice" and w["message"].startswith("the robust Ljung-Box on the innovations")]
# review r2 (F1): the NOTICE of the classical statistic alone has its own text under caution
_clc = lambda u: [w for w in u["warnings"] if "the robust one is under caution" in w["message"]  # noqa: E731
                  and w["level"] == "notice" and w["message"].startswith("the classical Ljung-Box on the innovations")]
_yP = np.random.default_rng(2121960).poisson(0.05, 300).astype(float)   # classical p 0.60, robust p 2e-11
_bufP = io.StringIO()
with contextlib.redirect_stdout(_bufP):
    _uP = ss.unobserved_components(_yP)
_txtP, _dP = _bufP.getvalue(), _uP["diagnostics"]
_share_hand = max(sum(1 for _v in _yP if _v == _c) for _c in set(_yP.tolist())) / len(_yP)
_vP = _uP["innovations"].dropna().to_numpy()
_m3 = math.fsum((_vP - _vP.mean()) ** 3) / len(_vP)
_m2 = math.fsum((_vP - _vP.mean()) ** 2) / len(_vP)
_skew_hand = (_m3 / _m2 ** 1.5) ** 2 / math.sqrt(len(_vP))
check("v2.12.19 F1, series P (300 independent Poisson(0.05) counts: robust p < 0.001, classical p > 0.2): the key "
      "ljung_box_robust_caution is True, there is no WARNING of autocorrelated innovations, and one NOTICE gives the "
      "two p-values, the two reasons with their numbers (skewness² / √n and the share of the most frequent value, "
      "both computed here by hand) and says that the rejection needs confirmation",
      _dP["ljung_box_robust_p"] < 0.001 and _dP["ljung_box_p"] > 0.2 and _dP["ljung_box_robust_caution"] is True
      and not _auto(_uP) and not _cls(_uP) and len(_cau(_uP)) == 1
      and f"the robust Ljung-Box on the innovations rejects (p = {_dP['ljung_box_robust_p']:.3g}, 24 lags) and the "
          f"classical one does not (p = {_dP['ljung_box_p']:.3g})" in _cau(_uP)[0]["message"]
      and f"very skewed innovations for this n (skewness² / √n = {_skew_hand:.2f} > 0.15) and "
          f"{100 * _share_hand:.0f}% of the observed values of y are the same number" in _cau(_uP)[0]["message"]
      and _share_hand > 0.75 and _skew_hand > 0.15
      and _cau(_uP)[0]["message"].endswith("This rejection needs confirmation"), _uP["warnings"])
check("v2.12.19 F1, series P: the NOTICE carries the measured shares (6% to 96% against 4% to 14%; 1% to 3% with "
      "errors that are only skewed), its action sends to the series and names the three cases (a count or an "
      "intermittent series; one extreme value, with the intervention; skewed errors, with the transformation), and "
      "the printed line says 'under caution'",
      "the robust statistic rejected in 6% to 96% of series (the classical one in 4% to 14%)" in _f1(_cau(_uP))["message"]
      and "it kept its level (1% to 3%)" in _f1(_cau(_uP))["message"]
      and "series without autocorrelation of which most were under this caution" in _f1(_cau(_uP))["message"]
      and "and the function cannot tell the two apart" in _f1(_cau(_uP))["message"]
      and _f1(_cau(_uP))["action"].startswith("look at the series before adding a component.")
      and "on it this test rejects with or without dynamics: the rejection alone is no reason to add a component, "
          "and this skill has no model for counts" in _f1(_cau(_uP))["action"]
      and "the two rejected together in 54% to 59% of simulated series with n = 300 and in 91% to 100% with n = 1000"
      in _f1(_cau(_uP))["action"]
      and "refit with that date as an intervention (a dummy in exog) and read the test again" in _f1(_cau(_uP))["action"]
      and "fit the transformed series and read the test again" in _f1(_cau(_uP))["action"]
      and "add a component (AR" not in _f1(_cau(_uP))["action"]
      and f"Innovations: robust Ljung-Box p = {_dP['ljung_box_robust_p']:.3g}, under caution (24 lags; classical p = "
          f"{_dP['ljung_box_p']:.3g}, valid only with a constant variance)" in _txtP
      and "NOTICE: the robust Ljung-Box on the innovations rejects" in _txtP, _txtP[-900:])
check("v2.12.19 F1: series A, D and E (GARCH error, no caution) have the key False, and their printed line does not "
      "say 'under caution'",
      all(_u["diagnostics"]["ljung_box_robust_caution"] is False for _u in (_uA, _uD, _uE))
      and "under caution" not in _txtA and not _cau(_uA) and not _cau(_uD))
# series W (seed 2121972): AR(1) error with lognormal shocks, under caution by the skewness, and both statistics reject
_uW = quiet(ss.unobserved_components, _ln_ar19(2121972))
_dW = _uW["diagnostics"]
check("v2.12.19 F1, series W (a real AR(1) error with lognormal shocks; under caution; robust p and classical p both "
      "below 0.02): the WARNING comes, with the robust p first, and says that the robust statistic is under caution "
      "and that the classical one rejects too; no NOTICE of caution",
      _dW["ljung_box_robust_caution"] is True and max(_dW["ljung_box_robust_p"], _dW["ljung_box_p"]) < 0.02
      and len(_auto(_uW)) == 1 and _auto(_uW)[0]["level"] == "warning" and not _cau(_uW) and not _cls(_uW)
      and f"(robust Ljung-Box p = {_dW['ljung_box_robust_p']:.3g}, 24 lags): the model leaves dynamics out (the "
          "robust statistic is under caution, very skewed innovations for this n" in _auto(_uW)[0]["message"]
      and f"the classical one rejects too, p = {_dW['ljung_box_p']:.3g})" in _auto(_uW)[0]["message"],
      (_dW, _uW["warnings"]))
# the level under caution. Series X (seed 2122053: classical p 0.070, robust p 0.088, under caution): nothing at
# 0.05, and at 0.10 both reject. Series R (Poisson counts, seed 2121962: robust p 0.006, classical p 0.98): the
# NOTICE of caution at 0.05 and nothing at 0.001. Seeds: tri1/busca_tri1.log and busca_tri1b.log
_yX = _ln_ar19(2122053)
_uX05, _uX10 = quiet(ss.unobserved_components, _yX), quiet(ss.unobserved_components, _yX, alpha=0.10)
_yR = np.random.default_rng(2121962).poisson(0.05, 300).astype(float)
_uR05, _uR001 = quiet(ss.unobserved_components, _yR), quiet(ss.unobserved_components, _yR, alpha=0.001)
check("v2.12.19 F1, the level under caution: series X (both p-values between 0.05 and 0.10) gets nothing at alpha = "
      "0.05 and the WARNING, with the caution named, at alpha = 0.10; series R (robust p between 0.001 and 0.05, "
      "classical p above 0.5) gets the NOTICE of caution at 0.05 and nothing at 0.001",
      _uX05["diagnostics"]["ljung_box_robust_caution"] is True
      and 0.05 < _uX05["diagnostics"]["ljung_box_p"] < 0.10 and 0.05 < _uX05["diagnostics"]["ljung_box_robust_p"] < 0.10
      and not _auto(_uX05) and not _cau(_uX05) and not _cls(_uX05)
      and len(_auto(_uX10)) == 1 and "the robust statistic is under caution" in _auto(_uX10)[0]["message"]
      and not _cau(_uX10) and not _cls(_uX10)
      and 0.001 < _uR05["diagnostics"]["ljung_box_robust_p"] < 0.05 < 0.5 < _uR05["diagnostics"]["ljung_box_p"]
      and len(_cau(_uR05)) == 1 and not _auto(_uR05)
      and not _cau(_uR001) and not _auto(_uR001) and not _cls(_uR001),
      (_uX05["diagnostics"], _uR05["diagnostics"], _uX10["warnings"], _uR001["warnings"]))
# the caution is about the robust statistic: when that one could not be computed (replaced here by NaN) the
# classical one decides as in check (6), and the message does not speak of caution; the key still describes the series
try:
    _vol._robust_q = lambda x, lags, pairwise=False: (float("nan"), float("nan"), None)
    _bufWn = io.StringIO()
    with contextlib.redirect_stdout(_bufWn):
        _uWn = ss.unobserved_components(_ln_ar19(2121972))
finally:
    _vol._robust_q = _real_q
check("v2.12.19 F1, series W with the robust statistic not computed: the WARNING comes from the classical one, says "
      "that the robust one could not be computed and nothing about caution (in the message and in the printed "
      "line); the key ljung_box_robust_caution is still True",
      np.isnan(_uWn["diagnostics"]["ljung_box_robust_p"]) and _uWn["diagnostics"]["ljung_box_robust_caution"] is True
      and len(_auto(_uWn)) == 1 and "the robust one could not be computed" in _auto(_uWn)[0]["message"]
      and "under caution" not in _auto(_uWn)[0]["message"] and "under caution" not in _bufWn.getvalue()
      and "robust Ljung-Box not computed (" in _bufWn.getvalue() and not _cau(_uWn), _uWn["warnings"])
# review r2: seven mutants of the reviewer survived because no check read the two limits on each side, the
# quantities they are computed on, or the case "under caution, only the classical statistic rejects". One series for
# each (seeds: claude/scripts/v21219/tri2/busca_tri2.log and tri1/busca_tri1.log in the development repository)


def _tern19(seed, p0, n=300, miss=0):
    """Independent values -1, 0, 1 (zero with probability p0, the others equally likely): symmetric, mostly one value."""
    rng = np.random.default_rng(seed)
    y = np.where(rng.random(n) < p0, 0.0, rng.choice([-1.0, 1.0], n))
    if miss:
        y[rng.choice(n, miss, replace=False)] = np.nan
    return y


def _caut19(y):
    """(key, skewness² / sqrt(n) of the observed innovations by hand, share of the most frequent observed y by hand)."""
    u = quiet(ss.unobserved_components, y)
    v = u["innovations"].dropna().to_numpy()
    m2 = math.fsum((v - v.mean()) ** 2) / len(v)
    m3 = math.fsum((v - v.mean()) ** 3) / len(v)
    seen = [float(x) for x in y if np.isfinite(x)]
    return (u["diagnostics"]["ljung_box_robust_caution"], (m3 / m2 ** 1.5) ** 2 / math.sqrt(len(v)),
            max(seen.count(c) for c in set(seen)) / len(seen), u)


_kA, _sA, _hA, _uSA = _caut19(_tern19(2122202, 0.85, miss=60))        # 240 observed dates of 300, 86% of them zero
_kB, _sB, _hB, _ = _caut19(_tern19(2122211, 0.62))                     # 64% zeros
_rngC = np.random.default_rng(2122220)
_kC, _sC, _hC, _ = _caut19(np.cumsum(np.sqrt(0.1) * _rngC.standard_normal(1000)) + _rngC.exponential(1.0, 1000) - 1.0)
_rngD = np.random.default_rng(2122232)
_kD, _sD, _hD, _ = _caut19(np.cumsum(np.sqrt(0.1) * _rngD.standard_normal(120))
                           + (np.exp(_rngD.standard_normal(120)) - np.exp(0.5)) / np.sqrt((np.e - 1) * np.e))
_kE, _sE, _hE, _ = _caut19(0.1 * np.random.default_rng(2122241).standard_normal(300))
check("v2.12.19 F1 (review r2), the share limit: a symmetric series of -1, 0, 1 with 86% zeros among its 240 observed "
      "dates (60 of 300 missing: 69% of all the dates) is under caution by the share alone, counted among the "
      "observed values; with 64% zeros it is not",
      _kA is True and _hA > 0.75 and _hA * 240 / 300 < 0.75 and _sA < 0.015
      and _kB is False and 0.50 < _hB < 0.75 and _sB < 0.015, (_kA, _sA, _hA, _kB, _sB, _hB))
check("v2.12.19 F1 (review r2), the skewness limit: with exponential errors and n = 1000 the ratio is between 0.015 "
      "and 0.15 and there is no caution; with lognormal errors and n = 120 (119 innovations) it is above 0.15 and "
      "there is, by the skewness alone; a continuous series of small values (all zero if rounded) has no caution",
      _kC is False and 0.015 < _sC < 0.15 and _hC < 0.05
      and _kD is True and _sD > 0.15 and _hD < 0.05 and _kE is False and _sE < 0.015 and _hE < 0.05,
      (_kC, _sC, _kD, _sD, _kE, _sE, _hE))
# series V (seed 2121970: a real AR(1) error with lognormal shocks, under caution; classical p 0.011, robust p 0.12):
# only the classical statistic rejects. The WARNING needs both, so it does not come; the NOTICE of the classical
# statistic alone does, as without caution
_uV = quiet(ss.unobserved_components, _ln_ar19(2121970))
_dV = _uV["diagnostics"]
check("v2.12.19 F1 (review r2), series V (under caution; classical p below 0.02, robust p above 0.10): no WARNING of "
      "autocorrelated innovations (the classical statistic does not decide under caution), no NOTICE of the robust "
      "statistic, and one NOTICE that only the classical statistic rejects, in its form under caution",
      _dV["ljung_box_robust_caution"] is True and _dV["ljung_box_p"] < 0.02 and _dV["ljung_box_robust_p"] > 0.10
      and not _auto(_uV) and not _cau(_uV) and len(_cls(_uV)) == 1 and len(_clc(_uV)) == 1, (_dV, _uV["warnings"]))


def _inar19(seed, n=300, a=0.5, lam=0.05, burn=200):
    """INAR(1): X_t = binomial thinning of X_(t-1) with probability a, plus Poisson(lam) arrivals. A count with a
    real autocorrelation of a; with lam = 0.05 about 90% of the values are zero."""
    rng = np.random.default_rng(seed)
    x, y = 0, np.empty(n + burn)
    for t in range(n + burn):
        x = rng.binomial(x, a) + rng.poisson(lam)
        y[t] = x
    return y[burn:]


# series I (seed 2122421: a count with a real autocorrelation of 0.5; classical p 0.002, robust p 0.58)
_uI = quiet(ss.unobserved_components, _inar19(2122421))
_dI = _uI["diagnostics"]
_mI, _aI = _f1(_clc(_uI))["message"], _f1(_clc(_uI))["action"]
check("v2.12.19 F1 (review r2), series I (a count with real autocorrelation, under caution, only the classical "
      "statistic rejects): the NOTICE gives the two p-values and the reasons of the caution, says that neither "
      "statistic settles it, with the measured shares, and that the rejection needs confirmation; it does not say "
      "'read the robust one'",
      _dI["ljung_box_robust_caution"] is True and _dI["ljung_box_p"] < 0.02 and _dI["ljung_box_robust_p"] > 0.3
      and not _auto(_uI) and not _cau(_uI) and len(_clc(_uI)) == 1
      and _mI.startswith(f"the classical Ljung-Box on the innovations rejects (p = {_dI['ljung_box_p']:.3g}) and the "
                         f"robust one does not (p = {_dI['ljung_box_robust_p']:.3g}, 24 lags), and the robust one is "
                         "under caution: ")
      and "of the observed values of y are the same number. Neither statistic settles it on such a series." in _mI
      and "the classical one alone rejected in 0.5% of simulated independent counts with a rare event, in 23% to 50% "
          "of series that were 80% zeros with a changing variance in the rest and no autocorrelation, and in 3% to "
          "26% of counts, intermittent series and indicators with real dynamics left out (n = 300); with errors that "
          "were only skewed, in 3.5% of series without autocorrelation and in 16.8% with an AR(1) error of 0.5 left "
          "out (n = 300). This rejection needs confirmation" in _mI
      and "read the robust one" not in _mI + _aI and "With missing dates" not in _mI, (_dI, _mI))
check("v2.12.19 F1 (review r2), series I, the action, whole: not the robust p, no component yet; why the variance "
      "checks do not settle it on a count; the two cases; more data, with the measured share; no model for counts "
      "in the skill; the transformation for errors that are only skewed",
      _aI == "do not read the robust p as the answer here, and do not add a component yet. On a count or an "
      "intermittent series the variance of the innovations moves with the level, so the heteroskedasticity p and "
      "volatility.stylized_facts on the innovations usually find a changing variance and do not tell the cases "
      "apart. If the part of the series that is not the repeated value has a variance that changes (returns of an "
      "illiquid asset), the rejection is likely the variance; if the series is a count with a rare event and a "
      "constant rate, it is more likely real dynamics. More data settle it (with real dynamics the two statistics "
      "rejected together in 91% to 100% of simulated series with n = 1000); this skill has no model for counts. "
      "Errors that are only skewed (a series that a log makes symmetric): fit the transformed series and read the "
      "test again" and _f1(_clc(_uV))["action"] == _aI, _aI)
# series S (seed 2125397, 10 values, exponential squared): the classical p is NaN (one lag for two parameters), the
# caution holds and the robust p is 0.022. Under caution the WARNING needs the classical statistic, so there is a
# NOTICE, and it does not say that the classical statistic "does not" reject (review r2, F3)
_rngS = np.random.default_rng(2125397)
_yS = _rngS.exponential(1.0, int(_rngS.integers(9, 12))) ** 2
_uS = quiet(ss.unobserved_components, _yS)
_dS = _uS["diagnostics"]
check("v2.12.19 F3 (review r2), series S (10 observations: classical p NaN, robust p below 0.05, under caution): no "
      "WARNING; the NOTICE of caution says that the classical statistic was not computed and cannot confirm the "
      "rejection, and has no 'p = nan'",
      len(_yS) == 10 and np.isnan(_dS["ljung_box_p"]) and _dS["ljung_box_robust_p"] < 0.05
      and _dS["ljung_box_robust_caution"] is True and not _auto(_uS) and len(_cau(_uS)) == 1
      and "and the classical one was not computed (too few lags for the parameters of the model), so it cannot "
          "confirm the rejection, and the robust one is under caution: " in _f1(_cau(_uS))["message"]
      and "nan" not in _f1(_cau(_uS))["message"], (_dS, _uS["warnings"]))
# the two halves of "the WARNING needs both": the Poisson series above are the half "the robust statistic alone is
# not enough"; these are the other half. Known truth: 80% exact zeros and, in the rest, a GARCH(1,1) without
# autocorrelation (n = 1000). Bands from claude/scripts/v21219/tri2/t9_agregado.txt in the development repository
# (400 other series of this generator: the classical statistic rejected in 41.8%, the WARNING came in 3.0%, the
# caution held in 100%): the classical statistic rejects in at least 27% of 150 series (3.7 standard errors below
# 41.8%), the WARNING comes in at most 10%


def _illiq19(seed, n=1000, a=0.20, b=0.75, burn=200):
    rng = np.random.default_rng(seed)
    h, e = 1.0, np.empty(n + burn)
    for t in range(n + burn):
        if t:
            h = (1 - a - b) + a * e[t - 1] ** 2 + b * h
        e[t] = np.sqrt(h) * rng.standard_normal()
    return np.where(rng.random(n) < 0.8, 0.0, e[burn:])


_nZ = _clZ = _cauZ = _warnZ = _clcZ = 0
for _i in range(150):
    _u = ss.unobserved_components(_illiq19(_zl.crc32(f"v21219-illiq-{_i}".encode())), show=False)
    if np.isfinite(_u["diagnostics"]["ljung_box_robust_p"]) and np.isfinite(_u["diagnostics"]["ljung_box_p"]):
        _nZ += 1
        _clZ += _u["diagnostics"]["ljung_box_p"] < 0.05
        _cauZ += _u["diagnostics"]["ljung_box_robust_caution"]
        _warnZ += len(_auto(_u))
        _clcZ += len(_clc(_u))
check("v2.12.19 F7 (review r2), 150 series that are 80% zeros with a GARCH in the rest and no autocorrelation "
      "(n = 1000): the caution holds in at least 95% of them, the classical statistic rejects in at least 27% and "
      "the WARNING comes in at most 10% (under caution the classical statistic alone does not warn); its NOTICE "
      "under caution comes in at least 20%",
      _nZ >= 148 and _cauZ >= 0.95 * _nZ and _clZ >= 0.27 * _nZ and _warnZ <= 0.10 * _nZ and _clcZ >= 0.20 * _nZ,
      (_nZ, _cauZ, _clZ, _warnZ, _clcZ))
print(f"     (series tested {_nZ}, under caution {_cauZ}, classical p < 0.05 in {_clZ}, WARNING {_warnZ}, NOTICE of "
      f"the classical statistic alone {_clcZ})")
# series F (Poisson(0.05) counts with 15 of 300 dates missing, seed 2122252: robust p below 0.001, classical p 0.34)
_rngF = np.random.default_rng(2122252)
_yF = _rngF.poisson(0.05, 300).astype(float)
_yF[_rngF.choice(300, 15, replace=False)] = np.nan
_uF19 = quiet(ss.unobserved_components, _yF)
check("v2.12.19 F1 (review r2), series F (counts with missing dates): the NOTICE of caution comes with missing dates "
      "too, and no WARNING",
      _uF19["diagnostics"]["ljung_box_robust_p"] < 0.001 and _uF19["diagnostics"]["ljung_box_p"] > 0.2
      and int(np.isnan(_yF).sum()) == 15 and len(_cau(_uF19)) == 1 and not _auto(_uF19), _uF19["warnings"])
_nP = _rejP = _cauP = _warnP = _notP = 0
for _i in range(300):
    _u = ss.unobserved_components(np.random.default_rng(_zl.crc32(f"v21219-pois-{_i}".encode())).poisson(0.05, 300)
                                  .astype(float), show=False)
    if np.isfinite(_u["diagnostics"]["ljung_box_robust_p"]) and np.isfinite(_u["diagnostics"]["ljung_box_p"]):
        _nP += 1
        _rejP += _u["diagnostics"]["ljung_box_robust_p"] < 0.05
        _cauP += _u["diagnostics"]["ljung_box_robust_caution"]
        _warnP += len(_auto(_u))
        _notP += len(_cau(_u))
check("v2.12.19 F1, 300 series of independent Poisson(0.05) counts (n = 300, no autocorrelation): the robust p is "
      "below 0.05 in at least 80% of them (what the caution is for), the caution holds in at least 97%, the WARNING "
      "of autocorrelated innovations comes in at most 12% and the NOTICE of caution in at least 70%",
      _nP >= 295 and _rejP >= 0.80 * _nP and _cauP >= 0.97 * _nP and _warnP <= 0.12 * _nP and _notP >= 0.70 * _nP,
      (_nP, _rejP, _cauP, _warnP, _notP))
print(f"     (series tested {_nP}, robust p < 0.05 in {_rejP}, under caution {_cauP}, WARNING {_warnP}, NOTICE {_notP})")
_nL = _cauL = _warnL = 0
for _i in range(400):
    _u = ss.unobserved_components(_ln_ar19(_zl.crc32(f"v21219-lnar-{_i}".encode())), show=False)
    _nL += 1
    _cauL += _u["diagnostics"]["ljung_box_robust_caution"]
    _warnL += len(_auto(_u))
check("v2.12.19 F1, 400 local levels with an AR(1) error of 0.5 and lognormal shocks (n = 300): the caution holds in "
      "at least 60% of them and the WARNING still comes in at least 20% (the caution does not silence a real "
      "left-out term that both statistics see)",
      _nL == 400 and _cauL >= 240 and _warnL >= 80, (_nL, _cauL, _warnL))
print(f"     (series tested {_nL}, under caution {_cauL}, WARNING {_warnL})")
# F4: y observed every second date: the odd lags have no pair of observed dates, the robust statistic is NaN
_yQ = _ll19(2121900, 300, "iid")
_yQ[1::2] = np.nan
_bufQ = io.StringIO()
with contextlib.redirect_stdout(_bufQ):
    _uQ = ss.unobserved_components(_yQ)
_txtQ = " ".join(_bufQ.getvalue().split())
check("v2.12.19 F4, y observed every second date: the robust p is NaN, and the printed line says that it was not "
      "computed and why, in place of 'p = nan'; the classical p is there, and the caution key is a bool",
      np.isnan(_uQ["diagnostics"]["ljung_box_robust_p"]) and np.isfinite(_uQ["diagnostics"]["ljung_box_p"])
      and "Innovations: robust Ljung-Box not computed (at some lag no two observed dates are that far apart, or the "
          "innovations do not vary) (" in _txtQ and "Ljung-Box p = nan" not in _txtQ
      and f"classical p = {_uQ['diagnostics']['ljung_box_p']:.3g}, valid only" in _txtQ
      and isinstance(_uQ["diagnostics"]["ljung_box_robust_caution"], bool), _txtQ[:600])
# F5: the NOTICE of the classical statistic alone. Series G (seed 2122003): a third of the sample missing in one
# block, constant variance: classical p 0.022, robust p 0.18 (review r2, F8: the comment had the p-values of the
# series of the seed search, tri1/busca_tri1.log, whose generator draws the level before the error)
_yG = _ll19(2122003, 300, "iid")
_yG[100:200] = np.nan
_uG5 = quiet(ss.unobserved_components, _yG)
_gap_txt = ("With missing dates the classical statistic is unreliable too (with a third of the sample missing in one "
            "block and a constant variance it rejected 17% to 29% of series without autocorrelation, the robust one "
            "3% to 5%).")
check("v2.12.19 F5, series G (100 of 300 dates missing in one block; only the classical statistic rejects): the "
      "NOTICE says that with missing dates the classical statistic is unreliable too, with the measured shares; "
      "series A, with no missing date, does not get that sentence; both say 'at level 5%' next to the shares",
      _uG5["diagnostics"]["ljung_box_p"] < 0.05 <= _uG5["diagnostics"]["ljung_box_robust_p"]
      and len(_cls(_uG5)) == 1 and not _auto(_uG5) and _cls(_uG5)[0]["message"].endswith(_gap_txt)
      and "With missing dates" not in _f1(_cls(_uA))["message"] and len(_cls(_uA)) == 1
      and all("(at level 5%: 8% to 55% of simulated series, where the robust one rejected 1.5% to 6.8%)"
              in _f1(_cls(_u))["message"] for _u in (_uA, _uG5)), (_uG5["diagnostics"], _uG5["warnings"]))
# F9: the advice must match the tools: every function that an action of these messages names exists, and the one of
# the NOTICE runs on what the sentence says to give it
import re as _re19  # noqa: E402
_acts19 = " ".join(w["action"] for _u in (_uA, _uP, _uW, _uG5, _uI, _uV, _uS) for w in _u["warnings"])
_named19 = sorted(set(_re19.findall(r"\b(volatility|state_space|forecasting|ts_univariate)\.(\w+)", _acts19)))
_sf19 = quiet(_vol.stylized_facts, _uA["innovations"].dropna())
check("v2.12.19 F9: the functions named in the actions of the warnings of series A, P, W and G exist "
      "(volatility.stylized_facts among them), and volatility.stylized_facts runs on the innovations of series A "
      "without their missing values and returns its table with the rows of the squares and of ARCH-LM",
      ("volatility", "stylized_facts") in _named19
      and all(hasattr({"volatility": _vol, "state_space": ss}.get(_m), _f) for _m, _f in _named19)
      and {"facts", "clustering"} <= set(_sf19)
      and any("r²" in str(_f) for _f in _sf19["facts"]["fact"]) and any("ARCH-LM" in str(_f) for _f in _sf19["facts"]["fact"]),
      _named19)
_actA = _f1(_cls(_uA))["action"]
check("v2.12.19 F5/F9, the action of the NOTICE of the classical statistic alone (no caution), whole: read the "
      "robust one; stylized_facts first, with what it looks for; what the heteroskedasticity p compares; when the "
      "classical rejection is some evidence (a short or medium sample, no changing variance, no missing date), with "
      "how often only the classical statistic rejected with and without the left-out term (review r2, F6); and that "
      "not rejecting is not evidence",
      _actA == "read the robust one, and check the variance of the innovations before adding an AR, seasonal or "
      "slope term: volatility.stylized_facts on the innovations without their missing values looks for clustering "
      "(Ljung-Box on the squares, ARCH-LM), and the heteroskedasticity p compares the variance of the first and of "
      "the last third of the sample. If neither finds a changing variance and no date is missing, the classical "
      "rejection is some evidence of dynamics left out in a short or medium sample: with errors of constant "
      "variance and n of 120 to 300, only the classical statistic rejected in 5.5% to 17.5% of simulated series "
      "with an AR(1) measurement error of 0.5 left out and in 0.5% to 3.5% without it (with n = 1000, in 0.0% to "
      "6.8% and in 1.8% to 5.0%: no evidence either way). Not rejecting is not evidence of no autocorrelation", _actA)


# ============================================================================================ v2.12.41: level_change
# References, none of them the function's own route (it works with the precision of the states, in band form):
# - a closed form for two dates, written here; exact rational arithmetic for a short series (fractions);
# - the covariance form (generalized least squares on the diffuse quantities, dense matrices, written here), with the
#   seasonal as plain dummies of the seasons (the function uses contrasts: the same space, another basis);
# - statsmodels' smoother at a fixed ratio, for the estimate; a mixture over a grid ten times finer, made of the dense
#   form; the same series read backwards; simulation with a known level.
# Measurements that fixed the bands: claude/medicoes-v2.12.41.md (development repository), M1, M1f and M2b.
from fractions import Fraction  # noqa: E402
from scipy import optimize as _opt41, stats as _st41  # noqa: E402


def _dummies41(n, period):
    """Plain dummies of the first period - 1 seasons (with the free first level they span what the function's contrasts span)."""
    return (np.arange(n)[:, None] % period == np.arange(period - 1)[None, :]).astype(float)


def _dense41(y, s, e, q, X=None):
    """Covariance form: y = F phi + xi with no prior on phi (first level, regressors) and xi ~ N(0, V sigma2),
    V = q L L' + I. Returns the log restricted likelihood (sigma2 integrated out, up to a constant), the estimate of
    level_e - level_s, its variance factor, the sum of squares, the degrees of freedom and the level at s and at e (the
    first coefficient plus the walk: the level with the columns of X at zero)."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    ob = ~np.isnan(y)
    L = np.tril(np.ones((n, n)))
    L[:, 0] = 0
    F, V = [np.ones(n)], q * L @ L.T + np.eye(n)
    if X is not None:
        F += list(np.asarray(X, dtype=float).T)
    F, V = np.column_stack(F)[ob], V[np.ix_(ob, ob)]
    c = np.zeros(n)
    c[e] += 1
    c[s] -= 1
    k = (q * L @ L.T @ c)[ob]
    Vi = np.linalg.inv(V)
    FVF = F.T @ Vi @ F
    b = np.linalg.solve(FVF, F.T @ Vi @ y[ob])
    r = y[ob] - F @ b
    KL = q * L @ L.T
    a = F.T @ Vi @ k
    nu = int(ob.sum()) - F.shape[1]
    S = float(r @ Vi @ r)
    ll = -0.5 * np.linalg.slogdet(V)[1] - 0.5 * np.linalg.slogdet(FVF)[1] - nu / 2 * np.log(S)
    return (ll, float(k @ Vi @ r), float(q * c @ L @ L.T @ c - k @ Vi @ k + a @ np.linalg.solve(FVF, a)), S, nu,
            float(b[0] + KL[s, ob] @ Vi @ r), float(b[0] + KL[e, ob] @ Vi @ r), b)


def _mix41(y, s, e, X=None, alpha=0.05, G=600, prior=1.0, tail=0):
    """The interval by the dense form on a fixed fine grid of log sqrt(q): low, high, mean, SD, information, the
    change that the formula of "detectable" gives from that SD and that information, the two levels, the 5% and 95%
    points of the weight of q and the q of the largest likelihood. tail: how many of the last columns of X are the dummies
    of the seasons; the level is then that of the last season, and adding the sum of their coefficients over tail + 1
    makes it the average over the seasons."""
    a1 = np.linspace(np.log(1e-3), np.log(100), G)
    D_ = [_dense41(y, s, e, np.exp(2 * x1), X) for x1 in a1]
    R = np.array([d_[:7] for d_ in D_])
    R[:, 5:7] += np.array([d_[7][-tail:].sum() / (tail + 1) if tail else 0.0 for d_ in D_])[:, None]
    nu = int(R[0, 4])
    lw = R[:, 0] - np.log1p((np.exp(a1) / prior) ** 2) + a1
    t1 = np.ones(G)
    t1[[0, -1]] = 0.5
    w = np.exp(lw - lw.max()) * t1
    w /= w.sum()
    m, sc = R[:, 1], np.sqrt(R[:, 3] / nu * R[:, 2])
    cdf = lambda x: w @ _st41.t.cdf((x - m) / sc, nu)               # noqa: E731
    br = (m.min() - 80 * sc.max(), m.max() + 80 * sc.max())
    mean = float(w @ m)
    var = float(w @ (sc ** 2 * nu / (nu - 2) + m ** 2)) - mean ** 2
    info = 1 - var / float(w @ (R[:, 3] / (nu - 2) * abs(e - s) * np.exp(2 * a1)))
    k_ = min(max(info, 0.0), 1.0)
    det = np.sqrt(var) * (_st41.norm.ppf(1 - alpha / 2) + 0.8416212335729143 * np.sqrt(k_)) / k_ if k_ > 0 else np.inf
    cum, q1 = np.cumsum(w), np.exp(2 * a1)
    return (_opt41.brentq(lambda x: cdf(x) - alpha / 2, *br), _opt41.brentq(lambda x: cdf(x) - 1 + alpha / 2, *br), mean,
            float(np.sqrt(var)), info, det, float(w @ R[:, 5]), float(w @ R[:, 6]), float(q1[np.searchsorted(cum, 0.05)]),
            float(q1[min(np.searchsorted(cum, 0.95), G - 1)]), float(q1[np.argmax(R[:, 0])]))


class _Lost(float):
    """What a call that raised leaves (v2.12.42, TST-32): false, equal to nothing, and the same whatever is asked of it, so
    that the checks that use it fail and the file goes on to its last line."""
    __getitem__ = __getattr__ = lambda self, k: self if not str(k).startswith("__") else (_ for _ in ()).throw(AttributeError(k))
    __bool__ = __contains__ = lambda self, *a: False
    __len__ = lambda self: 0
    __iter__ = lambda self: iter(())


def _lc_raw(*a, **k):
    return quiet(ss.level_change, *a, show=False, **k)


def _lc(*a, **k):
    try:
        return _lc_raw(*a, **k)
    except Exception:  # noqa: BLE001
        return _Lost("nan")


def _uc42(*a, **k):
    try:
        return quiet(ss.unobserved_components, *a, **{"show": False, **k})
    except Exception:  # noqa: BLE001
        return _Lost("nan")


def _raises41(text, *a, **k):
    try:
        _lc_raw(*a, **k)
    except ValueError as err:
        return text in str(err)
    except Exception:  # noqa: BLE001  (another kind of error is a failure of the check, not of the file)
        return False
    return False


def _show41(*a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = ss.level_change(*a, **k)
    return r, buf.getvalue()


# --- the engine at one ratio: closed form, exact arithmetic, the dense form
_y2 = np.array([3.0, 7.5])
_pt = ss._lc_point(0.6, ss._lc_setup(_y2, 0, 1, None))
check("v2.12.41 engine, two dates: the change is q / (q + 2) * (y2 - y1), its variance factor 2 q / (q + 2) and the sum "
      "of squares (y2 - y1)^2 / (q + 2) (closed form of the local level with a diffuse start)",
      _pt is not None and close(_pt[2] - _pt[1], 0.6 / 2.6 * 4.5, 1e-12) and close(_pt[3], 1.2 / 2.6, 1e-12)
      and close(_pt[4], 4.5 ** 2 / 2.6, 1e-12), _pt)


def _exact41(y, s, e, q):
    """Posterior mean and variance factor of level_e - level_s by rational arithmetic: the levels are a + L u; the
    posterior precision of (a, u_2..u_n) is [prior 0 for a, 1/q for each u] + Z'Z, Z = [1, L]; Gauss elimination."""
    n = len(y)
    Z = [[Fraction(1)] + [Fraction(1 if j <= t else 0) for j in range(1, n)] for t in range(n)]
    A = [[sum(Z[t][i] * Z[t][j] for t in range(n)) + (Fraction(1) / q if i == j and i > 0 else 0) for j in range(n)]
         for i in range(n)]
    b = [sum(Z[t][i] * y[t] for t in range(n)) for i in range(n)]
    c = [Z[e][i] - Z[s][i] for i in range(n)]
    M = [row[:] + [b[i], c[i]] for i, row in enumerate(A)]
    for i in range(n):
        piv = M[i][i]
        M[i] = [x / piv for x in M[i]]
        for j in range(n):
            if j != i and M[j][i] != 0:
                f = M[j][i]
                M[j] = [x - f * z for x, z in zip(M[j], M[i])]
    return sum(c[i] * M[i][n] for i in range(n)), sum(c[i] * M[i][n + 1] for i in range(n))


_yf = [Fraction(v) for v in (2, 5, 4, 9, 7, 8, 12)]
_ex = _exact41(_yf, 1, 5, Fraction(3, 10))
_pt = ss._lc_point(0.3, ss._lc_setup(np.array([float(v) for v in _yf]), 1, 5, None))
check("v2.12.41 engine, seven dates: estimate and variance factor equal the ones of exact rational arithmetic "
      f"({_ex[0]} and {_ex[1]}) to 1e-12",
      close(_pt[2] - _pt[1], float(_ex[0]), 1e-12) and close(_pt[3], float(_ex[1]), 1e-12), _pt)
_ex0 = _exact41(_yf, 0, 6, Fraction(3, 10))
_pt0 = ss._lc_point(0.3, ss._lc_setup(np.array([float(v) for v in _yf]), 0, 6, None))
check("v2.12.41 engine: the same with the first date of the series, whose level has no prior (statsmodels 0.15.0 "
      "returns a wrong covariance between that date and another one; the function does not use its smoother)",
      close(_pt0[2] - _pt0[1], float(_ex0[0]), 1e-12) and close(_pt0[3], float(_ex0[1]), 1e-12), _pt0)

_rng41 = np.random.default_rng(4141)
_worst41, _first41, _kinds41 = np.zeros(4), 0, set()
for _i in range(60):
    _per = (0, 4, 12)[_i % 3]
    _n = int(_rng41.integers(max(14, 3 * _per + 2), 64))
    _q = 10 ** _rng41.uniform(-3, 2)
    _y = 50 + np.cumsum(_rng41.normal(0, 1, _n)) + _rng41.normal(0, 1, _n)
    if _per:
        _y = _y + np.tile(_rng41.normal(0, 2, _per), _n // _per + 1)[:_n]
    if _i % 2:
        _y[_rng41.choice(_n, _n // 7, replace=False)] = np.nan
        for _j in range(_per):                    # a season with no observed value is not identified (refused: below)
            if np.isnan(_y[_j::_per]).all():
                _y[_j] = 50.0
    _X = _rng41.normal(size=(_n, 2)) if _i % 4 >= 2 else None
    if _per:                                      # the seasonal enters the engine as regressors
        _X = _dummies41(_n, _per) if _X is None else np.column_stack([_X, _dummies41(_n, _per)])
    _s, _e = (int(v) for v in _rng41.choice(_n, 2, replace=False))
    if _i % 10 == 0:
        _s = 0
    _first41 += _s == 0 or _e == 0
    _kinds41.add((_per, bool(_i % 2), _i % 4 >= 2, _s > _e))
    _P = ss._lc_setup(_y, _s, _e, _X)
    _a, _a2 = ss._lc_point(_q, _P), ss._lc_point(3 * _q, _P)
    _b, _b2 = _dense41(_y, _s, _e, _q, _X), _dense41(_y, _s, _e, 3 * _q, _X)
    _worst41 = np.maximum(_worst41, [abs(_a[2] - _a[1] - _b[1]) / np.sqrt(_b[2]), abs(_a[3] / _b[2] - 1),
                                     abs(_a[4] / _b[3] - 1), abs((_a[0] - _a2[0]) - (_b[0] - _b2[0]))])
check("v2.12.41 engine against the covariance form in 60 designs (no regressor, two regressors, the dummies of 4 and of "
      "12 seasons; missing dates; the two dates in either order, the first date of the series in 6 or more): the "
      "estimate to 1e-8 standard errors, the variance factor and the sum of squares to 1e-8, and the difference of the "
      "log restricted likelihood between two ratios to 1e-6",
      _worst41[0] < 1e-8 and _worst41[1] < 1e-8 and _worst41[2] < 1e-8 and _worst41[3] < 1e-6 and _first41 >= 6
      and len(_kinds41) >= 16, (_worst41, _first41, len(_kinds41)))

# --- statsmodels' smoother at a fixed ratio: a third route for the estimate (not for the covariance between dates)
_ys = np.asarray(NILE, dtype=float)
_qn = 1469.1 / 15099.0
_sm41 = sm.tsa.UnobservedComponents(_ys, "local level", use_exact_diffuse=True).smooth([15099.0, 1469.1])
_ptn = ss._lc_point(_qn, ss._lc_setup(_ys, 27, 28, None))
_dn = _dense41(_ys, 27, 28, _qn)
check("v2.12.41 engine on the Nile at the published variances (Durbin and Koopman 2012: 15099 and 1469.1): the change "
      "of the level from 1898 to 1899 is the difference of statsmodels' smoothed levels (1e-6 of its standard error), "
      "and the sum of squares over the degrees of freedom is 15099 to 1% (the published values are the maximum)",
      abs((_ptn[2] - _ptn[1]) - (_sm41.smoothed_state[0][28] - _sm41.smoothed_state[0][27])) < 1e-6 * np.sqrt(_dn[2] * 15099)
      and abs(_ptn[4] / _dn[4] / 15099.0 - 1) < 0.01, (_ptn, _ptn[4] / _dn[4]))

# --- the mixture: the public function against the dense form on a grid ten times finer
_w41, _cases41, _lev41, _rat41 = 0.0, 0, 0.0, 0.0
_rng41 = np.random.default_rng(4142)
for _i in range(9):
    _per = (0, 0, 4)[_i % 3]
    _n = int(_rng41.integers(30, 60))
    _y = 1e4 + 37 * (np.cumsum(_rng41.normal(0, np.sqrt(10 ** _rng41.uniform(-2.5, 1)), _n)) + _rng41.normal(0, 1, _n))
    if _per:
        _y = _y + 37 * np.tile(_rng41.normal(0, 2, _per), _n)[:_n]
    if _i % 2:
        _y[_rng41.choice(_n, _n // 8, replace=False)] = np.nan
    _X = 5 + _rng41.normal(size=(_n, 1)) if _i >= 6 else None      # a mean far from zero: where the level is taken shows
    _s, _e = (int(v) for v in _rng41.choice(_n, 2, replace=False))
    _r = _lc(_y, _s, _e, seasonal=_per or None, exog=_X)
    _F = [v for v in (_X, _dummies41(_n, _per) if _per else None) if v is not None]
    _ref = _mix41(_y, _s, _e, np.column_stack(_F) if _F else None, tail=_per - 1 if _per else 0)
    _wd = _ref[1] - _ref[0]
    _lev41 = max(_lev41, abs(_r["levels"]["start"] - _ref[6]) / _wd, abs(_r["levels"]["end"] - _ref[7]) / _wd)
    _rat41 = max(_rat41, abs(np.log(_r["ratio"]["low"] / _ref[8])), abs(np.log(_r["ratio"]["high"] / _ref[9])),
                 abs(np.log(_r["fixed_ratio"]["q"] / _ref[10])))
    _w41 = max(_w41, abs(_r["ci_low"] - _ref[0]) / _wd, abs(_r["ci_high"] - _ref[1]) / _wd, abs(_r["estimate"] - _ref[2]) / _wd,
               abs(_r["se"] / _ref[3] - 1), abs(_r["information"] - min(max(_ref[4], 0), 1)),
               abs(_r["detectable"] / _ref[5] - 1) if np.isfinite(_ref[5]) else float(np.isfinite(_r["detectable"])))
    _cases41 += 1
check("v2.12.41 level_change against the mixture made with the dense form on a fixed grid of 600 points of log sqrt(q), "
      "9 series in other units (1e4 + 37 y), with missing dates, a seasonal of 4 (dummies of the seasons in the dense "
      "form) and a regressor of mean 5: limits and estimate to 2e-4 of the width of the interval, the SD, the information "
      "and the detectable change (se * (z + 0.8416 * sqrt(information)) / information) to 2e-4; the two levels are those of "
      "the dense form with the regressor at zero and, with a seasonal, averaged over the seasons (2e-4 of the width); the 5% and 95% points of the "
      "weight of q and the q of the largest likelihood within one step of the function's grid (0.4 in log q)",
      _cases41 == 9 and _w41 < 2e-4 and _lev41 < 2e-4 and _rat41 < 0.4, (_w41, _lev41, _rat41))

# --- the grid against one a hundred times finer, through the engine: the window of the refinement, its passes, its ends
def _fine41(y, s_, e_, scale):
    """Limits of the 95% interval from 6000 points over the whole range of the ratio (the two end points with half weight)."""
    P = ss._lc_setup((y - np.median(y)) / scale, s_, e_, None)
    a = np.linspace(np.log(1e-3), np.log(100), 6000)
    R = np.array([ss._lc_point(float(np.exp(2 * x)), P) for x in a])
    lw = R[:, 0] - np.log1p(np.exp(a) ** 2) + a
    w = np.exp(lw - lw.max())
    w[[0, -1]] *= 0.5
    w /= w.sum()
    m, sc = R[:, 2] - R[:, 1], np.sqrt(R[:, 4] / P["nu"] * R[:, 3])
    return ss._lc_quantile(0.025, m, sc, w, P["nu"]) * scale, ss._lc_quantile(0.975, m, sc, w, P["nu"]) * scale


_fine_err = []
for _seed, _nn, _qq, _s, _e in ((4148, 150, 1.0, 100, 149), (4150, 1200, 1.0, 900, 1199), (4147, 60, None, 40, 41)):
    _g = np.random.default_rng(_seed)
    _yf = np.cumsum(_g.normal(0, np.sqrt(_qq or 1.0), _nn)) + (_g.normal(0, 1, _nn) if _qq else 0.0)
    _rf = _lc(_yf, _s, _e)
    _lof, _hif = _fine41(_yf, _s, _e, _rf["used"]["scale"])
    _fine_err.append((max(abs(_rf["ci_low"] - _lof), abs(_rf["ci_high"] - _hif)) / (_hif - _lof), _rf["used"]["passes"]))
check("v2.12.41 level_change against 6000 points over the whole range of the ratio: with 150 dates and a ratio of 1 the "
      "limits agree to 1e-5 of the width in one pass (a window that drops weight moves them by 3e-4); with 1200 dates, "
      "to 1e-5 after a second pass (without it, 2e-3); in a random walk with no measurement error, where the weight "
      "reaches the upper end of the grid, to 5e-5 (with whole weight at the two ends, 3e-4)",
      _fine_err[0][0] < 1e-5 and _fine_err[0][1] == 1 and _fine_err[1][0] < 1e-5 and _fine_err[1][1] >= 2
      and _fine_err[2][0] < 5e-5, _fine_err)

# --- a long series: the likelihood is sharp and the grid has to follow it
_rng41 = np.random.default_rng(4143)
_yl = np.cumsum(_rng41.normal(0, 0.5, 3000)) + _rng41.normal(0, 1, 3000)
_rl = _lc(_yl, 2700, 2999)
_Pl = ss._lc_setup((_yl - np.median(_yl)) / _rl["used"]["scale"], 2700, 2999, None)
_al = np.linspace(np.log(0.3), np.log(0.8), 400)                      # sqrt(q) around the truth, 0.5
_Rl = np.array([ss._lc_point(float(np.exp(2 * a)), _Pl) for a in _al])
_wl = np.exp(_Rl[:, 0] - np.log1p(np.exp(_al) ** 2) + _al - (_Rl[:, 0] - np.log1p(np.exp(_al) ** 2) + _al).max())
_wl /= _wl.sum()
_ml, _sl = _Rl[:, 2] - _Rl[:, 1], np.sqrt(_Rl[:, 4] / _Pl["nu"] * _Rl[:, 3])
_lol = ss._lc_quantile(0.025, _ml, _sl, _wl, _Pl["nu"]) * _rl["used"]["scale"]
_hil = ss._lc_quantile(0.975, _ml, _sl, _wl, _Pl["nu"]) * _rl["used"]["scale"]
check("v2.12.41 level_change with 3000 dates: more than one pass over the grid, the ratio with most weight within 25% "
      "of the true 0.25, and the limits equal to those of 400 points spread over sqrt(q) from 0.3 to 0.8 (1e-3 of the width)",
      _rl["used"]["passes"] >= 2 and 0.75 < _rl["ratio"]["mode"] / 0.25 < 1.25
      and max(abs(_rl["ci_low"] - _lol), abs(_rl["ci_high"] - _hil)) < 1e-3 * (_hil - _lol),
      (_rl["used"]["passes"], _rl["ratio"], _rl["ci_low"] - _lol, _rl["ci_high"] - _hil))

# --- properties: the series read backwards, the order of the dates, the units, the fixed seasonal as regressors
_rng41 = np.random.default_rng(4144)
_n = 72
_yp = pd.Series(200 + np.cumsum(_rng41.normal(0, 0.6, _n)) + _rng41.normal(0, 1, _n) + np.tile(_rng41.normal(0, 2, 12), 6),
                index=pd.period_range("2019-01", periods=_n, freq="M"))
_yp.iloc[[5, 30, 31, 60]] = np.nan
_xp = pd.DataFrame({"promo": _rng41.normal(size=_n), "price": _rng41.normal(size=_n)}, index=_yp.index)
_base = _lc(_yp, "2021-03", "2024-06", seasonal=12, exog=_xp)
_keys41 = ("estimate", "se", "ci_low", "ci_high", "information", "detectable")
_rev = _lc(_yp.to_numpy()[::-1], _n - 1 - 26, _n - 1 - 65, seasonal=12, exog=_xp.to_numpy()[::-1])
check("v2.12.41 level_change: the series read backwards, with the two dates in their new positions, gives the same "
      "change and the same interval (1e-7; with a seasonal of 12, two regressors and four missing dates)",
      all(close(_base[k], _rev[k], 1e-7, 1e-9) for k in _keys41), [(_base[k], _rev[k]) for k in _keys41])
_swap = _lc(_yp, "2024-06", "2021-03", seasonal=12, exog=_xp)
check("v2.12.41 level_change: with start and end exchanged the change and the interval change sign and the rest stays",
      close(_swap["estimate"], -_base["estimate"], 1e-10) and close(_swap["ci_low"], -_base["ci_high"], 1e-8)
      and close(_swap["ci_high"], -_base["ci_low"], 1e-8) and close(_swap["se"], _base["se"], 1e-10)
      and close(_swap["levels"]["start"], _base["levels"]["end"], 1e-10) and _swap["used"]["positions"] == [65, 26]
      and _base["used"]["positions"] == [26, 65] and _base["used"]["distance"] == 39,
      (_swap["estimate"], _base["estimate"], _swap["used"]["positions"]))
_unit_ok = []
for _a, _b in ((0.0, 1e-6), (1e3, 1e6), (-40.0, 0.01)):
    _u = _lc(_a + _b * _yp, "2021-03", "2024-06", seasonal=12, exog=_xp * np.array([1e6, 1e-6]))
    _unit_ok.append(all(close(_u[k], _b * _base[k], 1e-6) for k in ("estimate", "se", "ci_low", "ci_high"))
                    and close(_u["information"], _base["information"], 1e-6)
                    and close(_u["levels"]["end"], _a + _b * _base["levels"]["end"], 1e-6, 1e-9 * abs(_b))
                    and close(_u["fixed_ratio"]["ci_low"], _b * _base["fixed_ratio"]["ci_low"], 1e-6)
                    and close(_u["ratio"]["mode"], _base["ratio"]["mode"], 1e-6)
                    and close(_u["detectable"], _b * _base["detectable"], 1e-6))
_sh41 = _lc(_yp, "2021-03", "2024-06", seasonal=12, exog=_xp + np.array([7.0, 0.0]))
_d41 = _sh41["levels"]["start"] - _base["levels"]["start"]
check("v2.12.41 level_change in other units (y in millionths, a + 1e6 y, -40 + 0.01 y; the regressors rescaled by 1e6 "
      "and 1e-6): the change, its SD, the interval, the detectable change and the fixed-ratio limit scale with y, the "
      "level moves with it, the information and the ratio do not change (1e-6). A regressor shifted by 7 leaves the "
      "change and the interval as they are and moves the two levels by one same amount (they are the level with the "
      "regressors at zero)", all(_unit_ok) and all(close(_sh41[k], _base[k], 1e-7, 1e-9) for k in _keys41)
      and abs(_d41) > 1e-3 and close(_sh41["levels"]["end"] - _base["levels"]["end"], _d41, 1e-6), (_unit_ok, _d41))
_dum = pd.DataFrame(_dummies41(_n, 12), index=_yp.index, columns=[f"m{j}" for j in range(11)])
_fx, _fd = _lc(_yp, "2021-03", "2024-06", seasonal=12), _lc(_yp, "2021-03", "2024-06", exog=_dum)
check("v2.12.41 level_change with seasonal=12 is the local level with the dummies of eleven months as regressors (same "
      "change, SD, interval, information and detectable change to 1e-8); the seasonal is named in the model and is not "
      "among the regressors of `used`; stochastic_seasonal=True is refused with what was measured, and is ignored "
      "without a seasonal",
      all(close(_fx[k], _fd[k], 1e-8) for k in _keys41) and _fx["used"]["seasonal"] == 12 and _fx["used"]["exog"] == []
      and _fx["used"]["model"] == "local level + fixed seasonal(12) + measurement error" and _fd["used"]["seasonal"] is None
      and _fx["used"]["df"] == 68 - 1 - 11 and _base["used"]["df"] == 68 - 1 - 11 - 2 and _fx["used"]["grid"] == 60
      and _raises41("stochastic_seasonal=True is not covered (v2.12.41). Measured with a seasonal of period 12, the 95% "
                    "interval held the true change in 88.6% of 1000 simulated series of 40 dates (90.2% in 4000 more)",
                    _yp, "2021-03", "2024-06", seasonal=12, stochastic_seasonal=True)
      and _raises41("that interval held in 92% to 98% of simulated series whose seasonal moved (change over 12 dates)",
                    _yp, "2021-03", "2024-06", seasonal=12, stochastic_seasonal=True)
      and close(_lc(_yp, "2021-03", "2024-06", stochastic_seasonal=True)["estimate"], _lc(_yp, "2021-03", "2024-06")["estimate"], 1e-12),
      (_fx["used"], _base["used"]))

# --- what is returned and what is printed
_r41, _t41 = _show41(_yp, "2021-03", "2024-06", seasonal=12, exog=_xp)
_g41 = lambda v: ss._sv and __import__("_ties").general(float(v), 4)     # noqa: E731
check("v2.12.41 level_change returns the keys its docstring lists, estimate = levels end - start, the limits around "
      "the estimate, the fixed-ratio limits at 1.96 of its standard error, and `used` with the model and the two dates as given",
      list(_r41) == ["estimate", "se", "ci_low", "ci_high", "excludes_zero", "levels", "information", "detectable",
                     "ratio", "fixed_ratio", "n", "used", "warnings"]
      and close(_r41["estimate"], _r41["levels"]["end"] - _r41["levels"]["start"], 1e-9)
      and _r41["ci_low"] < _r41["estimate"] < _r41["ci_high"] and _r41["se"] > 0
      and 0 <= _r41["information"] <= 1 and _r41["n"] == 68 and _r41["used"]["n_missing"] == 4
      and _r41["used"]["model"] == "local level + fixed seasonal(12) + regressors + measurement error"
      and _r41["used"]["start"] == "2021-03" and _r41["used"]["end"] == "2024-06" and _r41["used"]["exog"] == ["promo", "price"]
      and list(_r41["used"]) == ["model", "seasonal", "exog", "start", "end", "positions", "distance", "n_obs",
                                 "n_missing", "df", "prior", "grid", "passes", "scale", "alpha", "skill_version"]
      and list(_r41["fixed_ratio"]) == ["q", "estimate", "se", "ci_low", "ci_high"]
      and close(_r41["fixed_ratio"]["ci_high"] - _r41["fixed_ratio"]["estimate"], 1.959963984540054 * _r41["fixed_ratio"]["se"], 1e-9)
      and close(_r41["fixed_ratio"]["estimate"] - _r41["fixed_ratio"]["ci_low"], 1.959963984540054 * _r41["fixed_ratio"]["se"], 1e-9)
      and list(_r41["ratio"]) == ["mode", "low", "high"] and _r41["ratio"]["low"] <= _r41["ratio"]["mode"] <= _r41["ratio"]["high"]
      and _r41["detectable"] > 0 and np.isfinite(_r41["detectable"]), _r41["used"])
_lines41 = _t41.strip().split("\n")
check("v2.12.41 level_change prints the numbers it returns, each under its label: the two levels, the change with its "
      "SD, the 95% interval and whether it holds zero, the line of the ratio with its three numbers, the fixed-ratio "
      "interval marked as a comparison, the share of variance removed with the detectable change, and the line on "
      "smoothed levels, word for word",
      _lines41[0] == "Change in the level from '2021-03' to '2024-06' (local level + fixed seasonal(12) + regressors "
                     "+ measurement error; n = 68 observed, 4 missing)"
      and _lines41[1] == (f"level at start {_g41(_r41['levels']['start'])}, at end {_g41(_r41['levels']['end'])} (with the "
                          "regressors at zero and the seasonal averaged over its period): change "
                          f"{_g41(_r41['estimate'])} (SD {_g41(_r41['se'])}), 95% interval [{_g41(_r41['ci_low'])}, "
                          f"{_g41(_r41['ci_high'])}], which " + ("excludes zero" if _r41["excludes_zero"] else "contains zero"))
      and f"[{_g41(_r41['fixed_ratio']['ci_low'])}, {_g41(_r41['fixed_ratio']['ci_high'])}] (for comparison, not the interval to report)" in _lines41[3]
      and f"with q fixed at its most likely value ({_r41['fixed_ratio']['q']:.3g})" in _lines41[3]
      and _lines41[2] == ("  the interval averages over q = variance of the level's shock / variance of the error (most weight at "
                          f"{_r41['ratio']['mode']:.3g}; 90% of it from {_r41['ratio']['low']:.3g} to {_r41['ratio']['high']:.3g})")
      and _lines41[4] == (f"  the data removed {100 * _r41['information']:.0f}% of the variance the model gives a change over "
                          "39 dates (`information`: near 0, the interval says what the model says of any such change); a true "
                          f"change of {_g41(_r41['detectable'])} is about what this interval would separate from zero in two "
                          "series out of three to four out of five (`detectable`: the docstring says where that was measured)")
      and _lines41[5] == ("Smoothed levels (the whole series is used): describe the past with them, never trade or forecast "
                          "with them. The model is not checked here: unobserved_components on the same series reads the "
                          "innovations (with a seasonal, pass it stochastic_seasonal=False)."), _lines41[:6])
_down41, _tdown41 = _show41(_yp - 0.5 * np.arange(_n), "2019-06", "2024-06")          # a fall: the interval is below zero
_r90, _t90 = _show41(_yp, "2021-03", "2024-06", alpha=0.10)
_r99, _t99 = _show41(_yp, "2021-03", "2024-06", alpha=0.01)
check("v2.12.41 level_change: alpha sets the level of the interval and of the printed line (90% inside 95% inside 99%; "
      "'90% interval' and '99% interval'), and excludes_zero says what the limits say, in both states and on both "
      "sides of zero",
      _r99["ci_low"] < _lc(_yp, "2021-03", "2024-06")["ci_low"] < _r90["ci_low"] and _r90["ci_high"] < _r99["ci_high"]
      and "90% interval [" in _t90 and "99% interval [" in _t99 and _r90["used"]["alpha"] == 0.10
      and _r90["excludes_zero"] == (_r90["ci_low"] > 0 or _r90["ci_high"] < 0)
      and {_lc(_yp + 0.5 * np.arange(_n), "2019-06", "2024-06")["excludes_zero"], _lc(_yp, "2024-05", "2024-06")["excludes_zero"]} == {True, False}
      and _down41["excludes_zero"] is True and _down41["ci_high"] < 0 and "which excludes zero" in _tdown41,
      (_r90["ci_low"], _r99["ci_low"], _down41["ci_high"]))

# --- the two notices: a date with no observation, and a change the data say little about
_ym = _yp.copy()
_ym.iloc[[26, 65]] = np.nan
_rm, _rm1 = _lc(_ym, "2021-03", "2024-06"), _lc(_ym, "2021-03", "2024-05")
_tm41 = _show41(_ym, "2021-03", "2024-06")[1]
_msg41 = lambda r: [w["message"] for w in r["warnings"]]                  # noqa: E731
check("v2.12.41 level_change: a NOTICE for each of the two dates that has no observed value, none for an observed "
      "one, the change between such dates is still the dense form's (1e-6 of the width), and with show=True each "
      "NOTICE is printed with its action",
      sum("y has no observed value at start = '2021-03'" in m for m in _msg41(_rm)) == 1
      and sum("y has no observed value at end = '2024-06'" in m for m in _msg41(_rm)) == 1
      and sum("no observed value" in m for m in _msg41(_rm1)) == 1 and not any("no observed value" in m for m in _msg41(_base))
      and all(w["level"] == "notice" and set(w) == {"level", "message", "action"} for w in _rm["warnings"])
      and abs(_rm["estimate"] - _mix41(_ym.to_numpy(), 26, 65)[2]) < 1e-6 * (_rm["ci_high"] - _rm["ci_low"])
      and _tm41.count("  NOTICE: y has no observed value at ") == 2 and _tm41.count("    action: say that the date has no") == 2,
      _msg41(_rm))
_near, _far = _lc(_yp, "2024-05", "2024-06"), _lc(_yp + 0.5 * np.arange(_n), "2019-06", "2024-06")
_five = _lc(_yp, "2024-07", "2024-12")                                   # five months apart: 44% of the variance removed
check("v2.12.41 level_change: the NOTICE that the data removed little of the model's variance comes below 50% with "
      "the percentage of `information` and the distance in dates (two neighbouring months; at 44% too, five months "
      "apart), and not above it",
      _near["information"] < 0.5 and _far["information"] >= 0.5
      and 0.4 < _five["information"] < 0.5 and sum("the data removed" in m for m in _msg41(_five)) == 1
      and sum(m.startswith(f"the data removed {100 * _near['information']:.0f}% of the variance that the model gives a change "
                           "of the level over 1 date:") for m in _msg41(_near)) == 1
      and not any("the data removed" in m for m in _msg41(_far)),
      (_near["information"], _far["information"], _msg41(_near)))

_g41z, _yz41 = np.random.default_rng(4145), None
for _ in range(60):                               # the first of these noisy series whose last two dates the data do not tell apart
    _nz = int(_g41z.integers(8, 40))
    _cand = np.cumsum(_g41z.normal(0, 0.05, _nz)) + _g41z.normal(0, 1, _nz)
    if _lc(_cand, _nz - 2, _nz - 1)["information"] == 0:
        _yz41 = _cand
        break
_rz41, _tz41 = (_show41(_yz41, len(_yz41) - 2, len(_yz41) - 1) if _yz41 is not None      # no such series: the check fails, the file goes on
                else ({"information": np.nan, "detectable": np.nan, "warnings": []}, ""))
check("v2.12.41 level_change: `detectable` is larger between two neighbouring months than between two dates five years "
      "apart (those on the series with a trend added) and is at least the usual (z + z) * se; when the data removed none of the model's variance (two neighbouring dates of a noisy "
      "series) it is infinite, and the printed line says that no size of change would be separated from zero; there "
      "the most likely ratio is printed as the lower end of the grid",
      _near["detectable"] > _far["detectable"] > 0 and _near["information"] < _far["information"] <= 1
      and _far["detectable"] >= (1.959964 + 0.841621) * _far["se"] * (1 - 1e-6)
      and _rz41["information"] == 0 and _rz41["detectable"] == np.inf
      and "change); no size of change would be separated from zero (`detectable`)" in _tz41
      and ", the lower end of the grid), which treats it as known" in _tz41 and "end of the grid" not in _t41
      and any(m.startswith("the data removed 0% of the variance") for m in _msg41(_rz41)),
      (_near["detectable"], _far["detectable"], _rz41["information"], _rz41["detectable"]))

# --- the dates: labels, positions, and what is refused
_yd = pd.Series(_yp.to_numpy(), index=pd.date_range("2019-01-31", periods=_n, freq="ME"))
_ystr = pd.Series(_yp.to_numpy(), index=[f"t{j}" for j in range(_n)])
check("v2.12.41 level_change takes the dates as labels of the index (a period, a timestamp, a text) or as positions "
      "when y has no index (an array, a list, a one-column table), with the same result",
      all(close(r_["estimate"], _lc(_yp, "2021-03", "2024-06")["estimate"], 1e-12) for r_ in (
          _lc(_yd, pd.Timestamp("2021-03-31"), pd.Timestamp("2024-06-30")), _lc(_ystr, "t26", "t65"),
          _lc(_yp.to_numpy(), 26, 65), _lc(list(_yp.to_numpy()), 26, 65),
          _lc(pd.DataFrame({"v": _yp.to_numpy()}), 26, 65))))
_ydup = pd.Series(_yp.to_numpy(), index=["a", "a"] + [f"t{j}" for j in range(2, _n)])
_y5 = pd.Series(_yp.to_numpy(), index=pd.RangeIndex(5, 5 + _n))
check("v2.12.41 level_change refuses, with its own message: a date that is not in the index (a range that starts at 5 is "
      "an index of labels), a label of text that matches two rows, the same date twice, and a position when the index has labels",
      _raises41("start = '2030-01' is not a date of y (labels of the index of y, from", _yp, "2030-01", "2024-06")
      and _raises41("end = 99 is not a date of y (positions 0 to n - 1, because y has no index of its own)", _yp.to_numpy(), 3, 99)
      and _raises41("start = 'a' matches 2 rows of y", _ydup, "a", "t40")
      and _raises41("end = 99 is not a date of y (labels of the index of y, from 5 to 76)", _y5, 31, 99)
      and close(_lc(_y5, 31, 70)["estimate"], _lc(_yp, "2021-03", "2024-06")["estimate"], 1e-12)
      and _raises41("start and end are the same date", _yp, "2024-06", "2024-06")
      and _raises41("is not a date of y", _ystr, 26, 65))
# --- neighbouring rows are neighbouring dates: what the function makes of the index (reviews r1 to r3). It says nothing
#     only when it has checked that the rows are equally spaced; it refuses what is certain; the rest gets a NOTICE.
def _try41(f):
    """The value of f(), or False when it raises: under a wrong function a check fails and the file goes on."""
    try:
        return f()
    except Exception:  # noqa: BLE001
        return False


def _v41(index):
    """What the function makes of an index: None (checked, regular), the tuple behind its NOTICE, or the text of its refusal."""
    try:
        return ss._lc_spacing(index if isinstance(index, pd.Index) else pd.Index(index))
    except ValueError as err:
        return str(err)
    except Exception as err:  # noqa: BLE001
        return f"another error: {type(err).__name__}: {err}"


def _recipe41(y, *a):
    """Runs the line that the refusal of missing periods writes, as it is written (from "y.reindex(" on), and the function
    on its result: the repaired series and the result; None when there is no such line or something raises."""
    try:
        _lc_raw(y, *a)
    except ValueError as err:
        msg = str(err)
        if "has periods missing" in msg and "y.reindex(" in msg:
            try:
                fixed = eval(msg[msg.index("y.reindex("):], {"pd": pd, "y": y})   # noqa: S307  (the function's own text)
                return fixed, _lc_raw(fixed, *a)
            except Exception:  # noqa: BLE001
                return None
    return None


def _holed41(y, out):
    """y with the rows `out` made missing values (the series that the reindex has to give back)."""
    z = y.copy()
    z.iloc[list(out)] = np.nan
    return z


_ix41 = lambda r: [w for w in r["warnings"] if w["message"].startswith(("the dates of y are not", "the index of y"))]   # noqa: E731
_absent41 = ("in simulated monthly series with a block of dates absent from y and start or end next to the block, the 95% "
             "interval held the true change in 36% to 86% of them")
_hole = _yp.drop(_yp.index[30:40])
_one = _yp.drop(_yp.index[40])
_q41 = pd.Series(_yp.to_numpy()[:40], index=pd.period_range("2010Q1", periods=40, freq="Q"))
_2m41 = pd.Series(_yp.to_numpy()[:40], index=pd.period_range("2015-01", periods=40, freq="2M"))
_3m41 = pd.Series(_yp.to_numpy()[:40], index=pd.period_range("2010-01", periods=120, freq="M")[::3])
_rec41 = {nm: (_recipe41(y_.drop(y_.index[10:15]), y_.index[7], y_.index[35]),
               _try41(lambda y_=y_: _lc(_holed41(y_, range(10, 15)), y_.index[7], y_.index[35])))
          for nm, y_ in (("Q", _q41), ("2M", _2m41), ("3M", _3m41))}
_mo41 = pd.Series(np.resize(_yp.to_numpy(), 90), index=pd.period_range("2012-01", periods=90, freq="M"))
_at41 = np.cumsum(np.r_[0, np.tile([2, 3], 17)])                       # months 0, 2, 5, 7, 10, ...: steps of two and of three
_rec41["steps of 2 and 3"] = (_recipe41(_mo41.iloc[_at41], _mo41.index[7], _mo41.index[60]),
                              _try41(lambda: _lc(_holed41(_mo41.iloc[:86], sorted(set(range(86)) - set(_at41))), _mo41.index[7], _mo41.index[60])))
_recm41 = _recipe41(_hole, "2019-06", "2024-06")
_reco41 = _recipe41(pd.Series(_hole.to_numpy(), index=pd.Index(list(_hole.index), dtype=object)), _yp.index[5], _yp.index[65])
_bdp41 = pd.bdate_range("2024-01-01", periods=_n).to_period("D")
_alld41 = pd.period_range("2024-01-01", periods=200, freq="D")
_mon41 = _alld41[_alld41.dayofweek == 0]                               # one row a week, held as the period of its Monday
_pb41 = pd.Index(list(pd.period_range("2024-01-01", periods=_n, freq="B")), dtype=object)      # pandas warns that B is deprecated
_fri41 = pd.PeriodIndex([p_ for p_ in pd.period_range("2019-01-01", periods=_n * 31, freq="D")
                         if p_.dayofweek == 4 and p_.day <= 7][:_n], freq="D")                  # the first Friday of each month
_wkp41 = pd.period_range("2024-01-01", periods=_n, freq="W")
check("v2.12.41 level_change refuses periods with ten missing, and with one, and the reindex that the message writes, run "
      "as written, gives back the series with its missing values (monthly, also as objects; quarterly; a frequency of two "
      "months; months kept one in three, where the line ends in [::3]; months two and three apart, where it does not): "
      "the rows, the distance and the estimate of that series; weekly periods with one out are refused too; with periods "
      "that are not on the grid of their frequency the message gives no line to run",
      _raises41("the index of y, from 2019-01 to 2024-12, has periods missing (62 rows). The function takes neighbouring rows "
                "as neighbouring dates: put each missing period back as a row with NaN, "
                "y.reindex(pd.period_range(y.index[0], y.index[-1], freq='M'))", _hole, "2019-06", "2024-06")
      and _raises41("has periods missing (71 rows)", _one, "2019-06", "2024-06")
      and _try41(lambda: len(_recm41[0]) == 72 and _recm41[1]["used"]["distance"] == 60 and _recm41[1]["used"]["n_missing"] == 12
                 and close(_recm41[1]["estimate"], _lc(_holed41(_yp, range(30, 40)), "2019-06", "2024-06")["estimate"], 1e-12))
      and _try41(lambda: len(_reco41[0]) == 72 and close(_reco41[1]["estimate"], _recm41[1]["estimate"], 1e-12))
      and all(_try41(lambda v_=v_, nm=nm: len(v_[0][0]) == (86 if nm == "steps of 2 and 3" else 40)
                     and v_[0][1]["used"]["distance"] == (53 if nm == "steps of 2 and 3" else 28)
                     and v_[0][1]["used"]["n_missing"] == v_[1]["used"]["n_missing"] and close(v_[0][1]["estimate"], v_[1]["estimate"], 1e-12))
              for nm, v_ in _rec41.items())
      and _raises41("freq='Q-DEC'))", _q41.drop(_q41.index[10:15]), _q41.index[7], _q41.index[35])
      and _raises41("freq='2M'))", _2m41.drop(_2m41.index[10:15]), _2m41.index[7], _2m41.index[35])
      and _raises41("freq='M')[::3])", _3m41.drop(_3m41.index[10:15]), _3m41.index[7], _3m41.index[35])
      and "has periods missing (71 rows)" in str(_v41(_wkp41.delete(20)))
      and _try41(lambda: "put each missing period back as a row with NaN, reindex y to every period of its calendar" in _v41(
          pd.PeriodIndex([f"2015-{m_:02d}" for m_ in (1, 2, 3, 4, 6, 7, 8, 9)], freq="2M")) and "y.reindex(" not in _v41(
          pd.PeriodIndex([f"2015-{m_:02d}" for m_ in (1, 2, 3, 4, 6, 7, 8, 9)], freq="2M"))),
      (_recm41 and _recm41[1]["used"], {k_: v_[0] and (len(v_[0][0]), v_[0][1]["used"]["distance"]) for k_, v_ in _rec41.items()}))
check("v2.12.41 level_change: periods with a constant step are regular (one, three months, two months as a frequency, "
      "quarters, a Monday a week, business-day periods as objects); periods of a day or finer are judged as dates: daily "
      "periods on consecutive business days and on the first Friday of each month say nothing, and with rows out they get "
      "the NOTICE of dates and no refusal (business days with one out, 1 to 4 days apart; every day and Monday to Saturday "
      "with one out, 1 to 2; Mondays with three weeks out, 7 to 28; the first Fridays with ten months out; hours of the "
      "working day)",
      all(_v41(ix_) is None for ix_ in (_yp.index, _3m41.index, _2m41.index, _q41.index, _bdp41, _mon41, _pb41, _fri41))
      and _v41(_bdp41.delete(20)) == ("dates", 1.0, 4.0) and _v41(_pb41.delete(20)) == ("dates", 1.0, 4.0)
      and _v41(pd.period_range("2024-01-01", periods=_n, freq="D").delete(20)) == ("dates", 1.0, 2.0)
      and _v41(_alld41[_alld41.dayofweek < 6][:_n].delete(20)) == ("dates", 1.0, 2.0)
      and _v41(_mon41.delete([5, 6, 7])) == ("dates", 7.0, 28.0)
      and _try41(lambda: _v41(_fri41[np.r_[0:30, 40:_n]])[0] == "dates" and _v41(_fri41[np.r_[0:30, 40:_n]])[2] > 300)
      and _try41(lambda: _v41(pd.PeriodIndex([t_ for t_ in pd.date_range("2024-01-01", periods=400, freq="h")
                                              if 9 <= t_.hour < 17 and t_.dayofweek < 5][:_n], freq="h"))[0] == "dates"),
      (_v41(_3m41.index), _v41(_bdp41), _v41(_bdp41.delete(20))))
_yd41 = pd.DatetimeIndex(list(_yd.index))                             # as read from a file: no frequency attached
_ord41 = ("the dates of the index of y are not in the order of time. If the rows of y are in that order, the dates were read wrong (a "
          "day-first date read month-first does this): make the index again, stating the format of the dates. If they are not, sort y "
          "by date (y.sort_index()) and the rows of exog with it. The function takes neighbouring rows as neighbouring dates")
_twice41 = (" of the index of y comes more than once, and each date needs one row. If the rows of y are different dates, the dates "
            "were read wrong (a day-first date read month-first does this): make the index again, stating the format of the dates. If "
            "the index is local time and an hour comes twice because the clocks went back, give the index its time zone "
            "(pd.DatetimeIndex(index).tz_localize(zone, ambiguous='infer')) and keep both hours: with one of them dropped the rows look equally spaced "
            "and the function cannot see the gap. Otherwise keep one row for each date.")
_clock41 = ("If the index is local time and an hour comes twice because the clocks went back, give the index its time zone "
            "(pd.DatetimeIndex(index).tz_localize(zone, ambiguous='infer')) and keep both hours: with one of them dropped the rows look equally spaced "
            "and the function cannot see the gap. ")
_twicep41 = _twice41.replace(_clock41, "")                             # periods of a day or coarser, and dates that have a zone: no clock
_twiceh41 = _twice41.replace("pd.DatetimeIndex(index)", "pd.PeriodIndex(index).to_timestamp()")   # periods of an hour or finer


def _line41(index, zone="America/New_York"):
    """The index that the line of the refusal of repeated dates gives, run as it is written (the text between "time zone (" and
    ") and keep both hours"); False when the refusal has no such line, or when the line raises."""
    msg = str(_v41(index))
    if "give the index its time zone (" not in msg:
        return False
    try:
        return eval(msg[msg.index("time zone (") + 11:msg.index(") and keep both hours")], {"pd": pd, "index": index, "zone": zone})   # noqa: S307
    except Exception:  # noqa: BLE001
        return False


_min41 = pd.date_range("2024-11-03 04:30", periods=240, freq="1min", tz="UTC").tz_convert("America/New_York")    # 00:30 to 04:29 there
_minw41 = _min41.tz_localize(None)                                     # the local clock: the hour from 01:00 to 01:59 comes twice
_2nd41 = np.asarray(_minw41.duplicated(keep="first"))                  # its second pass: 60 rows
_hl41 = pd.date_range("2024-03-01", periods=48, freq="h").to_period("h")   # hours held as periods
_q15h41 = pd.period_range("2024-03-01", periods=48, freq="15min")             # a multiple of a frequency finer than the hour
_lost41 = "the index of y has 1 label missing (NaN or NaT), and every row needs its date"
check("v2.12.41 level_change refuses, each alone and with its own message: periods and dates in decreasing order (the rows "
      "are out of the order of time, or the dates were read wrong: it does not say to sort as if there were one cause), a "
      "period and a date that come twice (dates read wrong first, then the hour that comes twice when the clocks go back; it "
      "does not say to drop rows first, and it counts dates, not rows: one date three times is 1, three months twelve times "
      "each are 3), the 60 minutes of that hour on a local clock with no zone, which the line of the message, run as written, "
      "turns into an index that is regular, whether the index is of dates, of date objects or of periods of a minute or an "
      "hour (each kind gets a line that runs on it); periods of a day or coarser and dates that have a zone get the message "
      "without the sentence on the clock; and a label that is missing (NaT among dates, among periods and among date "
      "objects, NaN among numbers; two of them are counted)",
      _raises41(_ord41, _yp.iloc[::-1], "2019-06", "2024-06")
      and _ord41 in str(_v41(_yd41[::-1])) and _ord41 in str(_v41(pd.Index([t_.date() for t_ in _yd41[::-1]], dtype=object)))
      and all(("level_change: 1 date" + _twice41) in str(_v41(ix_)) for ix_ in (
          pd.DatetimeIndex([_yd41[0]] + list(_yd41[:-1])), pd.DatetimeIndex(list(_yd41[:-1]) + [_yd41[0]])))
      and _clock41 in _twice41 and "tz_localize" not in _twicep41 and "clocks" not in _twicep41 and _twiceh41 != _twice41
      and all(("level_change: 1 date" + _twicep41) in str(_v41(ix_)) and "tz_localize" not in str(_v41(ix_)) and _line41(ix_) is False
              for ix_ in (pd.PeriodIndex([_yp.index[0]] + list(_yp.index[:-1]), freq="M"),
                          pd.PeriodIndex([_alld41[0]] + list(_alld41[:71]), freq="D"),
                          pd.DatetimeIndex([_yd41[0]] + list(_yd41[:-1])).tz_localize("UTC"),
                          pd.DatetimeIndex([_min41[0]] + list(_min41[:-1]))))
      and all(_try41(lambda tw_=tw_, ix_=ix_: ("level_change: 60 dates" + tw_.replace("comes more", "come more")) in str(_v41(ix_))
                     and len(_line41(ix_)) == 240 and _v41(_line41(ix_)) is None)
              for tw_, ix_ in ((_twice41, _minw41), (_twice41, pd.Index(list(_minw41), dtype=object)),
                               (_twice41, pd.Index([t_.to_pydatetime() for t_ in _minw41], dtype=object)),
                               (_twiceh41, _minw41.to_period("min")), (_twiceh41, pd.Index(list(_minw41.to_period("min")), dtype=object))))
      and ("level_change: 1 date" + _twiceh41) in str(_v41(pd.PeriodIndex([_hl41[0]] + list(_hl41[:47]), freq="h")))
      and ("level_change: 1 date" + _twiceh41) in str(_v41(pd.PeriodIndex([_q15h41[0]] + list(_q15h41[:47]), freq="15min")))
      and ("level_change: 1 date" + _twice41) in str(_v41(pd.Index([_yd41[0].date()] + [t_.date() for t_ in _yd41[:-1]], dtype=object)))
      and _raises41("level_change: 1 date" + _twice41, pd.Series(_yp.to_numpy(), index=list(_yd41[:-1]) + [_yd41[0]]), _yd41[5], _yd41[9])
      and ("level_change: 60 dates" + _twice41.replace("comes more", "come more")) in str(_v41(_minw41))
      and int(_2nd41.sum()) == 60 and _v41(_min41) is None
      and ("level_change: 1 date" + _twice41) in str(_v41(pd.DatetimeIndex([_yd41[0], _yd41[0], _yd41[0]] + list(_yd41[1:]))))
      and ("level_change: 3 dates" + _twicep41.replace("comes more", "come more")) in str(_v41(pd.PeriodIndex(
          [str(p_) for p_ in _yp.index[:3]] * 12, freq="M").sort_values()))
      and _try41(lambda: _line41(_minw41).equals(_min41))
      and _raises41(_lost41, pd.Series(_yp.to_numpy(), index=pd.DatetimeIndex([pd.NaT] + list(_yd41[1:]))), _yd41[5], _yd41[9])
      and _lost41 in str(_v41(pd.PeriodIndex(["NaT"] + [str(p_) for p_ in _yp.index[1:]], freq="M")))
      and _lost41 in str(_v41(pd.Index([None] + [t_.date() for t_ in _yd41[1:]], dtype=object)))
      and _lost41 in str(_v41(pd.Index([np.nan] + list(np.arange(1.0, _n)))))
      and "the index of y has 2 labels missing (NaN or NaT)" in str(_v41(pd.DatetimeIndex([pd.NaT, pd.NaT] + list(_yd41[2:])))),
      (_v41(_yd41[::-1]), _v41(pd.DatetimeIndex([pd.NaT] + list(_yd41[1:])))))
_s41 = pd.DatetimeIndex(list(pd.date_range("2019-03-31", periods=_n, freq="ME")))     # month ends; the first step is not the shortest
_k41 = np.r_[0:30, 40:_n]
_bd = pd.DatetimeIndex(list(pd.bdate_range("2024-01-01", periods=_n)))
_hr41 = pd.DatetimeIndex(list(pd.date_range("2024-01-01", periods=_n, freq="h")))
_nh = _lc(pd.Series(_yp.to_numpy()[_k41], index=_s41[_k41]), _s41[5], _s41[65])
_wk41 = pd.DatetimeIndex([d_ for d_ in pd.date_range("2024-01-05", periods=120, freq="D") if d_.dayofweek in (4, 5, 1, 2, 3)][:_n])
_hrh41 = _lc(pd.Series(_yp.to_numpy()[np.r_[0:30, 46:_n]], index=_hr41[np.r_[0:30, 46:_n]]), _hr41[5], _hr41[65])
_12h41 = pd.DatetimeIndex([pd.Timestamp("2024-03-01") + pd.Timedelta(hours=12 * i_) for i_ in range(_n)]).tz_localize("America/New_York")
_nyd41 = pd.date_range("2024-03-01", periods=_n, freq="D", tz="America/New_York")             # local midnight; 10 March has 23 hours
check("v2.12.41 level_change with dates that are not equally spaced gives a NOTICE and no refusal: month ends with ten "
      "months out (28 to 334 days apart; the same as date objects, as stamp objects and in seconds), with one month out, "
      "four dates with one gap, business days with a day out, hours with sixteen out (0.04167 to 0.7083 of a day), two rows "
      "on each business day, and Friday, Saturday, Tuesday to Thursday; one row an hour at whatever minute; a Sunday or the "
      "Monday after, each week; with a time zone, minutes with the second pass of the hour that comes twice out (regular on "
      "the local clock: 1 to 61 minutes apart in real time), noon and midnight by the local clock across a change of clock (11 "
      "and 12 hours), and days with one out next to that change (1 to 1.958 days); the NOTICE gives the two distances with "
      "four digits, the rows between start and end, and what to do in each case, starting with the dates themselves, with "
      "the share measured",
      len(_ix41(_nh)) == 1 and _ix41(_nh)[0]["level"] == "notice" and _nh["used"]["distance"] == 50
      and _ix41(_nh)[0]["message"] == ("the dates of y are not equally spaced: neighbouring rows are from 28 to 334 days apart. "
                                       "The function takes neighbouring rows as neighbouring dates (start and end are 50 rows apart)")
      and _ix41(_nh)[0]["action"] == ("look at the two distances first: if they are not those of the data (a monthly series has rows 28 "
                                      "to 31 days apart), the dates were read wrong and the index has to be made again. If dates "
                                      "are missing from y, put each one back as a row with NaN (reindex y to every date of "
                                      f"its calendar) and run again: {_absent41}. If the calendar itself is irregular (trading "
                                      "days, the weeks of a 4-4-5 calendar), say that the distance is counted in rows")
      and _try41(lambda: _ix41(_hrh41)[0]["message"].startswith("the dates of y are not equally spaced: neighbouring rows are from "
                                                                "0.04167 to 0.7083 days apart. The function"))
      and _try41(lambda: _v41(pd.DatetimeIndex([pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i_, minutes=(i_ * 7) % 50)
                                                for i_ in range(_n)]))[0] == "dates")
      and _v41(pd.DatetimeIndex([pd.Timestamp("2024-01-07") + pd.Timedelta(days=7 * i_ + (1 if i_ % 4 == 2 else 0)) for i_ in range(_n)])) == ("dates", 6.0, 8.0)
      and _try41(lambda: _v41(_min41[~_2nd41])[0] == "dates" and close(_v41(_min41[~_2nd41])[1:], (1 / 1440, 61 / 1440), 1e-12))
      and _try41(lambda: _v41(_12h41)[0] == "dates" and close(_v41(_12h41)[1:], (11 / 24, 12 / 24), 1e-12))
      and _try41(lambda: _v41(_nyd41.delete(9))[0] == "dates" and close(_v41(_nyd41.delete(9))[1:], (1.0, 47 / 24), 1e-12))
      and all(_v41(ix_) == ("dates", 28.0, 334.0) for ix_ in (
          pd.Index([t_.date() for t_ in _s41[_k41]], dtype=object), pd.Index(list(_s41[_k41]), dtype=object), _s41[_k41].as_unit("s")))
      and _try41(lambda: _v41(_s41.delete(40))[0] == "dates" and _v41(_s41[[0, 1, 2, 7]]) == ("dates", 30.0, 153.0))
      and _v41(_bd.delete(20)) == ("dates", 1.0, 4.0)
      and _try41(lambda: _v41(_hr41[np.r_[0:30, 46:_n]])[0] == "dates" and close(_v41(_hr41[np.r_[0:30, 46:_n]])[1:], (1 / 24, 17 / 24), 1e-12))
      and _try41(lambda: _v41(pd.DatetimeIndex([d_ + pd.Timedelta(hours=h_) for d_ in _bd[:36] for h_ in (10, 15)]))[0] == "dates")
      and _v41(_wk41) == ("dates", 1.0, 3.0), (_ix41(_nh), _v41(_s41[[0, 1, 2, 7]]), _v41(_wk41)))
_d15 = pd.DatetimeIndex([t_.replace(day=15) for t_ in _yd41])
_reg41 = {
    "a step of 100 milliseconds": pd.date_range("2024-01-01", periods=_n, freq="100ms"),
    "a step of 36 hours": pd.date_range("2024-01-01", periods=_n, freq="36h"),
    "midnight in New York stored in UTC, across a change of clock (one row a day)":
        pd.date_range("2024-03-01", periods=_n, freq="D", tz="America/New_York").tz_convert("UTC").tz_localize(None),
    "one row a week, a Friday or the Thursday before":
        pd.DatetimeIndex([pd.Timestamp("2024-01-05") + pd.Timedelta(days=7 * i_ - (1 if i_ % 9 == 4 else 0)) for i_ in range(_n)]),
    "month ends": _yd41, "the 15th of each month": _d15,
    "every third month, on the 10th": pd.DatetimeIndex([pd.Timestamp(2010 + (3 * i_) // 12, (3 * i_) % 12 + 1, 10) for i_ in range(40)]),
    "one row a quarter, in whichever month": pd.DatetimeIndex([pd.Timestamp(2010 + i_ // 4, 3 * (i_ % 4) + 1 + (i_ * 2) % 3, 10) for i_ in range(40)]),
    "one row a year, in whichever month": pd.DatetimeIndex([pd.Timestamp(1990 + i_, 1 + (i_ * 5) % 12, 10) for i_ in range(30)]),
    "business days": _bd,
    "days in London, with its zone (local midnight; not one a day in UTC)": pd.date_range("2024-03-01", periods=_n, freq="D", tz="Europe/London"),
    "hours in New York, with its zone, across the hour that comes twice": pd.date_range("2024-11-02", periods=_n, freq="h", tz="America/New_York"),
    "business days in Tokyo, with its zone (Monday there is Sunday in UTC)": pd.DatetimeIndex(list(pd.bdate_range("2024-03-01", periods=_n, tz="Asia/Tokyo"))),
    "date objects": pd.Index([t_.date() for t_ in _yd41], dtype=object),
    "numbers from a range": pd.RangeIndex(5, 5 + _n), "whole numbers five apart": pd.Index(np.arange(0, 5 * _n, 5)),
    "tenths": pd.Index(0.1 * np.arange(_n)), "tenths from a billion (equal up to the rounding of the labels)": pd.Index(1e9 + 0.1 * np.arange(_n)),
    "durations a day apart": pd.to_timedelta(np.arange(_n), unit="D"),
    "every second month, on the 15th (not one row in each quarter)": pd.DatetimeIndex([pd.Timestamp(2010 + (2 * i_) // 12, (2 * i_) % 12 + 1, 15) for i_ in range(40)]),
    "a Saturday or the Sunday after, each week (the week ends on Sunday)":
        pd.DatetimeIndex([pd.Timestamp("2024-01-06") + pd.Timedelta(days=7 * i_ + (1 if i_ % 4 == 2 else 0)) for i_ in range(_n)]),
    "dates as numpy objects": pd.Index([np.datetime64(t_) for t_ in _yd41], dtype=object),
    "whole numbers from 2 to the 53 (exact: as decimals they would not increase)": pd.Index(2 ** 53 + np.arange(_n)),
    "nanoseconds since 1970, 100 apart": pd.Index(1_700_000_000_000_000_000 + 100 * np.arange(_n)),
    "tenths held in 32 bits (equal up to the rounding of that type)": pd.Index((0.1 * np.arange(_n)).astype("float32")),
    "tenths in the nullable 32-bit type": pd.Index((0.1 * np.arange(_n)).astype("float32"), dtype="Float32"),
    "whole numbers from 2 to the 49 held as decimals (compared as whole numbers)": pd.Index(2.0 ** 49 + np.arange(_n))}
_regv41 = {nm: _v41(ix_) for nm, ix_ in _reg41.items()}
with warnings.catch_warnings(record=True) as _seen41:
    warnings.simplefilter("always")
    _v41(_pb41), _v41(_pb41.delete(20)), _v41(_bdp41.delete(20))
_quiet41 = len(_seen41)
warnings.filterwarnings("ignore")
_ny41 = _reg41["midnight in New York stored in UTC, across a change of clock (one row a day)"]
check("v2.12.41 level_change says nothing about the index when it has checked that the rows are equally spaced: a constant "
      "step in the dates' own resolution (100 ms, 36 hours); one row in each day (midnight in New York stored in UTC across "
      "a change of clock: steps of 23 and 24 hours), week, month, quarter or year; every third month; business days; with a "
      "time zone, in its local time (days in London, business days in Tokyo) or in UTC (hours in New York across the "
      "hour that comes twice); one row every second month; whole numbers or durations with a constant step, compared "
      "exactly, also when they are held as decimals, and other decimals up to the rounding of their type (27 indexes); no "
      "warning of pandas reaches the caller (business-day periods, which pandas calls deprecated)",
      all(v_ is None for v_ in _regv41.values()) and len(_regv41) == 27 and _quiet41 == 0
      and _try41(lambda: sorted({int(x_) for x_ in np.diff(_ny41.to_numpy()) / np.timedelta64(1, "h")}) == [23, 24])
      and all(_ix41(r_) == [] for r_ in (
          _lc(pd.Series(_yp.to_numpy(), index=_yd41), _yd41[5], _yd41[65]), _lc(pd.Series(_yp.to_numpy(), index=_d15), _d15[5], _d15[65]),
          _lc(pd.Series(_yp.to_numpy(), index=_ny41), _ny41[5], _ny41[65]), _lc(_yp.to_numpy(), 5, 65), _lc(_yp, "2019-06", "2024-06")))
      and _lc(pd.Series(_yp.to_numpy(), index=_bd), _bd[5], _bd[65])["used"]["distance"] == 60,
      {nm: v_ for nm, v_ in _regv41.items() if v_ is not None})
_ym41 = [t_.year * 100 + t_.month for t_ in _yd41]
_numr41 = _lc(pd.Series(_yp.to_numpy()).drop(index=range(30, 40)), 3, 70)
_num41 = _ix41(_numr41)
check("v2.12.41 level_change with increasing numbers of unequal steps gives a NOTICE: a numbered series with ten rows out "
      "(steps from 1 to 11, 57 rows between the two dates) or with one out, months as 202412, halves with rows out, durations "
      "(in days), steps that differ by a millionth, whole numbers from 2 to the 50 and decimals from 2 to the 42 with one "
      "out, tenths in 32 bits with one out; it prints the steps with six digits; it says what to do if they count dates and "
      "that it cannot tell if they are labels, with the share measured and a line for codes such as 202412 that, run as "
      "written, gives an index the function checks; decimals whose steps are within their rounding are not checked, and it says so",
      len(_num41) == 1 and _num41[0]["level"] == "notice"
      and _num41[0]["message"] == ("the index of y is made of increasing numbers that are not equally spaced (steps from 1 to 11). "
                                   "The function takes neighbouring rows as neighbouring dates (start and end are 57 rows apart)")
      and _num41[0]["action"] == ("if those numbers count dates, or rows were dropped from y, put each missing date back as a row "
                                  f"with NaN and run again: {_absent41}. If they are only labels (a code such as 202412, the row "
                                  "numbers of a filtered table), the function cannot tell whether a date is missing: check that y "
                                  "has one row for each date, or give y an index of dates or periods made with the format stated "
                                  "(for 202412, pd.to_datetime(labels.astype(str), format='%Y%m')), which it checks")
      and _try41(lambda: _v41(eval("pd.to_datetime(labels.astype(str), format='%Y%m')", {"pd": pd, "labels": pd.Index(_ym41)})) is None
                 and _v41(eval("pd.to_datetime(labels.astype(str), format='%Y%m')", {"pd": pd, "labels": pd.Index(_ym41).delete(40)}))[0] == "dates")
      and _v41(pd.Index(np.delete(2 ** 50 + np.arange(_n), 40))) == ("numbers", 1.0, 2.0, "")
      and _v41(pd.Index(0.5 * np.r_[0, 5:_n])) == ("numbers", 0.5, 2.5, "")
      and _v41(pd.Index(np.delete(2.0 ** 42 + np.arange(_n), 40))) == ("numbers", 1.0, 2.0, "")
      and _v41(pd.Index(np.delete(2.0 ** 49 + np.arange(_n), 40))) == ("numbers", 1.0, 2.0, "")
      and _try41(lambda: _v41(pd.Index(np.delete(1e6 + 2e-9 * np.arange(_n), 40)))[0] == "numbers")
      and _v41(pd.to_timedelta(np.arange(_n)[_k41], unit="D").as_unit("s")) == ("numbers", 1.0, 11.0, " days")
      and _try41(lambda: _v41(pd.Index(np.delete((0.1 * np.arange(_n)).astype("float32"), 40)))[0] == "numbers")
      and _v41(pd.Index(1.7e9 + 1e-6 * np.arange(_n))) == ("unread", "numbers whose steps are within the rounding of the labels")
      and _try41(lambda: "(steps from 3600.25 to 7200.5). The function" in _ix41(_lc(pd.Series(
          np.delete(_yp.to_numpy(), 40), index=np.delete(3600.25 * np.arange(_n), 40)), 3600.25 * 5, 3600.25 * 65))[0]["message"])
      and _v41(pd.Index(np.delete(np.arange(_n), 40))) == ("numbers", 1.0, 2.0, "") and _v41(pd.Index(np.r_[0, 5:_n])) == ("numbers", 1.0, 5.0, "")
      and _v41(pd.Index(_ym41)) == ("numbers", 1.0, 89.0, "") and _v41(pd.Index(0.5 * np.arange(_n)[_k41])) == ("numbers", 0.5, 5.5, "")
      and _v41(pd.to_timedelta(np.arange(_n)[_k41], unit="D")) == ("numbers", 1.0, 11.0, " days")
      and _try41(lambda: "(steps from 1 to 11 days)" in _ix41(_lc(pd.Series(_yp.to_numpy()[_k41], index=pd.to_timedelta(
          np.arange(_n)[_k41], unit="D")), pd.Timedelta(days=5), pd.Timedelta(days=65)))[0]["message"])
      and _try41(lambda: _v41(pd.Index(np.cumsum(1 + 1e-6 * (-1.0) ** np.arange(_n))))[0] == "numbers")
      and len(_ix41(_lc(pd.Series(_yp.to_numpy(), index=_ym41), 201906, 202406))) == 1, (_num41, _v41(pd.Index(_ym41))))
_iso = [str(t_)[:7] for t_ in _s41]
_dm41 = [t_.replace(day=1).strftime("%d/%m/%Y") for t_ in _s41]        # the first of each month, day first: "01/03/2019", "01/04/2019", ...
_txt41 = _lc(pd.Series(_yp.to_numpy()[_k41], index=[_iso[k_] for k_ in _k41]), _iso[5], _iso[65])
_unr41 = {
    "text": [[t_.strftime("%d/%m/%Y") for t_ in _s41[_k41]], [t_.strftime("%m%y") for t_ in _s41], [str(1700 + (37 * i_) % 500) for i_ in range(_n)],
             list(_ystr.index), [str(t_)[:10] for t_ in _s41]],
    "a CategoricalIndex": [pd.CategoricalIndex(list(_s41[_k41]))], "a MultiIndex": [pd.MultiIndex.from_arrays([_s41.year, _s41.month])],
    "an IntervalIndex": [pd.interval_range(0, _n)],
    "labels of a kind that the function does not read": [pd.Index([_s41[0], "2019-04"] + list(_s41[2:]), dtype=object), pd.Index([True, False] * 36),
                                                         pd.Index([Fraction(i_, 3) for i_ in range(_n)], dtype=object)],
    "objects that are not dates of one kind": [pd.Index([pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-01-02"),
                                                         pd.Timestamp("2024-01-03", tz="UTC")], dtype=object)],
    "numbers that do not increase": [pd.Index(np.arange(_n)[::-1]), pd.Index(np.random.default_rng(4157).permutation(_n)),
                                     pd.Index([0, 1, 1] + list(range(2, _n - 1))), pd.Index(list(np.arange(_n - 1.0)) + [np.inf]),
                                     pd.Index([0.0, 0.5, 0.5] + list(0.5 * np.arange(2, _n - 1)))]}
check("v2.12.41 level_change does not read text as dates and says so: months as text with ten out get a NOTICE that the index "
      "was not read and not checked (50 rows between the two dates), with what to do and the share measured; the same "
      "verdict, and no refusal, for day/month/year, four digits (months and years; codes out of order), labels, a "
      "CategoricalIndex, a MultiIndex, intervals, mixed objects, fractions, numbers that decrease, are shuffled, repeat or "
      "are infinite; once the text is made periods, the ten months out are refused; the NOTICE says that pandas reads "
      "01/02/2015 as 2 January without a format (it does, here), and its line with the format, run as written on the first "
      "of each month, gives dates that the function checks (28 to 334 days apart with ten months out)",
      len(_ix41(_txt41)) == 1 and _ix41(_txt41)[0]["level"] == "notice" and _txt41["used"]["distance"] == 50
      and _ix41(_txt41)[0]["message"] == ("the index of y (text) is not one that the function reads as dates, so it did not check "
                                          "whether a date is missing: it took the rows in the order given, one date after the "
                                          "other (start and end are 50 rows apart)")
      and _ix41(_txt41)[0]["action"] == ("if y has one row for each date, in order, there is nothing to do. To have it checked, give "
                                         "y an index of dates or periods. When they are made from text, state the format "
                                         "(pd.to_datetime(labels, format='%d/%m/%Y')) and look at the dates that come out: without a "
                                         "format pandas reads 01/02/2015 as 2 January and says nothing. Why it matters: "
                                         f"{_absent41}")
      and _try41(lambda: [(t_.month, t_.day) for t_ in pd.to_datetime(["01/02/2015", "01/03/2015", "01/04/2015"])] == [(1, 2), (1, 3), (1, 4)])
      and _try41(lambda: _v41(eval("pd.to_datetime(labels, format='%d/%m/%Y')", {"pd": pd, "labels": pd.Index(_dm41)})) is None
                 and _v41(eval("pd.to_datetime(labels, format='%d/%m/%Y')", {"pd": pd, "labels": pd.Index(_dm41)[_k41]})) == ("dates", 28.0, 334.0))
      and all(_v41(ix_) == ("unread", what_) for what_, many_ in _unr41.items() for ix_ in many_)
      and len(_ix41(_lc(_ystr, "t26", "t65"))) == 1
      and _try41(lambda: "(numbers that do not increase) is not one that the function reads as dates" in _ix41(_lc(pd.Series(
          _yp.to_numpy(), index=np.random.default_rng(4157).permutation(_n)), 5, 6))[0]["message"])
      and _raises41("has periods missing (62 rows)", pd.Series(_yp.to_numpy()[_k41], index=pd.PeriodIndex([_iso[k_] for k_ in _k41], freq="M")),
                    _iso[5], _iso[65]),
      (_ix41(_txt41), {w_: [_v41(ix_) for ix_ in m_] for w_, m_ in _unr41.items() if any(_v41(ix_) != ("unread", w_) for ix_ in m_)}))
_top41 = _show41(np.cumsum(np.random.default_rng(4156).normal(0, 1, 400)), 300, 399)
_lv41 = {(bool(x_), bool(s_)): _show41(_yp, "2021-03", "2024-06", exog=_xp if x_ else None, seasonal=12 if s_ else None)[1]
         for x_ in (0, 1) for s_ in (0, 1)}
_lvl41 = lambda t_: [ln_ for ln_ in t_.splitlines() if "with the " in ln_ and ("regressors at zero" in ln_ or "seasonal averaged" in ln_)]   # noqa: E731
check("v2.12.41 level_change: in a random walk of 400 dates with no measurement error the most likely ratio is printed as "
      "the upper end of the grid; the printed levels say where they are taken: nothing without regressors and seasonal, the "
      "regressors at zero with regressors, the seasonal averaged over its period with a seasonal, and both with both",
      "(1e+04, the upper end of the grid), which treats it as known" in _top41[1] and _top41[0]["fixed_ratio"]["q"] > 9999
      and _lvl41(_lv41[(False, False)]) == [] and "regressors at zero" not in _lv41[(False, False)] and "seasonal averaged" not in _lv41[(False, False)]
      and len(_lvl41(_lv41[(True, False)])) == 1 and "(with the regressors at zero)" in _lv41[(True, False)]
      and len(_lvl41(_lv41[(False, True)])) == 1 and "(with the seasonal averaged over its period)" in _lv41[(False, True)]
      and len(_lvl41(_lv41[(True, True)])) == 1 and "(with the regressors at zero and the seasonal averaged over its period)" in _lv41[(True, True)],
      {k_: _lvl41(v_) for k_, v_ in _lv41.items()})
_wp41 = np.tile([10.0, 12, 15, 11, 9, 0, 0], 12)                       # a weekly pattern with no error at all
_x41e = np.random.default_rng(4161).normal(size=84)
_ex41 = ("y at the observed dates up to rounding: what is left is below 2e-11 of the size of the terms that add up to y (the level, "
         "counted from the median of y, and the effect of each regressor or season), which cannot be told from the rounding of those terms, so there is no error to "
         "estimate and no interval to give. A value many orders of magnitude larger than the rest of the series has the same effect, "
         "and so have regressors whose effects are large and nearly cancel: the rounding of the large terms hides the rest")
_g41x = np.random.default_rng(4162)
_dr41 = {n_: np.round(np.cumsum(_g41x.normal(0.5, 1, n_)), 2) for n_ in (1000, 2000)}        # a price with a drift, two decimals
_t41e = np.arange(1000.0)
_c41a = _g41x.normal(size=250)
_c41b = _c41a + 1e-5 * _g41x.normal(size=250)
_rw41 = np.cumsum(_g41x.normal(0, 0.5, 84)) + _g41x.normal(0, 1, 84)
_pu41 = (np.arange(84) == 40).astype(float)


def _close41(j_):
    """A series that two regressors a hundred-thousandth apart reproduce, but only with coefficients of a million: what is
    left of it is 1e-11 to 5e-11 of its own size and 1e-16 of the size of the coefficients times the regressors."""
    r_ = np.random.default_rng(500 + j_)
    a_ = r_.normal(size=250)
    b_ = a_ + 1e-5 * r_.normal(size=250)
    return a_ + 1e6 * (b_ - a_), np.column_stack([a_, b_])


check("v2.12.41 level_change refuses a series that the fixed part of the model reproduces up to rounding, naming what "
      "reproduces it (a weekly pattern with seasonal=7; y = 2 + 3 x with x as regressor; both), also where the sum of squares "
      "of the engine was above any fixed limit: the series itself as regressor with 1000 and 2000 dates and a drift, the same "
      "in another unit, an exact trend on t with 1000 dates, two regressors that are "
      "almost the same (also when it takes coefficients of a million to do it), a series with dates that have no value; a "
      "value 1e13 times the rest has the same effect and the "
      "message says so; a constant that is not an "
      "exact binary number is called constant; with an error of a millionth or a billionth of the pattern there is an "
      "answer, with one of 1e-12 there is not; a random walk with no measurement error has an answer",
      _raises41("level_change: a constant level and the seasonal pattern reproduce " + _ex41, _wp41, 5, 60, seasonal=7)
      and _raises41("level_change: a constant level and the regressors reproduce " + _ex41, 2 + 3 * _x41e, 5, 60, exog=_x41e)
      and _raises41("level_change: a constant level, the seasonal pattern and the regressors reproduce " + _ex41, _wp41 + 3 * _x41e, 5, 60, seasonal=7, exog=_x41e)
      and all(_raises41("level_change: a constant level and the regressors reproduce " + _ex41, y_, len(y_) // 4, 3 * len(y_) // 4, exog=y_.copy())
              for y_ in _dr41.values())
      and _raises41("level_change: a constant level and the regressors reproduce " + _ex41, 5.1234 * _dr41[1000], 250, 750, exog=_dr41[1000])
      and _raises41("level_change: a constant level and the regressors reproduce " + _ex41, 0.37 * _t41e + 5.25, 250, 750, exog=_t41e)
      and _raises41("level_change: a constant level and the regressors reproduce " + _ex41, 1 + 2 * _c41a - 3 * _c41b, 60, 190,
                    exog=np.column_stack([_c41a, _c41b]))
      and _raises41("level_change: a constant level and the regressors reproduce " + _ex41,
                    np.where(np.isin(np.arange(84), [10, 30]), np.nan, 2 + 3 * _x41e), 5, 60, exog=_x41e)
      and all(_raises41("level_change: a constant level and the regressors reproduce " + _ex41, y_, 60, 190, exog=x_)
              for y_, x_ in map(_close41, range(6)))
      and _raises41("A value many orders of magnitude larger than the rest of the series has the same effect", _rw41 + 1e13 * _pu41,
                    5, 60, exog=_pu41)
      and _raises41("y is constant (or has fewer than two observed values)", np.full(84, 0.1), 5, 60)
      and all(_try41(lambda e_=e_: np.isfinite(_lc(_wp41 + e_ * np.std(_wp41) * _x41e, 5, 60, seasonal=7)["estimate"])) for e_ in (1e-6, 1e-9))
      and _raises41("reproduce " + _ex41, _wp41 + 1e-12 * np.std(_wp41) * _x41e, 5, 60, seasonal=7)
      and _try41(lambda: _lc(np.cumsum(_x41e), 5, 60)["excludes_zero"] in (True, False)))
_m0 = pd.Series((np.arange(_n) % 12 == 0).astype(float), index=_yp.index, name="january")
_g41r = np.random.default_rng(4159)               # 300 series of 48 to 120 dates and three signal-to-noise ratios
_any41 = [np.cumsum(_g41r.normal(0, np.sqrt(_g41r.choice([0.01, 0.1, 1.0])), _k)) + _g41r.normal(0, 1, _k)
          for _k in _g41r.integers(48, 121, 300)]
_pulse41 = _xp.assign(pulse=(np.arange(_n) == 5).astype(float))
_why41 = "these data do not identify the model: at the observed dates the "
_still42 = ("exog is constant at the dates where y has a value in column {} (a dummy of a date with no value is such a column): the level already holds the "
            "mean, and the data do not tell the coefficient; drop it").format
check("v2.12.41 level_change refuses a regressor that the seasonal pattern reproduces (the dummy of one month with "
      "seasonal=12) in each of 60 series of 72 dates, and the dummy of the last month in each of 300 series of 48 to 120 dates "
      "(the engine alone, or the rank without the column of ones, lets a few through), and accepts "
      "it without the seasonal; a pulse at a date with no observed value is refused too; each message names its case: "
      "the seasonal pattern only with a seasonal, and the month with no observed value only when a season has none",
      all(_raises41(_why41 + "seasonal pattern and the other regressors reproduce a regressor. Drop it or give more data",
                    _yp + _rng41.normal(0, 1, _n), "2021-03", "2024-06", seasonal=12, exog=_m0) for _ in range(60))
      and not _raises41("month with no observed value", _yp, "2021-03", "2024-06", seasonal=12, exog=_m0)
      and all(_raises41("these data do not identify the model", _v, 3, len(_v) - 2, seasonal=12,
                        exog=(np.arange(len(_v)) % 12 == 11).astype(float)) for _v in _any41)
      and _raises41(_still42("'pulse'"), _yp, "2021-03", "2024-06", exog=_pulse41)
      and not _raises41("season", _yp, "2021-03", "2024-06", exog=_pulse41)
      and _lc(_yp, "2021-03", "2024-06", exog=_m0)["used"]["exog"] == ["january"])
_nz41 = [np.random.default_rng(4170 + j_).normal(size=_n) for j_ in range(12)]
check("v2.12.41 level_change: where the refusal of a reproduced regressor stops: the dummy of one month plus noise of 3e-7 of "
      "its size is refused with seasonal=12, and with noise of 1e-4 it is a regressor of its own and is accepted (12 series each)",
      all(_raises41("these data do not identify the model", _yp, "2021-03", "2024-06", seasonal=12, exog=_m0.to_numpy() + 3e-7 * z_) for z_ in _nz41)
      and all(_try41(lambda z_=z_: np.isfinite(_lc(_yp, "2021-03", "2024-06", seasonal=12, exog=_m0.to_numpy() + 1e-4 * z_)["estimate"])) for z_ in _nz41))
_ynos = _yp.copy()
_ynos.iloc[np.arange(_n) % 12 == 3] = np.nan
_xcol = _xp.assign(twice=2 * _xp["promo"])
check("v2.12.41 level_change refuses, with its own message: a slope, a smooth trend and a latent AR (only the local "
      "level is covered), a period below 2 or not whole, an alpha outside (0, 1), a constant series, too few observed "
      "values, regressors that are collinear, constant, with a missing value or with another index, and a season with no "
      "observed value",
      _raises41("level_change covers the local level model only (v2.12.41)", _yp, "2021-03", "2024-06", trend="local linear trend")
      and _raises41("trend='smooth trend', ar=0 is not covered", _yp, "2021-03", "2024-06", trend="smooth trend")
      and _raises41("trend='local level', ar=1 is not covered", _yp, "2021-03", "2024-06", ar=1)
      and _raises41("72 observed values are too few for this model, which has 365 quantities with no prior (the first level, "
                    "the seasonal pattern, the regressors): it needs 368 observed values or more", _yp.fillna(200.0), "2021-03",
                    "2024-06", seasonal=365)
      and _raises41("seasonal must be an integer period >= 2, or None", _yp, "2021-03", "2024-06", seasonal=1)
      and _raises41("seasonal must be an integer period >= 2, or None", _yp, "2021-03", "2024-06", seasonal=2.5)
      and _raises41("alpha must be a number in (0, 1)", _yp, "2021-03", "2024-06", alpha=5)
      and _raises41("alpha must be a number in (0, 1)", _yp, "2021-03", "2024-06", alpha=0)
      and _raises41("y is constant", np.full(30, 7.0), 3, 20)
      and _raises41("3 observed values are too few for this model, which has 1 quantity with no prior", np.array([1.0, 2.5, np.nan, 2.0]), 0, 3)
      and not _raises41("", np.array([1.0, 2.5, 2.2, 2.0]), 0, 3)
      and _raises41("exog columns are collinear or nearly so", _yp, "2021-03", "2024-06", exog=_xcol)
      and _raises41(_still42("'one'"), _yp, "2021-03", "2024-06", exog=_xp.assign(one=1.0))
      and _raises41("exog has missing, non-numeric or infinite values", _yp, "2021-03", "2024-06", exog=_xp.where(_xp > -2))
      and _raises41("exog and y have different indexes", _yp, "2021-03", "2024-06", exog=_xp.iloc[::-1])
      and _raises41("exog must have the same number of rows as y", _yp, "2021-03", "2024-06", exog=_xp.iloc[:-1])
      and _raises41("exog has shape (71, 2): it needs one row per value of y (72 rows", _yp, "2021-03", "2024-06", exog=_xp.iloc[:-1].to_numpy())
      and _raises41("these data do not identify the model: a season has no observed value. Use a shorter period or give more data. "
                    "In simulated series of 40 dates with 15% of them missing and seasonal=12, 1% to 3% of the series had a month "
                    "with no observed value", _ynos, "2021-03", "2024-06", seasonal=12))


# --- after the review r6: with regressors or a seasonal the engine takes what the fixed part of the model leaves of y
_g41w = np.random.default_rng(15110203)                # the fourth series of the review r6 (its P1 with 20000 dates)
_xw41 = np.round(np.cumsum(_g41w.normal(0.5, 1, 20000)), 2)           # a price with a drift, two decimals
_ew41 = 1e-6 * _g41w.normal(size=20000)
_lw41 = _try41(lambda: (_lc(2 + 3 * _xw41 + _ew41, 5000, 15000, exog=_xw41), _lc(_ew41, 5000, 15000, exog=_xw41)))
_dw41 = (max(abs(_lw41[0][k_] - _lw41[1][k_]) for k_ in ("estimate", "se", "ci_low", "ci_high")) / _lw41[1]["se"]
         if _lw41 else float("nan"))
_ad41 = _try41(lambda: _lc(_yp + 7 * _xp["promo"] - 1e4 * _xp["price"], "2021-03", "2024-06", seasonal=12, exog=_xp))
check("v2.12.41 level_change gives the same change whatever multiple of a regressor is added to y (the engine takes what the "
      "fixed part of the model leaves of y): with 20000 dates, a regressor that is a price with a drift and y = 2 + 3 x plus "
      "an error of a millionth, the change, its SD and the interval are those of the error alone given the same regressor "
      "(1e-4 of the SD; the engine on y itself was 8.8 SD off and its interval excluded zero, review r6), the interval "
      "contains zero and the level with the regressor at zero is 2 above that of the error alone; with 72 dates, 7 times one "
      "regressor less 10000 times the other added to y leave the change, the interval and the two levels as they are",
      bool(_lw41) and _dw41 <= 1e-4 and not _lw41[0]["excludes_zero"] and not _lw41[1]["excludes_zero"]
      and all(abs(_lw41[0]["levels"][k_] - 2 - _lw41[1]["levels"][k_]) <= 1e-3 * _lw41[1]["se"] for k_ in ("start", "end"))
      and bool(_ad41) and all(close(_ad41[k_], _base[k_], 1e-7, 1e-9) for k_ in _keys41)
      and all(close(_ad41["levels"][k_], _base["levels"][k_], 1e-9) for k_ in ("start", "end")),
      (_dw41, _lw41 and (_lw41[0]["excludes_zero"], _lw41[0]["levels"], _lw41[1]["levels"])))
_g41b = np.random.default_rng(4163)
_xb41 = np.cumsum(_g41b.normal(0.3, 1, 300))
_Ab41 = np.column_stack([np.ones(300), _xb41])
_eb41 = _g41b.normal(size=300)
_eb41 = _eb41 - _Ab41 @ np.linalg.lstsq(_Ab41, _eb41, rcond=None)[0]         # no part of it on the constant or on x
_yb41 = 2 + 3 * _xb41
_sb41 = lambda m_: (m_ * 1e5 * np.finfo(float).eps * (1 + np.sqrt(2)) * np.linalg.norm(_yb41 - np.median(_yb41))      # noqa: E731
                    / np.linalg.norm(_eb41))
_rb41 = _try41(lambda: _lc(_eb41, 75, 225, exog=_xb41))
_ob41 = _try41(lambda: _lc(_yb41 + _sb41(1.01) * _eb41, 75, 225, exog=_xb41))
check("v2.12.41 level_change, where the refusal of a reproduced series stops, by a closed form: with one regressor and no "
      "date missing, what the fixed part leaves over the size of the terms is ||e|| / ((1 + sqrt 2) ||y - median of y||) "
      "when e has no part on the constant or on the regressor; at 0.99 times the limit of 1e5 machine epsilons the series is "
      "refused, at 1.01 times it is answered, and the answer is that of e alone times its size (1e-3 of the SD: at the limit "
      "the rounding of the terms is 1e-5 of e)",
      _raises41("level_change: a constant level and the regressors reproduce " + _ex41, _yb41 + _sb41(0.99) * _eb41, 75, 225, exog=_xb41)
      and bool(_rb41) and bool(_ob41)
      and all(abs(_ob41[k_] - _sb41(1.01) * _rb41[k_]) <= 1e-3 * _sb41(1.01) * _rb41["se"] for k_ in ("estimate", "se", "ci_low", "ci_high"))
      and _ob41["excludes_zero"] == _rb41["excludes_zero"],
      (_sb41(1.0), _ob41 and _rb41 and [(_ob41[k_] / _sb41(1.01), _rb41[k_]) for k_ in ("estimate", "se")]))
_g41u = np.random.default_rng(4166)
_xu41 = _g41u.normal(size=200)
_Au41 = np.column_stack([np.ones(200), _xu41])
_eu41 = _g41u.normal(size=200)
_eu41 = _eu41 - _Au41 @ np.linalg.lstsq(_Au41, _eu41, rcond=None)[0]         # no part of it on the constant or on x
_yu41 = 5 + 2 * _xu41
_su41 = 1.5 * 1e5 * np.finfo(float).eps * (1 + np.sqrt(2)) * np.linalg.norm(_yu41 - np.median(_yu41)) / np.linalg.norm(_eu41)
_ru41 = _try41(lambda: _lc(_eu41, 100, 101, exog=_xu41))
_ou41 = _try41(lambda: _lc(_yu41 + _su41 * _eu41, 100, 101, exog=_xu41))
_du41 = (max(abs(_ou41[k_] - _su41 * _ru41[k_]) for k_ in ("estimate", "se", "ci_low", "ci_high")) / (_su41 * _ru41["se"])
         if _ou41 and _ru41 else float("nan"))
check("v2.12.41 level_change, next to that limit and between two neighbouring dates, gives the limits of the interval of e "
      "alone times its size to 1e-4 of the SD (200 dates, a regressor of noise, e at 1.5 times the limit): the engine takes "
      "what the fixed part leaves at unit scale, and at the scale of y the absolute tolerances of the quantile put the limits "
      "1.4e-2 of the SD away (review r7)", _du41 <= 1e-4, _du41)
_g41q = np.random.default_rng(4167)
_aq41 = _g41q.normal(size=250)
_bq41 = _aq41 + 1e-5 * _g41q.normal(size=250)
_eq41 = 1e-3 * _g41q.normal(size=250)
_Xq41 = np.column_stack([_aq41, _bq41])
_yq41 = _aq41 + 1e6 * (_bq41 - _aq41) + _eq41
_wk41 = np.resize([10.0, 12, 15, 11, 9, 0, 0], 250)
_dq41 = [(max(abs(o_[k_] - r_[k_]) for k_ in ("estimate", "se", "ci_low", "ci_high")) / r_["se"]) if o_ and r_ else float("nan")
         for o_, r_ in ((_try41(lambda: _lc(_yq41, 50, 200, exog=_Xq41)), _try41(lambda: _lc(_eq41, 50, 200, exog=_Xq41))),
                        (_try41(lambda: _lc(_yq41 + _wk41, 50, 200, seasonal=7, exog=_Xq41)),
                         _try41(lambda: _lc(_eq41, 50, 200, seasonal=7, exog=_Xq41))))]
_es41 = 3e-10 * float(np.std(_wk41[:7])) * np.random.default_rng(4172).normal(size=2100)
_os41, _rs41 = _try41(lambda: _lc(np.resize(_wk41[:7], 2100) + _es41, 525, 1575, seasonal=7)), _try41(lambda: _lc(_es41, 525, 1575, seasonal=7))
_dq41.append((max(abs(_os41[k_] - _rs41[k_]) for k_ in ("estimate", "se", "ci_low", "ci_high")) / _rs41["se"]) if _os41 and _rs41
             else float("nan"))
check("v2.12.41 level_change with 250 dates and two regressors a hundred-thousandth apart that take coefficients of a "
      "million: the change, its SD and the interval are those of the error alone given the same regressors (1e-4 of the SD), "
      "without a seasonal and with a weekly pattern and seasonal=7; the engine on y itself was 0.28 SD off in both (review r7: "
      "the defect of r6 was not of long series only). With a seasonal alone too (2100 dates, a weekly pattern plus an error of "
      "3e-10 of its SD): the engine on y itself was 1.4e-2 SD off", len(_dq41) == 3 and all(d_ <= 1e-4 for d_ in _dq41), _dq41)
_pf41 = {f_: pd.period_range("2024-01-01", periods=72, freq=f_).delete(20) for f_ in ("min", "s", "ms", "15min", "2D")}
_py41 = pd.Series(_yp.to_numpy()[:39], index=pd.period_range("1990", periods=40, freq="Y").delete(20))
_pyr41 = _recipe41(_py41, _py41.index[5], _py41.index[30])
_old41 = pd.period_range("1500-01-01", periods=72, freq="D").delete(20)
_oldr41 = _try41(lambda: _lc(pd.Series(_yp.to_numpy()[:71], index=_old41), _old41[5], _old41[60]))
check("v2.12.41 level_change, periods of a day or finer with one missing are judged as dates and get the NOTICE with the two "
      "distances, whatever the frequency (a minute, a second, a millisecond, 15 minutes, 2 days: the longest step is twice "
      "the shortest), and periods of a year with one missing are refused, with a line that puts it back; days of the year "
      "1500, which pandas 2 does not hold as dates, get the NOTICE of the dates or the one of an index that was not read, "
      "never an error of pandas; decimals that hold whole numbers from 2^53 on are not compared as whole numbers (their "
      "steps are within the rounding of the labels)",
      all(_try41(lambda ix_=ix_: _v41(ix_)[0] == "dates" and abs(_v41(ix_)[2] / _v41(ix_)[1] - 2) < 1e-9) for ix_ in _pf41.values())
      and _try41(lambda: _v41(_pf41["2D"]) == ("dates", 2.0, 4.0) and close(_v41(_pf41["15min"])[1], 15 / 1440, 1e-9))
      and _raises41("has periods missing (39 rows)", _py41, _py41.index[5], _py41.index[30])
      and _pyr41 is not None and len(_pyr41[0]) == 40 and bool(np.isnan(_pyr41[0].iloc[20]))
      and _pyr41[0].drop(_pyr41[0].index[20]).equals(_py41)
      and _v41(_old41) in (("dates", 1.0, 2.0), ("unread", "periods outside the years that this pandas holds as dates"))
      and bool(_oldr41) and len(_ix41(_oldr41)) == 1
      and _v41(pd.Index(2.0 ** 53 + 2.0 * np.r_[0:30, 31:73])) == ("unread", "numbers whose steps are within the rounding of the labels"),
      ({f_: _v41(ix_) for f_, ix_ in _pf41.items()}, _v41(_py41.index), _v41(_old41), _v41(pd.Index(2.0 ** 53 + 2.0 * np.r_[0:30, 31:73]))))
_kc41 = np.where(np.isin(np.arange(84), [10, 30]), np.nan, 0.1)
check("v2.12.41 level_change: a constant with two dates that have no value is called constant (0.1 is not an exact binary "
      "number: its standard deviation is not zero); a series of amplitude 1e-12 is answered, with 1e-12 times the answer of "
      "the series; a series that the regressors reproduce, with a pulse among them at a date that has no value, is told "
      "of the pulse first",
      float(np.std(_kc41[~np.isnan(_kc41)])) > 0 and _raises41("y is constant (or has fewer than two observed values)", _kc41, 5, 60)
      and _try41(lambda: all(close(_lc(1e-12 * _rw41, 5, 60)[k_], 1e-12 * _lc(_rw41, 5, 60)[k_], 1e-9)
                             for k_ in ("estimate", "se", "ci_low", "ci_high")))
      and _raises41(_still42("'x2'"),
                    np.where(np.arange(84) == 40, np.nan, 2 + 3 * _x41e), 5, 60, exog=np.column_stack([_x41e, _pu41])))


# --- a known level: the interval holds the true change about as often as it says, and the fixed-ratio one does not
_cv41 = {}
for _nn, _qq in ((40, 0.01), (80, 1.0)):
    _g = np.random.default_rng(4160 + _nn)
    _k = _kf = 0
    for _ in range(300):
        _lev = np.cumsum(_g.normal(0, np.sqrt(_qq), _nn))
        _r = _lc(_lev + _g.normal(0, 1, _nn), _nn - 13, _nn - 1)
        _v = _lev[_nn - 1] - _lev[_nn - 13]
        _k += _r["ci_low"] <= _v <= _r["ci_high"]
        _kf += _r["fixed_ratio"]["ci_low"] <= _v <= _r["fixed_ratio"]["ci_high"]
    _cv41[_nn] = (_k / 300, _kf / 300)
check("v2.12.41 known level, 300 local levels each, change over the last 12 dates: with 40 dates and a signal-to-noise "
      "ratio of 0.01 the 95% interval holds the true change in 94.8% or more of the series and the one with the ratio fixed "
      "in 43.3% to 60.6%; with 80 dates and a ratio of 1, in 90.7% to 98.5% (three standard errors of 300 series around "
      "what 2400 series of other seeds gave, 0.9754, 0.5196 and 0.9463: claude/scripts/v21241/testes/faixas_teste.log in "
      "the development repository)",
      _cv41[40][0] >= 0.948 and 0.433 <= _cv41[40][1] <= 0.606 and 0.907 <= _cv41[80][0] <= 0.985, _cv41)

# ============================================================== v2.12.41 (SS-04): the NOTICE on the bands of the states
# The bands of unobserved_components treat the estimated variances as known. The condition of the NOTICE (fewer than 100
# observations in the likelihood, or a state variance at zero or imprecise) and the numbers of its text come from
# claude/medicoes-v2.12.41.md (development repository), M3; the check with a known level is below.
_BAND41 = "the bands of the states (the columns that end in _se) treat the estimated variances as known, and "
_TAIL41 = (". In simulated local levels in that case, the 95% band of the smoothed level at the last date held the true level "
           "in 81% to 93% of series with 40 and 80 observations (in 62% of those of 200 with such a variance); in the series "
           "outside that case, in 93% to 96% (200 and 500 observations). With a seasonal of period 12 in the model: 79% to 94% "
           "and 93% to 95%. With a slope or a latent AR it was not measured")
_LAST42 = (". For how much the level changed between two dates, use state_space.level_change (local level, with a fixed seasonal "
           "and regressors)")                                                                                 # v2.12.42: the action
_ACT41 = ("for the smoothed level at each date give the interval of the columns level_smoothed_ci_low and level_smoothed_ci_high, "
          "which does not treat the variances as known (at the last date the filtered level is the smoothed one); the filtered level of an "
          "earlier date and every other state have no such interval: read their _se as too narrow" + _LAST42)
_ACT42 = ("read each band as too narrow, and say so when a band carries the conclusion: no column of this model corrects it. With a "
          "local level, no latent AR and a seasonal that is fixed (stochastic_seasonal=False) the function gives an interval of "
          "the smoothed level that does not treat the variances as known" + _LAST42)
_band41 = lambda r: [w for w in r["warnings"] if "bands of the states" in w["message"]]        # noqa: E731
_rng41 = np.random.default_rng(4150)
_walk = np.cumsum(_rng41.normal(0, 1, 400)) + _rng41.normal(0, 1, 400)
_noise = 50 + _rng41.normal(0, 1, 400)
_u100, _u101, _u300 = (quiet(ss.unobserved_components, _walk[:k], show=False) for k in (100, 101, 300))
check("v2.12.41 unobserved_components: with 99 observations in the likelihood (100 dates, one diffuse state) the last "
      "warning is the NOTICE on the bands, word for word, with its action; with 100 (101 dates) and with 299 there is none "
      "(the variance of the level of this series is neither at zero nor imprecise)",
      _u100["n"] == 99 and len(_band41(_u100)) == 1 and _u100["warnings"][-1] is _band41(_u100)[0]
      and _band41(_u100)[0] == {"level": "notice", "message": _BAND41 + "the likelihood has 99 observations, fewer than 100"
                                + _TAIL41, "action": _ACT41}
      and _u101["n"] == 100 and _band41(_u101) == [] and _band41(_u300) == []
      and not any("sigma2.level is" in w["message"] for w in _u300["warnings"]), (_u100["n"], _band41(_u100), _band41(_u101)))
_um41 = quiet(ss.unobserved_components, np.where(np.arange(100) % 17 == 3, np.nan, _walk[:100]), show=False)
check("v2.12.41 unobserved_components: with missing values too the NOTICE on the bands is the last warning, after the one "
      "on the missing values",
      len(_band41(_um41)) == 1 and _um41["warnings"][-1] is _band41(_um41)[0]
      and any("missing values: the filter skips the update there" in w["message"] for w in _um41["warnings"][:-1]),
      [w["message"][:50] for w in _um41["warnings"]])
_z150, _z60 = (quiet(ss.unobserved_components, _noise[:k], show=False) for k in (150, 60))
check("v2.12.41 unobserved_components: a variance of the level at zero gives the NOTICE on the bands with 149 observations "
      "too, naming the variance and not the number of observations; with 59, the two reasons joined by 'and'",
      any(w["message"].startswith("sigma2.level is estimated at zero") for w in _z150["warnings"])
      and [w["message"] for w in _band41(_z150)] == [_BAND41 + "sigma2.level is at zero or imprecise" + _TAIL41]
      and [w["message"] for w in _band41(_z60)] == [_BAND41 + "the likelihood has 59 observations, fewer than 100 and "
                                                   "sigma2.level is at zero or imprecise" + _TAIL41],
      ([w["message"][:140] for w in _z150["warnings"]], [w["message"][:200] for w in _band41(_z60)]))
_g41i = np.random.default_rng(4170)
_i150 = quiet(ss.unobserved_components, np.cumsum(_g41i.normal(0, 0.1, 150)) + _g41i.normal(0, 1, 150), show=False)
check("v2.12.41 unobserved_components: a variance of the level that is imprecise and not at zero (its standard error above "
      "the estimate), with 149 observations, gives the NOTICE on the bands too",
      any(w["message"].startswith("sigma2.level is imprecise") for w in _i150["warnings"])
      and not any(w["message"].startswith("sigma2.level is estimated at zero") for w in _i150["warnings"])
      and [w["message"] for w in _band41(_i150)] == [_BAND41 + "sigma2.level is at zero or imprecise" + _TAIL41],
      [w["message"][:90] for w in _i150["warnings"]])
_c60 = quiet(ss.unobserved_components, _noise[:60], trend="constant", show=False)
_s60 = quiet(ss.unobserved_components, _walk[:60] + np.tile([3.0, -1.0, 0.0, -2.0], 15), seasonal=4, show=False)
check("v2.12.41 unobserved_components: a model with no state that moves (a constant and noise) gets no NOTICE on the bands "
      "with 59 observations; a local level with a seasonal gets it",
      _band41(_c60) == [] and len(_band41(_s60)) == 1 and "sigma2.level" not in _c60["table"].index
      and "sigma2.seasonal" in _s60["table"].index, (_band41(_c60), _c60["table"].index.tolist()))
_b41, _t41b = io.StringIO(), None
with contextlib.redirect_stdout(_b41):
    ss.unobserved_components(_walk[:100])
check("v2.12.41 unobserved_components prints the NOTICE on the bands with its action, after the line on filtered and "
      "smoothed states",
      _b41.getvalue().rstrip().endswith("  NOTICE: " + _BAND41 + "the likelihood has 99 observations, fewer than 100"
                                        + _TAIL41 + "\n    action: " + _ACT41), _b41.getvalue()[-300:])
_cov41 = {}
for _nn, _qq in ((60, 0.01), (300, 1.0)):
    _g = np.random.default_rng(4151 + _nn)
    _hit = _flag = 0
    for _ in range(200):
        _lev = np.cumsum(_g.normal(0, np.sqrt(_qq), _nn))
        _r = quiet(ss.unobserved_components, _lev + _g.normal(0, 1, _nn), show=False)
        _hit += abs(_r["states"]["level_smoothed"].iloc[-1] - _lev[-1]) <= 1.959964 * _r["states"]["level_smoothed_se"].iloc[-1]
        _flag += len(_band41(_r)) == 1
    _cov41[_nn] = (_hit / 200, _flag)
check("v2.12.41 known level, 200 local levels each: with 60 dates and a signal-to-noise ratio of 0.01 every series gets the "
      "NOTICE and the 95% band of the last smoothed level holds the true one in 88.2% of them or fewer; with 300 dates and a "
      "ratio of 1 none gets it and the band holds in 90.3% or more (three standard errors of 200 series from what 1600 "
      "series of other seeds gave, 0.7969 and 0.9494: claude/scripts/v21241/testes/faixas_teste_a200.log in the development "
      "repository)",
      _cov41[60][1] == 200 and _cov41[60][0] <= 0.882 and _cov41[300][1] == 0 and _cov41[300][0] >= 0.903, _cov41)

# ============================================================== v2.12.42: the interval of the smoothed level (SS-04)
_ACT42n = ("read each band as too narrow, and say so when a band carries the conclusion: the interval of the smoothed level, which does not treat "
           "the variances as known, could not be computed here (the next finding says why)")
_ACT42c = ("read the band of the level as too narrow, and say so when it carries the conclusion: with a constant level and no latent AR, least squares of y on "
           "a constant, the regressors and, with a fixed seasonal, contrasts that add up to zero over the seasons gives the same level with its standard error")
# level_smoothed_ci_low and level_smoothed_ci_high against the covariance form of the model by generalized least squares on
# dense matrices, written here; the smoother of statsmodels at the same variances; properties; a known level.
def _dense42(y, at, q, X=None, tail=0):
    """y = F phi + walk + error, no prior on phi (first level, regressors, dummies of the seasons). The level at `at` with the
    regressors at zero, averaged over the seasons (the last `tail` columns of X): restricted log likelihood, mean, variance
    factor, sum of squares, degrees of freedom."""
    y = np.asarray(y, dtype=float)
    n, ob = len(y), ~np.isnan(y)
    K = q * np.minimum.outer(np.arange(n), np.arange(n)).astype(float)                   # the covariance of a random walk from zero
    F = np.column_stack([np.ones(n)] + ([np.asarray(X, dtype=float)] if X is not None else []))[ob]
    h = np.zeros(F.shape[1])
    h[0] = 1.0
    if tail:
        h[-tail:] = 1.0 / (tail + 1)
    Vi = np.linalg.inv(K[np.ix_(ob, ob)] + np.eye(int(ob.sum())))
    FVF, k = F.T @ Vi @ F, K[at, ob]
    b = np.linalg.solve(FVF, F.T @ Vi @ y[ob])
    r, a = y[ob] - F @ b, h - F.T @ Vi @ k
    S, nu = float(r @ Vi @ r), int(ob.sum()) - F.shape[1]
    ll = 0.5 * np.linalg.slogdet(Vi)[1] - 0.5 * np.linalg.slogdet(FVF)[1] - nu / 2 * np.log(S)
    return ll, float(h @ b + k @ Vi @ r), float(K[at, at] - k @ Vi @ k + a @ np.linalg.solve(FVF, a)), S, nu


def _band42(y, at, X=None, tail=0, alpha=0.05, G=500):
    a1 = np.linspace(np.log(1e-3), np.log(100), G)
    R = np.array([_dense42(y, at, np.exp(2 * x1), X, tail) for x1 in a1])
    lw = R[:, 0] - np.log1p(np.exp(2 * a1)) + a1
    w = np.exp(lw - lw.max())
    w /= w.sum()
    sc, nu = np.sqrt(R[:, 3] / R[0, 4] * R[:, 2]), R[0, 4]
    return [_opt41.brentq(lambda x: w @ _st41.t.cdf((x - R[:, 1]) / sc, nu) - p, R[:, 1].min() - 90 * sc.max(), R[:, 1].max() + 90 * sc.max())
            for p in (alpha / 2, 1 - alpha / 2)]


_cols42 = ("level_smoothed_ci_low", "level_smoothed_ci_high")
_ci42 = lambda r: (np.column_stack([np.asarray(r["states"][c_], dtype=float) for c_ in _cols42]) if set(_cols42) <= set(r["states"].columns)     # noqa: E731
                   else np.full((len(r["states"]), 2), np.nan))
_y42 = _yp.to_numpy()
_x42 = _xp.to_numpy() * np.array([1.0, 3.0]) + np.array([7.0, -20.0])                    # regressors far from zero
_cases42 = {"alone": ({}, None, 0), "regressors": ({"exog": _x42}, _x42, 0),
            "seasonal": ({"seasonal": 12, "stochastic_seasonal": False}, _dummies41(_n, 12), 11),
            "both": ({"exog": _x42, "seasonal": 12, "stochastic_seasonal": False}, np.column_stack([_x42, _dummies41(_n, 12)]), 11)}
_off42, _sm42 = {}, {}
for _nm, (_kw, _Xd, _tl) in _cases42.items():
    _r = _uc42(_y42, **_kw)
    _gap = []
    for _at in (0, 30, _n - 1):                                                          # the first date, one with no value, the last
        _lh = _band42(_y42, _at, _Xd, _tl)
        _gap.append(np.abs(_ci42(_r)[_at] - _lh).max() / (_lh[1] - _lh[0]) if _r else np.nan)
    _off42[_nm] = float(np.max(_gap))
    if _r and "exog" not in _kw:                                                         # with regressors statsmodels takes their coefficients as known
        _t = _r["table"]["estimate"]
        _yz = _y42 - np.nanmedian(_y42)
        _P = ss._lc_setup(_yz, 0, _n - 1, ss._lc_contrasts(_n, 12) if _tl else None, np.zeros(11) if _tl else None)
        _m, _v = ss._lc_path(_P, np.array([_t["sigma2.level"] / _t["sigma2.irregular"]]))
        _sm42[_nm] = max(float(np.abs(_m[:, 0] + np.nanmedian(_y42) - _r["states"]["level_smoothed"]).max()),
                         float(np.abs(np.sqrt(_v[:, 0] * _t["sigma2.irregular"]) / _r["states"]["level_smoothed_se"] - 1).max()))
check("v2.12.42 unobserved_components: the interval of the smoothed level at the first date, at a date with no value and at the "
      "last one is that of the covariance form on dense matrices averaged over 500 ratios (1e-5 of its width): the level alone, "
      "with two regressors far from zero, with a fixed seasonal of 12 (the level averaged over the seasons) and with both",
      len(_off42) == 4 and all(d_ <= 1e-5 for d_ in _off42.values()), _off42)
check("v2.12.42: at the variances of the fit, the level and its standard error at every date are those of the smoother of "
      "statsmodels, without regressors and with a fixed seasonal (1e-6)", len(_sm42) == 2 and all(d_ <= 1e-6 for d_ in _sm42.values()), _sm42)
_sh42 = _y42[:9] - _y42[3]                                                              # nine dates: 8 degrees of freedom, where the t is far from the normal
_sg42 = [(np.abs(np.array(_try41(lambda a_=a_: ss._uc_level_interval(_sh42, None, 0, a_)[:2]) or np.full((2, 9), np.nan))[:, 8]
                 - _band42(_sh42, 8, alpha=a_, G=900)) / np.ptp(_band42(_sh42, 8, alpha=a_, G=900))).tolist() for a_ in (0.05, 0.01)]
check("v2.12.42: with nine dates the two limits at the last date are those of the covariance form too, at 95% and 99% (5e-5 of the width)",
      np.max(_sg42) <= 5e-5, _sg42)
_b42 = _uc42(_y42, **_cases42["both"][0])
_u42 = _uc42(-5 + 1e6 * _y42, exog=_x42 * np.array([1e5, 1e-5]), seasonal=12, stochastic_seasonal=False)
_s42 = _uc42(_y42[::-1], exog=_x42[::-1], seasonal=12, stochastic_seasonal=False)
_wid42 = lambda r: (_ci42(r)[:, 1] - _ci42(r)[:, 0]) if r else np.full(_n, np.nan)        # noqa: E731
check("v2.12.42: in other units of y and of the regressors the interval is the same in those units, and the series read backwards "
      "gives the same interval at each date (1e-6 of the width); a wider one with alpha = 0.01 and a narrower one with 0.10, each "
      "around that of 0.05",
      bool(_b42) and bool(_u42) and bool(_s42)
      and np.abs((_ci42(_u42) + 5) / 1e6 - _ci42(_b42)).max() <= 1e-6 * _wid42(_b42).min()
      and np.abs(_ci42(_s42)[::-1] - _ci42(_b42)).max() <= 1e-6 * _wid42(_b42).min()
      and all(_try41(lambda o_=o_, i_=i_: bool((_ci42(o_)[:, 0] < _ci42(i_)[:, 0]).all() and (_ci42(o_)[:, 1] > _ci42(i_)[:, 1]).all()))
              for o_, i_ in ((_uc42(_y42, alpha=0.01), _uc42(_y42)), (_uc42(_y42), _uc42(_y42, alpha=0.10)))))
_g42 = np.random.default_rng(4201)
_C42, _S42, _W42 = _g42.normal(size=(40, 15)), np.exp(2 * _g42.normal(size=(40, 15))), _g42.dirichlet(np.ones(15))
check("v2.12.42: the quantiles of many dates at once are those of the scalar routine, one date at a time (1e-9)",
      all(_try41(lambda p_=p_: close(ss._lc_quantiles(p_, _C42, _S42, _W42, 7), [ss._lc_quantile(p_, _C42[i_], _S42[i_], _W42, 7)
                                                                                   for i_ in range(40)], 1e-9, 1e-9)) for p_ in (0.001, 0.025, 0.5, 0.975)))
_no42 = {nm_: _uc42(_y42, **k_) for nm_, k_ in (("ar", {"ar": 1}), ("trend", {"trend": "local linear trend"}), ("constant", {"trend": "constant"}),
                                                ("drift", {"trend": "local level with drift"}), ("smooth", {"trend": "smooth trend"}),
                                                ("moving seasonal", {"seasonal": 12}))}
_hid42 = _y42.copy()
_hid42[3::12] = np.nan
_nc42 = _uc42(_hid42, seasonal=12, stochastic_seasonal=False)
_bn42 = _band41(_no42["moving seasonal"])
check("v2.12.42: the two columns and used['level_interval'] are there for the local level alone, with regressors and with a fixed "
      "seasonal, and for no other model (a latent AR, a slope, a constant, a seasonal that moves: the key is None and the NOTICE "
      "on the bands says which model gives the interval); with a season that is never observed the columns are NaN, the key and a "
      "NOTICE say why, and the NOTICE on the bands does not send to them",
      all(bool(r_) and not set(_cols42) & set(r_["states"].columns) and r_["used"]["level_interval"] is None for r_ in _no42.values())
      and [w_["action"] for w_ in _bn42] == [_ACT42]
      and bool(_b42) and _b42["used"]["level_interval"] == "averaged over q, half-Cauchy(0, 1) on sqrt(q)" and np.isfinite(_ci42(_b42)).all()
      and bool(_nc42) and np.isnan(_ci42(_nc42)).all()
      and _nc42["used"]["level_interval"] == ("not computed: the observed dates do not tell the level, the seasonal pattern and the "
                                              "regressors apart")
      and [w_["action"] for w_ in _band41(_nc42)] == [_ACT42n]
      and [(w_["level"], w_["action"]) for w_ in _nc42["warnings"] if w_["message"].startswith("the interval of the smoothed level was not computed")]
      == [("notice", "a season that is never observed, or a regressor that the seasonal pattern reproduces, has this effect: fit without the "
           "seasonal or without that regressor, or get the dates that are missing; do not read the _se columns as an interval of the level")],
      ({k_: bool(r_) and r_["used"]["level_interval"] for k_, r_ in _no42.items()}, bool(_nc42) and _nc42["used"]["level_interval"]))
_x1 = np.random.default_rng(4203).normal(size=40)
_ex42 = _uc42(3 + 2 * _x1, exog=_x1)
_keep42 = getattr(ss, "_lc_mixture", None)
ss._lc_mixture = lambda P: {"failed": True}
_bad42 = _try41(lambda: ss._uc_level_interval(_walk[:50], None, 0, 0.05))
_bd_uc42 = _uc42(_walk[:50])
ss._lc_mixture = _keep42
check("v2.12.42, reviews r1 and r3: when the regressors give y exactly the finding says to check exog and the largest value of y, not to get more data",
      bool(_ex42) and [w_["action"] for w_ in _ex42["warnings"] if w_["message"].startswith("the interval of the smoothed level was not computed")]
      == ["no level is left to estimate: check that exog is not y itself or made from it, and that y has no value many orders of magnitude larger than the rest (with a "
          "dummy of its date, its rounding hides all the others); do not read the _se columns as an interval of the level"])
check("v2.12.42: no interval, and the reason, when the regressors reproduce y exactly, when fewer than 3 degrees of freedom are left "
      "(4 values give an interval, 3 do not) and when the precision of the levels cannot be factored",
      bool(_ex42) and np.isnan(_ci42(_ex42)).all() and _ex42["used"]["level_interval"] == "not computed: the fixed part of the model reproduces y up to rounding"
      and _try41(lambda: ss._uc_level_interval(np.array([1.0, 2.0, 4.0, 3.0]), None, 0, 0.05)[2] is None)
      and _try41(lambda: ss._uc_level_interval(np.array([1.0, 2.0, 4.0]), None, 0, 0.05)[2] == "too few observed values for the quantities with no prior")
      and _try41(lambda: _bad42[2] == "the precision of the levels is not positive definite" and np.isnan(_bad42[0]).all()))
_rg42 = np.random.default_rng(4207)
_lg42, _rx42 = np.cumsum(_rg42.normal(size=300)), np.cumsum(_rg42.normal(size=300))
_yg42 = _lg42 + _rg42.normal(size=300)
_wr42, _wn42, _wt42 = (_band41(_uc42(_yg42 + b_ * _rx42, **k_)) for b_, k_ in ((2, {"exog": _rx42}), (0, {}), (2, {"exog": _rx42, "seasonal": 12})))
check("v2.12.42: with a regressor the NOTICE on the bands comes with 300 dates and precise variances, says that the coefficient is taken as known "
      "and what was measured with a regressor, and sends to the two columns (to none of them with a seasonal that moves); the same series without "
      "a regressor gets no such NOTICE",
      [len(w_) for w_ in (_wr42, _wn42, _wt42)] == [1, 0, 1]
      and _wr42[0]["message"] == ("the bands of the states (the columns that end in _se) treat the estimated variances and the coefficients of the regressors as known. In simulated "
                                  "local levels with one regressor that is a random walk, the 95% band of the smoothed level (with the regressor at zero) held the true level in 58% to "
                                  "91% of series with 40 and 80 observations and in 72% to 93% with 200. With other regressors it can hold in far less (last date): with a step (a dummy of "
                                  "0 and 1), in 45% to 62% with 80 and 60% to 70% with 200; with one whose mean is 20 times its standard deviation, in 30% and 46%. With a slope or a latent AR it was not measured")
      and _wr42[0]["action"] == _ACT41 and _wt42[0]["action"] == _ACT42, [[x_["message"][:150] for x_ in w_] for w_ in (_wr42, _wn42, _wt42)])
check("v2.12.42, review r2: a reason with no action of its own gets the general one, and says not to read the _se columns as an interval",
      bool(_bd_uc42) and [w_["action"] for w_ in _bd_uc42["warnings"] if w_["message"].startswith("the interval of the smoothed level was not computed")]
      == ["give more data or drop what the data do not identify; do not read the _se columns as an interval of the level"])
_ct42, _cn42 = (_band41(_uc42(5 + 0.3 * _rx42 + _rg42.normal(size=300), trend="constant", **k_)) for k_ in ({"exog": _rx42}, {}))
check("v2.12.42, review r1: a constant level with a regressor gets that NOTICE too (no variance of a state, but the coefficient is taken as known), "
      "and without a regressor it does not", len(_ct42) == 1 and "and the coefficients of the regressors as known" in _ct42[0]["message"]
      and _ct42[0]["action"] == _ACT42c and _cn42 == [], [[x_["message"][:150] for x_ in w_] for w_ in (_ct42, _cn42)])
_rz42 = np.column_stack([_rx42, _rg42.normal(size=300)])
_al42 = {nm_: [w_["action"] for w_ in _band41(_uc42((_yg42 + 2 * _rx42)[:m_], exog=x_[:m_], **k_))]
         for nm_, m_, x_, k_ in (("drift", 300, _rx42, {"trend": "local level with drift"}), ("smooth", 300, _rx42, {"trend": "smooth trend"}), ("slope, two", 300, _rz42, {"trend": "local linear trend"}),
                                 ("constant, two", 300, _rz42, {"trend": "constant"}), ("constant, 60 dates", 60, _rx42, {"trend": "constant"}))}
_al42 |= {nm_: [w_["action"] for w_ in _band41(_uc42(_yg42 + 2 * _rx42, exog=_rx42, **k_))]
         for nm_, k_ in (("constant, fixed seasonal", {"trend": "constant", "seasonal": 4, "stochastic_seasonal": False}), ("constant, moving seasonal", {"trend": "constant", "seasonal": 4}),
                         ("constant, ar", {"trend": "constant", "ar": 1}), ("slope", {"trend": "local linear trend"}), ("ar", {"ar": 1}))}
check("v2.12.42, reviews r2 and r3: with regressors the NOTICE on the bands comes in every model (ten cases, with one and with two regressors), and sends to least squares "
      "only with a constant level, no latent AR and no seasonal that moves", len(_al42) == 10 and _al42 == {
          nm_: [_ACT42c if nm_ in ("constant, fixed seasonal", "constant, two", "constant, 60 dates") else _ACT42] for nm_ in _al42}, _al42)
_yo42 = 5 + 0.3 * _rx42 + np.tile([1.0, -2.0, 0.5, 0.5], 75) + _rg42.normal(size=300)
_ols42 = np.linalg.lstsq(np.column_stack([np.ones(300), _rx42, _dummies41(300, 4) - 0.25]), _yo42, rcond=None)[0][0]
_uo42 = _uc42(_yo42, exog=_rx42, trend="constant", seasonal=4, stochastic_seasonal=False)
check("v2.12.42, review r2: there the level of least squares is that of the function (a hundredth of its _se)",
      bool(_uo42) and abs(_uo42["states"]["level_smoothed"].iloc[-1] - _ols42) <= 0.01 * _uo42["states"]["level_smoothed_se"].iloc[-1],
      bool(_uo42) and (_uo42["states"]["level_smoothed"].iloc[-1], _ols42))
_near42 = _uc42(3 + 2 * _x1 + 1e-9 * np.random.default_rng(1).normal(size=40), exog=_x1)
check("v2.12.42, review r1: with a rest of a billionth after the regressor the interval is given (the refusal of an exact fit starts below it)",
      bool(_near42) and np.isfinite(_ci42(_near42)).all() and np.ptp(_ci42(_near42), axis=1).max() < 1e-7)
_p42 = io.StringIO()
with contextlib.redirect_stdout(_p42):
    _q42 = _try41(lambda: ss.unobserved_components(_walk[:300], alpha=0.10))
check("v2.12.42 prints the interval of the last date under the last level, at the level 1 - alpha, with the names of the columns; "
      "a model without the interval prints no such line",
      bool(_q42) and (f"\n90% interval of the level at the last date, averaged over the ratio of the variances: [{_ci42(_q42)[-1, 0]:.4g}, "
                      f"{_ci42(_q42)[-1, 1]:.4g}] (each date: level_smoothed_ci_low, level_smoothed_ci_high)\n") in _p42.getvalue(),
      _p42.getvalue()[-900:])
_line42 = "interval of the level at the last date"
_pr42 = {}
for _nm, _ya, _kw in (("local level", _y42, {}), ("ar", _y42, {"ar": 1}), ("slope", _y42, {"trend": "local linear trend"}), ("constant", _y42, {"trend": "constant"}),
                      ("moving seasonal", _y42, {"seasonal": 12}), ("not computed", _hid42, {"seasonal": 12, "stochastic_seasonal": False})):
    _o = io.StringIO()
    with contextlib.redirect_stdout(_o):
        _try41(lambda: ss.unobserved_components(_ya, **_kw))
    _pr42[_nm] = ("Last level: filtered" in _o.getvalue(), _o.getvalue().count(_line42))
check("v2.12.42, review r1: that line is printed for the local level and for no model without the interval (a latent AR, a slope, a constant, a seasonal "
      "that moves), nor when the interval could not be computed", _pr42 == {k_: (True, int(k_ == "local level")) for k_ in _pr42}, _pr42)
_fw42 = _band41(_uc42(_y42, exog=_x42[:, 0]))
check("v2.12.42, review r1: with a regressor and fewer than 100 observations the NOTICE on the bands gives both reasons",
      len(_fw42) == 1 and f"the coefficients of the regressors as known, and the likelihood has {int((~np.isnan(_y42)).sum()) - 1} observations, fewer than 100" in _fw42[0]["message"],
      [w_["message"][:260] for w_ in _fw42])
_of42 = [_try41(lambda o_=o_: np.column_stack(ss._uc_level_interval(_y42 + o_, None, 0, 0.05)[:2]) - o_) for o_ in (0.0, 1e11)]
check("v2.12.42, review r1: a constant of 1e11 added to y moves the interval by it and no more (1e-4 of the width; the rounding of y is 1e-5)",
      _try41(lambda: bool(np.abs(_of42[1] - _of42[0]).max() <= 1e-4 * np.ptp(_of42[0], axis=1).min())))
import scipy.special as _sp42  # noqa: E402
_n42, _std42 = [0], _sp42.stdtr
_sp42.stdtr = lambda *a: (_n42.__setitem__(0, _n42[0] + 1), _std42(*a))[1]
_try41(lambda: ss._uc_level_interval(np.arange(2000) + 0.1 * np.random.default_rng(1).normal(size=2000), None, 0, 0.05))
_sp42.stdtr = _std42
_n42a, _std42 = [0], _sp42.stdtr
_sp42.stdtr = lambda *a: (_n42a.__setitem__(0, _n42a[0] + 1), _std42(*a))[1]
_ta42 = _try41(lambda: ss._uc_level_interval(_walk[:300], None, 0, 1e-6))
_sp42.stdtr = _std42
check("v2.12.42, review r2: with an alpha of 1e-6 the search stops too, and the two limits are mirror images when y changes sign",
      2 <= _n42a[0] <= 60 and _try41(lambda: close(_ta42[0], -ss._uc_level_interval(-_walk[:300], None, 0, 1e-6)[1], 1e-9, 1e-9)), _n42a)
check("v2.12.42, review r1: in a long series with a steep trend the search of the quantiles stops (12 rounds for the two "
      "limits; it went round 206 times, a minute with 20000 dates)", 2 <= _n42[0] <= 40, _n42)
_k42 = {}
for _nn, _qq in ((40, 0.01), (80, 1.0)):
    _g = np.random.default_rng(4210 + _nn)
    _h = []
    for _ in range(300):
        _lev = np.cumsum(_g.normal(0, np.sqrt(_qq), _nn))
        _lo, _hi, _ = ss._uc_level_interval(_lev + _g.normal(0, 1, _nn), None, 0, 0.05) if hasattr(ss, "_uc_level_interval") else (np.full(_nn, np.nan),) * 3
        _h.append((_lo[-1] <= _lev[-1] <= _hi[-1], np.mean((_lo <= _lev) & (_lev <= _hi))))
    _k42[_nn] = tuple(float(x_) for x_ in np.mean(_h, axis=0))
check("v2.12.42 known level, 300 local levels each: the interval holds the true level of the last date in 91.2% or more of them with "
      "40 dates and a ratio of 0.01, and in 89.5% or more with 80 dates and a ratio of 1 (three standard errors of 300 series "
      "below 95% and 93.3%)", _k42[40][0] >= 0.912 and _k42[80][0] >= 0.895, _k42)

# ============================================================== v2.12.42: what unobserved_components makes of the index (SS-05)
_ix42 = lambda r: [w_ for w_ in r["warnings"] if w_["message"].startswith(("the dates of y are not", "the index of y"))]   # noqa: E731


def _raises42(text, y, **k):
    try:
        quiet(ss.unobserved_components, y, show=False, **k)
    except ValueError as err:
        return str(err).startswith("unobserved_components: ") and text in str(err)
    return False


def _says42(text, fn, *a, **k):
    try:
        quiet(fn, *a, show=False, **k)
    except ValueError as err:
        return text in str(err)
    return False


def _fixed42(y):
    """The line that the refusal writes, run as written, and the function on its result."""
    try:
        quiet(ss.unobserved_components, y, show=False)
    except ValueError as err:
        return eval(str(err)[str(err).index("y.reindex("):], {"pd": pd, "y": y})          # noqa: S307  (the function's own text)
    return None


_twice42 = pd.Series(_y42, index=_yp.index[:-1].append(_yp.index[:1]).sort_values())
_lost42 = pd.Series(_y42, index=pd.DatetimeIndex([pd.NaT]).append(pd.date_range("2019-02-01", periods=_n - 1, freq="MS")))
check("v2.12.42 unobserved_components refuses, under its own name, an index that is certainly wrong: months missing, dates out of "
      "order, a month that comes twice, a label that is missing; the line of the refusal, run as written, gives back the series "
      "with the missing months as NaN, and the fit is that of this series",
      _raises42("has periods missing (62 rows)", _hole) and _raises42("are not in the order of time", _yp.iloc[::-1])
      and _raises42("1 date of the index of y comes more than once", _twice42) and _raises42("has 1 label missing (NaN or NaT)", _lost42)
      and _try41(lambda: _fixed42(_hole).equals(_holed41(_yp, range(30, 40))))
      and _try41(lambda: _uc42(_fixed42(_hole))["loglik"] == _uc42(_holed41(_yp, range(30, 40)))["loglik"]))
_gaps42 = {f_: pd.Series(_y42, index=pd.period_range("1950-01-01", periods=_n + 4, freq=f_).delete(range(20, 24))) for f_ in ("Q", "Y", "W")}
check("v2.12.42, review r1: quarters, years and weeks with four of them missing are refused as months are, and the line of the refusal gives them back",
      all(_raises42(f"has periods missing ({_n} rows)", y_) and _try41(lambda y_=y_: len(_fixed42(y_)) == _n + 4 and _fixed42(y_).dropna().equals(y_.dropna()))
          for y_ in _gaps42.values()))


def _with42(fn, *a):
    """The way the messages lead with a regressor: the line of the refusal on y, then exog.reindex(y.index), which leaves NaN in exog."""
    yy_ = _fixed42(_hole)
    xx_ = pd.DataFrame(_x42, index=_yp.index).loc[_hole.index].reindex(yy_.index)
    was_ = xx_.copy()
    r_ = quiet(fn, yy_, *a, exog=xx_, show=False)
    full_ = quiet(fn, yy_, *a, exog=pd.DataFrame(_x42, index=_yp.index), show=False)
    far_ = quiet(fn, yy_, *a, exog=xx_.fillna(1e3), show=False)
    return r_, full_, far_, xx_.equals(was_) and bool(xx_.isna().any(axis=None))


_wu42, _wl42 = _try41(lambda: _with42(ss.unobserved_components)), _try41(lambda: _with42(ss.level_change, "2019-03", "2024-06"))
check("v2.12.42, review r1: with regressors, the line of the refusal and then exog.reindex(y.index) run: a NaN in exog where y has no value is accepted by "
      "unobserved_components and by level_change, changes nothing (the same interval as with the true values there and with 1000, 1e-9 of it) and the "
      "caller's exog is left as it was; a NaN in exog where y has a value is refused, and a wrong number of rows says to reindex exog too",
      bool(_wu42) and bool(_wl42) and _wu42[3] and _wl42[3]
      and all(_try41(lambda r_=r_: close(_ci42(r_), _ci42(_wu42[0]), 1e-9, 1e-9)) for r_ in _wu42[1:3])
      and all(_try41(lambda r_=r_: close([r_["ci_low"], r_["ci_high"]], [_wl42[0]["ci_low"], _wl42[0]["ci_high"]], 1e-9, 1e-9)) for r_ in _wl42[1:3])
      and all(_says42("a NaN is accepted only at a date where y has no value", f_, _yp, *a_, exog=pd.DataFrame(_x42, index=_yp.index).where(lambda d_: d_ > d_.min()))
              and _says42("reindex exog too, exog.reindex(y.index)", f_, _yp, *a_, exog=pd.Series(_x42[:-1, 0], index=_yp.index[:-1]))
              for f_, a_ in ((ss.unobserved_components, ()), (ss.level_change, ("2019-03", "2024-06")))))
_ta42, _tb42 = ((r_["table"]["estimate"], r_["loglik"], r_["states"]["level_smoothed"]) for r_ in _wu42[:2]) if _wu42 else ((), ())
check("v2.12.42, review r2: with that NaN the likelihood is the same (1e-6) and the estimates and the level of the local level move by no more than the tolerance of the "
      "optimizer (1e-2 of the SE of the level)", _try41(lambda: abs(_ta42[1] - _tb42[1]) <= 1e-6 and np.abs(_ta42[2] - _tb42[2]).max()
                                                        <= 1e-2 * _wu42[1]["states"]["level_smoothed_se"].min() and close(_ta42[0], _tb42[0], 2e-2, 1e-6)))
_fx42 = np.array([[1.0, 10.0], [np.nan, np.nan], [3.0, 50.0], [5.0, 30.0]])
_gx42 = np.where(np.arange(8).reshape(4, 2) == 6, np.nan, _fx42)                        # and a NaN where y has a value
_hx42 = np.where(np.arange(8).reshape(4, 2) == 3, -9999.0, _fx42)                       # a code for a missing value where y has none
check("v2.12.42, reviews r2 and r3: what goes in the place of a value that is not used, a NaN or a number, is the mean of its own column where y has a value, and a NaN where "
      "y has a value stays",
      _try41(lambda: all(np.array_equal(ss._lc_unused(pd.DataFrame(z_), z_.copy(), np.array([False, True, False, False])),
                                        np.array([[1.0, 10.0], [3.0, 30.0], [3.0, 50.0], [5.0, 30.0]])) for z_ in (_fx42, _hx42))
             and np.isnan(ss._lc_unused(pd.DataFrame(_gx42), _gx42.copy(), np.array([False, True, False, False]))[3, 0])))
_wrong42 = []
for _f, _a in ((ss.unobserved_components, ()), (ss.level_change, ("2019-03", "2024-06"))):
    for _bad in (np.inf, -np.inf, "n/d"):                                                 # at a date where y has no value
        _xb = pd.Series(_x42[:, 0], index=_yp.index).astype(object if isinstance(_bad, str) else float)
        _xb.iloc[30] = _bad
        _wrong42.append(_says42("every value has to be a finite number, and a NaN is accepted only at a date where y has no value", _f, _yp, *_a, exog=_xb))
    for _c in (0.07, 1.67, 7.0, 0.1 * 3, -4.1):
        for _w in (False, True):
            _xb = pd.Series(_c, index=_yp.index)
            if _w:
                _xb[_yp.isna()] = np.nan
            _wrong42.append(_says42(_still42("'x1'"), _f, _yp, *_a, exog=_xb))
    _wrong42.append(_says42("NaN is accepted where y has no value", _f, _yp, *_a, exog=_x42[:-1]))
    _xb = pd.Series(1e9 + np.arange(_n) % 2, index=_yp.index)                             # moves by a billionth of its size: not constant
    _wrong42.append(not _says42("exog", _f, _yp, *_a, exog=_xb))
_rate42 = np.random.default_rng(4208).normal(0.05, 0.01, _n)
_yr42 = pd.Series(np.cumsum(np.random.default_rng(4209).normal(0, 0.3, _n)) + 100 * _rate42 + np.random.default_rng(4210).normal(size=_n), index=_yp.index).where(_yp.notna())
_put42 = []
for _bad in (None, np.nan, -9999.0, 99999.0, 0.0):
    _xb = pd.Series(_rate42, index=_yp.index)
    if _bad is not None:
        _xb[_yr42.isna()] = _bad
    _put42.append([(r_["table"]["estimate"].tolist(), r_["loglik"], r_["states"].to_numpy().tolist()) if r_ else None for r_ in (_uc42(_yr42, exog=_xb), _uc42(_yr42, exog=_xb, ar=1))]
                  + [_try41(lambda: [_lc(_yr42, "2019-03", "2024-06", exog=_xb)[k_] for k_ in ("estimate", "se", "ci_low", "ci_high")])])
check("v2.12.42, review r3: what stands in exog where y has no value (the true value, NaN, -9999, 99999 or 0 at the four dates) changes nothing in unobserved_components, with "
      "and without a latent AR, and in level_change, bit for bit; the coefficient of a rate, 100, comes out within three standard errors (with -9999 it was that of the start)",
      None not in _put42[0] and all(repr(p_) == repr(_put42[0]) for p_ in _put42[1:])
      and _try41(lambda: abs(_uc42(_yr42, exog=_rate42)["table"].loc["beta.x1", "estimate"] - 100) <= 3 * _uc42(_yr42, exog=_rate42)["table"].loc["beta.x1", "se"]))
_idx42 = 100 * 1.005 ** np.arange(_n + 1)
_made42 = {"growth rate": np.diff(_idx42) / _idx42[:-1], "log difference": np.diff(np.log(_idx42)), "difference of a trend": np.diff(0.37 * np.arange(_n + 1))}
_flat42 = [_says42(_still42(w_), f_, _yp, *a_, exog=np.column_stack(c_)) for f_, a_ in ((ss.unobserved_components, ()), (ss.level_change, ("2019-03", "2024-06")))
           for m_ in (*_made42.values(), np.full(_n, 7.0)) for w_, c_ in (("'x1'", (m_,)), ("'x2'", (_x42[:, 0], m_)), ("'x1'", (m_, _x42[:, 0])))]
check("v2.12.42, review r3: a constant that comes out of a calculation (the growth rate of an index that grows at a fixed rate, its difference of logs, the difference of a linear "
      "trend; none is constant to the last digit) is refused by both functions, alone and next to a column that moves, and a column of small numbers that moves is not",
      min(np.ptp(m_) for m_ in _made42.values()) > 0 and all(_flat42) and bool(_uc42(_y42, exog=1e-13 * _x42[:, 0])), _flat42)
def _gls42(r_, y_, A_):
    """The last coefficient and its standard error by generalized least squares on dense matrices, at the variances of the table of r_ (level, slope and error)."""
    n_, T_, ob_ = len(y_), r_["table"]["estimate"], ~np.isnan(y_)
    L_ = np.tril(np.ones((n_, n_)), -1)                                                    # a walk from zero, and a walk of walks
    V_ = T_["sigma2.irregular"] * np.eye(n_) + T_.get("sigma2.level", 0.0) * L_ @ L_.T + T_.get("sigma2.trend", 0.0) * (L_ @ L_) @ (L_ @ L_).T
    if "ar.L1" in T_.index:
        V_ = V_ + T_["sigma2.ar"] / (1 - T_["ar.L1"] ** 2) * T_["ar.L1"] ** np.abs(np.subtract.outer(np.arange(n_), np.arange(n_)))
    Q_ = np.linalg.solve(np.linalg.cholesky(V_[np.ix_(ob_, ob_)]), np.column_stack([A_[ob_], y_[ob_]]))
    g_ = np.linalg.norm(Q_[:, :-1], axis=0)
    C_ = np.linalg.inv((Q_[:, :-1] / g_).T @ (Q_[:, :-1] / g_))
    return float((C_ @ (Q_[:, :-1] / g_).T @ Q_[:, -1])[-1] / g_[-1]), float(np.sqrt(C_[-1, -1]) / g_[-1])


def _holds42(r_, res_, kept_, cov_):
    """Whether cov_ inverts the information of the fit in the directions of the coefficients that the data determine, and the table has its square roots in the units of y."""
    H_ = np.asarray(res_.model.opg_information_matrix(res_.params, transformed=True, includes_fixed=True, approx_complex_step=True, approx_centered=False)) * res_.nobs_effective
    nm_, u_, sd_ = res_.model.param_names, r_["used"]["scale"], iter(r_["used"]["exog_scale"])
    ib_ = [i_ for i_, q_ in enumerate(nm_) if q_.startswith("beta.")]
    B_ = np.eye(len(H_)) if kept_ is None else np.column_stack([np.delete(np.eye(len(H_)), ib_, axis=1), np.eye(len(H_))[:, ib_] @ kept_])
    M_, d_ = B_.T @ H_ @ B_, np.sqrt(np.diag(B_.T @ H_ @ B_))
    unit_ = np.array([u_ ** 2 if q_.startswith("sigma2.") else u_ / next(sd_) if q_.startswith("beta.") else 1.0 for q_ in nm_])
    gone_ = np.array([q_.startswith("beta.") and not np.allclose(B_[i_] @ B_[i_], 1, atol=1e-6) for i_, q_ in enumerate(nm_)])
    want_ = np.where(gone_, np.nan, np.sqrt(np.diag(cov_)) * unit_)
    return bool(np.abs((M_ / np.outer(d_, d_)) @ ((B_.T @ cov_ @ B_) * np.outer(d_, d_)) - np.eye(len(M_))).max() < 1e-4 and np.allclose(r_["table"]["se"], want_, rtol=1e-6, equal_nan=True))


_end42 = np.cumsum(np.random.default_rng(4211).normal(0, 0.3, 90)) + np.random.default_rng(4212).normal(size=90)
_two42 = np.column_stack([100 + np.cumsum(np.random.default_rng(4213).normal(size=90)), np.random.default_rng(4214).normal(0.05, 0.01, 90)])
_end42 = _end42 + 0.2 * _two42[:, 0] + 60 * _two42[:, 1]
_end42[[0, 1, 40, 41, 42, 88, 89]] = np.nan                                                # no value at the two ends and in the middle
_mod42 = {"local level": {}, "fixed seasonal": {"seasonal": 4, "stochastic_seasonal": False}, "moving seasonal": {"seasonal": 4}, "constant": {"trend": "constant"}, "ar": {"ar": 1},
          "drift": {"trend": "local level with drift"}, "slope": {"trend": "local linear trend"}, "smooth": {"trend": "smooth trend"}}
_same42b = {}
for _nm, _kw in _mod42.items():
    _all = []
    for _bad in (None, np.nan, -9999.0, 1e6):
        _xb = _two42.copy()
        if _bad is not None:
            _xb[np.isnan(_end42)] = (_bad, 7.0)
        _r = _uc42(_end42, exog=_xb, **_kw)
        _all.append(repr((_r["table"].to_numpy().tolist(), _r["loglik"], _r["states"].to_numpy().tolist(), _r["used"]["exog_scale"], [w_["message"] for w_ in _r["warnings"]])) if _r else None)
    _same42b[_nm] = None not in _all and len(set(_all)) == 1
check("v2.12.42, review r4: in each of eight models, with two regressors and no value of y at the two ends and in the middle, what stands in exog at those dates changes nothing (the "
      "table, the likelihood, the states, the scale and the findings, bit for bit)", len(_same42b) == 8 and all(_same42b.values()), _same42b)
_rest42 = np.column_stack([_two42[:, 0], np.where(np.isnan(_end42), -9999.0, 18.0)])
_fut42 = np.column_stack([_two42[:, 0], np.r_[np.full(80, 13.75), 13.75 - 0.25 * np.arange(1, 11)]])
_enf42 = np.where(np.arange(90) >= 80, np.nan, _end42)
check("v2.12.42, review r4: a column that does not move where y has a value is refused in each of the eight models and in level_change, whatever stands at the other dates (-9999; a "
      "rate that only changes in future dates), and so is one that repeats another there; the message says at which dates, and what to do",
      all(_says42(_still42("'x2'"), ss.unobserved_components, y_, exog=x_, **k_) for k_ in _mod42.values() for y_, x_ in ((_end42, _rest42), (_enf42, _fut42)))
      and all(_says42("subtract its mean first", f_, _end42, *a_, exog=_rest42)
              and _says42("exog columns are collinear or nearly so at the dates where y has a value", f_, _end42, *a_,
                          exog=np.column_stack([_two42[:, 0], np.where(np.isnan(_end42), 3.0, _two42[:, 0])]))
              for f_, a_ in ((ss.unobserved_components, ()), (ss.level_change, (5, 80))))
      and _says42(_still42("'x1'"), ss.unobserved_components, _end42, exog=1 + 5e-11 * (np.arange(90) % 2))
      and not _says42("exog", ss.unobserved_components, _end42, exog=1 + 1e-9 * (np.arange(90) % 2))
      and _says42("y is constant (or has fewer than two observed values)", ss.unobserved_components, np.full(90, np.nan), exog=_two42))


_many42 = pd.DataFrame({f"m{j_:02d}": (np.arange(90) == d_).astype(float) for j_, d_ in enumerate((0, 1, 40, 41, 42, 88, 89))}).assign(walk=_two42[:, 0])
check("v2.12.42, review r5: that refusal names the columns in both functions, the first five of seven; and y with no value at all is told of y, also when exog has a NaN",
      all(_says42("in columns 'm00', 'm01', 'm02', 'm03', 'm04' and 2 more (a dummy of a date", f_, _end42, *a_, exog=_many42)
          and _says42("in columns 'm05', 'm06' (a dummy", f_, _end42, *a_, exog=_many42[["walk", "m05", "m06"]])
          and _says42("y is constant (or has fewer than two observed values)", f_, np.full(90, np.nan), *a_, exog=np.where(np.arange(90) == 3, np.nan, _two42[:, 0]))
          for f_, a_ in ((ss.unobserved_components, ()), (ss.level_change, (5, 80)))))


def _free42(y_, x_, slope_, period_):
    """What can change with the fit at the observed dates the same, by another route: other columns (a dummy for each season and no column of ones, the row number, the
    regressors as given), and a quantity is fixed by the data when its row adds nothing to the rank of those columns."""
    n_, ob_, p_ = len(y_), ~np.isnan(y_), max(period_, 1)
    M_ = np.column_stack([np.eye(p_)[np.arange(n_) % p_]] + [np.arange(n_)[:, None]] * slope_ + ([x_] if x_ is not None else []))[ob_]
    g_ = np.linalg.norm(M_, axis=0) + (np.linalg.norm(M_, axis=0) == 0)                    # a season never observed has a column of zeros
    I_, rank_ = np.eye(M_.shape[1]), lambda A_: np.linalg.matrix_rank(A_, tol=1e-7)
    free_ = lambda f_: bool(rank_(np.vstack([M_ / g_, f_ / g_ / np.linalg.norm(f_ / g_)])) > rank_(M_ / g_))  # noqa: E731
    first_ = np.where(np.arange(len(I_)) < p_, 1 / p_, 0.0)                                # the level at the first date: the mean over the seasons, regressors at zero
    last_ = first_ + ((n_ - 1) * I_[p_] if slope_ else 0)
    return (["the level"] * (free_(first_) or free_(last_)) + ["the slope"] * (slope_ and free_(I_[p_]))
            + ["the seasonal pattern"] * (period_ > 0 and any(free_(I_[j_] - first_) for j_ in range(period_)))
            + [f"the coefficient of 'x{j_ + 1}'" for j_ in range(0 if x_ is None else x_.shape[1]) if free_(I_[p_ + slope_ + j_])])


_g42r, _agree42 = np.random.default_rng(4215), []
for _i in range(500):
    _nn, _pp, _sl = int(_g42r.integers(14, 40)), int(_g42r.choice([0, 4, 7])), bool(_g42r.integers(2))
    _yy = np.where(_g42r.random(_nn) < _g42r.choice([0.1, 0.5]), np.nan, _g42r.normal(size=_nn))
    _tt = np.arange(_nn)
    _cand = [_g42r.normal(3, 1, _nn), 2.0 * _tt + 5, (_tt % 4 == 1).astype(float), (_tt % 7 == 2).astype(float), _tt ** 2.0, np.cos(np.pi * _tt / 2), (_tt % 7 == 2) * 1.0 - (_tt % 7 == 5)]
    _xx = np.column_stack([_cand[j_] for j_ in _g42r.choice(7, int(_g42r.integers(1, 4)), replace=False)]) if _g42r.random() < 0.8 else None
    _ob = ~np.isnan(_yy)
    if _ob.sum() < 4 or (_xx is not None and (np.ptp(_xx[_ob], axis=0) == 0).any()):
        continue
    _agree42.append((_free42(_yy, _xx, _sl, _pp), _try41(lambda: ss._uc_apart(_xx, np.isnan(_yy), "local linear trend" if _sl else "constant", _pp,
                                                                              [f"x{j_ + 1}" for j_ in range(0 if _xx is None else _xx.shape[1])])[0])))
_kinds42 = {" ".join(w_[:-4] if "coef" in w_ else w_ for w_ in a_) for a_, _ in _agree42}
check("v2.12.42, reviews r4 and r5: what the dates do not determine among the level, the slope, the seasonal pattern and each coefficient, by name, in 500 random designs (the ones with a "
      "column that does not move left out), against the rank of other columns for the same model; 60 or more designs of each answer, and among the ones with a name, 10 or more where the "
      "level is not in it, and as many where a coefficient is not", len(_agree42) > 300 and all(a_ == b_ for a_, b_ in _agree42)
      and 60 <= sum(bool(a_) for a_, _ in _agree42) <= len(_agree42) - 60 and sum(bool(a_) and "the level" not in a_ for a_, _ in _agree42) >= 10
      and sum("the level" in a_ and not any("coef" in w_ for w_ in a_) for a_, _ in _agree42) >= 10 and len(_kinds42) >= 8,
      (len(_agree42), sum(bool(a_) for a_, _ in _agree42), sum(a_ != b_ for a_, b_ in _agree42), _kinds42, [q_ for q_ in _agree42 if q_[0] != q_[1]][:3]))
_line42x, _mon42 = 3.0 * np.arange(90) + 5, (np.arange(90) % 4 == 2).astype(float)
_hole42 = np.where(np.arange(90) % 4 == 1, np.nan, _end42)
_wave42 = np.column_stack([np.sin(np.pi * np.arange(90) / 2), np.cos(np.pi * np.arange(90) / 2)])
_join42 = np.column_stack([_two42[:, 0], _line42x - _two42[:, 0]])                          # neither is a line; their sum is
_long42 = np.cumsum(np.random.default_rng(4217).normal(0, 0.3, 130)) + np.random.default_rng(4218).normal(size=130)
_apw42 = lambda r_: [w_ for w_ in r_["warnings"] if w_["message"].startswith("the dates where y has a value do not determine ")]  # noqa: E731
_ap42 = lambda r_: [(w_["level"], w_["message"].split(" do not determine ")[1]) for w_ in _apw42(r_)] if r_ else None  # noqa: E731
_des42 = {nm_: _uc42(y_, **k_) for nm_, y_, k_ in (
    ("constant, season never seen", _hole42, {"trend": "constant", "seasonal": 4, "stochastic_seasonal": False}), ("moving seasonal, season never seen", _hole42, {"seasonal": 4}),
    ("local level, season never seen", _hole42, {"seasonal": 4, "stochastic_seasonal": False}), ("constant, dummy of a season", _end42, {"trend": "constant", "seasonal": 4, "exog": _mon42}),
    ("slope, line", _end42, {"trend": "local linear trend", "exog": _line42x}), ("drift, line", _end42, {"trend": "local level with drift", "exog": _line42x}),
    ("smooth, line", _end42, {"trend": "smooth trend", "exog": _line42x}), ("slope, line that is zero halfway", _end42, {"trend": "local linear trend", "exog": np.arange(90) - 44.5}),
    ("slope, a line but for a millionth", _end42, {"trend": "local linear trend", "exog": _line42x + np.random.default_rng(4220).normal(0, 1e-6, 90)}),
    ("slope, two that make a line", _end42, {"trend": "local level with drift", "exog": _join42}),
    ("season never seen and a walk", _hole42, {"seasonal": 4, "stochastic_seasonal": False, "exog": _two42[:, 0]}), ("waves of the season", _end42, {"seasonal": 4, "stochastic_seasonal": False, "exog": _wave42}),
    ("latent AR, dummy of a month, 130 dates", _long42, {"ar": 1, "seasonal": 12, "exog": (np.arange(130) % 12 == 0).astype(float)}),
    ("local level, line", _end42, {"exog": _line42x}), ("constant, dummy with no seasonal", _end42, {"trend": "constant", "exog": _mon42}), ("slope, two", _end42, {"trend": "local linear trend", "exog": _two42}),
    ("slope and seasonal", _end42, {"trend": "local linear trend", "seasonal": 4}), ("slope, square", _end42, {"trend": "local linear trend", "exog": _line42x ** 2}),
    ("slope, almost a line", _end42, {"trend": "local linear trend", "exog": _line42x + np.random.default_rng(4216).normal(0, 0.5, 90)}))}
_got42 = {k_: _ap42(r_) for k_, r_ in _des42.items()}
_lv42, _ls42, _lr42 = "the level", "the seasonal pattern", "the coefficient of 'x1'"
_exp42 = {"constant, season never seen": f"{_lv42} and {_ls42}", "moving seasonal, season never seen": f"{_lv42} and {_ls42}", "local level, season never seen": f"{_lv42} and {_ls42}",
          "constant, dummy of a season": f"{_lv42}, {_ls42} and {_lr42}", "slope, line": f"{_lv42}, the slope and {_lr42}", "drift, line": f"{_lv42}, the slope and {_lr42}",
          "smooth, line": f"{_lv42}, the slope and {_lr42}", "slope, line that is zero halfway": f"{_lv42}, the slope and {_lr42}", "slope, a line but for a millionth": f"{_lv42}, the slope and {_lr42}", "slope, two that make a line": f"{_lv42}, the slope, {_lr42} and the coefficient of 'x2'",
          "season never seen and a walk": f"{_lv42} and {_ls42}", "waves of the season": f"{_ls42}, {_lr42} and the coefficient of 'x2'",
          "latent AR, dummy of a month, 130 dates": f"{_lv42}, {_ls42} and {_lr42}"}
check("v2.12.42, reviews r4 and r5: then unobserved_components gives one WARNING, in every model, with the names of what is not determined (a season never observed, the dummy of a season "
      "next to the seasonal, also with a latent AR and 130 dates, a straight line next to a slope, two regressors that only together are one), and none when the same regressor is next to "
      "nothing that reproduces it", _got42 == {k_: [("warning", _exp42[k_] + ": other values of them fit y equally well")] if k_ in _exp42 else [] for k_ in _got42}, _got42)
_still42w = _uc42(_end42, seasonal=4, stochastic_seasonal=False)
check("v2.12.42, review r5: what to do is said word for word; and what the WARNING does not name is the same without the regressors that caused it: the level next to the two waves of the "
      "season stays within a hundredth of its standard error, and the coefficient of a walk, with a season never observed, is that of the seasons as dummies by least squares at those variances",
      all(w_["action"] == ("report none of these from this fit, nor a band or a standard error of them (the coefficients, the slope and the level that are not named here are determined). A season that is never observed, a regressor "
                           "that the seasonal pattern reproduces and, in a model with a slope, a regressor that is a straight line have this effect: fit without the seasonal, without the "
                           "slope or without that regressor, or get the dates that are missing") for k_ in _exp42 for w_ in _apw42(_des42[k_]))
      and _try41(lambda: np.abs(_des42["waves of the season"]["states"]["level_smoothed"] - _still42w["states"]["level_smoothed"]).max()
                 <= 1e-2 * _still42w["states"]["level_smoothed_se"].min())
      and _try41(lambda: close(_des42["season never seen and a walk"]["table"].loc["beta.x1", "estimate"], _gls42(
          _des42["season never seen and a walk"], _hole42, np.column_stack([np.eye(4)[np.arange(90) % 4][:, [0, 2, 3]], _two42[:, 0]]))[0], 1e-2)))
_settle42 = "settle first what the warning on the dates where y has a value says, and read the bands of the fit that comes out of it"
check("v2.12.42, review r5: with a constant level and that WARNING the NOTICE on the bands sends to it and does not say that least squares gives the level; without it, it does",
      _try41(lambda: [[w_["action"] for w_ in r_["warnings"] if w_["message"].startswith("the bands of the states")] for r_ in (
          _uc42(_end42, trend="constant", seasonal=4, stochastic_seasonal=False, exog=40 * _mon42), _uc42(_end42, trend="constant", seasonal=4, stochastic_seasonal=False, exog=_two42))]
          == [[_settle42], [_ACT42c]]))
_sd42 = []
for _i, _tr in enumerate(("local linear trend", "local linear trend", "smooth trend", "local level with drift", "local level")):
    _g = np.random.default_rng([4219, _i])                                                  # a year with four decimals: almost a straight line, and no effect
    _yy = 100 + 0.3 * np.arange(120) + np.cumsum(_g.normal(0, 0.3, 120)) + _g.normal(size=120)
    _xx = np.round(2011 + np.arange(120) / 12, 4)
    _r = _uc42(_yy, trend=_tr, exog=_xx)
    _sd42.append(_try41(lambda: float(_r["table"].loc["beta.x1", "se"] / _gls42(_r, _yy, np.column_stack([np.ones(120)] + [np.arange(120) / 120] * (_tr != "local level") + [_xx - _xx.mean()]))[1])))
check("v2.12.42, review r5: the standard error of the coefficient of a regressor with a trend is that of generalized least squares on dense matrices at the same variances (0.8 to 1.25 of "
      "it) in five series, with a variance at zero too (the pseudo-inverse of the information left it at 1e-11 of that, with p = 0)", all(0.8 <= q_ <= 1.25 for q_ in _sd42), _sd42)
# --- review r6: the coefficients against generalized least squares, and what is said of them
def _case42(seed_, n_, x_, trend_="local level", ar_=0, period_=0, hole_=False):
    """A series with a walk, noise and, when asked, a slope, a latent AR(1) of 0.7 and a seasonal of 4; the regressor x_; the columns of the fixed part with it last."""
    g_, t_ = np.random.default_rng([4230, seed_, n_]), np.arange(n_)
    y_ = 50 + np.cumsum(g_.normal(0, 0.3, n_)) + g_.normal(size=n_) + 0.03 * t_ * (trend_ != "local level")
    if ar_:
        e_, a_ = g_.normal(0, 0.8, n_), np.zeros(n_)
        for i_ in range(1, n_):
            a_[i_] = 0.7 * a_[i_ - 1] + e_[i_]
        y_ = y_ + a_
    c_ = {"pulse": (t_ == n_ // 2) * 1.0, "step": (t_ >= n_ // 2) * 1.0, "walk": np.cumsum(g_.normal(size=n_)), "year": np.round(2011 + t_ / 12, 4), "noise": g_.normal(size=n_)}[x_]
    y_ = y_ + (np.array([1, -1, 2, -2.0])[t_ % 4] if period_ else 0) + (5 * c_ if x_ in ("pulse", "step") else 0)
    if hole_:
        y_[[3, 4, 5, n_ - 7]] = np.nan
    A_ = [np.eye(period_)[t_ % period_]] if period_ else [np.ones((n_, 1))]
    return y_, c_, np.column_stack(A_ + [t_[:, None] / n_] * (trend_ != "local level") + [(c_ - c_.mean())[:, None]])


_fc42 = lambda r_, w_: [q_ for q_ in r_["warnings"] if w_ in q_["message"]]  # noqa: E731
_far42, _off42 = "the standard error of a coefficient in the table is far from its own", "the search stopped away from the best coefficients"
_cf42 = []
for _i, (_nn, _x1, _kw) in enumerate((
        (60, "pulse", {}), (120, "pulse", {"ar": 1}), (150, "step", {"seasonal": 4, "stochastic_seasonal": False}), (120, "pulse", {"trend": "local linear trend"}), (300, "pulse", {}),
        (60, "walk", {}), (120, "walk", {"ar": 1}), (150, "walk", {"seasonal": 4, "stochastic_seasonal": False}), (120, "noise", {"trend": "smooth trend"}), (300, "walk", {"trend": "local level with drift"}),
        (60, "year", {"trend": "local linear trend"}), (120, "year", {"trend": "smooth trend"}), (300, "year", {"trend": "local linear trend"}))):
    _yy, _xx, _aa = _case42(_i, _nn, _x1, _kw.get("trend", "local level"), _kw.get("ar", 0), _kw.get("seasonal") or 0, hole_=_i % 3 == 1)
    _r = _uc42(_yy, exog=pd.Series(_xx, name="z"), **_kw)
    _cf42.append((_nn, _x1, _kw, _r, _try41(lambda: _gls42(_r, _yy, _aa))))
_of42 = lambda r_, g_: f"'z': {g_[0]:.4g}, standard error {g_[1]:.3g}, p = {math.erfc(abs(g_[0] / g_[1]) / 2 ** 0.5):.2g}"  # noqa: E731
_ok42 = [(n_, x_, sorted(k_), bool(r_) and bool(g_) and abs(r_["table"].loc["beta.z", "estimate"] - g_[0]) <= 0.02 * g_[1] and not _fc42(r_, _off42),
          bool(r_) and bool(g_) and (r_["table"].loc["beta.z", "se"] / g_[1])) for n_, x_, k_, r_, g_ in _cf42]
check("v2.12.42, review r6: the coefficient is that of generalized least squares on dense matrices at the same variances (a fiftieth of its standard error) in thirteen series: the dummy of "
      "one date, a step, a walk, noise and a year with four decimals, with a latent AR, a fixed seasonal, a slope and dates with no value", all(q_[3] for q_ in _ok42), _ok42)
check("v2.12.42, review r6: where the standard error of the table is more than 1.5 times that one, or less than two thirds (the dummy of one date), a NOTICE gives the coefficient, the standard "
      "error and the p of generalized least squares, those of the dense matrices; elsewhere there is none",
      _try41(lambda: all([(w_["level"], w_["message"].split(" gives ")[1]) for w_ in _fc42(r_, _far42)]
                         == ([("notice", f"{_of42(r_, g_)} (the table has {r_['table'].loc['beta.z', 'se']:.3g})")] if not 1 / 1.5 <= r_["table"].loc["beta.z", "se"] / g_[1] <= 1.5 else [])
                         for *_, r_, g_ in _cf42))
      and sum(bool(r_) and len(_fc42(r_, _far42)) for *_, r_, _ in _cf42) >= 4 and not any(_fc42(r_, _far42) for _, x_, _, r_, _ in _cf42 if r_ and x_ in ("walk", "noise", "year")),
      [(x_, q_[4], [w_["message"][-90:] for w_ in _fc42(r_, _far42)]) for (_, x_, _, r_, _), q_ in zip(_cf42, _ok42) if r_])
_g = np.random.default_rng(4231)
_rt42 = _g.normal(0.05, 0.01, 120)
_yc42 = np.cumsum(_g.normal(0, 0.3, 120)) + 100 * _rt42 + _g.normal(size=120)
_cd42 = pd.DataFrame({"rate": np.where(np.arange(120) == 60, -9999.0, _rt42), "d60": (np.arange(120) == 60) * 1.0})
_cr42, _cn42b = _uc42(_yc42, exog=_cd42), _uc42(np.where(np.arange(120) == 60, np.nan, _yc42), exog=_cd42[["rate"]])
check("v2.12.42, review r6 (SS-17): with -9999 in a rate at a date where y has a value and the dummy of that date, the coefficient of the rate is the one of the fit without that date (it was "
      "that of the start of the search), and `fallbacks` says that the start from generalized least squares was better",
      _try41(lambda: abs(_cr42["table"].loc["beta.rate", "estimate"] - _cn42b["table"].loc["beta.rate", "estimate"]) <= 0.02 * _cn42b["table"].loc["beta.rate", "se"]
             and any("generalized least squares reached a higher likelihood" in f_ for f_ in _cr42["used"]["fallbacks"]) and not _fc42(_cr42, _off42)),
      bool(_cr42) and bool(_cn42b) and (_cr42["table"]["estimate"].to_dict(), _cn42b["table"]["estimate"].to_dict(), _cr42["used"]["fallbacks"]))
_g = np.random.default_rng([7, 300, 3, 6])                                                # two series where the search fails at its own maximum, and has to start from elsewhere
_ys42 = 100 + 0.05 * np.arange(300) + np.cumsum(_g.normal(0, 0.3, 300)) + _g.normal(size=300)
_xs42 = 100 * np.exp(np.cumsum(0.0004 + 0.0002 * _g.normal(size=1200)[900:]))
_g = np.random.default_rng([5, 1000, 1, 4])
_yl42 = 50 + 0.03 * np.arange(1000) + np.cumsum(_g.normal(0, 0.3, 1000)) + _g.normal(size=1000)
_st42 = [(_uc42(y_, trend="local linear trend", exog=pd.Series(x_, name="z")), y_, np.column_stack([np.ones(len(y_)), np.arange(len(y_)) / len(y_), x_ - x_.mean()]))
         for y_, x_ in ((_ys42, _xs42), (_yl42, np.round(2011 + np.arange(1000) / 12, 2)))]
check("v2.12.42, review r6: a price index in 300 dates and a year with two decimals in 1000, next to a slope, where the first new start ends in an abnormal line search: the coefficient is that of "
      "generalized least squares on dense matrices (a fiftieth of its standard error), and the fit converged",
      _try41(lambda: all(r_["converged"] and abs(r_["table"].loc["beta.z", "estimate"] - g_[0]) <= 0.02 * g_[1] and not _fc42(r_, _off42) and r_["used"]["fallbacks"] != []
                         for r_, g_ in ((r_, _gls42(r_, y_, A_)) for r_, y_, A_ in _st42))), [bool(r_) and (r_["converged"], r_["used"]["fallbacks"]) for r_, *_ in _st42])
_keepg42 = ss._uc_gls
ss._uc_gls = lambda *a_: (lambda g_: (g_[0] + 0.5 * g_[1], *g_[1:]))(_keepg42(*a_))
_aw42 = _uc42(_cf42[5][3]["innovations"].index.to_numpy() * 0.0 + _case42(5, 60, "walk")[0], exog=pd.Series(_case42(5, 60, "walk")[1], name="z")) if _cf42[5][3] else None
ss._uc_gls = _keepg42
check("v2.12.42, review r6: a coefficient that stays half a standard error from the best one gets a WARNING with the best one, and not to report the table; a search that does not reach a "
      "higher likelihood changes nothing",
      bool(_aw42) and np.array_equal(_aw42["table"]["estimate"], _cf42[5][3]["table"]["estimate"]) and _aw42["loglik"] == _cf42[5][3]["loglik"] and [(w_["level"], w_["action"].split(":")[0]) for w_ in _fc42(_aw42, _off42)] == [("warning", "do not report the coefficients of the table, nor the level")]
      and _try41(lambda: "'z': " + f"{_cf42[5][4][0] + 0.5 * _cf42[5][4][1]:.3g}"[:5] in _fc42(_aw42, _off42)[0]["message"]), bool(_aw42) and [w_["message"] for w_ in _fc42(_aw42, _off42)])

# the standard errors of the table, in the units of y, against what makes a matrix the inverse of the information
_rec42, _keepc42 = [], ss._uc_cov
def _spy42(res_, kept_):
    _rec42.append((res_, kept_, _keepc42(res_, kept_)))
    return _rec42[-1][2]


ss._uc_cov = _spy42
_inv42 = []
for _i, (_nn, _xs, _kw) in enumerate((
        (60, (), {"trend": "smooth trend", "ar": 2}), (300, (), {"trend": "local linear trend", "ar": 1}), (120, (), {"seasonal": 4}), (60, ("walk", "noise"), {}), (300, ("walk", "noise", "step"), {"seasonal": 4}),
        (120, ("year",), {"trend": "local linear trend", "seasonal": 4}), (150, ("year", "walk"), {"trend": "smooth trend", "ar": 1}), (60, ("line", "walk"), {"trend": "local level with drift"}))):
    _yy = _case42(20 + _i, _nn, "walk", _kw.get("trend", "local level"), _kw.get("ar", 0), _kw.get("seasonal") or 0)[0]
    _xx = pd.DataFrame({c_: 3.0 * np.arange(_nn) + 5 if c_ == "line" else _case42(40 + _i, _nn, c_)[1] for c_ in _xs}) if _xs else None
    _rec42.clear()
    _r = _uc42(_yy, exog=_xx, **_kw)
    _inv42.append((_nn, _xs, sorted(_kw), _try41(lambda: _holds42(_r, *_rec42[0]))) if _r and _rec42 else (_nn, _xs, sorted(_kw), False))
ss._uc_cov = _keepc42
check("v2.12.42, reviews r5 and r6: in eight models (no regressor to three, with a latent AR of order 1 and 2, a seasonal that moves, slopes, 60 to 300 dates, a straight line among the regressors) the "
      "covariance is the inverse of the information in the directions that the data determine (the product is the identity, in units of its diagonal), and the table has its square roots in the units of y; "
      "a coefficient that the data do not determine has no standard error", all(q_[3] is True for q_ in _inv42), _inv42)
_lw42 = [(_uc42(y_, exog=pd.DataFrame({"line": 3.0 * np.arange(60) + 5, "walk": x_}), trend="local level with drift"), _uc42(y_, exog=pd.DataFrame({"walk": x_}), trend="local level with drift"))
         for y_, x_, _ in (_case42(60 + j_, 60, "walk", "local level with drift") for j_ in range(6))]
_mo42 = pd.DataFrame({f"m{j_:02d}": (np.arange(90) % 12 == j_).astype(float) for j_ in range(1, 12)}).assign(walk=_two42[:, 0])
_mm42 = _uc42(_end42, seasonal=12, stochastic_seasonal=False, exog=_mo42), _uc42(_end42, seasonal=12, stochastic_seasonal=False, exog=_mo42[["walk"]])
_jj42 = pd.DataFrame({"a": _two42[:, 0], "b": _line42x - _two42[:, 0], "z": _two42[:, 0] + np.random.default_rng(4232).normal(size=90)})
_jo42 = _uc42(_end42, trend="local level with drift", exog=_jj42), _uc42(_end42, trend="local level with drift", exog=_jj42[["a", "z"]])
check("v2.12.42, review r6: the coefficient that the WARNING does not name has the standard error it has without the regressors that caused it (5%; the others made it up to 2.5 times as large): a walk "
      "next to a straight line with a slope in six series of 60 dates, a walk next to eleven dummies of months with the seasonal, and a regressor close to one of two that only together are a line",
      _try41(lambda: all(close(a_["table"].loc[c_, "se"], b_["table"].loc[c_, "se"], 0.05) and close(a_["table"].loc[c_, "estimate"], b_["table"].loc[c_, "estimate"], 0.05, 0.02 * b_["table"].loc[c_, "se"])
                         for c_, prs_ in (("beta.walk", _lw42), ("beta.walk", [_mm42]), ("beta.z", [_jo42])) for a_, b_ in prs_)),
      _try41(lambda: [(a_["table"].loc[c_, ["estimate", "se"]].tolist(), b_["table"].loc[c_, ["estimate", "se"]].tolist()) for c_, prs_ in (("beta.walk", _lw42), ("beta.walk", [_mm42]), ("beta.z", [_jo42])) for a_, b_ in prs_]))
check("v2.12.42, review r6: that WARNING names all of them, also when they are many (the seasonal, the level and eleven dummies), and their standard errors, p and intervals are NaN",
      _try41(lambda: _ap42(_mm42[0]) == [("warning", "the level, the seasonal pattern, " + ", ".join(f"the coefficient of 'm{j_:02d}'" for j_ in range(1, 11))
                                          + " and the coefficient of 'm11': other values of them fit y equally well")]
             and _mm42[0]["table"].filter(like="beta.m", axis=0)[["se", "z", "p", "ci_low", "ci_high"]].isna().all().all() and np.isfinite(_mm42[0]["table"].loc["beta.walk", ["se", "p"]].astype(float)).all()))
_nochk42 = "no check of the innovations was made: the filter never leaves its start (some season is never observed), so every innovation is NaN"
_buf42 = io.StringIO()
with contextlib.redirect_stdout(_buf42):
    _sh42 = _try41(lambda: ss.unobserved_components(_hole42, seasonal=4))
check("v2.12.42, review r6: with a season that is never observed every innovation is NaN, and a WARNING says that no check was made (the printed line does not blame the lags); with every season observed "
      "there is none", all(bool(_des42[k_]) and _des42[k_]["innovations"].isna().all() and [w_["level"] for w_ in _fc42(_des42[k_], _nochk42)] == ["warning"]
                           for k_ in ("moving seasonal, season never seen", "local level, season never seen", "constant, season never seen"))
      and not any(_fc42(r_, _nochk42) for k_, r_ in _des42.items() if "never seen" not in k_) and bool(_sh42)
      and "robust Ljung-Box not computed (every innovation is NaN: see the findings)" in _buf42.getvalue())
_rep42 = pd.DataFrame(_two42, columns=["a", "a"])
check("v2.12.42, review r6: two columns of exog with the same name are refused by both functions, with the name",
      all(_says42("exog has more than one column with the name of column 'a': give each regressor its own name", f_, _end42, *a_, exog=_rep42) for f_, a_ in ((ss.unobserved_components, ()), (ss.level_change, (5, 80)))))
check("v2.12.42, review r2: in both functions, an infinite value or a text in exog is refused also where y has no value, a constant column is refused at any value "
      "(the SD of 0.07 repeated is not zero), with and without NaN, one that moves by a billionth of its size is not, and an array with other rows is told of the reindex",
      _yp.isna().iloc[30] and all(_wrong42), _wrong42)
_bd42 = pd.Series(_y42, index=pd.bdate_range("2024-01-01", periods=_n))
_hd42, _xd42 = _bd42.drop(_bd42.index[20:24]), pd.DataFrame(_x42, index=_bd42.index).drop(_bd42.index[20:24])
_cal42 = pd.bdate_range(_bd42.index[0], _bd42.index[-1])
_ad42 = _uc42(_hd42, exog=_xd42)
_do42 = _uc42(_hd42.reindex(_cal42), exog=_xd42.reindex(_cal42))
check("v2.12.42, review r1: what the NOTICE on dates says to do (reindex y to every date of its calendar, and exog with it), done, gives the fit with no "
      "such NOTICE", _try41(lambda: "(reindex y to every date of its calendar, and exog with it)" in _ix42(_ad42)[0]["action"] and _ix42(_do42) == []
                                                                and bool(np.isfinite(_ci42(_do42)).all())))
_nd42, _nn42, _nt42 = (_uc42(y_, **k_) for y_, k_ in (
    (_bd42.drop(_bd42.index[20]), {"seasonal": 5}), (pd.Series(_y42).drop(range(30, 40)), {}), (pd.Series(_y42, index=[f"t{j_}" for j_ in range(_n)]), {})))
_tk42 = "The function takes neighbouring rows as neighbouring dates"
check("v2.12.42 unobserved_components gives one NOTICE, the first of its warnings, when it read the index and the rows are not equally "
      "spaced (a business day missing, with the distances and the season that goes by position; row numbers with ten dropped) or "
      "when it did not read it (text), with what to do and what was measured",
      all(bool(r_) and len(_ix42(r_)) == 1 and r_["warnings"][0] is _ix42(r_)[0] and "the 95% band of the smoothed level next to the block held "
          "the true level in " in _ix42(r_)[0]["action"] and _ix42(r_)[0]["level"] == "notice" for r_ in (_nd42, _nn42, _nt42))
      and _ix42(_nd42)[0]["message"] == ("the dates of y are not equally spaced: neighbouring rows are from 1 to 4 days apart. " + _tk42
                                         + ", and the season of a row from its position (every 5 rows)")
      and _ix42(_nn42)[0]["message"] == ("the index of y is made of increasing numbers that are not equally spaced (steps from 1 to 11). " + _tk42)
      and _ix42(_nt42)[0]["message"] == ("the index of y (text) is not one that the function reads as dates, so it did not check whether a date "
                                         "is missing: it took the rows in the order given. " + _tk42),
      [bool(r_) and [w_["message"][:200] for w_ in _ix42(r_)] for r_ in (_nd42, _nn42, _nt42)])
_ns42 = [_uc42(_bd42.drop(_bd42.index[20]), **k_) for k_ in ({}, {"seasonal": 4}, {"seasonal": 12, "stochastic_seasonal": False})]
check("v2.12.42, review r1: that NOTICE comes whatever the seasonal, and says the period of the one in the model",
      [[w_["message"].split(_tk42)[1] for w_ in _ix42(r_)] if r_ else None for r_ in _ns42]
      == [[""], [", and the season of a row from its position (every 4 rows)"], [", and the season of a row from its position (every 12 rows)"]])
_same42 = [_uc42(y_) for y_ in (_y42, _yp, _bd42, pd.Series(_y42, index=pd.date_range("2019-01-31", periods=_n, freq=pd.offsets.MonthEnd())),
                                pd.Series(_y42, index=range(5, 5 + _n)), pd.DataFrame({"v": _y42}))]
check("v2.12.42 unobserved_components says nothing about an index it checked (none, months as periods and as dates, business days, a "
      "range that starts at 5, a DataFrame), and the fit is the same", all(bool(r_) and _ix42(r_) == [] for r_ in _same42)
      and len({r_["loglik"] for r_ in _same42 if r_}) == 1)

# ------------------------------------------------------------------ v2.12.42: detectable with an information of zero (SS-12)
_last42 = [_y42[:60].copy() for _ in range(3)]
for _i, _z in enumerate(_last42):                                                         # the last date has no value: the data say nothing of the last step
    _z[59] = np.nan
    _z *= (1.0, 3.7, 0.011)[_i]
_d42 = [_lc(z_, 58, 59, **k_) for z_ in _last42 for k_ in ({}, {"seasonal": 12}, {"exog": _x42[:60]})]
check("v2.12.42 level_change: where the data say nothing of a change (the last step, whose date has no value) `detectable` is infinite, "
      "whatever the rounding leaves of `information` (below 1e-9), alone, with a seasonal and with regressors, in three units",
      all(bool(r_) and r_["information"] < 1e-9 and r_["detectable"] == np.inf for r_ in _d42),
      [(r_["information"], r_["detectable"]) for r_ in _d42])
_lo42 = np.cumsum(np.random.default_rng(6).normal(0, 0.05 ** 0.5, 1000)) + np.random.default_rng(7).normal(size=1000)
_lo42[10:990] = np.nan                                                                    # two neighbouring dates in the middle of a long block: little information, not none
_il42 = _lc(_lo42, 500, 501)
check("v2.12.42 level_change, review r1: with an information of about a thousandth `detectable` is a number, that of its formula",
      bool(_il42) and 1e-4 < _il42["information"] < 1e-2 and np.isfinite(_il42["detectable"])
      and close(_il42["detectable"], _il42["se"] * (_st41.norm.ppf(0.975) + _st41.norm.ppf(0.8) * np.sqrt(_il42["information"])) / _il42["information"], 1e-9, 0),
      (_il42["information"], _il42["detectable"]) if _il42 else None)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
