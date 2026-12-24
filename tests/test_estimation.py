"""Tests for estimation.py (v2.0): generic MLE, trinity tests, NLS, delta method, bootstraps.

Benchmarks: Wooldridge, *Introductory Econometrics*, Example 17.1 (probit, MROZ) and Example 17.3
(Poisson, CRIME1); statsmodels as an independent implementation; exact algebraic identities;
Monte Carlo size of the wild cluster bootstrap with few clusters.

Run from the repository root:  python3 tests/test_estimation.py
Needs: statsmodels, scipy, wooldridge (pip install wooldridge).
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import optimize, stats
from scipy.special import gammaln

import estimation as est

try:
    import wooldridge as woo
except ImportError:  # pragma: no cover
    sys.exit("SKIP: install the `wooldridge` package (pip install wooldridge) to run these tests")

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info)


# ---------------------------------------------------------------------------------------------
# Poisson by hand — Wooldridge Example 17.3 (CRIME1, narr86)
# ---------------------------------------------------------------------------------------------
cr = woo.data("crime1")
xs = ["pcnv", "avgsen", "tottime", "ptime86", "qemp86", "inc86", "black", "hispan", "born60"]
X = sm.add_constant(cr[xs]).to_numpy(float)
y = cr["narr86"].to_numpy(float)
names = ["const"] + xs


def ll_pois(b, X, y):
    xb = X @ b
    return y * xb - np.exp(xb) - gammaln(y + 1)


def sc_pois(b, X, y):
    return (y - np.exp(X @ b))[:, None] * X


m_n = est.mle(ll_pois, np.zeros(X.shape[1]), args=(X, y), names=names, method="newton")
m_b = est.mle(ll_pois, np.zeros(X.shape[1]), args=(X, y), names=names, method="bfgs")
sm_p = sm.Poisson(y, X).fit(disp=0)
book = {"const": -0.600, "pcnv": -0.402, "avgsen": -0.024, "tottime": 0.024, "ptime86": -0.099,
        "qemp86": -0.038, "inc86": -0.0081, "black": 0.661, "hispan": 0.500, "born60": -0.051}
check("W17.3 Poisson coefficients match the book",
      all(abs(m_n["params"][k] - v) < 0.0011 for k, v in book.items()),
      f"black {m_n['params']['black']:.3f}, pcnv {m_n['params']['pcnv']:.3f}")
check("Poisson: Newton = BFGS = statsmodels (coefficients)",
      np.allclose(m_n["params"], sm_p.params, atol=1e-5) and np.allclose(m_b["params"], sm_p.params, atol=1e-4))
check("Poisson: Hessian SEs = statsmodels", np.allclose(m_n["table"]["se"], sm_p.bse, rtol=1e-4))
check("Poisson: log-likelihood = statsmodels", abs(m_n["loglik"] - sm_p.llf) < 1e-6)
m_s = est.mle(ll_pois, np.zeros(X.shape[1]), args=(X, y), names=names, cov_type="sandwich")
sm_r = sm.Poisson(y, X).fit(disp=0, cov_type="HC0")
check("Poisson QMLE sandwich SEs = statsmodels HC0", np.allclose(m_s["table"]["se"], sm_r.bse, rtol=1e-3))
m_a = est.mle(ll_pois, np.zeros(X.shape[1]), args=(X, y), names=names, score=sc_pois)
check("analytic score gives the same estimates and SEs",
      np.allclose(m_a["params"], m_n["params"], atol=1e-6) and np.allclose(m_a["table"]["se"], m_n["table"]["se"], rtol=1e-4))
m_c = est.mle(ll_pois, np.zeros(X.shape[1]), args=(X, y), names=names, cov_type="cluster",
              cluster=np.arange(len(y)))
n = len(y)
check("one observation per cluster: clustered = sandwich x n/(n-1)",
      np.allclose(np.diag(m_c["cov"]), np.diag(m_s["cov"]) * n / (n - 1), rtol=1e-8))
check("overdispersed counts: sandwich SE of pcnv larger than Hessian SE",
      m_s["table"].loc["pcnv", "se"] > m_n["table"].loc["pcnv", "se"])

# ---------------------------------------------------------------------------------------------
# Probit by hand — Wooldridge Example 17.1 (MROZ, inlf)
# ---------------------------------------------------------------------------------------------
mz = woo.data("mroz")
pv = ["nwifeinc", "educ", "exper", "expersq", "age", "kidslt6", "kidsge6"]
Xp = sm.add_constant(mz[pv]).to_numpy(float)
yp = mz["inlf"].to_numpy(float)


def ll_probit(b, X, y):
    q = 2 * y - 1
    return stats.norm.logcdf(q * (X @ b))


pr = est.mle(ll_probit, np.zeros(Xp.shape[1]), args=(Xp, yp), names=["const"] + pv)
sm_pr = sm.Probit(yp, Xp).fit(disp=0)
bookp = {"const": 0.270, "nwifeinc": -0.012, "educ": 0.131, "exper": 0.123, "expersq": -0.0019,
         "age": -0.053, "kidslt6": -0.868, "kidsge6": 0.036}
check("W17.1 probit coefficients match the book",
      all(abs(pr["params"][k] - v) < 0.0011 for k, v in bookp.items()), f"kidslt6 {pr['params']['kidslt6']:.3f}")
check("probit SEs = statsmodels", np.allclose(pr["table"]["se"], sm_pr.bse, rtol=1e-3))

# ---------------------------------------------------------------------------------------------
# Trinity: H0 black = hispan = 0 in the Poisson model
# ---------------------------------------------------------------------------------------------
R = np.zeros((2, len(names)))
R[0, names.index("black")] = 1
R[1, names.index("hispan")] = 1
tri = est.trinity_test(ll_pois, np.zeros(len(names)), R, args=(X, y), unrestricted=m_n)
keep = [c for c in names if c not in ("black", "hispan")]
sm_rest = sm.Poisson(y, sm.add_constant(cr[[c for c in xs if c not in ("black", "hispan")]]).to_numpy(float)).fit(disp=0)
lr_sm = 2 * (sm_p.llf - sm_rest.llf)
check("LR statistic = 2(llf_u - llf_r) from statsmodels", abs(tri.loc["LR", "statistic"] - lr_sm) < 1e-4,
      f"LR {tri.loc['LR', 'statistic']:.3f}")
wald_sm = float(np.asarray(sm_p.wald_test(R, scalar=True).statistic))
check("Wald statistic = statsmodels wald_test", abs(tri.loc["Wald", "statistic"] - wald_sm) < 1e-3 * max(1, wald_sm))
check("restricted estimates satisfy R theta = 0", np.allclose(R @ tri.attrs["restricted_params"], 0, atol=1e-10))
check("LR, Wald and LM agree in a large sample (within 10%)",
      tri["statistic"].max() / tri["statistic"].min() < 1.10, tri["statistic"].round(2).to_dict())
check("all three reject H0 at 1%", (tri["p"] < 0.01).all())

# ---------------------------------------------------------------------------------------------
# NLS
# ---------------------------------------------------------------------------------------------
w1 = woo.data("wage1")
Xw = sm.add_constant(w1[["educ", "exper", "tenure"]]).to_numpy(float)
nl = est.nls(lambda b, X: X @ b, np.zeros(4), np.log(w1["wage"]).to_numpy(), args=(Xw,))
ols = sm.OLS(np.log(w1["wage"]).to_numpy(), Xw).fit(cov_type="HC1")
check("NLS with a linear f = OLS (coefficients)", np.allclose(nl["params"], ols.params, atol=1e-7))
check("NLS HC1 SEs = statsmodels OLS HC1", np.allclose(nl["table"]["se"], ols.bse, rtol=1e-5))

rng = np.random.default_rng(11)
xx = rng.uniform(0, 3, 2000)
yy = 2.0 * np.exp(0.7 * xx) + rng.normal(0, 1 + xx, 2000)          # heteroskedastic
fe = est.nls(lambda t, x: t[0] * np.exp(t[1] * x), [1.0, 0.1], yy, args=(xx,), names=["a", "b"])
check("NLS exponential recovers a=2, b=0.7 (inside 95% CI)",
      fe["table"].loc["a", "ci_low"] < 2 < fe["table"].loc["a", "ci_high"]
      and fe["table"].loc["b", "ci_low"] < 0.7 < fe["table"].loc["b", "ci_high"],
      fe["params"].round(3).to_dict())

# ---------------------------------------------------------------------------------------------
# Delta method
# ---------------------------------------------------------------------------------------------
th = ols.params
Vc = ols.cov_params()
a = np.array([0, 1, 2, 0.0])
dl = est.delta_method(lambda t: a @ t, th, Vc)
check("delta method of a linear function is exact", abs(dl["se"].iloc[0] - np.sqrt(a @ Vc @ a)) < 1e-9)
# ratio exper/educ: compare with simulation from the asymptotic normal
dr = est.delta_method(lambda t: t[2] / t[1], th, Vc)
sims = rng.multivariate_normal(th, Vc, 200_000)
check("delta-method SE of a ratio ~ simulated SE (within 5%)",
      abs(dr["se"].iloc[0] / (sims[:, 2] / sims[:, 1]).std() - 1) < 0.05)
vec = est.delta_method(lambda t: np.array([np.exp(t[1]) - 1, t[2] + t[3]]), th, Vc, names=["pct_educ", "exp_ten"])
check("vector delta method returns a joint covariance", vec.attrs["cov"].shape == (2, 2) and list(vec.index) == ["pct_educ", "exp_ten"])

# ---------------------------------------------------------------------------------------------
# Pairs and cluster bootstrap
# ---------------------------------------------------------------------------------------------
n = 600
x = rng.normal(size=n)
dfh = pd.DataFrame({"x": x, "y": 1 + 0.5 * x + rng.normal(size=n) * (0.5 + np.abs(x))})
bs = est.bootstrap(lambda d: smf.ols("y ~ x", d).fit().params["x"], dfh, B=499, seed=1)
hc = smf.ols("y ~ x", dfh).fit(cov_type="HC3").bse["x"]
check("pairs bootstrap SE ~ HC3 SE under heteroskedasticity (within 15%)",
      abs(bs["table"]["se"].iloc[0] / hc - 1) < 0.15, f"boot {bs['table']['se'].iloc[0]:.4f} vs HC3 {hc:.4f}")
G, m = 120, 10
g = np.repeat(np.arange(G), m)
xc = np.repeat(rng.normal(size=G), m) + rng.normal(size=G * m)
dfc = pd.DataFrame({"g": g, "x": xc, "y": 0.3 * xc + np.repeat(rng.normal(size=G), m) + rng.normal(size=G * m)})
bc = est.bootstrap(lambda d: smf.ols("y ~ x", d).fit().params["x"], dfc, B=499, cluster="g", seed=2)
cr1 = smf.ols("y ~ x", dfc).fit(cov_type="cluster", cov_kwds={"groups": dfc["g"]}).bse["x"]
iid = smf.ols("y ~ x", dfc).fit().bse["x"]
check("cluster bootstrap SE ~ CR1 SE (within 15%) and above the i.i.d. SE",
      abs(bc["table"]["se"].iloc[0] / cr1 - 1) < 0.15 and bc["table"]["se"].iloc[0] > 1.2 * iid,
      f"boot {bc['table']['se'].iloc[0]:.4f}, CR1 {cr1:.4f}, iid {iid:.4f}")

# ---------------------------------------------------------------------------------------------
# Wild cluster bootstrap: size with 8 clusters, power, CI coherent with the test
# ---------------------------------------------------------------------------------------------
def few_cluster_sample(r, beta, G=8, m=30):
    gg = np.repeat(np.arange(G), m)
    xg = np.repeat(r.normal(size=G), m) + 0.5 * r.normal(size=G * m)
    u = np.repeat(r.normal(size=G), m) * 1.0 + r.normal(size=G * m)
    return pd.DataFrame({"g": gg, "x": xg, "y": beta * xg + u})


rej_cr1, rej_wcr = [], []
for rep in range(300):
    r = np.random.default_rng(1000 + rep)
    d = few_cluster_sample(r, 0.0)
    fit = smf.ols("y ~ x", d).fit(cov_type="cluster", cov_kwds={"groups": d["g"]})
    rej_cr1.append(fit.pvalues["x"] < 0.05)
    w = est.wild_cluster_bootstrap(d, "y ~ x", "x", "g", B=399, seed=rep, ci=False)
    rej_wcr.append(w["p"] < 0.05)
size_cr1, size_wcr = np.mean(rej_cr1), np.mean(rej_wcr)
check("8 clusters: CR1 with normal critical values over-rejects (size > 10%)", size_cr1 > 0.10, f"{size_cr1:.3f}")
check("8 clusters: wild cluster bootstrap size within [2%, 9%]", 0.02 <= size_wcr <= 0.09, f"{size_wcr:.3f}")

pw = []
for rep in range(60):
    d = few_cluster_sample(np.random.default_rng(5000 + rep), 1.5)
    pw.append(est.wild_cluster_bootstrap(d, "y ~ x", "x", "g", B=399, seed=rep, ci=False)["p"] < 0.05)
check("wild cluster bootstrap has power against a large effect (> 70%)", np.mean(pw) > 0.70, f"{np.mean(pw):.2f}")

coherent = []
for s, beta in [(77, 1.5), (78, 0.0)]:   # one clear rejection, one clear non-rejection (p far from 5%)
    w = est.wild_cluster_bootstrap(few_cluster_sample(np.random.default_rng(s), beta), "y ~ x", "x", "g",
                                   B=1999, seed=3)
    coherent.append(((w["ci_low"] <= 0 <= w["ci_high"]) == (w["p"] > 0.05), round(w["p"], 3)))
check("test-inversion CI is coherent with the p-value for H0: beta = 0 (reject and non-reject cases)",
      all(c for c, _ in coherent), f"p-values {[p for _, p in coherent]}")
check("Webb weights chosen automatically with 8 clusters", "webb" in w["method"] and w["n_clusters"] == 8)


# --- v2.7.4: a missing cluster label in the wild cluster bootstrap ---------------------------------------------
rng74 = np.random.default_rng(7402)
G74 = 20
w74 = pd.DataFrame({"g": np.repeat(np.arange(G74), 15).astype(float)})
ug = rng74.normal(size=G74)
w74["x"] = rng74.normal(size=len(w74)) + ug[w74["g"].astype(int)]
w74["y"] = 0.3 * w74["x"] + rng74.normal(size=len(w74)) + rng74.normal(size=G74)[w74["g"].astype(int)]
w74n = w74.copy(); w74n.loc[w74n["g"] == 0, "g"] = np.nan
try:
    est.wild_cluster_bootstrap(w74n, "y ~ x", "x", "g", B=199, ci=False); msg = "no error"; okr = False
except ValueError as e_:
    msg = str(e_); okr = "15 missing label" in msg and "'g'" in msg
check("v2.7.4 wild_cluster_bootstrap: a missing cluster label raises (before: merged into the last cluster)", okr, msg)
# boundary: a missing label only on rows the formula drops anyway (y missing there) is not an error, and the result is
# the one on the complete rows
w74d = w74n.copy(); w74d.loc[w74d["g"].isna(), "y"] = np.nan
r_d = est.wild_cluster_bootstrap(w74d, "y ~ x", "x", "g", B=199, ci=False)
r_c = est.wild_cluster_bootstrap(w74d.dropna(), "y ~ x", "x", "g", B=199, ci=False)
check("v2.7.4 wild_cluster_bootstrap: a missing label on rows the formula drops is ignored (same as complete rows)",
      r_d["n_clusters"] == 19 and r_d["n"] == 285 and abs(r_d["se"] - r_c["se"]) < 1e-14 and r_d["p"] == r_c["p"])


# review r1 S3: a categorical cluster with unused categories (a filter before the call): clusters are the labels used
w74c = w74.copy()
w74c["g"] = pd.Categorical(w74c["g"].astype(int) * 2, categories=list(range(40)))
r_cat = est.wild_cluster_bootstrap(w74c, "y ~ x", "x", "g", B=199, ci=False)
r_pl = est.wild_cluster_bootstrap(w74, "y ~ x", "x", "g", B=199, ci=False)
check("v2.7.4 review r1 S3: unused categories do not count as clusters (n_clusters 20, the same se, p and CR1 p as "
      "with plain labels)", r_cat["n_clusters"] == 20 and abs(r_cat["se"] - r_pl["se"]) < 1e-14
      and r_cat["p_cr1_t_G-1"] == r_pl["p_cr1_t_G-1"], (r_cat["n_clusters"], r_cat["se"], r_pl["se"]))


# =============================================================================================
# v2.8.0: generic GMM (estimation.gmm) and the LR test between nested mle fits (estimation.lr_test)
# References are written here by other routes: the closed form of linear GMM, the IV formula, the HAC sum
# over all pairs, statsmodels' NonlinearIVGMM (independent code), the normal-regression LR n log(SSR_r/SSR_u),
# and a design with known truth (Euler equation with gamma = 2, beta = 0.995; QuantEcon "Estimating Euler
# Equations by GMM", lecture-python.myst 0dc4fe7, described there; the simulator below is ours).
# =============================================================================================
import contextlib
import io


def _lin_moments(th, y, X, Z):
    return (y - X @ th)[:, None] * Z


rng80 = np.random.default_rng(80)
n80 = 600
z80 = rng80.standard_normal((n80, 3))
v80 = rng80.standard_normal(n80)
x80 = 0.8 * z80.sum(1) + v80
u80 = (0.6 * v80 + rng80.standard_normal(n80)) * np.sqrt(0.5 + z80[:, 0] ** 2)   # endogenous and heteroskedastic
y80 = 1.0 + 2.0 * x80 + u80
X80 = np.column_stack([np.ones(n80), x80])
Z80 = np.column_stack([np.ones(n80), z80])

# closed form of two-step linear GMM (centered S, identity first step), written without the function
A80 = Z80.T @ X80 / n80
c80 = Z80.T @ y80 / n80


def _cf_step(W):
    return np.linalg.solve(A80.T @ W @ A80, A80.T @ W @ c80)


def _cf_S(th):
    g = (y80 - X80 @ th)[:, None] * Z80
    gc = g - g.mean(0)
    return gc.T @ gc / n80


th1 = _cf_step(np.eye(4))
W2 = np.linalg.inv(_cf_S(th1))
th2 = _cf_step(W2)
gbar2 = ((y80 - X80 @ th2)[:, None] * Z80).mean(0)
J_cf = n80 * gbar2 @ W2 @ gbar2
B80 = np.linalg.inv(A80.T @ W2 @ A80)
V_cf = B80 @ A80.T @ W2 @ _cf_S(th2) @ W2 @ A80 @ B80 / n80
g80 = est.gmm(_lin_moments, [0.0, 0.0], args=(y80, X80, Z80), names=["const", "x"], show=False)
check("v2.8.0 gmm: two-step linear GMM equals the closed form (A'WA)^-1 A'Wc with W = S(theta1)^-1 (rel <= 1e-9)",
      np.allclose(g80["params"].to_numpy(), th2, rtol=1e-9, atol=0), (g80["params"].to_numpy(), th2))
check("v2.8.0 gmm: sandwich covariance with S at the estimate equals the closed form (rel <= 1e-7)",
      np.allclose(g80["cov"].to_numpy(), V_cf, rtol=1e-7, atol=0))
check("v2.8.0 gmm: J = n gbar' W gbar with the step-2 weight, df = m - k = 2 (rel <= 1e-7)",
      abs(g80["j"] / J_cf - 1) < 1e-7 and g80["j_df"] == 2, (g80["j"], J_cf))
check("v2.8.0 gmm: j_p is the RIGHT tail chi2.sf(J, 2) and j_cdf = 1 - j_p",
      abs(g80["j_p"] - stats.chi2.sf(J_cf, 2)) < 1e-9 and abs(g80["j_p"] + g80["j_cdf"] - 1) < 1e-12)

# iterated: at the fixed point the estimate solves the problem with W = S(theta)^-1 at itself
g80i = est.gmm(_lin_moments, [0.0, 0.0], args=(y80, X80, Z80), steps="iterated", tol=1e-12, show=False)
th_i = g80i["params"].to_numpy()
check("v2.8.0 gmm: iterated GMM is a fixed point, theta = argmin with W = S(theta)^-1 (rel <= 1e-8)",
      np.allclose(_cf_step(np.linalg.inv(_cf_S(th_i))), th_i, rtol=1e-8, atol=0) and g80i["converged"])

# one-step: the user's weight, sandwich SEs, no J
W_zz = np.linalg.inv(Z80.T @ Z80 / n80)
g80o = est.gmm(_lin_moments, [0.0, 0.0], args=(y80, X80, Z80), steps="one-step", weight=W_zz, show=False)
th_o = _cf_step(W_zz)
Bo = np.linalg.inv(A80.T @ W_zz @ A80)
V_o = Bo @ A80.T @ W_zz @ _cf_S(th_o) @ W_zz @ A80 @ Bo / n80
check("v2.8.0 gmm: one-step with W = (Z'Z/n)^-1 is 2SLS, with the sandwich covariance (rel <= 1e-7)",
      np.allclose(g80o["params"].to_numpy(), th_o, rtol=1e-9, atol=0)
      and np.allclose(g80o["cov"].to_numpy(), V_o, rtol=1e-7, atol=0))
check("v2.8.0 gmm: one-step reports no J and says why",
      g80o["j"] is None and g80o["j_p"] is None
      and any(w["level"] == "notice" and "no J" in w["message"] for w in g80o["warnings"]))

# exactly identified: the IV formula, J = 0 and a notice
Zx = Z80[:, :2]
g80e = est.gmm(_lin_moments, [0.0, 0.0], args=(y80, X80, Zx), show=False)
iv = np.linalg.solve(Zx.T @ X80, Zx.T @ y80)
check("v2.8.0 gmm: exactly identified GMM equals the IV estimator (Z'X)^-1 Z'y and J = 0 (no p-value)",
      np.allclose(g80e["params"].to_numpy(), iv, rtol=1e-9, atol=0) and g80e["j_df"] == 0 and g80e["j"] < 1e-12
      and g80e["j_p"] is None)
check("v2.8.0 gmm: exactly identified gets the notice that J tests nothing",
      any(w["level"] == "notice" and "exactly identified" in w["message"] for w in g80e["warnings"])
      and not any("exactly identified" in w["message"] for w in g80["warnings"]))

# HAC S against the double sum over all pairs (|t - s| <= L, weight 1 - |t - s|/(L + 1) or 1)
rng_h = np.random.default_rng(81)
Gh = rng_h.standard_normal((60, 2))
Gh[1:] += 0.6 * Gh[:-1]
for kern in ("bartlett", "truncated"):
    U = Gh - Gh.mean(0)
    Sd = np.zeros((2, 2))
    for t in range(60):
        for s_ in range(60):
            lag = abs(t - s_)
            if lag <= 3:
                Sd += (1 - lag / 4 if kern == "bartlett" else 1.0) * np.outer(U[t], U[s_])
    Sd /= 60
    check(f"v2.8.0 gmm: the {kern} HAC long-run covariance equals the double sum over pairs (rel <= 1e-12)",
          np.allclose(est._gmm_S(Gh, 3, kern, True), Sd, rtol=1e-12, atol=0))


# Euler equation with known truth
def _euler_sim(n, gamma=2.0, beta=0.995, seed=0):
    r = np.random.default_rng(seed)
    burn = 200
    e = r.standard_normal(n + burn)
    dc = np.empty(n + burn)
    dc[0] = 0.0015
    for t in range(1, n + burn):
        dc[t] = 0.0015 * 0.6 + 0.4 * dc[t - 1] + 0.006 * e[t]
    cg = np.exp(dc[burn:])
    sdf = beta * cg ** (-gamma)
    xi = np.exp(0.02 * r.standard_normal(n) - 0.5 * 0.02 ** 2)     # mean one: E[sdf R] = 1
    return xi / sdf, cg


def _euler_arrays(R, cg, p):
    n = len(R)
    Z = [np.ones(n - p)]
    for j in range(1, p + 1):
        Z += [R[p - j:n - j], cg[p - j:n - j]]
    return R[p:], cg[p:], np.column_stack(Z)


def _euler_moments(th, R, cg, Z):
    return (th[1] * cg ** (-th[0]) * R - 1.0)[:, None] * Z


Re, ce = _euler_sim(5000, seed=3)
Rr, cr, Ze = _euler_arrays(Re, ce, 2)
ge = est.gmm(_euler_moments, [1.0, 0.99], args=(Rr, cr, Ze), names=["gamma", "beta"], center=False,
             weight=np.linalg.inv(Ze.T @ Ze / len(Ze)), show=False)
from statsmodels.sandbox.regression.gmm import NonlinearIVGMM


def _sm_err(params, exog):
    return params[1] * exog[:, 1] ** (-params[0]) * exog[:, 0] - 1.0


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sm_res = NonlinearIVGMM(np.zeros(len(Rr)), np.column_stack([Rr, cr]), Ze, _sm_err).fit(
        start_params=np.array([1.0, 0.99]), maxiter=2, optim_method="bfgs", optim_args={"disp": False, "gtol": 1e-12},
        wargs={"centered": False})
check("v2.8.0 gmm: Euler equation, same estimates as statsmodels NonlinearIVGMM two-step (rel <= 1e-8; "
      "different optimizers)", np.allclose(ge["params"].to_numpy(), sm_res.params, rtol=1e-8, atol=0),
      (ge["params"].to_numpy(), sm_res.params))
check("v2.8.0 gmm: Euler equation, same SEs and J as NonlinearIVGMM (rel <= 1e-6; numerical Jacobians differ)",
      np.allclose(ge["table"]["se"].to_numpy(), sm_res.bse, rtol=1e-6, atol=0)
      and abs(ge["j"] / sm_res.jtest()[0] - 1) < 1e-6, (ge["table"]["se"].to_numpy(), sm_res.bse))
check("v2.8.0 gmm: Euler equation with n = 4998: the rank test rejects rank < 2 (p < 1e-10) and there is no "
      "identification warning", ge["rank_p"] < 1e-10
      and not any("may not be identified" in w["message"] for w in ge["warnings"]), ge["rank_p"])

# Monte Carlo: 400 samples of 900 months, two instrument lags (5 moments), default options.
# Bands fixed before running: coverage of the 95% CI in [0.92, 0.98] (MC SE 1.1%); size of J at 5% in [0.02, 0.085]
# (catches a 2x inflation).
cov_g, cov_b, rej = [], [], []
for rep in range(400):
    R_, c_ = _euler_sim(900, seed=1000 + rep)
    a_ = _euler_arrays(R_, c_, 2)
    f_ = est.gmm(_euler_moments, [1.0, 0.99], args=a_, show=False)
    t_ = f_["table"]
    cov_g.append(t_["ci_low"].iloc[0] <= 2.0 <= t_["ci_high"].iloc[0])
    cov_b.append(t_["ci_low"].iloc[1] <= 0.995 <= t_["ci_high"].iloc[1])
    rej.append(f_["j_p"] < 0.05)
mc = (np.mean(cov_g), np.mean(cov_b), np.mean(rej))
check("v2.8.0 gmm: Euler Monte Carlo (400 x 900): 95% CI coverage of gamma and beta in [0.92, 0.98]",
      0.92 <= mc[0] <= 0.98 and 0.92 <= mc[1] <= 0.98, mc)
check("v2.8.0 gmm: Euler Monte Carlo: J rejects at 5% in [0.02, 0.085] of the samples (size)", 0.02 <= mc[2] <= 0.085, mc)

# bound: beta capped at 0.99 when the truth is 0.995 -> the estimate sits on the bound -> warning
gb = est.gmm(_euler_moments, [1.0, 0.98], args=(Rr, cr, Ze), names=["gamma", "beta"], bounds=[None, (0.0, 0.99)],
             show=False)
check("v2.8.0 gmm: an estimate on its bound gets the boundary warning (Andrews 1999)",
      abs(gb["params"]["beta"] - 0.99) < 1e-9 and any(w["level"] == "warning" and "upper bound" in w["message"]
                                                     for w in gb["warnings"]))
gb2 = est.gmm(_euler_moments, [1.0, 0.98], args=(Rr, cr, Ze), names=["gamma", "beta"], bounds=[None, (0.0, 1.5)],
              show=False)
check("v2.8.0 gmm: a bound far from the estimate (many SEs) gives no boundary warning",
      not any("bound" in w["message"] for w in gb2["warnings"]))


# weak and missing identification in a linear IV with one endogenous regressor (constant + 3 instruments)
def _iv_case(pi, seed, n=500):
    r = np.random.default_rng(seed)
    z = r.standard_normal((n, 3))
    v = r.standard_normal(n)
    x = pi * z.sum(1) + v + 1.0
    y = x + 0.5 * v + r.standard_normal(n)
    return y, np.column_stack([np.ones(n), x]), np.column_stack([np.ones(n), z])


def _fs_F(y, X, Z):
    return float(np.squeeze(sm.OLS(X[:, 1], Z).fit().f_test(np.eye(4)[1:]).fvalue))


strong = est.gmm(_lin_moments, [0.0, 0.0], args=_iv_case(1.0, 1), show=False)
check("v2.8.0 gmm: strong instruments (first-stage F in the hundreds): rank test rejects, no identification warning",
      not any("identif" in w["message"] for w in strong["warnings"]) and strong["rank_p"] < 1e-10)
check("v2.8.0 gmm: rank test df = m - k + 1 = 3 with 4 moments and 2 parameters, p = chi2.sf(stat, 3)",
      strong["rank_df"] == 3 and abs(strong["rank_p"] - stats.chi2.sf(strong["rank_stat"], 3)) < 1e-15,
      strong["rank_df"])

# v2.8.0 review r1 (S1-1): the rank statistic grows with n under any alternative, so it is not a first-stage F and
# carries no cut of 10. Before the fix, an instrument with a first-stage F of 1e8 (n = 100, 8 instruments) got
# "rank statistic / df" of 5 and a "weak identification" warning.
r_s = np.random.default_rng(1)
z_s = r_s.standard_normal((100, 8))
v_s = r_s.standard_normal(100)
x_s = 1000.0 * z_s.sum(1) + v_s
y_s = 1.0 + 2.0 * x_s + 0.5 * v_s + r_s.standard_normal(100)
X_s, Z_s = np.column_stack([np.ones(100), x_s]), np.column_stack([np.ones(100), z_s])
F_s = float(np.squeeze(sm.OLS(x_s, Z_s).fit().f_test(np.eye(9)[1:]).fvalue))
sat = est.gmm(_lin_moments, [0.0, 0.0], args=(y_s, X_s, Z_s), show=False)
check("v2.8.0 gmm: first-stage F of 1e8 -> rank statistic about 40 (estimation-theory.md), no identification warning "
      "and no 'ident_F' key (the old cut called it weak)",
      F_s > 1e7 and 35 < sat["rank_stat"] < 45 and sat["rank_p"] < 0.05 and "ident_F" not in sat
      and not any("identif" in w["message"] for w in sat["warnings"]), (F_s, sat["rank_stat"]))
# the old seeds on both sides of the dropped cut: both reject rank < 2, neither gets a warning now
wk_below = est.gmm(_lin_moments, [0.0, 0.0], args=_iv_case(0.08, 0), show=False)
check("v2.8.0 gmm: a weak but rank-identified design (pi 0.08) -> rank test rejects, no 'weak identification' "
      "verdict from the statistic", wk_below["rank_p"] < 0.05
      and not any("weak identification" in w["message"] for w in wk_below["warnings"]), wk_below["rank_p"])
none_ = est.gmm(_lin_moments, [0.0, 0.0], args=_iv_case(0.0, 0), show=False)
check("v2.8.0 gmm: irrelevant instruments (rank test p = 0.38) -> 'may not be identified' warning",
      none_["rank_p"] >= 0.05 and any("may not be identified" in w["message"] for w in none_["warnings"]),
      none_["rank_p"])
# size of the rank test under H0 (pi = 0: rank(D) = 1 < 2), 300 samples; band fixed before running: [0.02, 0.085]
rej0 = np.mean([est.gmm(_lin_moments, [0.0, 0.0], args=_iv_case(0.0, 500 + sd), show=False)["rank_p"] < 0.05
                for sd in range(300)])
check("v2.8.0 gmm: rank test rejects rank < 2 in [0.02, 0.085] of 300 samples when pi = 0 (size at 5%)",
      0.02 <= rej0 <= 0.085, rej0)

# the rank statistic with HAC, against a formula written here (S2-5: a mutation that dropped the lags survived).
# k = 1, moments z_t (y_t - x_t theta): the derivative is -z_t x_t, free of theta, so the statistic is
# n dbar' Omega^-1 dbar with Omega the Bartlett long-run covariance of z_t x_t (double sum over pairs). The rank
# test always uses Bartlett, even with kernel="truncated" (S1-2: the truncated variance went negative).
r_h = np.random.default_rng(83)
nh = 150
zh = r_h.standard_normal((nh, 3))
for t in range(1, nh):
    zh[t] += 0.6 * zh[t - 1]
xh = 0.3 * zh.sum(1) + r_h.standard_normal(nh)
yh = 1.5 * xh + r_h.standard_normal(nh)
dh = zh * xh[:, None]
Uh = dh - dh.mean(0)
Om_h = np.zeros((3, 3))
for t in range(nh):
    for s_ in range(nh):
        if abs(t - s_) <= 4:
            Om_h += (1 - abs(t - s_) / 5) * np.outer(Uh[t], Uh[s_])
Om_h /= nh
rk_cf = nh * dh.mean(0) @ np.linalg.solve(Om_h, dh.mean(0))
mom_h = lambda th, y, x, z: (y - x * th[0])[:, None] * z
for kern in ("bartlett", "truncated"):
    gh_ = est.gmm(mom_h, [0.0], args=(yh, xh, zh), hac_lags=4, kernel=kern, show=False)
    check(f"v2.8.0 gmm: rank statistic with hac_lags=4, kernel={kern} = n dbar' Omega_Bartlett^-1 dbar (rel <= 1e-6)",
          abs(gh_["rank_stat"] / rk_cf - 1) < 1e-6 and gh_["rank_df"] == 3
          and gh_["used"]["rank_test_cov"] == "Bartlett HAC with 4 lags", (gh_["rank_stat"], rk_cf))
gi_ = est.gmm(mom_h, [0.0], args=(yh, xh, zh), show=False)
Ui = dh - dh.mean(0)
check("v2.8.0 gmm: rank statistic without lags uses the iid covariance (differs from the HAC one here)",
      abs(gi_["rank_stat"] / (nh * dh.mean(0) @ np.linalg.solve(Ui.T @ Ui / nh, dh.mean(0))) - 1) < 1e-6
      and abs(gi_["rank_stat"] / rk_cf - 1) > 0.05 and gi_["used"]["rank_test_cov"] == "iid")

# S1-2: the review's design (differenced instruments, n = 120, truncated kernel, 3 lags): the old rank statistic was
# negative in 40 of 40 seeds (-6.4e3 to -4.7e16) with a false 'may not be identified'
neg_rk, notid = 0, 0
for sd in range(40):
    r_t = np.random.default_rng(sd)
    zt = r_t.standard_normal((121, 2))
    zt = zt[1:] - zt[:-1]
    et = r_t.standard_normal(121)
    vt = et[1:] - et[:-1]
    xt = 0.5 * zt.sum(1) + vt
    yt = 1.0 + xt + vt + r_t.standard_normal(120)
    gt_ = est.gmm(_lin_moments, [0.0, 0.0], args=(yt, np.column_stack([np.ones(120), xt]),
                                                   np.column_stack([np.ones(120), zt])),
                  hac_lags=3, kernel="truncated", show=False)
    neg_rk += not gt_["rank_stat"] >= 0
    notid += any("may not be identified" in w["message"] for w in gt_["warnings"])
check("v2.8.0 gmm: truncated kernel, review design, 40 seeds: no negative rank statistic and no false "
      "'may not be identified'", neg_rk == 0 and notid == 0, (neg_rk, notid))

# S3-1: a direction in which the derivatives do not vary (the moment x - theta has derivative -1 on every row):
# exactly identified along it; the statistic is inf, not 1e31 of rounding nor 0 from a pseudo-inverse
xd = np.random.default_rng(84).standard_normal(300)
gd_ = est.gmm(lambda th, x: np.column_stack([x - th[0], (x - th[0]) ** 2 - 1]), [0.1], args=(xd,), show=False)
check("v2.8.0 gmm: derivatives constant across rows -> rank statistic inf, p = 0, no identification warning",
      gd_["rank_stat"] == np.inf and gd_["rank_p"] == 0.0
      and not any("identif" in w["message"] for w in gd_["warnings"]), gd_["rank_stat"])

# review r2, S1-1: the rank statistic is invariant to invertible recombinations of the moments. An exogenous w + off
# is the moment of w plus off times the moment of the constant; an instrument times s is a rescaled moment. The cut
# of eigenvalues used one scale for all moments and dropped the small one (off 1000 -> 39.8 instead of 78.1;
# instrument x 1e-6 -> 0.17, p 0.92 and "may not be identified"). Reference: the same minimum Wald on the
# well-scaled design (off 0, scale 1), computed here by Powell from 30 starts, which needs no cut.
def _inv_design(off=0.0, s1=1.0, s2=1.0, seed=0, n=500):
    r = np.random.default_rng(seed)
    z1, z2, v = r.standard_normal(n), r.standard_normal(n), r.standard_normal(n)
    w = r.integers(0, 3, n).astype(float)
    x = 0.5 * z1 + v
    y = 1 + 2 * x + 0.5 * v + r.standard_normal(n)
    return y, np.column_stack([np.ones(n), w + off, x]), np.column_stack([np.ones(n), w + off, s1 * z1, s2 * z2])


def _min_wald_ref(y, X, Z, lags=None):
    d = -(X[:, None, :] * Z[:, :, None])          # n x m x k: d g_i / d theta' for g_i = (y - X theta) Z_i
    nn = len(y)

    def f(c):
        c = c / np.linalg.norm(c)
        u = d @ c
        S = _cf_hac(u - u.mean(0), lags)
        return nn * u.mean(0) @ np.linalg.solve(S, u.mean(0))
    rr = np.random.default_rng(5)
    return min(optimize.minimize(f, rr.standard_normal(X.shape[1]), method="Powell",
                                 options={"xtol": 1e-10, "ftol": 1e-13}).fun for _ in range(30))


def _cf_hac(U, lags):
    S = U.T @ U / len(U)
    for j in range(1, (lags or 0) + 1):
        G = U[j:].T @ U[:-j] / len(U)
        S = S + (1 - j / (lags + 1)) * (G + G.T)
    return S


y_i0, X_i0, Z_i0 = _inv_design()
ref_i0 = _min_wald_ref(y_i0, X_i0, Z_i0)
ref_i3 = _min_wald_ref(y_i0, X_i0, Z_i0, lags=3)
inv_bad = []
for off_, s1_, s2_ in [(0.0, 1.0, 1.0), (1e3, 1.0, 1.0), (3e3, 1.0, 1.0), (1e4, 1.0, 1.0), (0.0, 1e-6, 1.0),
                       (0.0, 1.0, 1e6), (1e3, 1e-6, 1.0), (1e3, 1e-3, 1e4)]:
    yi, Xi, Zi = _inv_design(off_, s1_, s2_)
    for lg_, ref_ in ((None, ref_i0), (3, ref_i3)):
        ri = est.gmm(_lin_moments, [0.0, 0.0, 0.0], args=(yi, Xi, Zi), weight=np.diag(1 / np.mean(Zi ** 2, 0)),
                     hac_lags=lg_, steps="one-step", show=False)
        if not abs(ri["rank_stat"] / ref_ - 1) < 1e-7 or any("identif" in w["message"] for w in ri["warnings"]):
            inv_bad.append((off_, s1_, s2_, lg_, ri["rank_stat"], ref_))
check("v2.8.0 gmm (r2 S1-1, r3 S2-1): rank statistic invariant to an exogenous offset (1e3, 3e3 and 1e4, with and "
      "without 3 HAC lags), an instrument x 1e-6 or x 1e6 and both together: equal to the well-scaled minimum Wald found by Powell "
      "(rel <= 1e-7), never 'may not be identified'", not inv_bad and 50 < ref_i0 < 120, (inv_bad, ref_i0, ref_i3))

# review r3, S2-1: with an offset of 1e4 and HAC the search over directions got stuck in a valley of width ~1/offset
# and the result depended on the random starts (2/12 seeds gave 84.35 instead of 80.66; once in CI). The search is now
# in preconditioned coordinates: the statistic is the same for 12 seeds of the starts (the generator inside the search
# is replaced for the call, then restored), at 1e4 with 3 lags and at 3e4 without lags, identified and not.
_real_rng = np.random.default_rng
seed_bad = []
for off_, lg_, pi_ in [(1e4, 3, 0.5), (3e4, None, 0.5), (1e4, 3, 0.0)]:
    r_ = _real_rng(0)
    z1s, z2s, vs = r_.standard_normal(500), r_.standard_normal(500), r_.standard_normal(500)
    ws = r_.integers(0, 3, 500).astype(float)
    xs = pi_ * z1s + vs
    ys = 1 + 2 * xs + 0.5 * vs + r_.standard_normal(500)
    Xs, Zs = np.column_stack([np.ones(500), ws + off_, xs]), np.column_stack([np.ones(500), ws + off_, z1s, z2s])
    ths = np.linalg.solve(Xs.T @ Xs, Xs.T @ ys)
    Gs = lambda t, Xs=Xs, Zs=Zs, ys=ys: (ys - Xs @ t)[:, None] * Zs
    vals_s = []
    for sd_ in range(12):
        np.random.default_rng = (lambda seed=None, sd_=sd_: _real_rng(1000 + sd_))
        try:
            vals_s.append(est._gmm_rank_test(Gs, ths, lg_, est._gmm_steps(Gs, ths, ths))[0])
        finally:
            np.random.default_rng = _real_rng
    if not max(vals_s) - min(vals_s) <= 1e-8 * max(vals_s):
        seed_bad.append((off_, lg_, pi_, min(vals_s), max(vals_s)))
check("v2.8.0 gmm (r3 S2-1): rank statistic with an offset of 1e4 and 3 lags, and 3e4 without lags: the same for 12 "
      "seeds of the search's random starts (rel 1e-8: the optimizer's tolerance; the valley gave 3%)", not seed_bad and np.random.default_rng is _real_rng, seed_bad)

# review r3, S1-1/S1-3/S1-5/S1-2: moments that do not depend on some parameters. The minimum Wald lies in a moment's
# null space, where that moment is dropped; a search over all directions missed it (block of moments in theta1 alone
# and a weak block in theta2: 140.6 and no warning, instead of 5.64 and the warning; k = 3 with the strong moment in
# theta1 + theta3: 176 instead of 0.54; a parameter outside the moments crashed with k = 1 and 3). Reference: the
# Wald of the weak block alone, written here (k = 1: n dbar' Var^-1 dbar of d_i = -(z2, z3) x2).
r_b = np.random.default_rng(1)
z1b = r_b.standard_normal(500); x1b = z1b + r_b.standard_normal(500); y1b = x1b + r_b.standard_normal(500)
z2b, z3b = r_b.standard_normal(500), r_b.standard_normal(500)
x2b = 0.02 * z2b + r_b.standard_normal(500); y2b = 0.5 * x2b + r_b.standard_normal(500)
dwb = -np.column_stack([z2b * x2b, z3b * x2b])
ref_weak = float(500 * dwb.mean(0) @ np.linalg.solve(np.cov(dwb.T, bias=True), dwb.mean(0)))
blk_bad = []
for name_, mom_, th0_ in [
        ("block", lambda t: np.column_stack([z1b * (y1b - t[0] * x1b), z2b * (y2b - t[1] * x2b), z3b * (y2b - t[1] * x2b)]),
         [0.5, 0.2]),
        ("sum", lambda t: np.column_stack([z1b * (y1b - (t[0] + t[1]) * x1b), z2b * (y2b - t[1] * x2b),
                                           z3b * (y2b - t[1] * x2b)]), [0.5, 0.2]),
        ("nonlinear", lambda t: np.column_stack([z1b * (y1b - np.exp(1e-4 * t[0] + t[1]) * x1b),
                                                 z2b * (y2b - np.sin(t[1]) * x2b), z3b * (y2b - np.sin(t[1]) * x2b)]),
         [-1000.0, 0.2])]:
    gb_ = est.gmm(mom_, th0_, show=False)
    # nonlinear case: the weak block's derivative is cos(theta2) times the linear one; the Wald does not change
    ok_ = abs(gb_["rank_stat"] / ref_weak - 1) < 1e-6 and any("may not be identified" in w["message"]
                                                                for w in gb_["warnings"])
    if not ok_:
        blk_bad.append((name_, gb_["rank_stat"], ref_weak))
check("v2.8.0 gmm (r3 S1-1): a block of moments in theta1 alone (or in theta1 + theta2, or nonlinear in "
      "1e-4 theta1 + theta2) and a weak block in theta2: rank statistic = Wald of the weak block alone (rel 1e-6), "
      "p > 0.05 and the 'may not be identified' warning", not blk_bad and 5 < ref_weak < 6.5, (blk_bad, ref_weak))

r_c = np.random.default_rng(2)
zac, zbc = r_c.standard_normal(500), r_c.standard_normal(500)
xac = zac + r_c.standard_normal(500); xbc = zbc + r_c.standard_normal(500)
yac = xac + r_c.standard_normal(500); ybc = xbc + r_c.standard_normal(500)
z2c, z3c = r_c.standard_normal(500), r_c.standard_normal(500)
x2c = 0.02 * z2c + r_c.standard_normal(500); y2c = 0.5 * x2c + r_c.standard_normal(500)
dwc = -np.column_stack([z2c * x2c, z3c * x2c])
ref_k3 = float(500 * dwc.mean(0) @ np.linalg.solve(np.cov(dwc.T, bias=True), dwc.mean(0)))
k3_vals = []
for rot_ in (False, True):
    mk3 = (lambda t, rot_=rot_: np.column_stack([zac * (yac - (t[0] + (t[2] if rot_ else 0.0)) * xac),
                                                 zbc * (ybc - t[1] * xbc), z2c * (y2c - t[2] * x2c),
                                                 z3c * (y2c - t[2] * x2c)]))
    k3_vals.append(est._gmm_rank_test(mk3, np.array([1.0, 1.0, 0.1]), None)[0])
check("v2.8.0 gmm (r3 S1-5): k = 3, weak block in theta3, strong moments in theta1 (or theta1 + theta3) and theta2: "
      "rank statistic = Wald of the weak block alone (rel 1e-6; the search over all directions gave 176)",
      all(abs(v / ref_k3 - 1) < 1e-6 for v in k3_vals) and ref_k3 < 2, (k3_vals, ref_k3))

# the other side of the null tolerance (singular-value ratio 1e-8): a genuine but small direction is not null. With a
# regressor stored as w + 1e5 the smallest singular-value ratio of a moment is 6.7e-4 (claude/desenho-r3-v2.8.0.md);
# the statistic still equals the well-scaled one (to 1e-5: the finite differences at 1e5); a tolerance of 1e-3 called
# that direction null and gave 0 ("not identified")
y5, X5, Z5 = _inv_design(1e5)
g5 = est.gmm(_lin_moments, [0.0, 0.0, 0.0], args=(y5, X5, Z5), weight=np.diag(1 / np.mean(Z5 ** 2, 0)),
             steps="one-step", show=False)
check("v2.8.0 gmm (r3): exogenous regressor stored as w + 1e5: rank statistic equal to the well-scaled minimum Wald "
      "(rel 1e-5), not treated as a null direction", abs(g5["rank_stat"] / ref_i0 - 1) < 1e-5, (g5["rank_stat"], ref_i0))

# review r4, S1-a: a regressor in units S inside one equation (the reviewer's design: equation 1 with t1 (S x1) + t2 w,
# strong instruments; equation 2 with a weak t2). A global scale took the small direction for a null one from
# S = 1e9 on: "not identified", 5.97 instead of 153.9. Reference: the minimum Wald with the exact derivatives in units
# of 1 (the statistic does not depend on the units of theta), over a 3601-point grid plus a refinement.
r_s = np.random.default_rng(5)
zas, zbs, zcs, zds = (r_s.standard_normal(500) for _ in range(4))
X1s = zas + r_s.standard_normal(500); ws = zbs + r_s.standard_normal(500)
y1s = X1s + ws + r_s.standard_normal(500)
vs_ = 0.02 * zcs + r_s.standard_normal(500); y2s = vs_ + r_s.standard_normal(500)
Dis = np.stack([np.column_stack([-zas * X1s, -zbs * X1s, 0 * zcs, 0 * zds]),
                np.column_stack([-zas * ws, -zbs * ws, -zcs * vs_, -zds * vs_])], axis=2)
def _wald_s(c):
    d = Dis @ c
    d = d[:, ~np.all(d == 0, axis=0)]
    mu = d.mean(0)
    return 500 * mu @ np.linalg.solve(np.atleast_2d(np.cov(d.T, bias=True)), mu)
gr_s = np.linspace(0, np.pi, 3601)
vs_g = [_wald_s(np.array([np.cos(a), np.sin(a)])) for a in gr_s]
i_s = int(np.argmin(vs_g))
ref_s = min(min(vs_g), optimize.minimize_scalar(lambda a: _wald_s(np.array([np.cos(a), np.sin(a)])),
                                                bounds=(gr_s[max(i_s - 1, 0)], gr_s[min(i_s + 1, 3600)]),
                                                method="bounded").fun)
sc_bad = []
for S_ in (1.0, 1e8, 1e9, 1e10):
    mom_s = lambda t, S_=S_: np.column_stack([zas * (y1s - t[0] * (S_ * X1s) - t[1] * ws),
                                              zbs * (y1s - t[0] * (S_ * X1s) - t[1] * ws),
                                              zcs * (y2s - t[1] * vs_), zds * (y2s - t[1] * vs_)])
    st_ = est._gmm_rank_test(mom_s, np.array([1.0 / S_, 1.0]), None)[0]
    if not abs(st_ / ref_s - 1) < 1e-6:
        sc_bad.append((S_, st_))
check("v2.8.0 gmm (r4 S1-a): a regressor in units of 1, 1e8, 1e9 and 1e10 within one equation: rank statistic equal to "
      "the minimum Wald with exact derivatives (rel 1e-6; it was 5.97 instead of 153.9 from 1e9, 176.6 at 1e8)",
      not sc_bad and 150 < ref_s < 160, (sc_bad, ref_s))
# review r4, S3-2: a strong moment that depends on theta2 through eps * theta2 * w (w correlated with its instrument)
# makes a valley of width ~eps in the directions; a grid missed it and overstated the statistic (5.70, 5.73 for eps
# 1e-7, 1e-6; with the per-moment null spaces, 9.8 for 1e-9). Reference: the weak block alone, as above.
r_e = np.random.default_rng(1)
z1e = r_e.standard_normal(500); x1e = z1e + r_e.standard_normal(500); y1e = x1e + r_e.standard_normal(500)
z2e, z3e = r_e.standard_normal(500), r_e.standard_normal(500)
x2e = 0.02 * z2e + r_e.standard_normal(500); y2e = 0.5 * x2e + r_e.standard_normal(500)
we = r_e.standard_normal(500) + z1e
dwe = -np.column_stack([z2e * x2e, z3e * x2e])
ref_e = float(500 * dwe.mean(0) @ np.linalg.solve(np.cov(dwe.T, bias=True), dwe.mean(0)))
eps_bad = []
for eps_ in (1e-9, 1e-7, 1e-6, 1e-3):
    st_ = est._gmm_rank_test(lambda t, eps_=eps_: np.column_stack([z1e * (y1e - t[0] * x1e - eps_ * t[1] * we),
                                                                    z2e * (y2e - t[1] * x2e), z3e * (y2e - t[1] * x2e)]),
                             np.array([1.0, 0.5]), None)[0]
    if not abs(st_ / ref_e - 1) < 1e-4:
        eps_bad.append((eps_, st_))
check("v2.8.0 gmm (r4 S3-2): a strong moment that depends on theta2 through eps theta2 w, eps 1e-9 to 1e-3: rank "
      "statistic equal to the weak block's Wald (rel 1e-4; the valley is ~eps wide)", not eps_bad, (eps_bad, ref_e))
# review r4, S2-b: the search has a budget; past it the notice says the statistic is an upper bound
_bud = est._RANK_BUDGET_EVALS
est._RANK_BUDGET_EVALS = 0
try:
    gb0 = est.gmm(lambda t: np.column_stack([z1b * (y1b - t[0] * x1b), z2b * (y2b - t[1] * x2b),
                                             z3b * (y2b - t[1] * x2b)]), [0.5, 0.2], show=False)
finally:
    est._RANK_BUDGET_EVALS = _bud
check("v2.8.0 gmm (r4 S2-b): with the search budget spent, the statistic is an upper bound (here the whole-space value, "
      "above the weak block's 5.64) and a notice says so", gb0["rank_stat"] >= ref_weak * (1 - 1e-9)
      and any("upper bound" in w["message"] for w in gb0["warnings"]), (gb0["rank_stat"], ref_weak))

# review r5, S1-1: the k = 2 polish left a one-dimensional null-space candidate but kept its dropped moments, so a moment
# that moves deterministically off the candidate was ignored and the statistic fell below the true minimum (K = 1e4:
# 2.3e-16 and "may not be identified"). Design of the reviewer: m1 = x - t0, m2 = (x - t0) z, m3 = K (x - t0)^2 z - t1 z;
# any c with c0 != 0 moves m1 deterministically (inf), so the minimum is at c = (0, 1): n zbar^2 / var(z).
r_pd = np.random.default_rng(0)
xpd = 1.0 + r_pd.standard_normal(1000); zpd = 0.3 + r_pd.standard_normal(1000)
ref_pd = 1000 * zpd.mean() ** 2 / zpd.var()
pd_bad = []
for K_ in (1.0, 1e2, 1e4):
    g_pd = est.gmm(lambda t, K_=K_: np.column_stack([xpd - t[0], (xpd - t[0]) * zpd, K_ * (xpd - t[0]) ** 2 * zpd
                                                     - t[1] * zpd]), [1.0, 1.0], show=False)
    if not (abs(g_pd["rank_stat"] / ref_pd - 1) < 1e-6
            and not any("may not be identified" in w["message"] for w in g_pd["warnings"])):
        pd_bad.append((K_, g_pd["rank_stat"]))
check("v2.8.0 gmm (r5 S1-1): a moment that moves deterministically off a null-space candidate (K = 1, 1e2, 1e4): rank "
      "statistic n zbar^2 / var(z) (rel 1e-6), no 'may not be identified' (1e4 gave 2.3e-16)", not pd_bad,
      (pd_bad, ref_pd))
# review r5, S1-2: the hyperplanes, searched first with multistart and counted against the budget, made a plain IV fit
# 5x slower and print "did not search every subspace" where no such subspace exists. k = 5, m = 10 (24.9 s, the notice)
r_iv5 = np.random.default_rng(1)
Ziv5 = r_iv5.standard_normal((1000, 10)); Viv5 = r_iv5.standard_normal((1000, 5))
Xiv5 = Ziv5[:, :5] * 0.5 + Viv5; yiv5 = Xiv5.sum(1) + r_iv5.standard_normal(1000)
import time as _time_iv
t_iv5 = _time_iv.time()
g_iv5 = est.gmm(_lin_moments, np.zeros(5), args=(yiv5, Xiv5, Ziv5), show=False)
dt_iv5 = _time_iv.time() - t_iv5
check("v2.8.0 gmm (r5 S1-2): a plain IV fit with k = 5 and m = 10 has no 'did not search every subspace' notice and "
      "takes under 20 s (it took 24.9 s and printed the notice)", dt_iv5 < 20
      and not any("upper bound" in w["message"] for w in g_iv5["warnings"]),
      (dt_iv5, [w["message"][:50] for w in g_iv5["warnings"]]))

r_u = np.random.default_rng(0)
zu = r_u.standard_normal((300, 3)); xu = zu.sum(1) + r_u.standard_normal(300); yu = 2 * xu + r_u.standard_normal(300)
un_res = []
for k_, mom_, th0_ in [(1, lambda t: (yu - 2.0 * xu)[:, None] * zu, [0.3]),
                       (2, lambda t: (yu - t[0] * xu)[:, None] * zu, [1.0, 0.5]),
                       (3, lambda t: (yu - t[0] * xu - t[1] * zu[:, 0])[:, None] * np.column_stack([zu, zu[:, 0] ** 2]),
                        [1.0, 0.0, 0.5])]:
    try:
        gu_ = est.gmm(mom_, th0_, show=False)
        un_res.append((k_, gu_["rank_stat"], any("may not be identified" in w["message"] for w in gu_["warnings"])))
    except Exception as e_:
        un_res.append((k_, repr(e_)[:80], False))
check("v2.8.0 gmm (r3 S1-2): a parameter that does not enter the moments, k = 1, 2, 3: rank statistic 0 and the "
      "'may not be identified' warning, no exception", all(v == 0.0 and w for _, v, w in un_res), un_res)

# review r2 (finding before r1): with the offset, S of the moments looked singular on its own scale, was floored,
# and the estimate moved (2.0486 at off 1000 against 2.0212). Iterated GMM is a fixed point and invariant to the
# recombination: the estimate and SEs at off 1e3 and 1e4 equal those at off 0, without the positive-definiteness warning
it_ref = est.gmm(_lin_moments, [0.0, 0.0, 0.0], args=(y_i0, X_i0, Z_i0), steps="iterated", tol=1e-12, show=False)
it_bad = []
for off_ in (1e3, 1e4):
    yi, Xi, Zi = _inv_design(off_)
    ri = est.gmm(_lin_moments, [0.0, 0.0, 0.0], args=(yi, Xi, Zi), weight=np.diag(1 / np.mean(Zi ** 2, 0)),
                 steps="iterated", tol=1e-12, show=False)
    dx = abs(ri["params"].iloc[2] - it_ref["params"].iloc[2])
    dse = abs(ri["table"]["se"].iloc[2] / it_ref["table"]["se"].iloc[2] - 1)
    if not (dx < 1e-6 and dse < 1e-5) or any("positive definite" in w["message"] for w in ri["warnings"]):
        it_bad.append((off_, ri["params"].iloc[2], it_ref["params"].iloc[2], dse))
check("v2.8.0 gmm (r2): iterated GMM with an exogenous offset of 1e3 and 1e4: same slope (abs <= 1e-6) and SE "
      "(rel <= 1e-5) as with no offset, and no 'S is not positive definite' warning", not it_bad, it_bad)

# review r2, S2-4: with persistent derivatives the rank test over-rejects (size 0.21 at a lag-1 autocorrelation of 0.5
# without lags, 0.39 at 0.9 with 4 lags; claude/medicoes-v2.8.0.md M7). Warning when the largest lag-1 autocorrelation
# of vec(dg_i/dtheta') passes 0.4 (no lags) or 0.6 (lags) and the statistic divided by the AR(1) long-run variance
# factor the kernel misses no longer rejects. used["rank_test_ac1"] against np.corrcoef on the lagged columns.
def _ar_p(r, n, rho, k):
    e = r.standard_normal((n + 200, k))
    x = np.zeros_like(e)
    for t in range(1, n + 200):
        x[t] = rho * x[t - 1] + e[t]
    return x[200:]


def _persist_fit(rho, pi, lags, seed, n=240, data=False):
    r = np.random.default_rng(seed)
    z = _ar_p(r, n, rho, 3)
    x = pi * z.sum(1) + _ar_p(r, n, rho, 1)[:, 0] + 1.0
    X, Z = np.column_stack([np.ones(n), x]), np.column_stack([np.ones(n), z])
    y = x + r.standard_normal(n)
    if data:
        return y, X, Z
    return est.gmm(_lin_moments, [0.0, 1.0], args=(y, X, Z), hac_lags=lags, steps="one-step", show=False), X, Z


per_h0, Xp, Zp = _persist_fit(0.9, 0.0, None, 1)
Dp = -(Zp[:, :, None] * Xp[:, None, :]).reshape(240, -1)
ac_ref = max(abs(np.corrcoef(Dp[1:, j], Dp[:-1, j])[0, 1]) for j in range(Dp.shape[1]) if Dp[:, j].std() > 0)
pw = lambda g: any(w["level"] == "warning" and "persistent" in w["message"] for w in g["warnings"])
check("v2.8.0 gmm (r2 S2-4): AR(0.9) instruments and regressor, irrelevant instruments, no lags: the rank test "
      "rejects but gets the persistence warning; used['rank_test_ac1'] equals the lag-1 autocorrelation computed "
      "by np.corrcoef (abs 0.01)", per_h0["rank_p"] < 0.05 and pw(per_h0)
      and abs(per_h0["used"]["rank_test_ac1"] - ac_ref) < 0.01, (per_h0["rank_p"], per_h0["used"]["rank_test_ac1"], ac_ref))
# review r3, S2-3/S2-4 (decision of 2026-11-26: always warn, with the condition in the text): the check reads the
# row order as time order (a cross-section sorted by x has a lag-1 autocorrelation of 0.97 with iid data) and sees
# only lag-1 persistence (seasonal persistence escapes it). The message and the action say both; and printed by show.
pw_msg = [w for w in per_h0["warnings"] if "persistent" in w["message"]]
check("v2.8.0 gmm (r3 S2-3/S2-4): the persistence warning says it holds only if the rows are in time order and not "
      "in a cross-section, and its action that the check sees only lag-1 persistence (seasonal escapes it)",
      len(pw_msg) == 1 and "if the rows are in time order" in pw_msg[0]["message"]
      and "cross-section" in pw_msg[0]["message"] and "lag-1" in pw_msg[0]["action"]
      and "seasonal" in pw_msg[0]["action"], [w["message"][-160:] for w in pw_msg])
_buf_pw = io.StringIO()
with contextlib.redirect_stdout(_buf_pw):
    est.gmm(_lin_moments, [0.0, 1.0], args=_persist_fit(0.9, 0.0, None, 1, data=True), steps="one-step", show=True)
check("v2.8.0 gmm (r3 S2-3): show prints the persistence warning with its time-order condition",
      "if the rows are in time order" in _buf_pw.getvalue(), _buf_pw.getvalue()[-300:])
per_iid, _, _ = _persist_fit(0.0, 0.3, None, 1)
per_mod, _, _ = _persist_fit(0.5, 0.3, 4, 1)
check("v2.8.0 gmm (r2 S2-4): strong instruments with iid data, and with AR(0.5) data and 4 lags: rejects, no "
      "persistence warning", per_iid["rank_p"] < 0.05 and not pw(per_iid) and per_mod["rank_p"] < 0.05
      and not pw(per_mod), (per_iid["rank_p"], per_mod["rank_p"], per_mod["used"]["rank_test_ac1"]))
per_b, _, _ = _persist_fit(0.8, 0.3, 8, 0)
check("v2.8.0 gmm (r2 S2-4): AR(0.8) data, informative instruments, 8 Bartlett lags (lag-1 autocorrelation 0.84, p "
      "2.7e-4): deflated only by the long-run variance the 8 lags miss, the statistic still rejects -> no warning "
      "(without the credit for the lags it would warn)", per_b["rank_p"] < 0.05 and per_b["used"]["rank_test_ac1"] >= 0.6
      and not pw(per_b), (per_b["rank_p"], per_b["used"]["rank_test_ac1"]))
check("v2.8.0 gmm (r2 S2-4): the Euler equation simulated with n = 4998 (lag-1 autocorrelation about 0.4, p 1e-193) "
      "gets no persistence warning: divided by the long-run factor the statistic still rejects", not pw(ge), ge["rank_p"])

# review r2, S3: a year-like regressor next to the constant makes the Wald inf near an axis; BFGS then printed 15
# RuntimeWarnings to the user's console (the reviewer's e5.py, seed 0)
r_y = np.random.default_rng(0)
yr_ = r_y.integers(2018, 2021, 600).astype(float)
z1y, z2y, vy = r_y.standard_normal(600), r_y.standard_normal(600), r_y.standard_normal(600)
xy_ = 0.4 * z1y + 0.3 * z2y + vy
yy_ = 1 + 0.1 * (yr_ - 2019) + 2 * xy_ + 0.5 * vy + r_y.standard_normal(600)
with warnings.catch_warnings(record=True) as rec_y:
    warnings.simplefilter("always")
    gy_ = est.gmm(_lin_moments, [0.0, 0.0, 0.0], args=(yy_, np.column_stack([np.ones(600), yr_, xy_]),
                                                       np.column_stack([np.ones(600), yr_, z1y, z2y])), show=False)
check("v2.8.0 gmm (r2 S3): rank test with a year-like regressor (k = 3): no RuntimeWarning reaches the user, and the "
      "statistic is finite and rejects", not any(issubclass(q.category, RuntimeWarning) for q in rec_y)
      and np.isfinite(gy_["rank_stat"]) and gy_["rank_p"] < 0.05,
      ([str(q.message)[:60] for q in rec_y], gy_["rank_stat"]))

# S2-2: k >= 3 in seconds (k = 5, m = 10, n = 2000 took 397 s), and the minimum over directions against an
# independent optimizer (Powell from 40 random starts on the Wald of D(c) computed here)
r_k = np.random.default_rng(85)
nk = 2000
zk = r_k.standard_normal((nk, 9))
vk = r_k.standard_normal((nk, 4))
xk = 0.5 * zk[:, :1] + 0.5 * zk[:, :4] + vk
yk = 1.0 + xk.sum(1) + 0.5 * vk[:, 0] + r_k.standard_normal(nk)
Xk, Zk = np.column_stack([np.ones(nk), xk]), np.column_stack([np.ones(nk), zk])
import time as _time
t0_ = _time.time()
gk_ = est.gmm(_lin_moments, np.zeros(5), args=(yk, Xk, Zk), show=False)
dt_ = _time.time() - t0_
Dk = -(Zk[:, :, None] * Xk[:, None, :])                     # derivative of z_i (y_i - x_i'theta): -z_i x_i'


def _wald_k(c):
    c = c / np.linalg.norm(c)
    d = Dk @ c
    u = d - d.mean(0)
    return nk * d.mean(0) @ np.linalg.solve(u.T @ u / nk, d.mean(0))


rk_ref = min(optimize.minimize(_wald_k, r_k.standard_normal(5), method="Powell").fun for _ in range(40))
check("v2.8.0 gmm: k = 5, m = 10, n = 2000: the whole fit in under 60 s and the rank statistic equals the minimum "
      "found by Powell from 40 starts (rel <= 1e-6)", dt_ < 60 and abs(gk_["rank_stat"] / rk_ref - 1) < 1e-6,
      (dt_, gk_["rank_stat"], rk_ref))

# truncated kernel with an indefinite S (an MA(1) with a unit root in the MA part, two lags; seed 1)
r_neg = np.random.default_rng(1)
e_neg = r_neg.standard_normal(81)
x_neg = e_neg[1:] - e_neg[:-1]
gneg = est.gmm(lambda th, x: (x - th[0])[:, None], [0.0], args=(x_neg,), hac_lags=2, kernel="truncated", show=False)
check("v2.8.0 gmm: truncated kernel with a negative S -> warning, a positive weight, finite estimate",
      any(w["level"] == "warning" and "not positive definite" in w["message"] for w in gneg["warnings"])
      and np.isfinite(gneg["params"].iloc[0]) and np.linalg.eigvalsh(gneg["weight"]).min() > 0)
gpos = est.gmm(lambda th, x: (x - th[0])[:, None], [0.0], args=(x_neg,), hac_lags=2, kernel="bartlett", show=False)
check("v2.8.0 gmm: the same data with the Bartlett kernel -> no positive-definiteness warning",
      not any("positive definite" in w["message"] for w in gpos["warnings"]))

# iterated GMM that is not allowed to settle
g_ns = est.gmm(_lin_moments, [0.0, 0.0], args=(y80, X80, Z80), steps="iterated", maxiter=1, tol=0.0, show=False)
check("v2.8.0 gmm: iterated GMM stopped by maxiter -> converged False and the warning",
      g_ns["converged"] is False and any("did not settle" in w["message"] for w in g_ns["warnings"]))

# few observations per moment
few = est.gmm(_lin_moments, [0.0, 0.0], args=(y80[:39], X80[:39], Z80[:39]), show=False)
enough = est.gmm(_lin_moments, [0.0, 0.0], args=(y80[:40], X80[:40], Z80[:40]), show=False)
check("v2.8.0 gmm: 39 observations for 4 moments -> notice; 40 -> no notice",
      any("per moment" in w["message"] for w in few["warnings"])
      and not any("per moment" in w["message"] for w in enough["warnings"]))

# stdout: labels the reader sees
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    est.gmm(_lin_moments, [0.0, 0.0], args=_iv_case(0.0, 0), names=["const", "x"])
txt = buf.getvalue()
check("v2.8.0 gmm show: prints the method, the table, J with 'p (right tail)', the CDF labelled as not the "
      "p-value, the identification line saying a rejection does not rule out weak identification, and each finding "
      "with its action",
      "GMM (two-step)" in txt and "estimate" in txt and "p (right tail)" in txt and "not the p-value" in txt
      and "Cragg-Donald" in txt and "does not rule out weak identification" in txt
      and "WARNING: the parameters may not be identified" in txt and "action:" in txt
      and "per df" not in txt and "weak below" not in txt, txt[-500:])
check("v2.8.0 gmm: 'used' records the choices actually applied", g80["used"]["steps"] == "two-step"
      and g80["used"]["first_weight"] == "identity" and g80["used"]["n"] == n80 and g80["used"]["m"] == 4
      and g80o["used"]["first_weight"] == "user" and g80["used"]["skill_version"])

# refusals
for bad, kw in (("steps", dict(steps="three")), ("kernel", dict(kernel="tukey", hac_lags=2)),   # "parzen" until v2.11.3; v2.12.0 added that kernel
                ("hac_lags", dict(hac_lags=-1))):
    try:
        est.gmm(_lin_moments, [0.0, 0.0], args=(y80, X80, Z80), show=False, **kw)
        refused = False
    except ValueError:
        refused = True
    check(f"v2.8.0 gmm: refuses a bad {bad}", refused)
try:
    est.gmm(_lin_moments, [0.0, 0.0, 0.0], args=(y80, X80[:, :1].repeat(3, 1), Z80[:, :2]), show=False)
    under = False
except ValueError:
    under = True
check("v2.8.0 gmm: fewer moments than parameters is refused (not identified)", under)

# S2-3: a user Jacobian is checked once against central differences (it was reshaped silently and gave other estimates
# and SEs with converged=True). A wrong shape is an error; wrong values are a "probably wrong" warning (since the
# decision of 2026-11-26 after review r5 the check never refuses: four rounds of "refuse only when clear" rules each
# let a wrong Jacobian pass silently or refused a right one somewhere; these checks expected a refusal before)


def _jac_fit(*a, **kw):
    """('error', message) when gmm raises, else ('fit', [warning messages])."""
    try:
        return "fit", [w["message"] for w in est.gmm(*a, show=False, **kw)["warnings"]]
    except ValueError as e_:
        return "error", str(e_)


def _wrong(r_, col=None):
    return r_[0] == "fit" and any("probably wrong" in m and (col is None or f"column(s) [{col}]" in m)
                                  for m in r_[1])
jac_ok = lambda th, y, X, Z: -(Z.T @ X) / len(y)                 # d mean(z (y - X theta)) / d theta' : m x k
gj = est.gmm(_lin_moments, [0.0, 0.0], args=(y80, X80, Z80), jacobian=jac_ok, show=False)
check("v2.8.0 gmm: the right analytic Jacobian is accepted and gives the closed-form estimate (rel <= 1e-9)",
      np.allclose(gj["params"].to_numpy(), th2, rtol=1e-9, atol=0))
for lab, jf in (("transposed (k x m)", lambda th, y, X, Z: (-(Z.T @ X) / len(y)).T),
                ("wrong values, right shape", lambda th, y, X, Z: -2.0 * (Z.T @ X) / len(y))):
    r_jf = _jac_fit(_lin_moments, [0.0, 0.0], args=(y80, X80, Z80), jacobian=jf)
    check(f"v2.8.0 gmm: a {lab} Jacobian is refused for its shape, or flagged 'probably wrong'",
          (r_jf[0] == "error" and "must return an array of shape (m, k) = (4, 2)" in r_jf[1]) if "transposed" in lab
          else _wrong(r_jf), r_jf)
Zsq = Z80[:, :2]                                                  # m = k = 2: a transposed square Jacobian
sq = _jac_fit(_lin_moments, [0.0, 0.0], args=(y80, X80, Zsq), jacobian=lambda th, y, X, Z: (-(Z.T @ X) / len(y)).T)
check("v2.8.0 gmm: a transposed square Jacobian (m = k) is flagged 'probably wrong' by the check against central "
      "differences", _wrong(sq), sq)

# S3-2: moments that become NaN during the search stop with a message that says so (it was numpy's error)
xn = np.random.default_rng(86).standard_normal(200) + 2.0
try:
    est.gmm(lambda th, x: np.column_stack([x - th[0], (x - th[0]) * np.where(th[0] > 1.5, np.nan, 1.0)]), [0.0],
            args=(xn,), show=False)
    nan_msg = ""
except ValueError as err:
    nan_msg = str(err)
check("v2.8.0 gmm: moments that turn NaN in the search -> ValueError naming theta and suggesting bounds",
      "NaN or inf at theta" in nan_msg and "bounds" in nan_msg, nan_msg)

# review r2, S1-2: the Jacobian check compared the whole matrix, so a wrong column in small units hid behind a
# large one (regressor in units of 1e-4, second column x 2: accepted, SE 172.7 instead of 345.3). Now per column.
r_j = np.random.default_rng(0)
zj, vj = r_j.standard_normal((400, 3)), r_j.standard_normal(400)
xj = zj.sum(1) + vj
Xj = np.column_stack([np.ones(400), 1e-4 * xj])
Zj = np.column_stack([np.ones(400), zj])
yj = 1 + 2.0 * xj + 0.5 * vj + r_j.standard_normal(400)
jac_j = lambda th, y, X, Z: -(Z.T @ X) / len(y)


def _jac_col2(th, y, X, Z):
    D = -(Z.T @ X) / len(y)
    D[:, 1] *= 2.0
    return D


col_r = _jac_fit(_lin_moments, [0.0, 0.0], args=(yj, Xj, Zj), jacobian=_jac_col2)
gj_ok = est.gmm(_lin_moments, [0.0, 0.0], args=(yj, Xj, Zj), jacobian=jac_j, show=False)
gj_num = est.gmm(_lin_moments, [0.0, 0.0], args=(yj, Xj, Zj), show=False)
check("v2.8.0 gmm (r2 S1-2): a Jacobian with one wrong column in small units is flagged 'probably wrong' naming "
      "the column; the right one gets no jacobian warning and the SEs of the numerical fit (rel <= 1e-6)",
      _wrong(col_r, 1) and not any("jacobian" in w["message"] for w in gj_ok["warnings"])
      and np.allclose(gj_ok["table"]["se"], gj_num["table"]["se"], rtol=1e-6, atol=0), col_r)

# S2-3 and the steps: a parameter of order 1e-4 (an exponential rate). The right analytic Jacobian was refused
# (finite-difference step with an absolute floor), and without a Jacobian the fit moved by 1.4e-4 (estimate) and
# 0.3% (SE). Reference: the same moments with theta in units of 1e-4 (lam = 1e4 theta, a parameter near 2).
x_r = np.random.default_rng(0).exponential(1e4, size=2000)
mom_r = lambda th, x: np.column_stack([x - 1 / th[0], x ** 2 - 2 / th[0] ** 2])
jac_r = lambda th, x: np.array([[1 / th[0] ** 2], [4 / th[0] ** 3]])


def _gmm_or_failed(*a, **kw):
    """est.gmm, or a stand-in with NaN numbers when it raises, so the checks below fail one by one instead of
    stopping the file (review r3, S3: two mutants were caught only by the exception)."""
    try:
        return est.gmm(*a, **kw)
    except Exception as e_:                       # noqa: BLE001
        print(f"  (gmm raised {type(e_).__name__}: {str(e_)[:100]})")
        k_ = len(np.atleast_1d(a[1]))
        return {"params": pd.Series(np.full(k_, np.nan)), "table": pd.DataFrame({"se": np.full(k_, np.nan)}),
                "converged": False, "warnings": [], "rank_p": np.nan, "rank_stat": np.nan}


g_rn = _gmm_or_failed(mom_r, [2e-4], args=(x_r,), show=False)
g_ra = _gmm_or_failed(mom_r, [2e-4], args=(x_r,), jacobian=jac_r, show=False)
g_rl = est.gmm(lambda la, x: mom_r(np.asarray(la) * 1e-4, x), [2.0], args=(x_r,), show=False)
eq_r = [(g["params"].iloc[0] / (g_rl["params"].iloc[0] * 1e-4) - 1, g["table"]["se"].iloc[0] /
         (g_rl["table"]["se"].iloc[0] * 1e-4) - 1) for g in (g_rn, g_ra)]
check("v2.8.0 gmm (r2 S2-3): theta of order 1e-4: the right analytic Jacobian is accepted, and with or without it "
      "the estimate and SE equal those with theta rescaled to order 1 (rel <= 1e-7 and 1e-5)",
      all(abs(a) < 1e-7 and abs(b) < 1e-5 for a, b in eq_r), eq_r)

# review r3, S2-2: steps relative to max(|theta|, |theta0|) brought the error back when theta0 is far from the
# estimate (the usual start of 1: estimate off by 1.4e-4, SE by 3.4e-3); steps relative to the estimate would fail
# when it is 0 by chance. The steps are now on the scale of the response. (a) rate of order 1e-4 started at 1.
with warnings.catch_warnings(record=True) as rec_r1:
    warnings.simplefilter("always")
    g_r1 = _gmm_or_failed(mom_r, [1.0], args=(x_r,), bounds=[(1e-12, None)], show=False)
check("v2.8.0 gmm (r3 S3): started at 1 the search tries steps where 1/theta is undefined: no RuntimeWarning reaches "
      "the user (it printed the user's 'divide by zero' and a matmul 'invalid value')",
      not any(issubclass(q.category, RuntimeWarning) for q in rec_r1), [str(q.message)[:60] for q in rec_r1])
eq_r1 = (g_r1["params"].iloc[0] / (g_rl["params"].iloc[0] * 1e-4) - 1,
         g_r1["table"]["se"].iloc[0] / (g_rl["table"]["se"].iloc[0] * 1e-4) - 1)
check("v2.8.0 gmm (r3 S2-2): theta of order 1e-4 started at theta0 = 1: estimate and SE equal those with theta "
      "rescaled to order 1 (rel <= 1e-7 and 1e-5)", g_r1["converged"] and abs(eq_r1[0]) < 1e-7 and abs(eq_r1[1]) < 1e-5,
      eq_r1)
# (b) exactly identified IV whose slope estimate is 0 up to rounding (the error is made orthogonal to the
# instrument in the sample), started at (0, 0) (r4: from (1, 1) the old relative steps passed too): SEs against
# the robust IV formula written here,
# V = (Z'X)^-1 (sum e_i^2 z_i z_i') (X'Z)^-1
r_z = np.random.default_rng(4)
nz = 800
zz = r_z.standard_normal(nz)
xz = zz + r_z.standard_normal(nz)
Zz = np.column_stack([np.ones(nz), zz])
Xz = np.column_stack([np.ones(nz), xz])
ez = r_z.standard_normal(nz) * (1 + 0.5 * np.abs(zz))
ez = ez - Zz @ np.linalg.lstsq(Zz, ez, rcond=None)[0]
yz = 3.0 + ez
g_z = _gmm_or_failed(_lin_moments, [0.0, 0.0], args=(yz, Xz, Zz), show=False)
bz = np.linalg.solve(Zz.T @ Xz, Zz.T @ yz)
uz = yz - Xz @ bz
Az = np.linalg.inv(Zz.T @ Xz)
Vz = Az @ (Zz.T * uz ** 2) @ Zz @ Az.T
se_z = np.sqrt(np.diag(Vz))
check("v2.8.0 gmm (r3 S2-2, r4 S3-5): slope estimated at 0 up to rounding (|b| < 1e-12), started at (0, 0) (where "
      "steps relative to theta fail): estimates and "
      "SEs equal the IV closed form (abs 1e-10, rel 1e-7)", abs(bz[1]) < 1e-12
      and np.allclose(g_z["params"], bz, rtol=0, atol=1e-10)
      and np.allclose(g_z["table"]["se"], se_z, rtol=1e-7, atol=0), (bz, g_z["params"].tolist(), g_z["table"]["se"].tolist(), se_z))

# S2-1: a NaN at a trial step of the search is recoverable (the trust region shrinks); it raised ValueError from a
# start of 2e-4 (the search tried theta = 0, where 1/theta is undefined)
g_s1 = _gmm_or_failed(mom_r, [1e-4], args=(x_r,), show=False)
check("v2.8.0 gmm (r2 S2-1): start 2e-4 with x - 1/theta converges to the same estimate as a start of 1e-4 "
      "(rel <= 1e-8), no error", g_rn["converged"] and abs(g_rn["params"].iloc[0] / g_s1["params"].iloc[0] - 1) < 1e-8,
      (g_rn["params"].iloc[0], g_s1["params"].iloc[0]))

# review r3, S2-5: finite differences that are exactly 0 at both steps are no reference. GMM for a median (an
# indicator moment) with a kernel-density Jacobian, the main reason to pass one, was refused as a "clear"
# disagreement; a subgradient at a kink at theta0 too. Now a warning, and the rank test (which differentiates the
# contributions numerically: 0 for step functions) is not computed, with a notice; a true zero column with noise
# of 1e-20 in the analytic one passes silently.
r_md = np.random.default_rng(0)
y_md = r_md.standard_normal(400)
z_md = np.column_stack([np.ones(400), r_md.standard_normal(400)])
mom_md = lambda t: ((y_md <= t[0]) - 0.5)[:, None] * z_md
jac_md = lambda t: (stats.gaussian_kde(y_md)(t[0])[0] * z_md.mean(0))[:, None]
md_res = []
for th0_ in (0.1, 0.0):
    try:
        g_md = est.gmm(mom_md, [th0_], jacobian=jac_md, steps="one-step", show=False)
        frac = float(np.mean(y_md <= g_md["params"].iloc[0]))
        md_res.append((0.45 <= frac <= 0.55,
                       any("finite differences of the mean moment are 0" in w["message"] for w in g_md["warnings"]),
                       np.isnan(g_md["rank_p"]) and any("rank test of the Jacobian was not computed" in w["message"]
                                                         for w in g_md["warnings"]),
                       not any("may not be identified" in w["message"] for w in g_md["warnings"])))
    except Exception as e_:
        md_res.append(repr(e_)[:120])
check("v2.8.0 gmm (r3 S2-5): GMM for a median with a kernel-density jacobian, started at 0.1 and at 0: accepted, "
      "estimate between the 45% and 55% sample quantiles, a 'not checked' warning, the rank test not computed (with "
      "its notice, no 'may not be identified')", all(r_ == (True, True, True, True) for r_ in md_res), md_res)
r_kk = np.random.default_rng(1)
e_kk = r_kk.standard_normal(300)
mom_kk = lambda t: np.column_stack([np.abs(t[0] - 0.3) + 0.0 * e_kk, e_kk + 1.0 - t[0]])
jac_kk = lambda t: np.array([[1.0], [-1.0]])          # a subgradient of |theta - 0.3| at 0.3
try:
    g_kk = est.gmm(mom_kk, [0.3], jacobian=jac_kk, steps="one-step", show=False)
    kk_ok = any("not checked in column(s) [0]" in w["message"] for w in g_kk["warnings"])
except Exception as e_:
    kk_ok, g_kk = False, repr(e_)[:120]
check("v2.8.0 gmm (r3 S2-5): a subgradient at a kink at theta0 (|theta - 0.3| started at 0.3): not refused, a 'not "
      "checked' warning", kk_ok, g_kk if not kk_ok else None)
r_zc = np.random.default_rng(2)
zz_ = r_zc.standard_normal((300, 3)); xz_ = zz_.sum(1) + r_zc.standard_normal(300); yz_ = 2 * xz_ + r_zc.standard_normal(300)
mom_zc = lambda t: (yz_ - t[0] * xz_)[:, None] * zz_
jac_zc = lambda t: np.column_stack([-(zz_ * xz_[:, None]).mean(0), np.full(3, 1e-20)])
g_zc = _gmm_or_failed(mom_zc, [1.0, 0.5], jacobian=jac_zc, show=False)
# since r6 the column is also checked at the estimate: the 1e-20 column lets theta2 run to about -8e19, where it
# claims a change of the moments of about 0.8 of their scale over the estimate's own size, which the moments (that
# ignore theta2) do not show: "probably wrong" (do not report), with the rank test's "may not be identified"
check("v2.8.0 gmm (r3 S3, r6): a parameter outside the moments, with noise of 1e-20 in its analytic column: no "
      "'disagrees' or 'not checked' warning, the 'do not change at all' warning (theta2 ran to ~-8e19) and the 'may "
      "not be identified' warning",
      not any(("disagrees" in w["message"] or "not checked" in w["message"]) for w in g_zc["warnings"])
      and any("do not change at all" in w["message"] for w in g_zc["warnings"])
      and abs(g_zc["params"].iloc[1]) > 1e15
      and any("may not be identified" in w["message"] for w in g_zc["warnings"]),
      [w["message"][:70] for w in g_zc["warnings"]])

# the other side: a wrong entry where the true Jacobian is a structural 0 (each moment depends on one parameter;
# the user's has 0.5 off the diagonal) is never accepted silently: the 'not checked' warning says the jacobian is
# wrong there if the moment does not depend on that parameter (r5: with the probe, a far start or moments that are
# NaN out of the domain made it pass; the probe is gone)
r_sz = np.random.default_rng(3)
zsz = r_sz.standard_normal((400, 2)); x1sz = zsz[:, 0] + r_sz.standard_normal(400); x2sz = zsz[:, 1] + r_sz.standard_normal(400)
y1sz, y2sz = x1sz + r_sz.standard_normal(400), x2sz + r_sz.standard_normal(400)
mom_sz = lambda t: np.column_stack([zsz[:, 0] * (y1sz - t[0] * x1sz), zsz[:, 1] * (y2sz - t[1] * x2sz)])
jac_sz = lambda t: np.array([[-(zsz[:, 0] * x1sz).mean(), 0.5], [0.5, -(zsz[:, 1] * x2sz).mean()]])
sz_r = _jac_fit(mom_sz, [0.5, 0.5], jacobian=jac_sz)


def _jac_flag(r_):
    return r_[0] == "fit" and any(("probably wrong" in m or "jacobian not checked" in m) for m in r_[1])


# the reviewer's designs (r4 p16, r5 q6): a far start with a Poisson block (rms 4e7 and 8e11), and moments that are NaN
# for theta1 <= 0
r_p16 = np.random.default_rng(3)
xp16 = r_p16.standard_normal(400); yp16 = r_p16.poisson(np.exp(0.3 * xp16)).astype(float)
zp16 = r_p16.standard_normal(400); x2p16 = zp16 + r_p16.standard_normal(400); y2p16 = x2p16 + r_p16.standard_normal(400)
mom_p16 = lambda t: np.column_stack([yp16 - np.exp(t[0] * xp16), (yp16 - np.exp(t[0] * xp16)) * xp16,
                                     zp16 * (y2p16 - t[1] * x2p16), (y2p16 - t[1] * x2p16)])
def _jac_p16(t, off):
    mu = np.exp(t[0] * xp16)
    return np.array([[-(mu * xp16).mean(), off], [-(mu * xp16 * xp16).mean(), 0], [0, -(zp16 * x2p16).mean()],
                     [0, -x2p16.mean()]])
r_q6 = np.random.default_rng(0)
xq6 = 1.0 + r_q6.standard_normal(1000); zq6 = r_q6.standard_normal(1000)
def _mom_q6(t):
    if t[1] <= 0:
        return np.full((1000, 3), np.nan)
    e = xq6 - t[0]
    return np.column_stack([e, e * zq6, e ** 2 - t[1]])
jac_q6 = lambda t: np.array([[-1.0, 5.0], [-zq6.mean(), 0.0], [-2 * (xq6 - t[0]).mean(), -1.0]])
sz_all = [sz_r] + [_jac_fit(mom_p16, [t_, 0.5], jacobian=lambda t, o_=o_: _jac_p16(t, o_))
                   for t_ in (6.0, 9.0) for o_ in (0.5, 5.0)] + [_jac_fit(_mom_q6, [0.5, 0.5], jacobian=jac_q6)]
check("v2.8.0 gmm (r3 S2-5, r5 S1-3/S1-4): a non-zero entry where the true Jacobian is a structural 0 always gets a "
      "jacobian warning ('probably wrong' or 'not checked'): next to the moment it belongs to, with a far start "
      "(theta0 6 and 9), and with moments that are NaN outside their domain", all(_jac_flag(r_) for r_ in sz_all),
      [r_ for r_ in sz_all if not _jac_flag(r_)])

# review r4, S1-b: one rounding floor for all moments (rms of all contributions at theta0) let a wrong sign pass
# silently when one block of moments was far larger than another (a Poisson block at theta0 = 10: rms 1e12; a block
# in units of 1e12). Each moment is now on its own scale: flagged 'probably wrong' in both.
r_fs = np.random.default_rng(0)
xfs = r_fs.standard_normal(1000); yfs = r_fs.poisson(np.exp(0.3 * xfs)).astype(float)
wfs = np.exp(0.5) + r_fs.standard_normal(1000)
mom_fs = lambda t: np.column_stack([yfs - np.exp(t[0] * xfs), (yfs - np.exp(t[0] * xfs)) * xfs, wfs - np.exp(t[1]),
                                    (wfs - np.exp(t[1])) * xfs])
def _jac_fs(t, sg):
    mu = np.exp(t[0] * xfs)
    return np.array([[-(mu * xfs).mean(), 0], [-(mu * xfs * xfs).mean(), 0], [0, -sg * np.exp(t[1])],
                     [0, -sg * np.exp(t[1]) * xfs.mean()]])
r_mu = np.random.default_rng(1)
xmu = r_mu.standard_normal(500) + 1; wmu = r_mu.standard_normal(500) + np.exp(0.5)
mom_mu = lambda t: np.column_stack([1e12 * (xmu - t[0]), wmu - np.exp(t[1]), 1e12 * (xmu ** 2 - t[0] ** 2 - 1)])
jac_mu = lambda t: np.array([[-1e12, 0], [0, +np.exp(t[1])], [-2e12 * t[0], 0]])       # wrong sign in column 1
fs_res = [_jac_fit(mom_fs, [10.0, 0.0], jacobian=lambda t: _jac_fs(t, -1.0)),
          _jac_fit(mom_mu, [1.0, 0.5], jacobian=jac_mu)]
ok_fs = _gmm_or_failed(mom_fs, [10.0, 0.0], jacobian=lambda t: _jac_fs(t, 1.0), show=False)
check("v2.8.0 gmm (r4 S1-b): a wrong sign in a small block next to a block 1e12 larger is flagged 'probably wrong' in "
      "column 1 (a Poisson block at theta0 = 10, and moments in units of 1e12); the right Jacobian at theta0 = 10 gets "
      "no jacobian warning (estimate 0.2574, 0.5341)", all(_wrong(r_, 1) for r_ in fs_res)
      and not any("jacobian" in w["message"] for w in ok_fs["warnings"])
      and np.allclose(ok_fs["params"], [0.2574, 0.5341], atol=1e-4), (fs_res, list(ok_fs["params"])))

# review r4, S2-a: with 15 or 30 observations and a start away from the data a right kernel-density Jacobian was
# refused. The check never refuses now: a 'not checked' warning; with an estimate left exactly at theta0, a warning
# that the search could not move.
md_small = []
for n_, t0_ in ((15, 1e-3), (15, 2.0), (30, 1e-3), (30, 2.0), (60, 1e-3)):
    r_ = np.random.default_rng(0)
    ys_ = r_.standard_normal(n_); zs_ = np.column_stack([np.ones(n_), r_.standard_normal(n_)])
    try:
        g_ = est.gmm(lambda t, ys_=ys_, zs_=zs_: ((ys_ <= t[0]) - 0.5)[:, None] * zs_, [t0_],
                     jacobian=lambda t, ys_=ys_, zs_=zs_: (stats.gaussian_kde(ys_)(t[0])[0] * zs_.mean(0))[:, None],
                     steps="one-step", show=False)
        stuck = g_["params"].iloc[0] == t0_
        md_small.append(any("not checked" in w["message"] for w in g_["warnings"])
                        and (not stuck or any("exactly theta0" in w["message"] for w in g_["warnings"])))
    except ValueError as e_:
        md_small.append(str(e_)[:60])
check("v2.8.0 gmm (r4 S2-a): GMM for a median with 15 to 60 observations, started at 1e-3 or 2: the kernel-density "
      "jacobian is used with a 'not checked' warning (it was refused), and an estimate left at theta0 is flagged",
      all(v is True for v in md_small), md_small)
# review r4, S2-e: without a jacobian the same moments returned theta0 with SE 0 and converged=True, silently. A
# stationary point at the start looks the same locally (r5 S2-2: theta entering as t1^2, started at 0), so both get a
# warning (no longer an error) that names step functions and stationary points and says not to report the estimates
nj_r = _jac_fit(mom_md, [0.1], steps="one-step")
r_st = np.random.default_rng(7)
xst = r_st.standard_normal(300) + 1.0
st_r = _jac_fit(lambda t: np.column_stack([xst - t[0] - t[1] ** 2, (xst - t[0] - t[1] ** 2) * xst]), [0.5, 0.0])
check("v2.8.0 gmm (r4 S2-e, r5 S2-2): numerical derivatives of exactly 0 with the estimate left at theta0 (an "
      "indicator moment; a parameter entering as t1^2 started at 0): a warning naming step functions and a "
      "stationary point, no error",
      all(r_[0] == "fit" and any("step functions" in m and "stationary point" in m for m in r_[1]) for r_ in (nj_r, st_r)),
      (nj_r, st_r))

# S2-2: the check stays inside the bounds (log theta with theta0 = 1e-6 next to a lower bound of 1e-8 raised)
x_g = np.random.default_rng(0).gamma(2.0, 1.0, size=1000)
mom_g = lambda th, x: np.column_stack([np.log(x) - np.log(th[0]), x / th[0] - 2.0])
jac_g = lambda th, x: np.array([[-1 / th[0]], [-np.mean(x) / th[0] ** 2]])
g_b1 = _gmm_or_failed(mom_g, [1e-6], args=(x_g,), jacobian=jac_g, bounds=[(1e-8, None)], show=False)
g_b2 = _gmm_or_failed(mom_g, [0.5], args=(x_g,), jacobian=jac_g, bounds=[(1e-8, None)], show=False)
check("v2.8.0 gmm (r2 S2-2): analytic Jacobian, start 1e-6 next to the bound 1e-8: no error, same estimate as "
      "from 0.5 (rel <= 1e-8)", g_b1["converged"] and abs(g_b1["params"].iloc[0] / g_b2["params"].iloc[0] - 1) < 1e-8,
      (g_b1["params"].iloc[0], g_b2["params"].iloc[0]))
lo_b, hi_b = np.array([1e-6]), np.array([np.inf])
fd_b = est._fd_column(lambda t: mom_g(t, x_g).mean(0), np.array([1e-6]), 0, 1e-6 * 6e-6, lo_b, hi_b)
# a moment undefined below its bound (NaN for theta < 0.5) and smooth at it: the difference must not step outside
f_bd = lambda t: np.where(t[0] < 0.5, np.nan, np.array([1.0 - t[0] ** 2, 2.0 - 3 * t[0] ** 2]))
fd_bd = est._fd_column(f_bd, np.array([0.5]), 0, 0.5 * 6.06e-6, np.array([0.5]), np.array([np.inf]))
check("v2.8.0 gmm (r2 S2-2): at a lower bound below which the moments are undefined, the difference stays inside "
      "(finite, equal to the analytic -2 theta and -6 theta, rel 1e-8)",
      np.all(np.isfinite(fd_bd)) and np.allclose(fd_bd, [-1.0, -3.0], rtol=1e-8, atol=0), fd_bd)
check("v2.8.0 gmm: at a lower bound the finite difference is one-sided (second order) and equals the analytic "
      "derivative (rel <= 1e-6)", np.allclose(fd_b, jac_g(np.array([1e-6]), x_g)[:, 0], rtol=1e-6, atol=0), fd_b)

# a disagreement where the finite differences are themselves unstable is a warning, not a refusal (decision of
# 2026-11-26): moments read from a table with a resolution of 1e-5 near the size of the step
q_t = lambda t: np.round(t * 1e5) / 1e5
x_t = np.random.default_rng(3).normal(2, 1, 400)
mom_t = lambda th, x: np.column_stack([x - q_t(th[0]), x ** 2 - q_t(th[0]) ** 2 - 1])
g_t = est.gmm(mom_t, [2.000003], args=(x_t,), jacobian=lambda th, x: np.array([[-1.0], [-2 * th[0]]]), show=False)
check("v2.8.0 gmm: Jacobian disagreeing with unstable finite differences -> warning 'not conclusive', no refusal",
      any(w["level"] == "warning" and "not conclusive" in w["message"] for w in g_t["warnings"]),
      [w["message"] for w in g_t["warnings"]])


# ---------------------------------------------------------------------------------------------
# lr_test: normal linear regression, where LR = n log(SSR_r / SSR_u) exactly at the MLE
# ---------------------------------------------------------------------------------------------
def _ll_normal(th, y, X):
    b, ls = th[:-1], th[-1]
    e = y - X @ b
    return -0.5 * np.log(2 * np.pi) - ls - 0.5 * e ** 2 * np.exp(-2 * ls)


rng_l = np.random.default_rng(82)
nl = 300
Xl = np.column_stack([np.ones(nl), rng_l.standard_normal((nl, 3))])
yl = Xl @ np.array([1.0, 0.5, 0.15, 0.0]) + rng_l.standard_normal(nl)
fu = est.mle(_ll_normal, np.r_[np.zeros(4), 0.0], args=(yl, Xl))
fr = est.mle(_ll_normal, np.r_[np.zeros(2), 0.0], args=(yl, Xl[:, :2]))
ssr = lambda X: float(np.sum((yl - X @ np.linalg.lstsq(X, yl, rcond=None)[0]) ** 2))
lr_cf = nl * np.log(ssr(Xl[:, :2]) / ssr(Xl))
lt = est.lr_test(fu, fr, show=False)
check("v2.8.0 lr_test: equals n log(SSR_r/SSR_u) of the normal regression (rel <= 1e-6), df = 2",
      abs(lt["statistic"] / lr_cf - 1) < 1e-6 and lt["df"] == 2, (lt["statistic"], lr_cf))
check("v2.8.0 lr_test: p is the right tail chi2.sf and chi2_cdf = 1 - p",
      abs(lt["p"] - stats.chi2.sf(lt["statistic"], 2)) < 1e-12 and abs(lt["p"] + lt["chi2_cdf"] - 1) < 1e-12
      and lt["reject"] == (lt["p"] < 0.05))
fr_short = est.mle(_ll_normal, np.r_[np.zeros(2), 0.0], args=(yl[:-1], Xl[:-1, :2]))
try:
    est.lr_test(fu, fr_short, show=False)
    same_n = False
except ValueError:
    same_n = True
check("v2.8.0 lr_test: fits on different samples are refused", same_n)
lb1 = est.lr_test(fu, fr, df=1, boundary=True, show=False)
check("v2.8.0 lr_test: boundary with one restriction -> p = half the chi2(1) p (Self-Liang), with a notice",
      abs(lb1["p"] - 0.5 * stats.chi2.sf(lb1["statistic"], 1)) < 1e-12
      and any(w["level"] == "notice" for w in lb1["warnings"]))
lb2 = est.lr_test(fu, fr, boundary=True, show=False)
check("v2.8.0 lr_test: boundary with two restrictions -> chi2(2) p and the 'conservative' warning",
      abs(lb2["p"] - lt["p"]) < 1e-15 and any("conservative" in w["message"] for w in lb2["warnings"]))
lneg = est.lr_test(fr, fu, df=2, show=False)
check("v2.8.0 lr_test: arguments swapped (LR < 0) -> warning and p = 1",
      lneg["statistic"] < 0 and lneg["p"] == 1.0
      and any("higher log-likelihood" in w["message"] for w in lneg["warnings"]))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    est.lr_test(fu, fr)
check("v2.8.0 lr_test show: prints LR, df, 'p (right tail)' and the CDF labelled as not the p-value",
      "LR =" in buf.getvalue() and "p (right tail)" in buf.getvalue() and "not the p-value" in buf.getvalue())


# v2.8.0 review r6. S1-1: the Jacobian is also checked at the estimate. Euler equation beta g^-gamma R - 1 with three
# instruments; two typical bugs agree with the right Jacobian at the natural start (beta, gamma) = (1, 0): g^+gamma
# instead of g^-gamma (equal at gamma = 0) and a missing factor beta in the gamma column (equal at beta = 1). Both
# passed with no warning (gamma -8.29 instead of 5.66 with the first); the right Jacobian gets none.
r_e6 = np.random.default_rng(0)
g_e6 = np.exp(0.005 + 0.01 * r_e6.standard_normal(900))
R_e6 = np.exp(0.003 + 0.04 * r_e6.standard_normal(900) + 2 * np.log(g_e6) - 0.01)
Z_e6 = np.column_stack([np.ones(899), g_e6[:-1], R_e6[:-1]])
gg_e6, RR_e6 = g_e6[1:], R_e6[1:]
mom_e6 = lambda t: (t[0] * gg_e6 ** (-t[1]) * RR_e6 - 1)[:, None] * Z_e6


def _jac_e6(t, sign=-1.0, beta_factor=True):
    e_ = gg_e6 ** (sign * t[1]) * RR_e6
    d_gamma = -(t[0] if beta_factor else 1.0) * np.log(gg_e6) * e_
    return np.column_stack([(e_[:, None] * Z_e6).mean(0), (d_gamma[:, None] * Z_e6).mean(0)])


r_e6_ok = _jac_fit(mom_e6, [1.0, 0.0], jacobian=_jac_e6)
r_e6_sign = _jac_fit(mom_e6, [1.0, 0.0], jacobian=lambda t: _jac_e6(t, sign=1.0))
r_e6_beta = _jac_fit(mom_e6, [1.0, 0.0], jacobian=lambda t: _jac_e6(t, beta_factor=False))
check("v2.8.0 gmm (r6 S1-1): a Jacobian wrong only away from theta0 (g^+gamma, start gamma = 0; no factor beta, start "
      "beta = 1) is flagged 'probably wrong' at the estimate; the right one is not flagged",
      _wrong(r_e6_sign) and _wrong(r_e6_beta, 1)
      and all(any("at the estimate" in m and "probably wrong" in m for m in r_[1]) for r_ in (r_e6_sign, r_e6_beta))
      and r_e6_ok[0] == "fit" and not any(m.startswith("jacobian") for m in r_e6_ok[1]),
      (r_e6_ok, r_e6_sign, r_e6_beta))

# S1-2: a made-up Jacobian column for a parameter that enters no moment was used (in a reviewer's design theta2 =
# 1.08, SE 0.196) with only "not checked" and no rank test; it is now "probably wrong" (do not report) and the rank
# test is computed (it says "not identified")
r_e7 = np.random.default_rng(7)
z_e7 = r_e7.standard_normal((500, 2)); x_e7 = z_e7 @ [1.0, 0.5] + r_e7.standard_normal(500)
y_e7 = 2.0 * x_e7 + r_e7.standard_normal(500)
mom_e7 = lambda t: (y_e7 - t[0] * x_e7)[:, None] * z_e7          # t[1] enters no moment
jac_e7 = lambda t: np.column_stack([-(z_e7 * x_e7[:, None]).mean(0), [0.3, -0.2]])
f_e7 = est.gmm(mom_e7, [0.0, 0.7], jacobian=jac_e7, show=False)
m_e7 = [w["message"] for w in f_e7["warnings"]]
check("v2.8.0 gmm (r6 S1-2): a non-zero Jacobian column for a parameter outside the moments is 'probably wrong' "
      "(do not report), and the rank test is computed and does not reject",
      any("do not change at all" in m and "column(s) [1]" in m for m in m_e7)
      and any(w["action"].startswith("do not report") and "do not change at all" in w["message"]
              for w in f_e7["warnings"])
      and np.isfinite(f_e7["rank_p"]) and f_e7["rank_p"] > 0.05, (m_e7, f_e7["rank_p"]))

# S1-3: the SVD of the rank test's null spaces built an n x n matrix in every fit with k >= 2 (n = 2e4 ran out of
# memory, n = 1e5 asked for 74.5 GiB). IV with an intercept and a slope, n = 12 000: 2.3 GB traced before, 4 MB now
import tracemalloc  # noqa: E402
r_e8 = np.random.default_rng(8)
z_e8 = r_e8.standard_normal((12_000, 2)); x_e8 = z_e8 @ [1.0, 0.5] + r_e8.standard_normal(12_000)
y_e8 = 0.5 + 1.5 * x_e8 + r_e8.standard_normal(12_000)
Z_e8 = np.column_stack([np.ones(12_000), z_e8])
tracemalloc.start()
f_e8 = est.gmm(lambda t: (y_e8 - t[0] - t[1] * x_e8)[:, None] * Z_e8, [0.0, 0.0], show=False)
peak_e8 = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
check("v2.8.0 gmm (r6 S1-3): IV (intercept and slope) with n = 12 000 peaks under 200 MB traced (2.3 GB before) and "
      "estimates the slope (true 1.5, |error| < 0.03)", peak_e8 < 2e8 and abs(f_e8["params"].iloc[1] - 1.5) < 0.03,
      (peak_e8, f_e8["params"].iloc[1]))

# S3-4: step-function moments started outside the data gave scipy's raw "Residuals are not finite in the initial point"
y_e9 = 10 + np.random.default_rng(9).standard_normal(500)
r_e9 = _jac_fit(lambda t: ((y_e9 <= t[0]) - 0.5)[:, None], [0.0])
check("v2.8.0 gmm (r6 S3-4): a moment with zero variance (median started below every observation) stops with a message "
      "that says so and to start inside the data", r_e9[0] == "error" and "every moment has zero variance" in r_e9[1]
      and "start inside the data" in r_e9[1], r_e9)


# review r7, S2-2: the r6 zero-variance error also stopped a calibration moment constant by construction (t1 - 3 next
# to two regular moments) and one-step fits, which ran before with a warning. Now only a weight update in which every
# moment is constant raises; otherwise the fit runs, pins t1 at 3 and warns naming the constant moment
r_c7 = np.random.default_rng(17)
x_c7 = r_c7.standard_normal(300); y_c7 = 1.0 + x_c7 + r_c7.standard_normal(300)
mom_c7 = lambda t: np.column_stack([y_c7 - t[0] - x_c7, (y_c7 - t[0] - x_c7) * x_c7, np.full(300, t[1] - 3.0)])
cal_ok = []
for st_ in ("two-step", "one-step"):
    try:
        f_c7 = est.gmm(mom_c7, [0.0, 0.0], steps=st_, show=False)
        cal_ok.append((abs(f_c7["params"].iloc[1] - 3.0) < 1e-8,
                       any("moment(s) [2] have zero variance" in w["message"] for w in f_c7["warnings"])))
    except ValueError as e_:
        cal_ok.append(repr(e_)[:100])
check("v2.8.0 gmm (r7 S2-2): a calibration moment constant by construction runs in two-step and one-step, pins the "
      "parameter at 3 and warns naming moment [2]", cal_ok == [(True, True), (True, True)], cal_ok)

# review r7, S3-2: the probe "the moments ignore the parameter" counted points on one side only (the other side NaN)
# as enough; it now needs one valid point on each side. Moments that are NaN below 0.4 and constant above it, probed
# from 0.5: not taken as ignoring the parameter; a constant on both sides is
inf_ = np.array([np.inf])
with np.errstate(all="ignore"):
    one_side = est._gmm_moment_ignores(lambda t: np.array([np.log(t[0] - 0.4) * 0.0 + 1.0]), np.array([0.5]), 0,
                                       -inf_, inf_)
both_sides = est._gmm_moment_ignores(lambda t: np.array([1.0]), np.array([0.5]), 0, -inf_, inf_)
check("v2.8.0 gmm (r7 S3-2): the 'moments ignore the parameter' probe needs a valid point on each side (NaN on one "
      "side: False; constant on both: True)", (one_side, both_sides) == (False, True), (one_side, both_sides))

# =========================================================================================================
# v2.12.15: a variance that is zero or negative has no standard error (EST-01). References written here: the
# z statistic and its p from scipy for the rows that keep their numbers; the closed-form variance of a - b;
# counts of NaN by hand. The cuts DELTA_CANCEL and NLS_EXACT_EPS have a case on each side.
# =========================================================================================================
import contextlib as _cl15
import io as _io15

_NOW15 = [{"level": "attrs has no 'warnings'", "message": "", "action": ""}] * 99    # a FAIL line, not a KeyError


def _out15(f, *a, **kw):
    buf = _io15.StringIO()
    with _cl15.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = f(*a, **kw)
    return r, buf.getvalue()


_t15 = est._table(np.array([1.5, 0.0, 2.0, -3.0, 1.0, 4.0]), np.diag([0.0, 0.0, -1e-18, -4.0, np.nan, 0.25]),
                  ["zero", "zero0", "tiny_neg", "neg", "nan", "fine"])
_nan_cols = ["se", "z", "p", "ci_low", "ci_high"]
check("v2.12.15 _table: variance 0 or negative -> se, z, p and interval NaN (5 columns x 4 rows), never inf nor p = 0",
      int(_t15.loc[["zero", "zero0", "tiny_neg", "neg"], _nan_cols].isna().to_numpy().sum()) == 20
      and not np.isinf(_t15.drop(columns="estimate").to_numpy()).any() and not (_t15["p"] == 0).any(), _t15)
check("v2.12.15 _table: attrs['no_se'] names the rows with variance <= 0, not the row whose variance is NaN",
      _t15.attrs.get("no_se") == ["zero", "zero0", "tiny_neg", "neg"] and _t15.loc["nan", _nan_cols].isna().all(),
      _t15.attrs)
check("v2.12.15 _table: a row with a positive variance keeps z = est/se, p = 2 sf(|z|) and est -+ 1.96 se",
      abs(_t15.loc["fine", "se"] - 0.5) < 1e-15 and abs(_t15.loc["fine", "z"] - 8.0) < 1e-12
      and abs(_t15.loc["fine", "p"] / (2 * stats.norm.sf(8.0)) - 1) < 1e-12
      and abs(_t15.loc["fine", "ci_low"] - (4.0 - stats.norm.ppf(0.975) * 0.5)) < 1e-12
      and list(_t15.columns) == ["estimate", "se", "z", "p", "ci_low", "ci_high"], _t15.loc["fine"])
_tt15 = est._table(np.array([1.0, 2.0]), np.diag([0.0, 4.0]), ["a", "b"], dist="t", df_resid=7)
check("v2.12.15 _table with t: the same rule, and the other row keeps p = 2 sf_t(1, 7)",
      _tt15.loc["a", ["se", "t", "p", "ci_low", "ci_high"]].isna().all() and _tt15.attrs["no_se"] == ["a"]
      and abs(_tt15.loc["b", "p"] / (2 * stats.t.sf(1.0, 7)) - 1) < 1e-12, _tt15)

# delta_method ----------------------------------------------------------------------------------------------
_d15, _o15 = _out15(est.delta_method, lambda t: [t[0] - t[1]], [2.0, 1.0], [[1.0, 1.01], [1.01, 1.0]], names=["a-b"])
_w15 = _d15.attrs.get("warnings", [])
check("v2.12.15 delta_method, covariance not PSD (Var(g) = -0.02): NaN se, z, p and interval; one warning that names "
      "the function, with an action; printed with its level and action",
      _d15.loc["a-b", _nan_cols].isna().all() and _d15.loc["a-b", "estimate"] == 1.0 and len(_w15) == 1
      and _w15[0]["level"] == "warning" and "variance of a-b is zero or negative" in _w15[0]["message"]
      and "do not report a p-value" in _w15[0]["action"] and _o15.count("WARNING: the estimated variance of a-b") == 1
      and _o15.count("action: do not report") == 1, (_d15, _o15))
import _quiet  # noqa: E402  (v2.12.28: with show=False a returned warning is printed, each text once in a process)
_quiet._SHOWN.clear()
_quiet._CAPPED.clear()
_d15b, _o15b = _out15(est.delta_method, lambda t: [3.0 + 0 * t[0], t[0]], [2.0, 1.0], np.eye(2), names=["const", "a"],
                      show=False)
_f15b = _d15b.attrs.get("warnings", _NOW15)[0]
check("v2.12.15 delta_method, a function that does not depend on theta: its row is NaN, the other row is untouched "
      "(se 1), the warning names only the first; show=False prints the line of the call and that warning, and no "
      "table (v2.12.28; nothing until v2.12.27)",
      _d15b.loc["const", _nan_cols].isna().all() and abs(_d15b.loc["a", "se"] - 1) < 1e-9
      and _o15b == ("  estimation.delta_method (show=False) returned 1 warning:\n    WARNING: " + _f15b["message"]
                    + "\n      action: " + _f15b["action"] + "\n")
      and len(_d15b.attrs.get("warnings", _NOW15)) == 1 and "of const is zero" in _d15b.attrs.get("warnings", _NOW15)[0]["message"],
      (_d15b, _o15b))
_d15c, _ = _out15(est.delta_method, lambda t: [t[0] - t[1]], [2.0, 1.0], [[1.0, 1.01], [1.01, 1.0]], df=10)
check("v2.12.15 delta_method with df: the same NaN row in the t table",
      _d15c.iloc[0][["se", "t", "p", "ci_low", "ci_high"]].isna().all() and len(_d15c.attrs.get("warnings", _NOW15)) == 1, _d15c)


def _amb(rho):
    return _out15(est.delta_method, lambda t: [t[0] - t[1]], [2.0, 1.0], [[1.0, rho], [rho, 1.0]])


# Var(a - b) = 2 (1 - rho); its share of sum |J||V||J'| = 2 + 2 rho is (1 - rho)/(1 + rho)
_lo15, _olo15 = _amb(1 - 1e-9)       # share 5e-10: flagged
_hi15, _ohi15 = _amb(1 - 4e-9)       # share 2e-9: not flagged
_far15, _ofar15 = _amb(1 - 1e-6)
check("v2.12.15 delta_method, cancellation (DELTA_CANCEL = 1e-9): a - b with correlation 1 - 1e-9 (share 5e-10) is "
      "flagged and keeps its numbers (se = sqrt(2e-9) to 1e-6); 1 - 4e-9 (share 2e-9) and 1 - 1e-6 are not flagged",
      est.DELTA_CANCEL == 1e-9 and len(_lo15.attrs.get("warnings", _NOW15)) == 1
      and "1e-9 or less of the terms that cancel" in _lo15.attrs.get("warnings", _NOW15)[0]["message"]
      and _lo15.attrs.get("warnings", _NOW15)[0]["level"] == "warning"
      and abs(_lo15["se"].iloc[0] / np.sqrt(2e-9) - 1) < 1e-6 and np.isfinite(_lo15["p"].iloc[0])
      and _hi15.attrs.get("warnings", _NOW15) == [] and _ohi15 == "" and abs(_hi15["se"].iloc[0] / np.sqrt(8e-9) - 1) < 1e-6
      and _far15.attrs.get("warnings", _NOW15) == [] and abs(_far15["se"].iloc[0] / np.sqrt(2e-6) - 1) < 1e-8
      and _olo15.count("WARNING: the variance of g0 is 1e-9 or less") == 1,
      (_lo15.attrs.get("warnings", _NOW15), _hi15.attrs.get("warnings", _NOW15), _lo15["se"].iloc[0], _hi15["se"].iloc[0]))
_ex15, _ = _amb(1.0)                 # exactly singular: the Jacobian's rounding decides the sign of what is left
check("v2.12.15 delta_method, correlation exactly 1: either the NaN row (variance <= 0) or the cancellation warning, "
      "never numbers without a warning",
      len(_ex15.attrs.get("warnings", _NOW15)) == 1 and (np.isnan(_ex15["se"].iloc[0])
                                             or "terms that cancel" in _ex15.attrs.get("warnings", _NOW15)[0]["message"]),
      (_ex15, _ex15.attrs.get("warnings", _NOW15)))
_g15 = np.random.default_rng(21215)
_nflag15 = 0
for _ in range(200):
    _A = _g15.normal(size=(3, 6))
    _V = _A @ _A.T / 6
    _dd, _ = _out15(est.delta_method, lambda t: [t[0] * t[1], t[2] / (1 + t[0] ** 2)], _g15.normal(size=3) + 2, _V)
    _nflag15 += len(_dd.attrs.get("warnings", _NOW15))
check("v2.12.15 delta_method: no warning in 200 ordinary cases (full-rank covariance, two nonlinear functions)",
      _nflag15 == 0, _nflag15)

# nls ---------------------------------------------------------------------------------------------------------
_x15 = np.random.default_rng(15).normal(size=60)
_f15 = lambda t, x: t[0] * np.exp(t[1] * x)
for _ct in ("HC1", "classical"):
    _r15 = est.nls(_f15, [1.0, 0.1], 2.0 * np.exp(0.3 * _x15), args=(_x15,), cov_type=_ct)
    check(f"v2.12.15 nls, exact fit ({_ct}): se, t, p and intervals NaN (10 cells), cov NaN, estimates kept, one "
          "warning that says the fit is exact to rounding and not to report them",
          int(_r15["table"][["se", "t", "p", "ci_low", "ci_high"]].isna().to_numpy().sum()) == 10
          and np.isnan(_r15["cov"].to_numpy()).all() and np.allclose(_r15["params"], [2.0, 0.3], rtol=1e-12)
          and sum("exact to rounding" in w and "Do not report them" in w for w in _r15["warnings"]) == 1,
          (_r15["table"], _r15["warnings"]))
_e15 = np.random.default_rng(16).normal(size=60)
_rn15 = {s: est.nls(_f15, [1.0, 0.1], 2.0 * np.exp(0.3 * _x15) * (1 + s * _e15), args=(_x15,), cov_type="classical")
         for s in (1e-6, 1e-12, 1e-14)}
_rel15 = {s: float(np.sqrt(r["ssr"] / np.sum((2.0 * np.exp(0.3 * _x15)) ** 2)) / np.finfo(float).eps)
          for s, r in _rn15.items()}
check("v2.12.15 nls, the other side of the cut (NLS_EXACT_EPS = 2): a relative noise of 1e-12 and of 1e-14 (residual "
      "of more than 20 eps of y) keeps its standard errors, equal to those at 1e-6 rescaled within 5%, and no warning",
      est.NLS_EXACT_EPS == 2.0 and all(_rel15[s] > 20 for s in (1e-12, 1e-14))
      and all(not any("exact to rounding" in w for w in _rn15[s]["warnings"]) for s in _rn15)
      and all(abs(_rn15[s]["table"]["se"].iloc[0] / (_rn15[1e-6]["table"]["se"].iloc[0] * s / 1e-6) - 1) < 0.05
              for s in (1e-12, 1e-14)), (_rel15, {s: r["table"]["se"].iloc[0] for s, r in _rn15.items()}))
_tiny15 = est.nls(_f15, [1.0, 0.1], 2.0 * np.exp(0.3 * _x15) * (1 + 2e-16 * np.sign(_e15)), args=(_x15,),
                  cov_type="classical")
check("v2.12.15 nls, a residual of one unit in the last place of y (2e-16 relative): below the cut, NaN with the warning",
      np.isnan(_tiny15["table"]["se"]).all() and any("exact to rounding" in w for w in _tiny15["warnings"]),
      (_tiny15["table"], float(np.sqrt(_tiny15["ssr"]))))
_xs15 = np.arange(9.0)
try:
    est.nls(lambda t, x: t[0] * x + 0 * t[1], [1.0, 0.1], 2.0 * _xs15 + np.sin(_xs15), args=(_xs15,))
    _msg15, _typ15 = "no error", None
except Exception as _e:  # noqa: BLE001   (numpy's LinAlgError is itself a ValueError: the exact type is checked)
    _msg15, _typ15 = str(_e), type(_e)
check("v2.12.15 nls, a parameter that does not enter f: ValueError of the skill (J'J exactly singular), not "
      "numpy's LinAlgError (a subclass of ValueError: the type must be ValueError itself)",
      _typ15 is ValueError and _msg15.startswith("nls: J'J is exactly singular at the solution")
      and "a parameter does not enter f" in _msg15 and "usually NOT refused" in _msg15,
      (_typ15, _msg15))
_yl15 = 1.0 + 0.5 * _x15 + _e15
_lin15 = lambda t, x: t[0] + t[1] * x
check("v2.12.15: the tables record the kind of standard error (nls classical and HC1; mle hessian, opg, sandwich)",
      est.nls(_lin15, [0.0, 0.0], _yl15, args=(_x15,), cov_type="classical")["table"].attrs["se_type"]
      == "conventional (non-robust)"
      and est.nls(_lin15, [0.0, 0.0], _yl15, args=(_x15,))["table"].attrs["se_type"] == "heteroskedasticity-robust (HC1)"
      and [est.mle(lambda t, y: stats.norm.logpdf(y, t[0], np.exp(t[1])), [0.0, 0.0], args=(_yl15,),
                   cov_type=c)["table"].attrs["se_type"] for c in ("hessian", "opg", "sandwich")]
      == ["model-based (inverse Hessian)", "outer product of gradients (OPG)", "QML sandwich (robust to the density)"])

# mle keeps its own rule (NaN set before _table, with its own warnings); gmm through a covariance changed in the test
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _m15 = est.mle(lambda t, y: -0.5 * (y - t[0]) ** 2 + 0 * t[1], [0.0, 1.0], args=(_e15,))
check("v2.12.15 mle, a parameter outside the likelihood: as before, NaN standard errors with mle's own warnings and "
      "no 'zero or negative' line (the variance reaches _table as NaN)",
      np.isnan(_m15["table"]["se"]).all() and _m15["table"].attrs["no_se"] == []
      and not any("zero or negative" in w for w in _m15["warnings"]) and len(_m15["warnings"]) >= 1, _m15["warnings"])
_orig15 = est._table


def _zero_first15(e, c, *a, **k):
    c = np.array(c, float)
    if np.isfinite(c[0, 0]):
        c[0, 0] = -abs(c[0, 0]) * 1e-20
    return _orig15(e, c, *a, **k)


_z15 = np.random.default_rng(17).normal(size=(300, 2))
_yg15 = 1.0 + 0.5 * _z15[:, 0] + np.random.default_rng(18).normal(size=300)
_mom15 = lambda t, y, z: np.column_stack([y - t[0] - t[1] * z[:, 0], (y - t[0] - t[1] * z[:, 0]) * z[:, 0],
                                          (y - t[0] - t[1] * z[:, 0]) * z[:, 1]])
def _gmm15(**kw):
    """gmm on the three moments; (None, the error) if it raises, so that a failure is a FAIL line."""
    try:
        return _out15(est.gmm, _mom15, [0.0, 0.0], args=(_yg15, _z15), names=["a", "b"], **kw)
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


est._table = _zero_first15
try:
    _gm15, _og15 = _gmm15()
finally:
    est._table = _orig15
_gw15 = [w for w in _gm15["warnings"] if "zero or negative" in w["message"]] if _gm15 is not None else []
check("v2.12.15 gmm with the variance of its first parameter made negative: that row is NaN, the other keeps its "
      "standard error, one finding of level warning names 'a' and is printed",
      _gm15 is not None and _gm15["table"].loc["a", ["se", "z", "p", "ci_low", "ci_high"]].isna().all()
      and np.isfinite(_gm15["table"].loc["b", "se"]) and len(_gw15) == 1 and _gw15[0]["level"] == "warning"
      and "variance of a is zero or negative" in _gw15[0]["message"] and "variance of a is zero or negative" in _og15,
      (_gm15 and _gm15["table"], _gw15, _og15[:200]))
def _gmm_type15(**kw):
    try:
        return _out15(est.gmm, _mom15, [0.0, 0.0], args=(_yg15, _z15), names=["a", "b"], **kw)[0]["table"].attrs.get("se_type")
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


_gok15, _ogok15 = _gmm15()
check("v2.12.15 gmm untouched: no such finding, and the table records its kind of standard error (without and with "
      "HAC lags)", _gok15 is not None and not any("zero or negative" in w["message"] for w in _gok15["warnings"])
      and _gmm_type15() == "GMM sandwich, heteroskedasticity-robust moments"
      and _gmm_type15(hac_lags=2) == "GMM sandwich, HAC (2 lags, bartlett kernel)", (_gmm_type15(), _gmm_type15(hac_lags=2)))
est._table = _zero_first15
try:
    _nz15 = est.nls(_lin15, [0.0, 0.0], _yl15, args=(_x15,), names=["a", "b"])
finally:
    est._table = _orig15
check("v2.12.15 nls with the variance of its first parameter made negative (a fit that is not exact): that row is NaN, "
      "the other keeps its standard error, and one warning names 'a' with the action",
      _nz15["table"].loc["a", ["se", "t", "p", "ci_low", "ci_high"]].isna().all() and np.isfinite(_nz15["table"].loc["b", "se"])
      and sum("variance of a is zero or negative" in w and "do not report a p-value" in w for w in _nz15["warnings"]) == 1
      and not any("exact to rounding" in w for w in _nz15["warnings"]), (_nz15["table"], _nz15["warnings"]))

# ---- review r1 of v2.12.15 ---------------------------------------------------------------------------------
def _try15(f, *a, **kw):
    """(result, printed) or the error as text: a refusal must be a FAIL line, never stop the file."""
    try:
        return _out15(f, *a, **kw)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


# F1: mle names the parameters whose variance is zero or negative. One mean per cluster and the clustered sandwich:
# the scores add to 0 inside each cluster, so each variance is 0 (exactly, or up to rounding: backlog EST-09)
_gc15 = np.repeat(np.arange(8), 4)
_yc15 = np.tile([0.0, 2.0, 1.0, 1.0], 8) + 2 * _gc15
_mc15 = _try15(est.mle, lambda t: -0.5 * (_yc15 - t[_gc15]) ** 2, _yc15.reshape(8, 4).mean(1) + 0.0, cov_type="cluster",
               cluster=_gc15, names=[f"m{j}" for j in range(8)])
_mc15 = _mc15 if isinstance(_mc15, str) else _mc15[0]
_nan15 = [] if isinstance(_mc15, str) else [n for n in _mc15["table"].index if np.isnan(_mc15["table"].loc[n, "se"])]
_wz15 = [] if isinstance(_mc15, str) else [w for w in _mc15["warnings"] if "is zero or negative" in w]
_wo15 = [] if isinstance(_mc15, str) else [w for w in _mc15["warnings"] if "add to zero within every cluster" in w]
# changed on purpose in v2.12.18: these rows are parameters of single clusters, named by that version's warning (it
# was the warning "is zero or negative", and the diagonal of cov kept the zeros); the warning of v2.12.15 is checked
# below with a parameter whose score is zero in every observation
check("v2.12.15 (r1), as changed in v2.12.18: mle, a clustered variance that is exactly 0 (one mean per cluster): the "
      "8 rows are NaN AND named in one warning with the action, the one for parameters of single clusters, not the "
      "one for a variance <= 0; their diagonal of cov is NaN",
      not isinstance(_mc15, str) and len(_nan15) == 8 and len(_wz15) == 0 and len(_wo15) == 1
      and _wo15[0].startswith(f"the scores of {', '.join(_nan15)} add to zero within every cluster")
      and "or leave it out of the table" in _wo15[0]
      and all(np.isnan(_mc15["cov"].loc[n, n]) for n in _nan15), (_mc15 if isinstance(_mc15, str) else _mc15["warnings"]))
# v2.12.18: the warning of v2.12.15 in mle by another route. A parameter that enters the likelihood only through a
# term whose score is zero in every observation at the maximum (-0.5 pen^2 in each row): its Hessian is -n, its
# column of scores is exactly zero, so the sandwich and the clustered variance are exactly 0
_yp18 = np.random.default_rng(1815).normal(2.0, 1.0, 32)
_rp18 = {}
for _ct in ("sandwich", "cluster"):
    _r = _try15(est.mle, lambda t: -0.5 * (_yp18 - t[0]) ** 2 - 0.5 * t[1] ** 2, [float(_yp18.mean()), 0.0],
                score=lambda t: np.column_stack([_yp18 - t[0], np.full(32, -t[1])]), names=["m", "pen"],
                cov_type=_ct, **({"cluster": _gc15} if _ct == "cluster" else {}))
    _rp18[_ct] = _r if isinstance(_r, str) else (
        [w for w in _r[0]["warnings"] if "is zero or negative" in w],
        [w for w in _r[0]["warnings"] if "add to zero within every cluster" in w],
        _r[0]["table"]["se"].tolist(), float(_r[0]["cov"].loc["pen", "pen"]))
check("v2.12.18 mle, a parameter whose score is zero in every observation, with 'sandwich' and with 'cluster': its "
      "variance is exactly 0, the row is NaN and named in the warning of v2.12.15 ('is zero or negative', with the "
      "action), not in the one for parameters of single clusters; the mean keeps a finite standard error",
      all(not isinstance(v, str) and len(v[0]) == 1 and v[0][0].startswith("the estimated variance of pen is zero or "
          "negative") and "do not report a p-value" in v[0][0] and v[1] == [] and np.isfinite(v[2][0])
          and np.isnan(v[2][1]) and v[3] == 0.0 for v in _rp18.values()), _rp18)
check("v2.12.15 (r1) the text for 'no standard error' names the four causes, a parameter held fixed among them",
      all(w in est._no_se_text(["a"])[1] for w in ("not positive semi-definite", "does not depend on the parameters",
                                                    "an exact fit", "a parameter that was held fixed")), est._no_se_text(["a"]))

# F3: gmm, a parameter on its bound whose variance is 0 (the moments ignore it) keeps its bound warning
_zb15 = np.random.default_rng(31).normal(size=(400, 2))
_xb15 = _zb15 @ [1.0, 0.5] + np.random.default_rng(32).normal(size=400)
_yb15 = 2 * _xb15 + np.random.default_rng(33).normal(size=400)
_gb15 = _try15(est.gmm, lambda t: _zb15 * (_yb15 - t[0] * _xb15 + 0 * t[1])[:, None], [1.0, 0.0],
               bounds=[(-10, 10), (0.0, 5.0)], names=["b", "free"])
_gbw15 = [] if isinstance(_gb15, str) else [w["message"] for w in _gb15[0]["warnings"] if w["level"] == "warning"]
check("v2.12.15 (r1) gmm, a parameter at its lower bound with no standard error: the bound warning is still there "
      "('is at its lower bound 0'; it was lost when the se became NaN) next to the one for the variance",
      not isinstance(_gb15, str) and bool(np.isnan(_gb15[0]["table"].loc["free", "se"]))
      and sum(m.startswith("free = ") and m.endswith("is at its lower bound 0") for m in _gbw15) == 1
      and sum("variance of free is zero or negative" in m for m in _gbw15) == 1
      and not any(m.startswith("b = ") for m in _gbw15), _gbw15 if not isinstance(_gb15, str) else _gb15)
_gk15 = _try15(est.gmm, _mom15, [0.0, 0.0], args=(_yg15, _z15), names=["a", "b"], hac_lags=3, kernel="parzen")
check("v2.12.15 (r1) gmm records the kernel it used in the kind of standard error (parzen, 3 lags)",
      not isinstance(_gk15, str)
      and _gk15[0]["table"].attrs.get("se_type") == "GMM sandwich, HAC (3 lags, parzen kernel)",
      _gk15 if isinstance(_gk15, str) else _gk15[0]["table"].attrs)


# delta_method: the cut uses |V| (a + b with a correlation near -1 cancels like a - b near +1)
def _apb(rho):
    r = _try15(est.delta_method, lambda t: [t[0] + t[1]], [2.0, 1.0], [[1.0, rho], [rho, 1.0]])
    return r if isinstance(r, str) else (len(r[0].attrs.get("warnings", _NOW15)), float(r[0]["se"].iloc[0]))


_pl15, _ph15 = _apb(-(1 - 1e-9)), _apb(-(1 - 4e-9))
check("v2.12.15 (r1) delta_method, a + b with correlation -(1 - 1e-9) is flagged (share 5e-10 of sum |J||V||J'|) and "
      "-(1 - 4e-9) is not; both keep se = sqrt(2 (1 + rho)) to 1e-6",
      not isinstance(_pl15, str) and not isinstance(_ph15, str) and _pl15[0] == 1 and _ph15[0] == 0
      and abs(_pl15[1] / np.sqrt(2e-9) - 1) < 1e-6 and abs(_ph15[1] / np.sqrt(8e-9) - 1) < 1e-6, (_pl15, _ph15))
_di15 = _try15(est.delta_method, lambda t: [t[0] + t[1]], [2.0, 1.0], [[1e308, 0.0], [0.0, 1e308]])
check("v2.12.15 (r1) delta_method, variances so large that the terms overflow: no cancellation warning (the cut is "
      "read only when the sum of the terms is finite)",
      not isinstance(_di15, str) and _di15[0].attrs.get("warnings", _NOW15) == [],
      _di15 if isinstance(_di15, str) else _di15[0].attrs)
_dq15 = _try15(est.delta_method, lambda t: [t[0] * t[1], t[0]], [2.0, 1.0], np.full((2, 2), np.nan), names=["ab", "a"])
_dq15w = [] if isinstance(_dq15, str) else _dq15[0].attrs.get("warnings", _NOW15)
check("v2.12.15 (r1) delta_method with a covariance of NaN (what nls returns after an exact fit): NaN rows AND one "
      "warning that names them and sends the reader to the warnings of the fit (they were NaN without a word)",
      not isinstance(_dq15, str) and _dq15[0][["se", "p"]].isna().all().all() and len(_dq15w) == 1
      and _dq15w[0]["level"] == "warning" and _dq15w[0]["message"].startswith("the variance of ab, a is NaN")
      and "read the warnings of the fit" in _dq15w[0]["action"] and _dq15[1].count("WARNING: the variance of ab, a is NaN") == 1,
      _dq15 if isinstance(_dq15, str) else _dq15w)
check("v2.12.15 (r1) the cancellation warning says what to do with a covariance straight from a fit (centre or "
      "rescale and fit again)",
      not isinstance(_lo15, str) and "centre or rescale the regressors and fit again"
      in _lo15.attrs.get("warnings", _NOW15)[0]["action"], _lo15.attrs)

# nls: the cut between 2 and 15 machine epsilons, and y in huge units
_base15 = 2.0 * np.exp(0.3 * _x15)
_mid15 = {}
for _s in (1e-15, 2e-15):
    _r = est.nls(_f15, [1.0, 0.1], _base15 * (1 + _s * np.sign(_e15)), args=(_x15,), cov_type="classical")
    _mid15[_s] = (float(np.linalg.norm(_r["resid"]) / np.linalg.norm(_base15) / np.finfo(float).eps),
                  bool(np.isfinite(_r["table"]["se"]).all()), any("exact to rounding" in w for w in _r["warnings"]))
check("v2.12.15 (r1) nls, residuals of 3 to 12 machine epsilons of y (relative noise 1e-15 and 2e-15) are above the "
      "cut of 2: standard errors kept, no 'exact' warning",
      all(3 < v[0] < 12 and v[1] and not v[2] for v in _mid15.values()), _mid15)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _big15 = est.nls(_lin15, [1e160, 5e159], 1e160 * _yl15, args=(_x15,), cov_type="classical")
check("v2.12.15 (r1) nls with y near 1e160 and real noise is NOT declared an exact fit (sum y^2 overflowed and "
      "inf <= inf read as exact); the estimates are 1e160 times those of y (the SSR still overflows there, so the "
      "standard errors are infinite: backlog EST-10)",
      not any("exact to rounding" in w for w in _big15["warnings"])
      and np.allclose(_big15["params"] / 1e160,
                      est.nls(_lin15, [0.0, 0.0], _yl15, args=(_x15,), cov_type="classical")["params"], rtol=1e-6),
      (_big15["warnings"], _big15["params"]))

# ---- review r2 of v2.12.15 ---------------------------------------------------------------------------------
# "naming the parameter", with a mixed table: eight cluster means whose clustered variance is 0 (analytic scores, dyadic
# data: the sums inside a cluster are exact) next to a slope with a real standard error
_xm15 = np.tile([-1.0, 1.0, -1.0, 1.0], 8)
_dm15 = np.array([0, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 0])
_ym15 = np.tile([0.0, 2.0, 1.0, 1.0], 8) + 2 * _gc15 + _dm15[_gc15] * _xm15
_Dm15 = np.column_stack([(_gc15 == j).astype(float) for j in range(8)] + [_xm15])
_mm15 = _try15(est.mle, lambda t: -0.5 * (_ym15 - _Dm15 @ t) ** 2, np.r_[_ym15.reshape(8, 4).mean(1), 0.5 + _dm15.mean()],
               cov_type="cluster", cluster=_gc15, score=lambda t: (_ym15 - _Dm15 @ t)[:, None] * _Dm15,
               names=[f"m{j}" for j in range(8)] + ["slope"])
_mm15 = _mm15 if isinstance(_mm15, str) else _mm15[0]
_mmn15 = [] if isinstance(_mm15, str) else [n for n in _mm15["table"].index if np.isnan(_mm15["table"].loc[n, "se"])]
_mmw15 = [] if isinstance(_mm15, str) else [w for w in _mm15["warnings"] if "add to zero within every cluster" in w]
# changed on purpose in v2.12.18: the rows are named by the warning for parameters of single clusters (all 8 means:
# it was the warning "is zero or negative", for the five or more whose variance came out exactly 0)
check("v2.12.15 (r2), as changed in v2.12.18: mle, a mixed table: the warning names exactly the rows without a "
      "standard error (the eight cluster means) and not the slope, whose se is sqrt(1/32) by hand (0.1768); no "
      "warning 'is zero or negative', and the text of that one still says what a row showed 'before v2.12.15'",
      not isinstance(_mm15, str) and len(_mmn15) == 8 and "slope" not in _mmn15 and len(_mmw15) == 1
      and _mmw15[0].startswith(f"the scores of {', '.join(_mmn15)} add to zero within every cluster")
      and not any("is zero or negative" in w for w in _mm15["warnings"])
      and "before v2.12.15" not in _mmw15[0] and "before v2.12.15" in est._no_se_text(["a"])[0]
      and abs(_mm15["table"].loc["slope", "se"] - np.sqrt(1 / 32)) < 1e-9,
      _mm15 if isinstance(_mm15, str) else (_mm15["table"]["se"].tolist(), _mm15["warnings"]))


def _sc_huge15(t, y):      # analytic scores with +-1e200 in two rows: they cancel in the sum, and overflow in G'G
    G = np.column_stack([y - t[0], y - t[1]])
    G[0, 1] += 1e200
    G[1, 1] -= 1e200
    return G


_mh15 = _try15(est.mle, lambda t, y: -0.5 * (y - t[0]) ** 2 - 0.5 * (y - t[1]) ** 2, [0.0, 0.0], args=(_e15[:20],),
               score=_sc_huge15, cov_type="opg", names=["a", "b"])
_mh15 = _mh15 if isinstance(_mh15, str) else _mh15[0]
_mhw15 = [] if isinstance(_mh15, str) else _mh15["warnings"]
check("v2.12.15 (r2) mle, a variance that is not a number with a usable Hessian (scores that overflow in G'G): the "
      "row is NaN AND named in a warning of its own ('is not a number'), apart from the one for a variance <= 0",
      not isinstance(_mh15, str) and bool(np.isnan(_mh15["table"]["se"]).all())
      and sum(w.startswith("the estimated variance of a is not a number") and "rescale" in w for w in _mhw15) == 1
      and sum(w.startswith("the estimated variance of b is zero or negative") for w in _mhw15) == 1,
      _mh15 if isinstance(_mh15, str) else (_mh15["table"]["se"].tolist(), _mhw15))
_dx15 = _try15(est.delta_method, lambda t: [t[0] - t[1], t[0], t[0] * np.nan], [2.0, 1.0], [[1.0, 1.01], [1.01, 1.0]],
               names=["a-b", "a", "bad"])
_dxw15 = [] if isinstance(_dx15, str) else [w["message"] for w in _dx15[0].attrs.get("warnings", _NOW15)]
check("v2.12.15 (r2) delta_method, three rows in one call: a variance <= 0, a good row and a g that is NaN. Two "
      "warnings, each naming its own row only; the good row keeps se 1",
      not isinstance(_dx15, str) and len(_dxw15) == 2
      and sum(m.startswith("the estimated variance of a-b is zero or negative") for m in _dxw15) == 1
      and sum(m.startswith("the variance of bad is NaN") for m in _dxw15) == 1
      and abs(_dx15[0].loc["a", "se"] - 1) < 1e-9, _dx15 if isinstance(_dx15, str) else _dxw15)
_gbd15 = {}
for _key, _bd in (("near lower", [(-10, 10), (0.45, 5)]), ("far", [(-10, 10), (0.3, 5)]), ("near upper", [(-10, 10), (-5, 0.52)])):
    _r = _try15(est.gmm, _mom15, [0.0, 0.5], args=(_yg15, _z15), names=["a", "b"], bounds=_bd)
    _gbd15[_key] = _r if isinstance(_r, str) else (round(float(_r[0]["table"].loc["b", "estimate"]), 3),
                                                  [w["message"].split(" is within one SE (")[-1] for w in _r[0]["warnings"]
                                                   if " bound " in w["message"]])
check("v2.12.15 (r2) gmm with a finite standard error (b = 0.484, se 0.060): a bound 0.034 away gets the warning "
      "'within one SE' (lower and upper), a bound 0.18 away gets none (the condition did not change in this version)",
      all(not isinstance(v, str) and v[0] == 0.484 for v in _gbd15.values())
      and len(_gbd15["near lower"][1]) == 1 and _gbd15["near lower"][1][0].endswith(") of its lower bound 0.45")
      and len(_gbd15["near upper"][1]) == 1 and _gbd15["near upper"][1][0].endswith(") of its upper bound 0.52")
      and _gbd15["far"][1] == [], _gbd15)

# =================================================================================================================
# v2.12.18: mle with cov_type="cluster" and a parameter of single clusters; gmm: hac_lags by name, an interval
# that passes a bound. References written here by another route: the within estimator of least squares and its
# cluster-robust variance, the closed form of the variance of log sigma, sigma / sqrt(n_g) for the Hessian.
# =================================================================================================================
OWN18 = "add to zero within every cluster"


def _fe18(seed, G_=8, per=25, slope=False, scale=1.0, labels=None, unbalanced=False):
    """y = mu_g + 0.5 x + e in units of `scale`; parameters: the G_ cluster means, (the slope), log sigma."""
    g = np.random.default_rng(seed)
    sizes = g.integers(3, 30, G_) if unbalanced else np.full(G_, per)
    gi = np.repeat(np.arange(G_), sizes)
    n = len(gi)
    x = 1.0 + g.standard_normal(n)
    y = (1.0 + 0.3 * (gi % 5) + (0.5 * x if slope else 0.0) + g.standard_normal(n)) * scale
    k = G_ + (2 if slope else 1)

    def ll(th):
        mu = th[:G_][gi] + (th[G_] * x if slope else 0.0)
        s = np.exp(th[-1])
        return -0.5 * np.log(2 * np.pi) - np.log(s) - 0.5 * ((y - mu) / s) ** 2

    th0 = np.r_[np.full(G_, y.mean()), ([0.0] if slope else []), np.log(y.std())]
    nm = [f"mu{j}" for j in range(G_)] + (["b"] if slope else []) + ["log_s"]
    cl = gi if labels is None else np.asarray(labels)[gi]
    return ll, th0, nm, cl, gi, x, y, k


def _mle18(ll, th0, nm, **kw):
    """(result, warnings) or the error as text."""
    try:
        r = est.mle(ll, th0, names=nm, **kw)
        return r, list(r["warnings"])
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}", []


_ll, _th0, _nm, _cl, _gi, _x, _y, _k = _fe18(1801)
_r18, _w18 = _mle18(_ll, _th0, _nm, cov_type="cluster", cluster=_cl)
_own_w18 = [w for w in _w18 if OWN18 in w]
_bad18 = isinstance(_r18, str)
_tb18 = None if _bad18 else _r18["table"]
check("v2.12.18 mle, one mean per cluster with cov_type='cluster' (8 clusters of 25): converged; the 8 means have NaN "
      "in se, z, p and both ends of the interval (on main: se of 1e-13 to 1e-12, |z| of 1e13 and p = 0)",
      not _bad18 and _r18["converged"] and bool(_tb18.iloc[:8][["se", "z", "p", "ci_low", "ci_high"]].isna().all().all())
      and bool(np.all(np.isfinite(_tb18.iloc[:8]["estimate"]))), _r18 if _bad18 else _tb18.iloc[:8])
check("v2.12.18 that fit has ONE warning for it, which names the 8 means and no other parameter, says the other "
      "parameters keep their clustered standard errors and what to report instead",
      len(_own_w18) == 1 and _own_w18[0].startswith("the scores of mu0, mu1, mu2, mu3, mu4, mu5, mu6, mu7 " + OWN18)
      and "log_s" not in _own_w18[0] and "the other parameters keep their clustered standard errors" in _own_w18[0]
      and "report the standard error of a fit with cov_type='hessian' or 'sandwich', which take the observations of a "
          "cluster as independent, and say so; or leave it out of the table" in _own_w18[0], _own_w18)
# review r1 (S3-1, S3-3, S3-10): every sentence of the warning is read
check("v2.12.18 (r1) the warning says what kind of parameter it is by the fact (a cluster fixed effect, a dummy for "
      "one cluster, a parameter fixed by a constraint inside every cluster), what the clustered variance gave, that "
      "the rows and columns of cov are NaN, that the Hessian advice is for a nuisance parameter and that an effect "
      "of interest that varies inside one cluster has no cluster-robust inference from this fit",
      len(_own_w18) == 1 and all(t in _own_w18[0] for t in (
          OWN18 + ", as for a cluster fixed effect, a dummy for one cluster, or a parameter fixed by a constraint that "
          "holds inside every cluster.",
          "it gave a standard error of rounding size with p = 0, or one several times too small when other parameters "
          "are estimated with it",
          "so its standard error, statistic, p and interval are NaN, and so are its rows and columns of 'cov';",
          "For a nuisance parameter such as a fixed effect, report",
          "If it is an effect of interest that varies inside one cluster only, this fit has no cluster-robust "
          "inference for it: say so"))
      and "belongs to single clusters" not in _own_w18[0], _own_w18)
check("v2.12.18 that fit: no second warning for the same rows (neither 'zero or negative' nor 'is not a number')",
      not any("zero or negative" in w or "is not a number" in w for w in _w18), _w18)
# closed form for log sigma: score e^2 - 1, Hessian -2n, clustered meat sum_g (sum_i (e_i^2 - 1))^2, times G/(G-1)
if not _bad18:
    _e18 = (_y - np.array([_y[_gi == g_].mean() for g_ in range(8)])[_gi])
    _s2_18 = float(np.mean(_e18 ** 2))
    _sg18 = np.array([np.sum(_e18[_gi == g_] ** 2 / _s2_18 - 1) for g_ in range(8)])
    _se_ref18 = float(np.sqrt(np.sum(_sg18 ** 2) / (2 * len(_y)) ** 2 * 8 / 7))
check("v2.12.18 that fit: log sigma keeps its clustered standard error, equal to the closed form "
      "sqrt(sum_g (sum_i (e_i^2/s^2 - 1))^2 G/(G-1)) / (2n) (relative 1e-6)",
      not _bad18 and abs(_tb18.loc["log_s", "se"] / _se_ref18 - 1) < 1e-6,
      None if _bad18 else (_tb18.loc["log_s", "se"], _se_ref18))
check("v2.12.18 that fit: in 'cov' the rows and columns of the 8 means are NaN and the variance of log sigma is the "
      "square of its standard error",
      not _bad18 and bool(_r18["cov"].iloc[:8, :].isna().all().all()) and bool(_r18["cov"].iloc[:, :8].isna().all().all())
      and abs(_r18["cov"].loc["log_s", "log_s"] / _se_ref18 ** 2 - 1) < 1e-6, None if _bad18 else _r18["cov"].iloc[-1, -1])
# the action followed: the same model with cov_type="hessian" and "sandwich"
_rh18, _wh18 = _mle18(_ll, _th0, _nm, cov_type="hessian")
_rs18, _ws18 = _mle18(_ll, _th0, _nm, cov_type="sandwich")
check("v2.12.18 the action followed: with cov_type='hessian' the means have the standard error s / sqrt(25) of the "
      "closed form (relative 1e-5), no such warning; with 'sandwich' they are finite and within 40% of it, no warning",
      not isinstance(_rh18, str) and not isinstance(_rs18, str)
      and float(np.max(np.abs(_rh18["table"]["se"].iloc[:8] / (np.sqrt(_s2_18) / 5) - 1))) < 1e-5
      and not any(OWN18 in w for w in _wh18 + _ws18) and bool(np.all(np.isfinite(_rs18["table"]["se"])))
      and float(np.max(np.abs(_rs18["table"]["se"].iloc[:8] / (np.sqrt(_s2_18) / 5) - 1))) < 0.4,
      None if isinstance(_rh18, str) else (_rh18["table"]["se"].iloc[:3].tolist(), np.sqrt(_s2_18) / 5))

# cluster means AND a common slope: the means are named, the slope keeps the within estimator's clustered SE
_ll, _th0, _nm, _cl, _gi, _x, _y, _k = _fe18(1802, slope=True)
_r18b, _w18b = _mle18(_ll, _th0, _nm, cov_type="cluster", cluster=_cl)
_nm18b = list(_nm)
_bad18b = isinstance(_r18b, str)
if not _bad18b:
    _xt18 = _x - np.array([_x[_gi == g_].mean() for g_ in range(8)])[_gi]
    _yt18 = _y - np.array([_y[_gi == g_].mean() for g_ in range(8)])[_gi]
    _b18 = float(_xt18 @ _yt18 / (_xt18 @ _xt18))
    _u18 = _yt18 - _b18 * _xt18
    _vb18 = float(sum((_xt18[_gi == g_] @ _u18[_gi == g_]) ** 2 for g_ in range(8)) / (_xt18 @ _xt18) ** 2 * 8 / 7)
    _ownb18 = [w for w in _w18b if OWN18 in w]
check("v2.12.18 mle, cluster means and a common slope, cov_type='cluster': the slope is the within estimator "
      "(relative 1e-6) and its standard error is that estimator's cluster-robust one with G/(G-1) (relative 1e-5)",
      not _bad18b and abs(_r18b["params"]["b"] / _b18 - 1) < 1e-6
      and abs(_r18b["table"].loc["b", "se"] / np.sqrt(_vb18) - 1) < 1e-5,
      _r18b if _bad18b else (_r18b["params"]["b"], _b18, _r18b["table"].loc["b", "se"], np.sqrt(_vb18)))
check("v2.12.18 that fit (a mixed table): the 8 means are NaN and named in the one warning; the slope and log sigma "
      "are not named and keep finite standard errors (on main the means had plausible standard errors several "
      "times too small, and no warning)",
      not _bad18b and len(_ownb18) == 1 and _ownb18[0].startswith("the scores of mu0, mu1, mu2, mu3, mu4, mu5, mu6, mu7 add")
      and bool(_r18b["table"]["se"].iloc[:8].isna().all()) and bool(np.all(np.isfinite(_r18b["table"]["se"].iloc[8:])))
      and bool(np.isfinite(_r18b["cov"].loc["b", "log_s"])) and bool(np.isnan(_r18b["cov"].loc["b", "mu0"])),
      None if _bad18b else _w18b)

# a dummy for ONE cluster next to a common intercept: only the dummy is named
_g18 = np.random.default_rng(1803)
_gi18 = np.repeat(np.arange(30), 10)
_yd18 = 1.0 + 0.8 * (_gi18 == 4) + _g18.standard_normal(30)[_gi18] * 0.5 + _g18.standard_normal(300)
_lld18 = lambda th: (-0.5 * np.log(2 * np.pi) - th[2] - 0.5 * ((_yd18 - th[0] - th[1] * (_gi18 == 4)) / np.exp(th[2])) ** 2)
_rd18, _wd18 = _mle18(_lld18, [0.0, 0.0, 0.0], ["const", "d_cluster4", "log_s"], cov_type="cluster", cluster=_gi18)
check("v2.12.18 mle, a dummy for one of 30 clusters next to a common intercept: only the dummy is named and NaN; the "
      "intercept keeps a finite clustered standard error",
      not isinstance(_rd18, str) and [w for w in _wd18 if OWN18 in w]
      and [w for w in _wd18 if OWN18 in w][0].startswith("the scores of d_cluster4 add to zero")
      and bool(np.isnan(_rd18["table"].loc["d_cluster4", "se"])) and bool(np.isfinite(_rd18["table"].loc["const", "se"]))
      and bool(np.isfinite(_rd18["table"].loc["log_s", "se"])), _wd18)

# units, labels and unbalanced clusters: the same parameters named
_eq18 = {}
for _key, _kw in (("unit 1", {}), ("unit 1e6", {"scale": 1e6}), ("unit 1e-6", {"scale": 1e-6}),
                  ("text labels", {"labels": [f"firm {c}" for c in "abcdefgh"]}), ("unbalanced", {"unbalanced": True})):
    _ll, _th0, _nm, _cl, _gi, _x, _y, _k = _fe18(1804, slope=True, **_kw)
    _r, _w = _mle18(_ll, _th0, _nm, cov_type="cluster", cluster=_cl)
    _eq18[_key] = _r if isinstance(_r, str) else (
        [w.split(" add to zero")[0] for w in _w if OWN18 in w], _r["table"]["se"].isna().tolist(),
        float(_r["table"].loc["b", "se"] / abs(_r["params"]["b"])), float(_r["table"].loc["log_s", "se"]), _r["converged"])
_names18 = ["the scores of " + ", ".join(f"mu{j}" for j in range(8))]
check("v2.12.18 mle by cluster with y in units of 1, 1e6 and 1e-6, with text labels and with clusters of 3 to 29: every "
      "fit converges, names the 8 means and only them, and leaves NaN in those 8 rows only",
      all(not isinstance(v, str) and v[4] and v[0] == _names18 and v[1] == [True] * 8 + [False, False]
          for v in _eq18.values()), {k_: (v if isinstance(v, str) else v[0]) for k_, v in _eq18.items()})
check("v2.12.18 the same in three units: the standard error of log sigma and the relative one of the slope are equal "
      "to 1e-5 (the slope's value is in units of y per unit of x, so it is compared relative to the estimate)",
      all(not isinstance(_eq18[k_], str) for k_ in ("unit 1", "unit 1e6", "unit 1e-6"))
      and all(abs(_eq18[k_][2] / _eq18["unit 1"][2] - 1) < 1e-5 and abs(_eq18[k_][3] / _eq18["unit 1"][3] - 1) < 1e-5
              for k_ in ("unit 1e6", "unit 1e-6")),
      {k_: (v if isinstance(v, str) else v[2:4]) for k_, v in _eq18.items()})

# the other side: parameters common to the clusters are never named, even with errors correlated -0.99 within the cluster
_g18 = np.random.default_rng(1805)
_gic18 = np.repeat(np.arange(50), 20)
_ec18 = _g18.standard_normal(1000)
for _i in range(1, 1000):
    if _gic18[_i] == _gic18[_i - 1]:
        _ec18[_i] = -0.99 * _ec18[_i - 1] + np.sqrt(1 - 0.99 ** 2) * _ec18[_i]
_xc18 = _g18.standard_normal(50)[_gic18] + _g18.standard_normal(1000)
_yc18 = 1.0 + 0.5 * _xc18 + _ec18
_llc18 = lambda th: -0.5 * np.log(2 * np.pi) - th[2] - 0.5 * ((_yc18 - th[0] - th[1] * _xc18) / np.exp(th[2])) ** 2
_rc18, _wc18 = _mle18(_llc18, [0.0, 0.0, 0.0], ["const", "b", "log_s"], cov_type="cluster", cluster=_gic18)
_olsc18 = sm.OLS(_yc18, sm.add_constant(_xc18)).fit(cov_type="cluster", cov_kwds={"groups": _gic18, "use_correction": False})
check("v2.12.18 mle by cluster, parameters common to 50 clusters whose errors are correlated -0.99 inside the cluster "
      "(the clustered sums nearly cancel): none is named, and the clustered standard errors of the intercept and the "
      "slope equal statsmodels' OLS cluster ones with G/(G-1) (relative 1e-4)",
      not isinstance(_rc18, str) and not any(OWN18 in w for w in _wc18)
      and float(np.max(np.abs(_rc18["table"]["se"].iloc[:2].to_numpy() / (_olsc18.bse * np.sqrt(50 / 49)) - 1))) < 1e-4,
      _rc18 if isinstance(_rc18, str) else (_rc18["table"]["se"].tolist(), (_olsc18.bse * np.sqrt(50 / 49)).tolist()))

# the cut itself, one case on each side, on scores built to have a known ratio: per cluster two rows (1, -1 + d),
# so the clustered sum of squares is G d^2 and the plain one G (1 + (1 - d)^2)
def _own_of18(ratio, unit):
    d = np.sqrt(2 * ratio)
    col = unit * np.tile([1.0, -1.0 + d], 40)         # the ratio is of squares: it does not depend on the unit of the score
    Gm = np.column_stack([col, np.random.default_rng(1806).standard_normal(80), np.zeros(80)])
    meat, _ = est._cluster_meat(Gm, np.repeat(np.arange(40), 2))
    real = float(meat[0, 0] / np.sum(col ** 2))
    return est._cluster_own(Gm, meat), real


_lo18, _hi18 = _own_of18(0.5e-6, 100.0), _own_of18(2e-6, 0.01)
check("v2.12.18 _cluster_own, the cut of 1e-6 from both sides: a score column whose clustered sum of squares is "
      "0.5e-6 of the plain one is listed (scores of size 100), one with 2e-6 is not (scores of size 0.01); an "
      "ordinary column and a column of zeros never",
      _lo18[0] == [0] and _hi18[0] == [] and 0.4e-6 < _lo18[1] < 0.6e-6 and 1.8e-6 < _hi18[1] < 2.2e-6
      and est.CLUSTER_OWN_RATIO == 1e-6, (_lo18, _hi18))

# a fit stopped early is not judged by this rule (its scores do not add to zero yet)
_ll, _th0, _nm, _cl, _gi, _x, _y, _k = _fe18(1807)
_rn18, _wn18 = _mle18(_ll, _th0 + 0.4, _nm, cov_type="cluster", cluster=_cl, maxiter=1, method="newton")
check("v2.12.18 mle by cluster stopped after one Newton step from a start 0.4 away: not converged, and the fit says "
      "that; the rule of this version never names the common parameter there (review r1: the check did not read "
      "the rule)",
      not isinstance(_rn18, str) and _rn18["converged"] is False
      and any("did not report convergence" in w or "could not be verified" in w for w in _wn18)
      and not any(OWN18 in w and "log_s" in w.split(OWN18)[0] for w in _wn18), _wn18)
# review r1 (S3-4, S3-9): a fit left 5e-4 standard errors from the maximum is not converged (the limit is 1e-4), and the
# ratio of each cluster mean is about (5e-4)^2 = 2.5e-7, under the cut: the means are named and NaN. With the rule
# applied to converged fits only (tried in the triage) they showed a standard error of 1e-4 against 0.2
_rc18, _ = _mle18(_ll, _th0, _nm, cov_type="hessian")
if not isinstance(_rc18, str):
    _t5 = _rc18["params"].to_numpy().copy()
    _t5[:8] += 5e-4 * _rc18["table"]["se"].to_numpy()[:8]
    _r5, _w5 = _mle18(_ll, _t5, _nm, cov_type="cluster", cluster=_cl, maxiter=0)
else:
    _r5, _w5 = _rc18, []
check("v2.12.18 (r1) mle by cluster left 5e-4 standard errors from the maximum (maxiter=0): step_se is 5e-4, the fit "
      "is not converged and says so, and the 8 cluster means are still named and NaN while log sigma keeps a finite "
      "standard error",
      not isinstance(_r5, str) and _r5["converged"] is False and 4e-4 < _r5["step_se"] < 6e-4
      and any("did not report convergence" in w for w in _w5) and len([w for w in _w5 if OWN18 in w]) == 1
      and [w for w in _w5 if OWN18 in w][0].startswith("the scores of mu0, mu1, mu2, mu3, mu4, mu5, mu6, mu7 " + OWN18)
      and bool(_r5["table"]["se"].iloc[:8].isna().all()) and bool(np.isfinite(_r5["table"].loc["log_s", "se"])),
      _r5 if isinstance(_r5, str) else (_r5["step_se"], _w5))

# without a negative definite Hessian nothing has a standard error, and the rule of this version says nothing: the
# likelihood has a term +0.5 c^2 (convex in c, flat scores), so the point where the search stops is not a maximum
_ys18 = np.random.default_rng(1808).normal(0.0, 1.0, 32) + 2 * _gc15
_rsd18, _wsd18 = _mle18(lambda t: -0.5 * (_ys18 - t[:8][_gc15]) ** 2 + 0.5 * t[8] ** 2,
                        np.r_[[float(_ys18[_gc15 == j].mean()) for j in range(8)], 0.0],
                        [f"m{j}" for j in range(8)] + ["c"], cov_type="cluster", cluster=_gc15,
                        score=lambda t: np.column_stack([((_ys18 - t[:8][_gc15])[:, None] * (_gc15[:, None] == np.arange(8))),
                                                         np.full(32, t[8])]))
check("v2.12.18 mle by cluster where the Hessian is not negative definite at the solution: every standard error is "
      "NaN, the fit is not converged and says the Hessian is not negative definite; the warning for parameters of "
      "single clusters does not come (their scores add to zero, but there is no maximum to speak of)",
      not isinstance(_rsd18, str) and _rsd18["converged"] is False and bool(_rsd18["table"]["se"].isna().all())
      and any("not negative definite" in w for w in _wsd18) and not any(OWN18 in w for w in _wsd18), _wsd18)

# ---- review r1 (S2-1): delta_method after a clustered fit with cluster effects, the whole cov passed
_d18 = {}
if not _bad18b:
    _ib = _nm18b.index("b")
    for _key, _fn in (("2b", lambda t: 2 * t[_ib]), ("exp(log_s)", lambda t: np.exp(t[-1])),
                      ("mu0 + b", lambda t: t[0] + t[_ib]),
                      ("joint", lambda t: np.array([2 * t[_ib], t[0] + t[_ib], t[_ib] - t[-1]]))):
        try:
            _d18[_key] = est.delta_method(_fn, _r18b["params"], _r18b["cov"], show=False)
        except Exception as e:  # noqa: BLE001
            _d18[_key] = f"{type(e).__name__}: {e}"
_okd18 = bool(_d18) and all(not isinstance(v, str) for v in _d18.values())
check("v2.12.18 (r1) delta_method on a function of the common parameters only, with the whole cov of that clustered "
      "fit (NaN rows and columns for the 8 means): 2b has twice the slope's clustered standard error and "
      "exp(log sigma) has sigma times that of log sigma (1e-6), with no warning (it was NaN: 0 x NaN)",
      _okd18 and abs(_d18["2b"]["se"].iloc[0] / (2 * _r18b["table"].loc["b", "se"]) - 1) < 1e-6
      and abs(_d18["exp(log_s)"]["se"].iloc[0]
              / (np.exp(_r18b["params"]["log_s"]) * _r18b["table"].loc["log_s", "se"]) - 1) < 1e-6
      and _d18["2b"].attrs["warnings"] == [] and _d18["exp(log_s)"].attrs["warnings"] == [],
      {k_: (v if isinstance(v, str) else v["se"].tolist()) for k_, v in _d18.items()})
check("v2.12.18 (r1) delta_method on a function that uses a cluster mean (mu0 + b): NaN, with the warning that names "
      "the cause (a parameter of single clusters after cov_type='cluster'); jointly, [2b, mu0 + b, b - log sigma] "
      "has NaN only in the second row, its row and column of the joint covariance are NaN and the covariance of the "
      "first with the third is the fit's 2 (var(b) - cov(b, log sigma)) (1e-6)",
      _okd18 and bool(np.isnan(_d18["mu0 + b"]["se"].iloc[0])) and len(_d18["mu0 + b"].attrs["warnings"]) == 1
      and "a parameter of single clusters after cov_type='cluster'" in _d18["mu0 + b"].attrs["warnings"][0]["action"]
      and "a parameter the function uses has no standard error to carry over, or g is not finite near theta" in _d18["mu0 + b"].attrs["warnings"][0]["action"]
      and np.isnan(_d18["joint"]["se"]).tolist() == [False, True, False]
      and bool(np.all(np.isnan(_d18["joint"].attrs["cov"][1, :]))) and bool(np.all(np.isnan(_d18["joint"].attrs["cov"][:, 1])))
      and abs(_d18["joint"].attrs["cov"][0, 2]
              / (2 * (_r18b["cov"].loc["b", "b"] - _r18b["cov"].loc["b", "log_s"])) - 1) < 1e-6,
      {k_: (v if isinstance(v, str) else (v["se"].tolist(), v.attrs["warnings"])) for k_, v in _d18.items()})
# review r2 (S3-5, S3-11): a negative derivative in the parameter without a variance; a function that is not finite
# near theta next to one that is fine
_d18r = {}
if not _bad18b:
    for _key, _fn in (("b - mu0", lambda t: t[_ib] - t[0]),
                      ("[log(b - 10), 2b, b - mu0]", lambda t: np.array([np.log(t[_ib] - 10.0), 2 * t[_ib], t[_ib] - t[0]]))):
        try:
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _d18r[_key] = est.delta_method(_fn, _r18b["params"], _r18b["cov"], show=False)
        except Exception as e:  # noqa: BLE001
            _d18r[_key] = f"{type(e).__name__}: {e}"
_okd18r = len(_d18r) == 2 and all(not isinstance(v, str) for v in _d18r.values())
check("v2.12.18 (r2) delta_method with that cov: b - mu0 (a negative derivative in the cluster mean) is NaN; in "
      "[log(b - 10), 2b, b - mu0] the first is not finite near theta and is NaN, the third uses a cluster mean and is "
      "NaN, and 2b keeps twice the slope's standard error (one function that is not finite made all of them NaN)",
      _okd18r and bool(np.isnan(_d18r["b - mu0"]["se"].iloc[0]))
      and np.isnan(_d18r["[log(b - 10), 2b, b - mu0]"]["se"]).tolist() == [True, False, True]
      and bool(np.all(np.isnan(_d18r["[log(b - 10), 2b, b - mu0]"].attrs["cov"][0, :])))
      and bool(np.all(np.isnan(_d18r["[log(b - 10), 2b, b - mu0]"].attrs["cov"][:, 0])))
      and not any("zero or negative" in w["message"] for w in _d18r["[log(b - 10), 2b, b - mu0]"].attrs["warnings"])
      and abs(_d18r["[log(b - 10), 2b, b - mu0]"]["se"].iloc[1] / (2 * _r18b["table"].loc["b", "se"]) - 1) < 1e-6,
      {k_: (v if isinstance(v, str) else v["se"].tolist()) for k_, v in _d18r.items()})
_Vn18 = np.array([[np.nan, np.nan], [np.nan, 4.0]])
_dn18 = _try15(est.delta_method, lambda t: 3 * t[1], [1.0, 2.0], _Vn18, show=False)
_dn18b = _try15(est.delta_method, lambda t: t[0] * t[1], [1.0, 2.0], _Vn18, show=False)
_dn18c = _try15(est.delta_method, lambda t: 3 * t[1], [1.0, 2.0], np.full((2, 2), np.nan), show=False)
_dn18d = _try15(est.delta_method, lambda t: 1e-9 * t[0] + 3 * t[1], [1.0, 2.0], _Vn18, show=False)
check("v2.12.18 (r1) delta_method with a typed covariance [[NaN, NaN], [NaN, 4]]: 3 theta1 has se 6 (the closed "
      "form 3 x 2); theta0 theta1 is NaN with one warning; a covariance that is all NaN gives NaN as before; "
      "1e-9 theta0 + 3 theta1 uses theta0, however little, and is NaN (review r2: no threshold on the derivative)",
      not any(isinstance(v, str) for v in (_dn18, _dn18b, _dn18c, _dn18d)) and abs(_dn18[0]["se"].iloc[0] - 6.0) < 1e-9
      and bool(np.isnan(_dn18d[0]["se"].iloc[0]))
      and bool(np.isnan(_dn18b[0]["se"].iloc[0])) and len(_dn18b[0].attrs["warnings"]) == 1
      and bool(np.isnan(_dn18c[0]["se"].iloc[0])) and len(_dn18c[0].attrs["warnings"]) == 1,
      (_dn18 if isinstance(_dn18, str) else _dn18[0]["se"].tolist(), _dn18b if isinstance(_dn18b, str) else _dn18b[0]["se"].tolist()))

# the cancellation flag of v2.12.15 still works next to a parameter without a variance that the function does not use
_rho18 = 1 - 1e-10
_Vt18 = np.array([[np.nan, np.nan, np.nan], [np.nan, 1.0, _rho18], [np.nan, _rho18, 1.0]])
_dt18 = _try15(est.delta_method, lambda t: t[1] - t[2], [1.0, 2.0, 3.0], _Vt18, show=False)
check("v2.12.18 (r1) delta_method, theta1 - theta2 with correlation 1 - 1e-10 and a NaN row for theta0, which the "
      "function does not use: the variance is the closed form 2e-10 (1e-4) and the cancellation warning of v2.12.15 "
      "comes (the terms were NaN with the NaN entries counted, and the flag was lost)",
      not isinstance(_dt18, str) and abs(_dt18[0]["se"].iloc[0] ** 2 / 2e-10 - 1) < 1e-4
      and len(_dt18[0].attrs["warnings"]) == 1 and "1e-9 or less of the terms that cancel" in _dt18[0].attrs["warnings"][0]["message"],
      _dt18 if isinstance(_dt18, str) else (_dt18[0]["se"].tolist(), _dt18[0].attrs["warnings"]))

# ---- review r1 (S2-3, S3-1): labels that are missing or too few; one cluster
_ll, _th0, _nm, _cl, _gi, _x, _y, _k = _fe18(1809)
_lab18 = {}
_clf = _cl.astype(float)
_clf[_gi == 0] = np.nan
_clo = np.array([None if g_ == 3 else f"c{g_}" for g_ in _gi], dtype=object)
_tup18 = [(int(g_) // 2, int(g_) % 2) for g_ in _gi]                    # two variables that together are the cluster
_cat18 = pd.Series(pd.Categorical([f"c{g_}" for g_ in _gi], categories=["a0", "b0"] + [f"c{j}" for j in range(8)] + ["z9"]))
for _key, _c in (("NaN", _clf), ("None", _clo), ("pandas NaN", pd.Series(_clf)), ("short", _cl[:-5]),
                 ("long", np.r_[_cl, _cl[:5]]), ("2-D", np.asarray(_cl).reshape(-1, 1)),
                 ("ok text", np.array([f"c{g_}" for g_ in _gi])), ("plain", _cl), ("list of tuples", _tup18),
                 ("Series of tuples, own index", pd.Series(_tup18, index=np.arange(len(_gi))[::-1])),
                 ("categorical with unused categories", _cat18)):
    _r, _w = _mle18(_ll, _th0, _nm, cov_type="cluster", cluster=_c)
    _lab18[_key] = _r if isinstance(_r, str) else (int(_r["n_clusters"]), len([w for w in _w if OWN18 in w]),
                                                   float(_r["table"].loc["log_s", "se"]))
# review r3: a list of lists (pandas takes it; the labels cannot be hashed) and a 0-d covariance
_r, _w = _mle18(_ll, _th0, _nm, cov_type="cluster", cluster=[[int(g_) // 2, int(g_) % 2] for g_ in _gi])
_lol18 = _r if isinstance(_r, str) else "no error"
_d0n18 = _try15(est.delta_method, lambda t: 2 * t[0], [2.0], np.array(np.nan), show=False)
_d0f18 = _try15(est.delta_method, lambda t: 2 * t[0], [2.0], np.array(0.04), show=False)
check("v2.12.18 (r3) mle by cluster with a list of lists as labels: the skill's ValueError, which says to use tuples "
      "(it ended in Python's TypeError 'unhashable type'); delta_method with a 0-d covariance raises with NaN as it "
      "does with a number (the first fix of the NaN rule took the NaN one)",
      _lol18.startswith("ValueError: cluster labels must be values that can be compared for equality, one per "
                        "observation (for two variables, a list of tuples, not of lists)")
      and isinstance(_d0n18, str) and isinstance(_d0f18, str) and _d0n18.split(":")[0] == _d0f18.split(":")[0],
      (_lol18, _d0n18, _d0f18))
_lab18 = {k_: (v if isinstance(v, str) or k_ not in ("NaN", "None", "pandas NaN", "short", "ok text") else v[:2])
          for k_, v in _lab18.items()}
check("v2.12.18 (r2) mle by cluster, labels read as before: a list of tuples (two variables) is one label per row "
      "and gives the fit of the plain labels, as does a Series of tuples with its own index (the first fix "
      "flattened the tuples and refused them as 400 labels for 200 observations); a categorical with unused "
      "categories before and after the used ones gives 8 clusters and the same standard error (a category that no "
      "row has was counted as a cluster on main when it sorted before a used one)",
      all(not isinstance(_lab18[k_], str) for k_ in ("plain", "list of tuples", "Series of tuples, own index",
                                                      "categorical with unused categories"))
      and _lab18["plain"][0] == 8 and all(_lab18[k_][:2] == _lab18["plain"][:2]
                                           and abs(_lab18[k_][2] / _lab18["plain"][2] - 1) < 1e-12
                                           for k_ in ("list of tuples", "Series of tuples, own index",
                                                      "categorical with unused categories")), _lab18)
check("v2.12.18 (r2) mle by cluster: labels longer than the data and a 2-D array of labels are refused with the "
      "skill's ValueError (205 labels for 200 observations; one label per observation), and the two messages of "
      "the first fix carry their second sentence",
      isinstance(_lab18["long"], str) and _lab18["long"].startswith("ValueError: cluster has 205 labels for 200 "
          "observations: give one label per observation, in the order of the data")
      and isinstance(_lab18["2-D"], str) and _lab18["2-D"].startswith("ValueError: cluster must have one label per "
          "observation, in the order of the data (a list, a 1-D array or a Series; for two variables, a list of tuples)")
      and isinstance(_lab18["NaN"], str) and _lab18["NaN"].endswith("a missing label is not a cluster of its own")
      and isinstance(_lab18["short"], str) and "give one label per observation, in the order of the data" in _lab18["short"],
      {k_: _lab18[k_] for k_ in ("long", "2-D")})
check("v2.12.18 (r1) mle by cluster with a missing label (NaN in an array or a Series, None among text labels): a "
      "ValueError that counts the 25 missing labels and says what to do (their rows were added to the last cluster "
      "without a word, and n_clusters left them out); labels shorter than the data: a ValueError with the two "
      "sizes; text labels without a gap fit as before (8 clusters)",
      all(isinstance(_lab18[k_], str) and _lab18[k_].startswith("ValueError: cluster has 25 missing label(s): drop "
          "those observations from the data and from cluster, or give them a label") for k_ in ("NaN", "None", "pandas NaN"))
      and isinstance(_lab18["short"], str)
      and _lab18["short"].startswith("ValueError: cluster has 195 labels for 200 observations")
      and _lab18["ok text"] == (8, 1), _lab18)
_r1c18, _w1c18 = _mle18(_ll, _th0, _nm, cov_type="cluster", cluster=np.zeros(len(_y), int))
check("v2.12.18 (r1) mle by cluster with ONE cluster: every standard error is NaN (they were infinite), with one "
      "warning that says a clustered variance needs clusters to compare and what to use, and neither the warning "
      "for parameters of single clusters nor 'is not a number' nor 'only 1 clusters'",
      not isinstance(_r1c18, str) and _r1c18["n_clusters"] == 1 and bool(_r1c18["table"]["se"].isna().all())
      and bool(_r1c18["cov"].isna().all().all())
      and len([w for w in _w1c18 if w.startswith("one cluster only: a clustered variance compares the sums of the "
               "scores across clusters") and "Use cov_type='sandwich' or 'hessian'" in w]) == 1
      and not any(OWN18 in w or "is not a number" in w or "only 1 clusters" in w or "zero or negative" in w
                  for w in _w1c18)
      and any("they were shown as infinite before v2.12.18" in w for w in _w1c18), _w1c18)
# review r2: the edge of that branch. Two clusters still have a clustered variance (G / (G - 1) = 2)
_r2c18, _w2c18 = _mle18(_ll, _th0, _nm, cov_type="cluster", cluster=(_gi >= 4).astype(int))
if not isinstance(_r2c18, str):
    _e2 = _y - np.array([_y[_gi == g_].mean() for g_ in range(8)])[_gi]
    _s2 = float(np.mean(_e2 ** 2))
    _se2 = float(np.sqrt(sum(np.sum(_e2[(_gi >= 4) == h_] ** 2 / _s2 - 1) ** 2 for h_ in (False, True)) * 2) / (2 * len(_y)))
check("v2.12.18 (r2) mle by cluster with TWO clusters: no warning for one cluster; log sigma has the closed form of "
      "its clustered standard error with G / (G - 1) = 2 (1e-6), and the fit says 'only 2 clusters'",
      not isinstance(_r2c18, str) and _r2c18["n_clusters"] == 2 and not any(w.startswith("one cluster only:") for w in _w2c18)
      and any("only 2 clusters" in w for w in _w2c18) and abs(_r2c18["table"].loc["log_s", "se"] / _se2 - 1) < 1e-6,
      _r2c18 if isinstance(_r2c18, str) else (_r2c18["table"].loc["log_s", "se"], _se2, _w2c18))

# ---- gmm: hac_lags by name, and other values that are not a number of lags
_hl18 = {}
for _v in ("andrews", "auto", "4", [2], float("nan"), float("inf"), 2.5, -1, None, 2, 2.0, np.int64(2), 0):
    _r = _try15(est.gmm, _mom15, [0.0, 0.5], args=(_yg15, _z15), names=["a", "b"], hac_lags=_v, show=False)
    _hl18[repr(_v)] = _r if isinstance(_r, str) else float(_r[0]["table"].loc["b", "se"])
_ref18 = "ValueError: hac_lags must be None or a non-negative integer (a number of lags), not "
check("v2.12.18 gmm, hac_lags by name ('andrews', 'auto', '4'): the skill's ValueError, which says what gmm takes, "
      "that those rules exist in emm and indirect_inference only, and how to choose the lags (on main: Python's "
      "'invalid literal for int()')",
      all(isinstance(_hl18[repr(v)], str) and _hl18[repr(v)].startswith(_ref18 + repr(v) + ": the rules 'auto' and "
          "'andrews' exist in emm and indirect_inference only. In gmm, take the lags from the problem")
          and all(t in _hl18[repr(v)] for t in (      # review r1 (S3-10, S3-11): each sentence of the advice is read
              "(an Euler equation over h periods has MA(h - 1) errors: hac_lags >= h - 1); without such a number, keep "
              "them few relative to n (a usual rule with the Bartlett kernel is 4 (n / 100)^(2/9), "
              "diagnostics.newey_west_lags(n)): with many "
              "lags the HAC variance is noise and too small. Report the number used and why",))   # a tuple of ONE text
          and "stop changing" not in _hl18[repr(v)] for v in ("andrews", "auto", "4")), _hl18)
check("v2.12.18 (r1) gmm, hac_lags = 0 is a number of lags and is taken (the review's mutant that refused it was "
      "caught by the source anchor only): a finite standard error",
      isinstance(_hl18["0"], float) and np.isfinite(_hl18["0"]), _hl18["0"])
check("v2.12.18 gmm, hac_lags that is a list, NaN, inf, 2.5 or -1: the same ValueError without the sentence about "
      "the rules by name",
      all(isinstance(_hl18[k_], str) and _hl18[k_].startswith(_ref18) and "exist in emm" not in _hl18[k_]
          and "invalid literal" not in _hl18[k_] and "cannot convert" not in _hl18[k_]
          for k_ in (repr([2]), "nan", "inf", "2.5", "-1")), _hl18)
check("v2.12.18 gmm, hac_lags None, 2 and numpy's 2 are taken as before, and 2.0 as 2 (on main it passed the check "
      "and ended in Python's TypeError inside range()): the three ways of writing 2 give the same standard error, "
      "which differs from the one without lags",
      all(isinstance(_hl18[k_], float) for k_ in ("None", "2", "2.0", repr(np.int64(2))))
      and _hl18["2"] == _hl18["2.0"] == _hl18[repr(np.int64(2))] and _hl18["2"] != _hl18["None"], _hl18)

# review r2: the helper's default is the text of emm and indirect_inference (they have a simulator), and the rule of
# thumb the message names is a function of the skill
import inspect
import diagnostics as _dg18
from reporting import _finding as _f18
_tab18 = pd.DataFrame({"estimate": [0.5], "se": [0.1], "ci_low": [0.304], "ci_high": [0.696]}, index=["p"])
_hd18 = est._ci_bound_findings(["p"], _tab18, np.array([0.35]), np.array([np.inf]), _f18)
_hg18 = est._ci_bound_findings(["p"], _tab18, np.array([0.35]), np.array([np.inf]), _f18, how="a bootstrap")
_src18 = inspect.getsource(est)
# v2.12.20 (review r1, S2-4): the default action now names the percentile interval of sim_bootstrap, which stays
# inside the bounds, with its coverage caveat; changed on purpose
check("v2.12.18 (r2) the notice for an interval past a bound: by default (emm, indirect_inference) the action names "
      "the studentized interval of sim_bootstrap cut at the bound, not its percentile one (v2.12.20, review r2); gmm passes how='a bootstrap' and is the only caller that does; "
      "diagnostics.newey_west_lags, named by the message of hac_lags, is 4 (n / 100)^(2/9) rounded down (4 at 200, "
      "6 at 1000)",
      len(_hd18) == 1 and _hd18[0]["action"].endswith("or the studentized interval of estimation.sim_bootstrap cut at the "
                                                       "bound (cutting does not change its coverage; its percentile "
                                                       "interval stays inside the bounds but covered much less where it "
                                                       "was measured: v2.12.20, stochastic volatility, a 52% to 70% and "
                                                       "s_y 44% to 57% against 89% to 98%; review r2 of v2.12.20) for an "
                                                       "interval that respects it")
      and len(_hg18) == 1 and _hg18[0]["action"].endswith("or a bootstrap for an interval that respects it")
      and _src18.count("_ci_bound_findings(names, tab, lo, hi, _finding)\n") == 2
      and _src18.count('_ci_bound_findings(names, tab, lo, hi, _finding, how="a bootstrap")') == 1
      and _dg18.newey_west_lags(200) == 4 and _dg18.newey_west_lags(1000) == 6, (_hd18, _hg18))

# ---- gmm: an interval that passes a bound the estimate is not within one SE of (b = 0.484, se 0.060)
_ci18 = {}
for _key, _bd in (("passes lower", [(-10, 10), (0.40, 5)]), ("passes upper", [(-10, 10), (-5, 0.57)]),
                  ("inside", [(-10, 10), (0.30, 0.70)]), ("within one SE", [(-10, 10), (0.45, 5)])):
    _r = _try15(est.gmm, _mom15, [0.0, 0.5], args=(_yg15, _z15), names=["a", "b"], bounds=_bd, show=True)
    _ci18[_key] = _r if isinstance(_r, str) else (
        [(w["level"], w["message"], w["action"]) for w in _r[0]["warnings"] if "passes its" in w["message"]],
        [w["message"] for w in _r[0]["warnings"] if "within one SE" in w["message"]],
        (float(_r[0]["table"].loc["b", "ci_low"]), float(_r[0]["table"].loc["b", "ci_high"])), _r[1])
_okci18 = all(not isinstance(v, str) for v in _ci18.values())
check("v2.12.18 gmm with the interval of b [0.366, 0.602] and a lower bound 0.40 (0.084 from the estimate, more than "
      "one SE): one NOTICE that gives the interval and the bound and says the normal interval does not know it, "
      "printed with its action; the same for an upper bound 0.57",
      _okci18 and len(_ci18["passes lower"][0]) == 1 and _ci18["passes lower"][0][0][0] == "notice"
      and _ci18["passes lower"][0][0][1].startswith("the interval of b [")
      and "passes its lower bound 0.4: the normal interval does not know the bound" in _ci18["passes lower"][0][0][1]
      and _ci18["passes lower"][0][0][2] == ("report the interval cut at the bound with this caveat, or use a profile "
                                              "of the criterion or a bootstrap for an interval that respects it")
      and "simulator" not in _ci18["passes lower"][3]       # review r1 (S3-6): gmm has no simulator
      and _ci18["passes lower"][3].count("passes its lower bound 0.4") == 1
      and "report the interval cut at the bound" in _ci18["passes lower"][3]
      and len(_ci18["passes upper"][0]) == 1 and "passes its upper bound 0.57" in _ci18["passes upper"][0][0][1]
      and _ci18["passes lower"][1] == [] and _ci18["passes upper"][1] == []
      and abs(_ci18["passes lower"][2][0] - 0.366) < 2e-3 and abs(_ci18["passes lower"][2][1] - 0.602) < 2e-3,
      {k_: (v if isinstance(v, str) else v[:3]) for k_, v in _ci18.items()})
check("v2.12.18 gmm: bounds outside the interval give no notice; a bound within one SE of the estimate gives the "
      "warning 'within one SE' and no notice (one message per bound, as in emm)",
      _okci18 and _ci18["inside"][0] == [] and _ci18["inside"][1] == []
      and _ci18["within one SE"][0] == [] and len(_ci18["within one SE"][1]) == 1,
      {k_: (v if isinstance(v, str) else v[:2]) for k_, v in _ci18.items()})

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
