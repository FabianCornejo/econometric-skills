"""volatility.py (module tests, rule T4): the robust test of no autocorrelation in returns used by stylized_facts,
news_impact, the verdict and the guard of sign_bias_test, and the asymmetry LR of garch_fit (all v2.12.2).

References that are not the implementation:
  - the robust statistic: R testcorr 0.4.0 (ac.test, values pasted; run on 2026-12-08 on the series stored in
    tests/data/v2122_testcorr_x.csv); the outer-product (LM) form, (rows) x the uncentred R² of a regression of ones on the
    products e_tk, by statsmodels; a closed form on an alternating series; simulations with the truth known
    (size under volatility clustering, power against an AR(1));
  - news_impact: the variance recursion of the arch package itself, with the parameters fixed (`fix`) and the last
    observation replaced by the fall and by the rise, forecast one step ahead; the closed form exp(-2 gamma k) of an
    EGARCH and its standard error 2 k SE(gamma); the spread of the log ratio over parameters drawn from the fit's
    covariance, with the variance equations written here; simulated GJR samples with the ratio known.

Run from the repository root:  python3 tests/test_volatility.py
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
from arch import arch_model  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402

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
    except Exception:  # noqa: BLE001 — any other exception is a failure of the check
        return False
    return False


def shown(f, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a, **kw)
    return buf.getvalue()


def garch_paths(reps, n, rng, w=0.05, al=0.10, be=0.85, gam=0.0, phi=0.0, df=6):
    """reps x n matrix of GARCH(1,1) / GJR paths (t(df) innovations of variance 1; AR(1) coefficient phi in the mean),
    after 300 discarded periods. Each row is one sample."""
    e = rng.standard_t(df, (reps, n + 300)) / np.sqrt(df / (df - 2))
    x = np.empty((reps, n + 300))
    s2 = np.full(reps, w / (1 - al - be - gam / 2))
    m = np.zeros(reps)
    for t in range(n + 300):
        u = np.sqrt(s2) * e[:, t]
        x[:, t] = phi * m + u
        m = x[:, t]
        s2 = w + (al + gam * (u < 0)) * u ** 2 + be * s2
    return x[:, 300:]


# ================================================================ 1. the robust test of no autocorrelation
rng = np.random.default_rng(21221)
x1 = garch_paths(1, 700, rng)[0] + 0.3
L = 6
q1, p1, t1 = vol._robust_q(x1, L)
xc = x1 - x1.mean()
t_lm = []
for k in range(1, L + 1):                              # LM form: regress ones on the products; rows x uncentred R²
    e_k = xc[k:] * xc[:-k]
    r2u = sm.OLS(np.ones(len(e_k)), e_k).fit().rsquared
    t_lm.append(np.sign(e_k.sum()) * np.sqrt(len(e_k) * r2u))
check("robust test: each lag's t is the signed root of rows x uncentred R² of a regression of ones on the products "
      "(statsmodels), to 1e-10, and Q is their sum of squares with a chi2(lags) right tail",
      np.allclose(t1, t_lm, rtol=1e-10, atol=0) and abs(q1 - float(np.sum(np.square(t_lm)))) < 1e-9 * q1
      and abs(p1 - stats.chi2.sf(float(np.sum(np.square(t_lm))), L)) < 1e-12, (t1, t_lm))
x_r = np.loadtxt(ROOT / "tests" / "data" / "v2122_testcorr_x.csv")
# R 4.6.2, testcorr 0.4.0 (GPL-3: numbers only), ac.test(x, max.lag = 6, lambda = 1e6), run on 2026-12-08: ttilde
# and the cumulative qtilde; with the package's default threshold (2.576) qtilde is the same on this series
T_R = [-0.582868039960473, 0.348830476128844, 0.642163629746467, -0.41236275082596, 0.137988708195299,
       -1.01600274725513]
Q_R = [0.339735152007363, 0.461417853083639, 0.873791980452797, 1.04383501872155, 1.06287590231096, 2.09513748474094]
P_R6 = 0.910744050925093
check("robust test against R testcorr on the stored series of 300 returns: the six t (ttilde) and the cumulative "
      "Q (qtilde with no cross-lag terms) to 1e-12 relative, and the p of Q(6)",
      len(x_r) == 300 and np.allclose(vol._robust_q(x_r, 6)[2], T_R, rtol=1e-12, atol=0)
      and all(abs(vol._robust_q(x_r, m_)[0] / Q_R[m_ - 1] - 1) < 1e-12 for m_ in range(1, 7))
      and abs(vol._robust_q(x_r, 6)[1] / P_R6 - 1) < 1e-12, vol._robust_q(x_r, 6))
alt = np.tile([1.0, -1.0], 60)                         # n = 120, mean 0: products are -1 at lag 1, +1 at lag 2
qa, pa, ta = vol._robust_q(alt, 2)
check("robust test, closed form on an alternating series of n = 120: t1 = -sqrt(119), t2 = +sqrt(118), Q = 237",
      abs(ta[0] + np.sqrt(119)) < 1e-12 and abs(ta[1] - np.sqrt(118)) < 1e-12 and abs(qa - 237.0) < 1e-9, (ta, qa))
check("robust test: unchanged by a shift and by a change of units of the series (1e-10)",
      np.allclose(vol._robust_q(1e4 + 250.0 * x1, L)[2], t1, rtol=1e-8, atol=0)
      and np.allclose(vol._robust_q(1e-6 * x1, L)[2], t1, rtol=1e-10, atol=0))
check("robust test: a constant series gives NaN, not a number; lags outside 1..n-2, a fraction or a bool are refused",
      np.isnan(vol._robust_q(np.ones(200), 3)[0]) and np.isnan(vol._robust_q(np.ones(200), 3)[1])
      and raises(vol._robust_q, x1, 0, text="lags must be an integer")
      and raises(vol._robust_q, x1, len(x1) - 1) and raises(vol._robust_q, x1, 2.5)
      and raises(vol._robust_q, x1, True) and np.isfinite(vol._robust_q(x1, len(x1) - 2)[0]))

# size and power with the truth known. Bands fixed before running: 600 samples, so a size of 5% has a simulation SE
# of 0.9 points and a size of 10% falls above 8% in about 95% of runs.
REPS, N_MC, L_MC = 600, 500, 10
P_null = garch_paths(REPS, N_MC, np.random.default_rng(21222))
P_iid = np.random.default_rng(21223).standard_normal((REPS, N_MC))
P_ar = garch_paths(REPS, N_MC, np.random.default_rng(21224), phi=0.15)
rej = lambda P, f: float(np.mean([f(row) < 0.05 for row in P]))                                  # noqa: E731
rob = lambda v: vol._robust_q(v, L_MC)[1]                                                        # noqa: E731
cla = lambda v: float(acorr_ljungbox(v, lags=[L_MC], return_df=True)["lb_pvalue"].iloc[0])       # noqa: E731
s_rob, s_cla = rej(P_null, rob), rej(P_null, cla)
check("robust test, size at 5% in 600 GARCH(1,1)-t(6) samples of 500 with no autocorrelation: within [0.025, 0.08], "
      "where the classical Ljung-Box rejects in more than 15%",
      0.025 <= s_rob <= 0.08 and s_cla > 0.15, (s_rob, s_cla))
i_rob, i_cla = rej(P_iid, rob), rej(P_iid, cla)
check("robust test, size at 5% in 600 iid normal samples of 500: within [0.025, 0.08], and so is the classical one",
      0.025 <= i_rob <= 0.08 and 0.025 <= i_cla <= 0.08, (i_rob, i_cla))
pw = rej(P_ar, rob)
check("robust test, power against an AR(1) of 0.15 with GARCH errors (600 samples of 500): above 0.30",
      pw > 0.30, pw)

# ---------------------------------------------------------------- stylized_facts reads the returns from the robust row
row = lambda f, name: f["facts"].set_index("fact").loc[name]                                     # noqa: E731
pick = None
for row_ in P_null:                                    # a sample with clustering where only the classical test rejects
    if cla(row_) < 0.01 and rob(row_) > 0.30:
        pick = row_
        break
f_g = quiet(vol.stylized_facts, pick, lags=L_MC) if pick is not None else None
check("stylized_facts: the table has the classical row and the robust row, and the robust row carries the statistic "
      "and p of 'ljung_box_robust' (lags, the per-lag t and the method there too)",
      f_g is not None and abs(row(f_g, "robust Ljung-Box on r (10 lags)")["value"] - vol._robust_q(pick, 10)[0]) < 1e-12
      and abs(row(f_g, "robust Ljung-Box on r (10 lags)")["p"] - f_g["ljung_box_robust"]["p"]) < 1e-15
      and abs(row(f_g, "Ljung-Box on r (10 lags)")["p"] - cla(pick)) < 1e-12
      and f_g["ljung_box_robust"]["lags"] == 10 and len(f_g["ljung_box_robust"]["t"]) == 10
      and "Dalla, Giraitis and Phillips" in f_g["ljung_box_robust"]["method"])
check("stylized_facts, volatility clustering without autocorrelation where the classical Ljung-Box rejects at 1% and "
      "the robust one does not (p > 0.30): the reading of the returns is the robust row's ('no autocorrelation in "
      "returns detected'), the classical row says it rejects and sends to the robust row, it never says "
      "'autocorrelation in returns', and the leverage reading has no note about autocorrelated returns",
      f_g is not None and row(f_g, "robust Ljung-Box on r (10 lags)")["reading"] == "no autocorrelation in returns detected"
      and row(f_g, "Ljung-Box on r (10 lags)")["reading"] == "rejects; valid only with a constant variance: read the robust row"
      and not f_g["facts"]["reading"].str.contains("autocorrelation in returns (model", regex=False).any()
      and "Ljung-Box on r rejects" not in f_g["leverage_reading"], None if f_g is None else f_g["facts"])
pick_ar = next((r_ for r_ in P_ar if rob(r_) < 0.001), None)
f_a = quiet(vol.stylized_facts, pick_ar, lags=L_MC) if pick_ar is not None else None
check("stylized_facts, an AR(1) in the returns that the robust test rejects: the robust row reads 'autocorrelation in "
      "returns (model the mean: AR terms)' and the leverage reading says that its level does not hold",
      f_a is not None
      and row(f_a, "robust Ljung-Box on r (10 lags)")["reading"] == "autocorrelation in returns (model the mean: AR terms)"
      and "the robust Ljung-Box on r rejects" in f_a["leverage_reading"]
      and "model the mean and run it on the residuals" in f_a["leverage_reading"])
pick_no = next((r_ for r_ in P_iid if cla(r_) > 0.30 and rob(r_) > 0.30), None)
f_n = quiet(vol.stylized_facts, pick_no, lags=L_MC)
check("stylized_facts, neither test rejects: the classical row says 'does not reject' (not 'rejects') and the robust "
      "row does not say 'autocorrelation in returns (model'",
      row(f_n, "Ljung-Box on r (10 lags)")["reading"].startswith("does not reject; valid only")
      and row(f_n, "robust Ljung-Box on r (10 lags)")["reading"] == "no autocorrelation in returns detected")
out_g = shown(vol.stylized_facts, pick, lags=L_MC)
check("stylized_facts prints both rows, the robust one after the classical one",
      "robust Ljung-Box on r (10 lags)" in out_g and "read the robust row" in out_g
      and out_g.index("read the robust row") < out_g.index("no autocorrelation in returns detected"), out_g[:600])
check("stylized_facts: the level of the robust reading is alpha (a p between 0.01 and 0.05 reads 'autocorrelation' at "
      "5% and 'no autocorrelation ... detected' at 1%)",
      (lambda v: v is not None
       and "model the mean" in row(quiet(vol.stylized_facts, v, lags=L_MC), "robust Ljung-Box on r (10 lags)")["reading"]
       and "detected" in row(quiet(vol.stylized_facts, v, lags=L_MC, alpha=0.01),
                             "robust Ljung-Box on r (10 lags)")["reading"])(
          next((r_ for r_ in P_ar if 0.012 < rob(r_) < 0.045), None)))

# ================================================================ 2. news_impact
SPEC = {"garch": dict(vol="GARCH", p=1, o=0, q=1), "gjr": dict(vol="GARCH", p=1, o=1, q=1),
        "egarch": dict(vol="EGARCH", p=1, o=1, q=1)}
x2 = garch_paths(1, 3000, np.random.default_rng(21225), al=0.03, gam=0.12)[0]
fits = {v: quiet(vol.garch_fit, x2, v, show=False) for v in SPEC}
KS = (0.5, 1.0, 2.0, 3.0)
worst = 0.0
for v, f in fits.items():
    r = quiet(vol.news_impact, f, shocks=KS, at="last")
    par = f["params"]["coef"]
    for k in KS:
        for col, sgn in (("var_fall", -1), ("var_rise", +1)):
            y = x2.copy()
            y[-1] = par["mu"] + sgn * k * np.sqrt(r["start_variance"])
            fx = arch_model(y, mean="Constant", dist="t", **SPEC[v]).fix(par.to_numpy())
            ref = float(fx.forecast(horizon=1).variance.iloc[-1, 0])
            worst = max(worst, abs(r["table"].loc[k, col] / ref - 1))
check("news_impact, at='last': the variance after a fall and after a rise of 0.5, 1, 2 and 3 SDs is arch's own "
      "one-step forecast with the parameters fixed and the last return replaced by the shock, for GARCH, GJR and "
      "EGARCH (relative 1e-9); the start is the last fitted variance",
      worst < 1e-9 and all(abs(quiet(vol.news_impact, f, at="last")["start_variance"]
                               - float(f["conditional_variance"].iloc[-1])) < 1e-12 for f in fits.values()), worst)
fj, fe, fg = fits["gjr"], fits["egarch"], fits["garch"]
rj = quiet(vol.news_impact, fj, shocks=KS)
pj = fj["params"]["coef"]
a_unc = pj["omega"] / (1 - pj["alpha[1]"] - pj["beta[1]"] - pj["gamma[1]"] / 2)
check("news_impact, at='unconditional', GJR with symmetric errors: the start is omega / (1 - alpha - beta - gamma/2) "
      "(garch_fit's unconditional variance), and the ratio is the variance equation written here at that start",
      abs(rj["start_variance"] / a_unc - 1) < 1e-12 and abs(rj["start_variance"] / fj["unconditional_variance"] - 1) < 1e-12
      and all(abs(rj["table"].loc[k, "estimate"]
                  / ((pj["omega"] + (pj["alpha[1]"] + pj["gamma[1]"]) * k * k * a_unc + pj["beta[1]"] * a_unc)
                     / (pj["omega"] + pj["alpha[1]"] * k * k * a_unc + pj["beta[1]"] * a_unc)) - 1) < 1e-12 for k in KS))
def attempt(f, *a, **kw):
    try:
        return quiet(f, *a, **kw)
    except Exception:  # noqa: BLE001 — the check that uses the result then fails
        return None


re_ = attempt(vol.news_impact, fe, shocks=KS)
ge, se_ge = fe["params"].loc["gamma[1]", "coef"], fe["params"].loc["gamma[1]", "se"]
check("news_impact, EGARCH: the ratio is exp(-2 gamma k) and the SE of its log is 2 k SE(gamma) (closed forms, 1e-6), "
      "from the unconditional start and from the last variance alike; z and p are the same at every k",
      re_ is not None and all(abs(re_["table"].loc[k, "estimate"] / np.exp(-2 * ge * k) - 1) < 1e-10
          and abs(re_["table"].loc[k, "se_log"] / (2 * k * se_ge) - 1) < 1e-6 for k in KS)
      and np.allclose(quiet(vol.news_impact, fe, shocks=KS, at="last")["table"]["estimate"], re_["table"]["estimate"],
                      rtol=1e-10)
      and np.ptp(re_["table"]["z"].to_numpy()) < 1e-6 * abs(re_["table"]["z"].iloc[0])
      and abs(re_["start_variance"] / np.exp(fe["params"].loc["omega", "coef"]
                                             / (1 - fe["params"].loc["beta[1]", "coef"])) - 1) < 1e-12,
      None if re_ is None else re_["table"])
draws = np.random.default_rng(21226).multivariate_normal(pj.to_numpy(), fj["param_cov"].to_numpy(), 40000)
ix = {nm: i for i, nm in enumerate(pj.index)}
om, al_, ga, be_ = (draws[:, ix[nm]] for nm in ("omega", "alpha[1]", "gamma[1]", "beta[1]"))
sd_ok = []
for k in KS:
    au = om / (1 - al_ - be_ - ga / 2)
    lr_u = np.log((om + (al_ + ga) * k * k * au + be_ * au) / (om + al_ * k * k * au + be_ * au))
    a_l = float(fj["conditional_variance"].iloc[-1])
    lr_l = np.log((om + (al_ + ga) * k * k * a_l + be_ * a_l) / (om + al_ * k * k * a_l + be_ * a_l))
    sd_ok.append(abs(np.std(lr_u[np.isfinite(lr_u)]) / rj["table"].loc[k, "se_log"] - 1))
    sd_ok.append(abs(np.std(lr_l) / quiet(vol.news_impact, fj, shocks=KS, at="last")["table"].loc[k, "se_log"] - 1))
check("news_impact, GJR: the delta-method SE of the log ratio is the spread of the log ratio over 40000 parameter "
      "vectors drawn from the fit's covariance, variance equations written here (within 5%, both starts, four sizes)",
      max(sd_ok) < 0.05, sd_ok)
Sg = fj["param_cov"].loc[["omega", "alpha[1]", "gamma[1]", "beta[1]"], ["omega", "alpha[1]", "gamma[1]", "beta[1]"]].to_numpy()
a_f = 1.7
r_f = quiet(vol.news_impact, fj, shocks=KS, at=a_f)
se_an = []
for k in KS:                                           # d log ratio / d (omega, alpha, gamma, beta) written out
    n1 = pj["omega"] + (pj["alpha[1]"] + pj["gamma[1]"]) * k * k * a_f + pj["beta[1]"] * a_f
    n2 = pj["omega"] + pj["alpha[1]"] * k * k * a_f + pj["beta[1]"] * a_f
    g_ = np.array([1 / n1 - 1 / n2, k * k * a_f * (1 / n1 - 1 / n2), k * k * a_f / n1, a_f * (1 / n1 - 1 / n2)])
    se_an.append(float(np.sqrt(g_ @ Sg @ g_)))
check("news_impact, GJR from a given variance: the SE of the log ratio is sqrt(g' S g) with the analytic gradient "
      "written here and the full covariance of (omega, alpha, gamma, beta), to 1e-6 (the covariances count: with "
      "the variances alone it differs by more than 1e-3)",
      np.allclose(r_f["table"]["se_log"], se_an, rtol=1e-6, atol=0)
      and max(abs(np.sqrt(g_ @ np.diag(np.diag(Sg)) @ g_) / se_an[-1] - 1), 0) > 1e-3, (r_f["table"]["se_log"].to_numpy(), se_an))
zq = stats.norm.ppf(0.975)
tj = rj["table"]
check("news_impact: the interval is exp(log ratio ± z SE), z = log ratio / SE, p two-sided normal; alpha moves the "
      "interval and not the estimate; 'used' records the level",
      np.allclose(tj["ci_low"], np.exp(np.log(tj["estimate"]) - zq * tj["se_log"]), rtol=1e-12)
      and np.allclose(tj["ci_high"], np.exp(np.log(tj["estimate"]) + zq * tj["se_log"]), rtol=1e-12)
      and np.allclose(tj["z"], np.log(tj["estimate"]) / tj["se_log"], rtol=1e-12)
      and np.allclose(tj["p"], 2 * stats.norm.sf(np.abs(tj["z"])), rtol=1e-10, atol=0)
      and (lambda r10: np.allclose(r10["table"]["estimate"], tj["estimate"])
           and (r10["table"]["ci_low"] > tj["ci_low"]).all() and abs(r10["used"]["level"] - 0.90) < 1e-12
           and abs(rj["used"]["level"] - 0.95) < 1e-12)(quiet(vol.news_impact, fj, shocks=KS, alpha=0.10)))
rg = quiet(vol.news_impact, fg)
check("news_impact, symmetric GARCH: ratio exactly 1 at every size, SE 0, p NaN, and a notice that this is by "
      "construction, with the action naming 'gjr' and asymmetry_lr; a GJR fit has no such notice",
      (rg["table"]["estimate"] == 1.0).all() and (rg["table"]["se_log"] == 0.0).all() and rg["table"]["p"].isna().all()
      and any(w["level"] == "notice" and "by construction" in w["message"] and "gjr" in w["action"]
              and "asymmetry_lr" in w["action"] for w in rg["warnings"])
      and not any("by construction" in w["message"] for w in rj["warnings"]), rg["warnings"])
KEYS = {"table", "estimand", "start_variance", "method", "n", "used", "warnings"}
USED = ["vol", "dist", "at", "start_variance", "shocks", "level", "n", "skill_version"]
COLS = ["var_fall", "var_rise", "estimate", "se_log", "ci_low", "ci_high", "z", "p"]
doc = vol.news_impact.__doc__
check("news_impact: the result's keys, the columns of 'table', its index name and the keys of 'used' are the ones the "
      "Returns block lists, and the block ends within the first 2500 characters of the docstring",
      set(rj) == KEYS and list(tj.columns) == COLS and tj.index.name == "shock_sd" and list(rj["used"]) == USED
      and all(f'"{k_}"' in doc.split("\n\n")[1] for k_ in KEYS) and str(COLS)[1:-1].replace("'", '"').replace(" ", "")
      in doc.split("\n\n")[1].replace("\n", "").replace(" ", "")
      and str(USED)[1:-1].replace("'", '"').replace(" ", "") in doc.split("\n\n")[1].replace("\n", "").replace(" ", "")
      and doc.index("\n\n", doc.index("Returns a dict")) < 2500 and rj["n"] == 3000
      and rj["used"]["vol"] == "gjr" and rj["used"]["dist"] == "t" and rj["used"]["at"] == "unconditional"
      and rj["used"]["shocks"] == list(KS), (set(rj) ^ KEYS, list(rj["used"])))
r_last = quiet(vol.news_impact, fj, at="last")
r_num = quiet(vol.news_impact, fj, at=2.5)
check("news_impact, at: 'last' adds a notice that the ratio describes that day (the unconditional start has none, nor "
      "has an EGARCH, whose ratio does not depend on the start); a "
      "number is used as given and recorded in 'used'",
      any(w["level"] == "notice" and "describes that day" in w["message"] for w in r_last["warnings"])
      and not any("describes that day" in w["message"] for w in rj["warnings"])
      and not any("describes that day" in w["message"]
                  for w in quiet(vol.news_impact, fe, at="last")["warnings"])     # an EGARCH ratio does not depend on it
      and r_num["start_variance"] == 2.5 and r_num["used"]["at"] == 2.5 and "a variance of 2.5" in r_num["method"]
      and "the unconditional variance" in rj["method"] and "the last fitted variance" in r_last["method"])
bad_cov = dict(fj, param_cov=fj["param_cov"] * np.nan)
not_conv = dict(fj, converged=False)
r_bc, r_nc = quiet(vol.news_impact, bad_cov), quiet(vol.news_impact, not_conv)
check("news_impact: a parameter covariance that is not finite gives the ratio with NaN SE, interval and p and a "
      "warning; a fit that did not converge gives a warning not to report (a converged one has neither)",
      r_bc["table"]["se_log"].isna().all() and r_bc["table"]["ci_low"].isna().all() and r_bc["table"]["p"].isna().all()
      and np.allclose(r_bc["table"]["estimate"], quiet(vol.news_impact, fj)["table"]["estimate"])
      and any(w["level"] == "warning" and "could not be computed" in w["message"] for w in r_bc["warnings"])
      and any(w["level"] == "warning" and "did not report convergence" in w["message"] for w in r_nc["warnings"])
      and not any(w["level"] == "warning" for w in rj["warnings"]), (r_bc["warnings"], r_nc["warnings"]))
dm = np.zeros((len(x2), 1))
dm[::5, 0] = 1.0
f_dum = quiet(vol.garch_fit, x2[:600], "garch", variance_dummies=dm[:600], show=False)
integrated = dict(fj, persistence=1.0001)
check("news_impact refuses: something that is not a garch_fit result; a fit with variance_dummies; shocks that are "
      "zero, negative, repeated or empty; at that is another word, zero or negative; alpha outside (0, 1); and the "
      "unconditional start with persistence >= 1, naming at='last' (which then works)",
      raises(vol.news_impact, {"params": 1}, text="returned by garch_fit")
      and raises(vol.news_impact, f_dum, text="variance_dummies")
      and all(raises(vol.news_impact, fj, shocks=s_, text="shocks must be") for s_ in ((0.0,), (-1.0,), (1.0, 1.0), ()))
      and all(raises(vol.news_impact, fj, at=a_, text="at must be") for a_ in ("mean", 0.0, -2.0, True))
      and raises(vol.news_impact, fj, alpha=0.0) and raises(vol.news_impact, fj, alpha=1.0)
      and raises(vol.news_impact, integrated, text="at='last'")
      and np.isfinite(quiet(vol.news_impact, integrated, at="last")["table"]["estimate"]).all())
out_j, out_gg = shown(vol.news_impact, fj, at="last"), shown(vol.news_impact, fg)
check("news_impact prints the method, the table, what the estimate is, and each finding with its level and action; "
      "show=False prints nothing",
      "news impact of GJR-GARCH(1,1)" in out_j and "var_fall" in out_j and "variance after a fall / after a rise" in out_j
      and "NOTICE: the shocks start from the last fitted variance" in out_j and "action: use at='unconditional'" in out_j
      and "NOTICE: a symmetric GARCH" in out_gg and "action: fit vol='gjr'" in out_gg
      and shown(vol.news_impact, fj, show=False) == "", out_j)
f_sk = quiet(vol.garch_fit, x2, "gjr", dist="skewt", show=False)
r_sk = quiet(vol.news_impact, f_sk)
check("news_impact with the skewed t: the unconditional start is garch_fit's unconditional variance (its kappa, not "
      "1/2), and the SE is finite",
      abs(r_sk["start_variance"] / f_sk["unconditional_variance"] - 1) < 1e-10 and np.isfinite(r_sk["table"]["se_log"]).all()
      and abs(f_sk["neg_weight"] - 0.5) > 1e-6, (r_sk["start_variance"], f_sk["unconditional_variance"]))
f_10 = quiet(vol.garch_fit, 10.0 * x2, "gjr", show=False)
r_10 = quiet(vol.news_impact, f_10, shocks=KS)
check("news_impact: returns in other units (x10) give the same ratios and SEs up to the optimiser (1%), and a start "
      "variance 100 times larger",
      np.allclose(r_10["table"]["estimate"], tj["estimate"], rtol=0.01)
      and np.allclose(r_10["table"]["se_log"], tj["se_log"], rtol=0.05)
      and abs(r_10["start_variance"] / (100 * rj["start_variance"]) - 1) < 0.02,
      (r_10["table"]["estimate"].to_numpy(), tj["estimate"].to_numpy()))
check("garch_fit carries what news_impact reads: 'vol', 'dist', 'converged' and 'param_cov' (a DataFrame indexed by "
      "the parameter names whose diagonal is the squared standard errors)",
      fj["vol"] == "gjr" and fj["dist"] == "t" and fj["converged"] is True
      and list(fj["param_cov"].index) == list(fj["params"].index)
      and np.allclose(np.sqrt(np.diag(fj["param_cov"])), fj["params"]["se"], rtol=1e-10)
      and list(f_dum["param_cov"].index) == list(f_dum["params"].index))

# known truth: GJR samples with the ratio known. Bands fixed before running: 200 samples, coverage of a 95% interval
# within [0.90, 0.99] (simulation SE 1.5 points), and the mean estimate within 5% of the truth.
W0, A0, G0, B0 = 0.05, 0.03, 0.12, 0.85
A_TRUE = W0 / (1 - A0 - B0 - G0 / 2)
TRUE2 = (W0 + (A0 + G0) * 4 * A_TRUE + B0 * A_TRUE) / (W0 + A0 * 4 * A_TRUE + B0 * A_TRUE)
P_g = garch_paths(200, 2000, np.random.default_rng(21227), w=W0, al=A0, be=B0, gam=G0)
cov_n, est_r, rej_n = 0, [], 0
for row_ in P_g:
    t_ = quiet(vol.news_impact, quiet(vol.garch_fit, row_, "gjr", show=False), shocks=(2.0,), show=False)["table"].iloc[0]
    cov_n += t_["ci_low"] <= TRUE2 <= t_["ci_high"]
    rej_n += t_["p"] < 0.05
    est_r.append(t_["estimate"])
check(f"news_impact, 200 GJR-t(6) samples of 2000 with gamma = 0.12 (true ratio at 2 SDs {TRUE2:.3f}): the 95% "
      "interval covers the truth in [0.90, 0.99] of them, the mean estimate is within 5% of it, and the ratio is "
      "found different from 1 in more than 80%",
      0.90 <= cov_n / 200 <= 0.99 and abs(np.mean(est_r) / TRUE2 - 1) < 0.05 and rej_n / 200 > 0.80,
      (cov_n / 200, float(np.mean(est_r)), TRUE2, rej_n / 200))

# ================================================================ 3. sign_bias_test (v2.12.2)
from statsmodels.stats.diagnostic import het_breuschpagan  # noqa: E402

z_iid = np.random.default_rng(21228).standard_t(8, 1500) / np.sqrt(8 / 6)
sb0 = quiet(vol.sign_bias_test, z_iid, show=False)
zl_ = z_iid[:-1]
neg_ = (zl_ < 0).astype(float)
X_sb = sm.add_constant(np.column_stack([neg_, neg_ * zl_, (1 - neg_) * zl_]))
lm_ref, lm_p_ref = het_breuschpagan(z_iid[1:], X_sb, robust=True)[:2]     # Koenker's n R² of resid² on X: the same LM
check("sign_bias_test: the joint statistic and its right-tail p are statsmodels' studentized Breusch-Pagan LM "
      "(n R² of z_t² on the three Engle-Ng terms) on regressors built here (1e-10)",
      abs(sb0["joint_stat"] / lm_ref - 1) < 1e-10 and abs(sb0["joint_p"] - lm_p_ref) < 1e-12
      and list(sb0["table"].index) == ["sign bias", "negative size bias", "positive size bias"],
      (sb0["joint_stat"], lm_ref))
check("sign_bias_test: keys of the result (alpha and the p of Ljung-Box on z² recorded; warnings a list)",
      set(sb0) == {"table", "joint_stat", "joint_p", "verdict", "alpha", "ljung_box_z2_p", "warnings"}
      and sb0["alpha"] == 0.05 and 0 <= sb0["ljung_box_z2_p"] <= 1 and isinstance(sb0["warnings"], list))
G_iid = np.random.default_rng(21229).standard_normal((4000, 400))
only_term = only_joint = mid = None
for row_ in G_iid:                                     # iid samples: the three situations the verdict must tell apart
    r_ = quiet(vol.sign_bias_test, row_, show=False)
    if r_["warnings"]:
        continue
    if only_term is None and r_["joint_p"] > 0.20 and r_["table"]["p"].min() < 0.04:
        only_term = (row_, r_)
    if only_joint is None and r_["joint_p"] < 0.04:
        only_joint = (row_, r_)
    if mid is None and 0.012 < r_["joint_p"] < 0.045:
        mid = (row_, r_)
    if only_term and only_joint and mid:
        break
check("sign_bias_test, the verdict comes from the joint test alone: a sample where one term has p < 0.04 and the "
      "joint test p > 0.20 reads 'does not reject symmetry' (v2.12.1 read 'asymmetry'); one where the joint test "
      "rejects reads 'asymmetry left in the residuals'",
      only_term is not None and only_term[1]["verdict"].startswith("the joint test does not reject symmetry")
      and "asymmetry_lr" in only_term[1]["verdict"]
      and only_joint is not None and only_joint[1]["verdict"] == "asymmetry left in the residuals: try GJR or EGARCH")
check("sign_bias_test, alpha: a joint p between 0.012 and 0.045 reads 'asymmetry left' at 5% and 'does not reject' "
      "at 1%, and 'alpha' records the level",
      mid is not None and mid[1]["verdict"].startswith("asymmetry left")
      and (lambda r_: r_["verdict"].startswith("the joint test does not reject") and r_["alpha"] == 0.01)(
          quiet(vol.sign_bias_test, mid[0], show=False, alpha=0.01))
      and raises(vol.sign_bias_test, z_iid, alpha=0.0, text="alpha must be") and raises(vol.sign_bias_test, z_iid, alpha=1.0))
raw = P_null[:400]                                     # symmetric GARCH(1,1)-t(6) returns, n = 500, no model fitted
r_raw = [quiet(vol.sign_bias_test, (v - v.mean()) / v.std(ddof=1), show=False) for v in raw]
share_j = float(np.mean([r_["joint_p"] < 0.05 for r_ in r_raw]))
share_w = float(np.mean([bool(r_["warnings"]) for r_ in r_raw]))
share_v = float(np.mean([r_["verdict"].startswith("asymmetry") for r_ in r_raw]))
check("sign_bias_test on returns of a SYMMETRIC GARCH that were only demeaned and scaled (400 samples of 500): the "
      "joint test rejects in more than 35% of them (volatility clustering, not asymmetry), the warning that z² is "
      "autocorrelated comes in more than 70%, and the verdict 'asymmetry' is left in fewer than 5%",
      share_j > 0.35 and share_w > 0.70 and share_v < 0.05, (share_j, share_w, share_v))
one = next(r_ for r_ in r_raw if r_["warnings"] and r_["joint_p"] < 0.05)
check("sign_bias_test, the warning: level 'warning', says z does not look like standardized residuals and that the "
      "test rejects for the clustering, the action names garch_fit and std_resid, and the verdict is 'not read' even "
      "though the joint test rejects",
      one["warnings"][0]["level"] == "warning" and "does not look like the standardized residuals" in one["warnings"][0]["message"]
      and "not for an asymmetry" in one["warnings"][0]["message"] and "garch_fit" in one["warnings"][0]["action"]
      and "std_resid" in one["warnings"][0]["action"] and one["verdict"].startswith("not read: z² is autocorrelated"))
v_w = next(v for v, r_ in zip(raw, r_raw) if r_["warnings"])
out_w = shown(vol.sign_bias_test, (v_w - v_w.mean()) / v_w.std(ddof=1))
out_c = shown(vol.sign_bias_test, z_iid)
check("sign_bias_test prints the warning with its level and action, and nothing of the kind on iid z",
      "WARNING: z² is autocorrelated" in out_w and "action: fit a volatility model (garch_fit)" in out_w
      and "→ not read" in out_w and "WARNING" not in out_c and "Joint n·R²" in out_c, out_w[-500:])
mid_g = next(((v, r_) for v, r_ in zip(G_iid, (quiet(vol.sign_bias_test, v, show=False) for v in G_iid))
              if 0.012 < r_["ljung_box_z2_p"] < 0.045), None)
check("sign_bias_test, the guard's level is alpha: a series whose Ljung-Box on z² has p between 0.012 and 0.045 has "
      "the warning at 5% and not at 1%",
      mid_g is not None and bool(mid_g[1]["warnings"])
      and quiet(vol.sign_bias_test, mid_g[0], show=False, alpha=0.01)["warnings"] == [])
fits_n = [quiet(vol.garch_fit, v, "garch", show=False) for v in garch_paths(300, 1000, np.random.default_rng(21230))]
sv_ = float(np.mean([f_["sign_bias"]["verdict"].startswith("asymmetry") for f_ in fits_n]))
sw_ = float(np.mean([bool(f_["sign_bias"]["warnings"]) for f_ in fits_n]))
check("sign_bias_test on the residuals of a fitted symmetric GARCH (300 samples of 1000; bands fixed before running): "
      "verdict 'asymmetry' in at most 8% and the warning in at most 10%",
      sv_ <= 0.08 and sw_ <= 0.10, (sv_, sw_))
# ---------------------------------------------------------------- garch_fit's asymmetry LR (v2.12.2)
def garch_series(n, rng, innov, w=0.05, al=0.10, be=0.85):
    e = innov(n + 300, rng)
    x = np.empty(n + 300)
    s2 = w / (1 - al - be)
    for t in range(n + 300):
        x[t] = np.sqrt(s2) * e[t]
        s2 = w + al * x[t] ** 2 + be * s2
    return x[300:]


rng_n = np.random.default_rng(21231)
fits_norm = [quiet(vol.garch_fit, garch_series(2000, rng_n, lambda m, g: g.standard_normal(m)), "garch", show=False)
             for _ in range(60)]
n_avail = sum(np.isfinite(f_["asymmetry_lr"]["p"]) for f_ in fits_norm)
n_rej = sum(f_["asymmetry_lr"]["p"] < 0.05 for f_ in fits_norm)
check("garch_fit, asymmetry LR on 60 symmetric GARCH samples with NORMAL innovations fitted with t errors: available "
      "in all of them (v2.12.1: the GJR stopped below the GARCH's likelihood in 7% to 17%), LR >= 0, and rejected in "
      "at most 8 of 60",
      n_avail == 60 and all(f_["asymmetry_lr"]["lr"] >= 0 for f_ in fits_norm) and n_rej <= 8
      and not any("not available" in w for f_ in fits_norm for w in f_["warnings"]), (n_avail, n_rej))
x_n0 = garch_series(2000, np.random.default_rng(21232), lambda m, g: g.standard_normal(m))
f_n0 = quiet(vol.garch_fit, x_n0, "garch", show=False)
ll0 = arch_model(x_n0, mean="Constant", dist="t", vol="GARCH", p=1, o=0, q=1).fit(disp="off", show_warning=False)
st_ = np.r_[ll0.params.to_numpy()[:3], 0.0, ll0.params.to_numpy()[3:]]
am1 = arch_model(x_n0, mean="Constant", dist="t", vol="GARCH", p=1, o=1, q=1)
ll1 = max(float(am1.fit(disp="off", show_warning=False).loglikelihood),
          float(am1.fit(disp="off", show_warning=False, starting_values=st_).loglikelihood))
check("garch_fit, asymmetry LR = 2 x (the higher of the GJR's two likelihoods, arch's start and the GARCH estimates "
      "with gamma = 0, minus the GARCH's), computed with arch here (1e-6)",
      abs(f_n0["asymmetry_lr"]["lr"] - max(0.0, 2 * (ll1 - float(ll0.loglikelihood)))) < 1e-6, f_n0["asymmetry_lr"])
skew_in = lambda m, g: -(g.gamma(4.0, 1.0, m) - 4.0) / 2.0                                       # noqa: E731  skewness -1
x_sk = garch_series(3000, np.random.default_rng(21233), skew_in)
f_skt, f_sks, f_skj = (quiet(vol.garch_fit, x_sk, v_, dist=d_, show=False)
                       for v_, d_ in (("garch", "t"), ("garch", "skewt"), ("gjr", "normal")))
z_ = f_skt["std_resid"].to_numpy()
t3 = float(np.mean(z_ ** 3) / (np.std(z_ ** 3, ddof=1) / np.sqrt(len(z_))))
is_skew_w = lambda f_: any("standardized residuals are skewed" in w for w in f_["warnings"])    # noqa: E731
check("garch_fit, skewed innovations (skewness -1, n = 3000) with symmetric errors: 'std_resid_skew' is the "
      "self-normalized t of z³ computed here and its two-sided normal p, and a warning names dist='skewt' (for "
      "'garch' with t and for 'gjr' with normal errors); with dist='skewt' there is no such warning",
      abs(f_skt["std_resid_skew"]["t"] / t3 - 1) < 1e-10 and t3 < -4
      and abs(f_skt["std_resid_skew"]["p"] / (2 * stats.norm.sf(abs(t3))) - 1) < 1e-8
      and is_skew_w(f_skt) and is_skew_w(f_skj) and not is_skew_w(f_sks)
      and all("dist='skewt'" in w and "asymmetry LR" in w for w in f_skt["warnings"] if "are skewed" in w),
      (f_skt["std_resid_skew"], t3))
n_sw = sum(is_skew_w(f_) for f_ in fits_n)
check("garch_fit, the skewness warning on 300 symmetric GARCH-t(6) samples of 1000 (band fixed before running): in "
      "at most 6% of them, and at alpha = 0.01 not in a sample whose p is between 0.01 and 0.05",
      n_sw <= 18 and (lambda v: v is None or not is_skew_w(quiet(vol.garch_fit, v, "garch", alpha=0.01, show=False)))(
          next((r_ for r_, f_ in zip(garch_paths(300, 1000, np.random.default_rng(21230)), fits_n)
                if 0.012 < f_["std_resid_skew"]["p"] < 0.045), None)), n_sw)
f_a01 = quiet(vol.garch_fit, P_null[0], "garch", alpha=0.01, lags=7, show=False)
check("garch_fit passes its alpha and lags to the sign-bias test",
      f_a01["sign_bias"]["alpha"] == 0.01 and fits_n[0]["sign_bias"]["alpha"] == 0.05
      and abs(f_a01["sign_bias"]["ljung_box_z2_p"] - f_a01["ljung_box_z2"]["p"]) < 1e-12)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
