"""v2.12.8: the rules that the output did not carry (R1 to R3 of the D/C triage) and the docstrings of its step 0
(items 13, 36, 40, 41, 42 and 44), plus the EGARCH warning that names the coefficients.

- R1: emm prints its quasi-t, and indirect_inference its distance t, with what they say (which score or statistic the
  model fails to reproduce, not why; not adjusted for looking at m of them); with m - k = 1 a line says every |t|
  equals sqrt(J). The property is checked here on the fits themselves.
- R2, R3: docstrings of gmm (simulated moments), emm, indirect_inference and reporting.cross_check (same simulator and
  shocks are not independent routes).
- 13: basel_traffic_light returns "n/a" off the 99% VaR, and the Basel table at 99% and 250 days.
- 36: delta_method(df=) gives t(df) intervals, checked against statsmodels' t_test (an independent route); without df
  the normal ones, checked against t_test(use_t=False).
- 40, 41: var_analysis prints the reading of the Granger matrix.
- 42: lr_test's boundary findings name the case with a parameter unidentified under the null; p is unchanged.
- 44: docstrings of ts_identify and arfima on the stationary initial condition.

Run from the repository root:  python3 tests/test_v2128.py
"""
import contextlib
import io
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal, stats  # noqa: E402

import estimation as es  # noqa: E402
import multivariate as mv  # noqa: E402
import reporting  # noqa: E402
import risk  # noqa: E402
import ts_univariate as tu  # noqa: E402
import volatility as vo  # noqa: E402

warnings.simplefilter("ignore")
results = []
LOG2PI = np.log(2 * np.pi)


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def run(f, *a, **kw):
    """Call f with show=True and return (result, printed text)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a, **kw)
    return out, buf.getvalue()


# ------------------------------------------------------------------------------------- simulators and auxiliaries
def sim_ar1(r, eps):
    rho, sig = r
    y0 = sig * eps[0] / np.sqrt(1 - rho ** 2)
    yy, _ = signal.lfilter([sig], [1.0, -rho], eps[1:], zi=np.array([rho * y0]))
    return np.concatenate([[y0], yy])


def ll_arp(p):
    def ll(th, y):
        u = y[p:] - sum(th[j] * y[p - 1 - j:len(y) - 1 - j] for j in range(p))
        return -0.5 * LOG2PI - np.log(th[p]) - 0.5 * u ** 2 / th[p] ** 2
    return ll


def lags(y, p):
    return np.column_stack([y[p - 1 - j:len(y) - 1 - j] for j in range(p)])


def ols_arp(y, p):
    X = lags(y, p)
    b = np.linalg.lstsq(X, y[p:], rcond=None)[0]
    return np.append(b, np.sqrt(np.mean((y[p:] - X @ b) ** 2)))


def arp_infl(p):
    def infl(y):
        X = lags(y, p)
        b = np.linalg.lstsq(X, y[p:], rcond=None)[0]
        u = y[p:] - X @ b
        s = np.sqrt(np.mean(u ** 2))
        return np.column_stack([(X * u[:, None]) @ np.linalg.inv(X.T @ X / len(u)), (u ** 2 - s ** 2) / (2 * s)])
    return infl


def sim_ma1(r, e):
    return r[1] * (e[1:] + r[0] * e[:-1])


B_AR = [(-0.99, 0.99), (1e-6, None)]
rng = np.random.default_rng(2128)
n = 500
y_ar = sim_ar1([0.5, 1.0], rng.standard_normal(n))
eps_ar = rng.standard_normal(20 * n)
y_ma = sim_ma1([0.4, 0.8], rng.standard_normal(n + 1))   # an MA(1) with psi 0.4 and sigma 0.8
sh_ma = [rng.standard_normal(n + 1) for _ in range(10)]

# =================================================================================================== R1: emm
QT_OLD = "|t| > 2: a feature the structural model misses"
for p_aux in (2, 3):
    f, txt = run(es.emm, sim_ar1, eps_ar, y_ar, ll_arp(p_aux), [0.5, 1.0], theta=ols_arp(y_ar, p_aux), bounds=B_AR,
                 names=["rho", "sigma"], show=True)
    dfj = f["j_df"]
    qt = f["quasi_t"].to_numpy()
    line = next((ln for ln in txt.splitlines() if ln.startswith("Quasi-t of each auxiliary score")), "")
    check(f"emm, AR({p_aux}) auxiliary (m - k = {dfj}): the quasi-t header says what it reads and that it is not "
          f"adjusted for the {f['m']} scores; the old reading is gone",
          "which score the structural model fails to reproduce, not why" in line
          and f"|t| > 2 is not adjusted for looking at {f['m']} of them" in line and QT_OLD not in txt, line)
    m1 = [ln for ln in txt.splitlines() if "m - k = 1: every |quasi-t| equals sqrt(J)" in ln]
    if dfj == 1:
        check("emm, m - k = 1: |quasi-t| equals sqrt(J) for every score (relative 1e-3; the property behind the line)",
              f["converged"] and np.max(np.abs(np.abs(qt) - np.sqrt(f["j"]))) <= 1e-3 * np.sqrt(f["j"]),
              (qt, np.sqrt(f["j"])))
        check("emm, m - k = 1: one line prints sqrt(J) with the value of the fit, and says they do not say which score "
              "fails", len(m1) == 1 and f"sqrt(J) = {np.sqrt(f['j']):.2f}" in m1[0]
              and "they do not say which score fails" in m1[0], m1)
    else:
        check(f"emm, m - k = {dfj}: no sqrt(J) line (the quasi-t differ)",
              not m1 and np.ptp(np.abs(qt)) > 1e-2, (m1, qt))

# ======================================================================================= R1: indirect_inference
for p_st in (2, 3):
    g, txt = run(es.indirect_inference, sim_ma1, sh_ma, y_ma, lambda y, p=p_st: ols_arp(y, p), [0.3, 0.8],
                 influence=arp_infl(p_st)(y_ma), names=["psi", "sigma"], bounds=[(-0.99, 0.99), (1e-6, None)], show=True)
    dfj, dt = g["j_df"], g["distance_t"].to_numpy()
    tl = [ln for ln in txt.splitlines() if ln.startswith("t = (data - simulated) / its SE")]
    check(f"indirect_inference, AR({p_st}) statistics (m - k = {dfj}): a line says what the t column reads and that "
          f"it is not adjusted for the {g['m']} statistics",
          len(tl) == 1 and "which statistic the structural model fails to reproduce, not why" in tl[0]
          and f"not adjusted for looking at {g['m']} of them" in tl[0], tl)
    s1 = [ln for ln in txt.splitlines() if "m - k = 1: every |t| equals sqrt(J)" in ln]
    if dfj == 1:
        check("indirect_inference, m - k = 1: |distance_t| equals sqrt(J) (relative 1e-3), and the line prints it",
              g["converged"] and np.max(np.abs(np.abs(dt) - np.sqrt(g["j"]))) <= 1e-3 * np.sqrt(g["j"])
              and len(s1) == 1 and f"sqrt(J) = {np.sqrt(g['j']):.2f}" in s1[0], (dt, np.sqrt(g["j"]), s1))
    else:
        check(f"indirect_inference, m - k = {dfj}: no sqrt(J) line", not s1, s1)
# without a covariance of the statistics there is no J and no t to read: no line
g0, txt0 = run(es.indirect_inference, sim_ma1, sh_ma, y_ma, lambda y: ols_arp(y, 3), [0.3, 0.8], names=["psi", "sigma"],
               bounds=[(-0.99, 0.99), (1e-6, None)], show=True)
check("indirect_inference without a covariance (j_p None): no reading line for a t column of NaN",
      g0["j_p"] is None and "t = (data - simulated) / its SE" not in txt0, g0["j_p"])

# ================================================================================================= R2, R3: docs
dg = " ".join(es.gmm.__doc__.split())
check("gmm docstring: never pass simulated moments; SEs about sqrt(1 + N/n) too small, 4.6 with N = 20n (= sqrt(21) "
      "rounded); use emm or indirect_inference",
      "Never pass moments computed on simulated rows" in dg and "sqrt(1 + N/n)" in dg
      and f"({np.sqrt(21):.1f} with N = 20n)" in dg and "Use emm or indirect_inference" in dg)
for nm, fn in (("emm", es.emm), ("indirect_inference", es.indirect_inference)):
    d = " ".join(fn.__doc__.split())
    check(f"{nm} docstring: emm and indirect_inference on the same simulator and shocks are not independent routes; "
          "the reading of the t says not why and not adjusted",
          "on the same simulator and the same shocks are not independent routes" in d
          and "not why" in d and "not adjusted for looking at m" in d and "10.7%" in d and "4.5%" in d)
dc = " ".join(reporting.cross_check.__doc__.split())
check("cross_check docstring names emm and indirect_inference on the same simulator and shocks as not independent",
      "Not independent routes (v2.12.8)" in dc and "estimation.emm and estimation.indirect_inference run on the same "
      "simulator and the same shocks" in dc)

# ============================================================================================ 13: Basel zones
z = [risk.basel_traffic_light(k) for k in range(16)]
check("basel_traffic_light at 99% and 250 days: the Basel Committee (1996) table, 0-4 green, 5-9 yellow, 10+ red",
      z == ["green"] * 5 + ["yellow"] * 5 + ["red"] * 6, z)
check("basel_traffic_light off the 99% VaR: 'n/a' for alpha 0.025 and 0.05 (as backtest_var), whatever the count",
      {risk.basel_traffic_light(k, 250, a) for k in (0, 11, 17, 40) for a in (0.025, 0.05)} == {"n/a"})
first = lambda zone, nn: next(k for k in range(60) if risk.basel_traffic_light(k, nn) == zone)  # noqa: E731
db = " ".join(risk.basel_traffic_light.__doc__.split())
check("basel_traffic_light docstring: its numbers for n = 500 are the function's own cut-offs; FRTB 12 and 30",
      f"n = 500: yellow from {first('yellow', 500)}, red from {first('red', 500)}" in db
      and "above 12 exceptions at 99% or 30 at 97.5%" in db and '"n/a"' in db, db)
r_ = pd.Series(np.random.default_rng(1).standard_normal(300))
tb = risk.backtest_var(r_, {"m": pd.Series(-stats.norm.ppf(0.975), index=r_.index)}, alpha=0.025, show=False)
check("backtest_var at 97.5% still says 'n/a' for the traffic light", tb.loc["m", "traffic_light_last_250"] == "n/a")

# ======================================================================================= 36: delta_method(df=)
import statsmodels.api as sm  # noqa: E402

gr_ = np.random.default_rng(36)
X = sm.add_constant(gr_.standard_normal((40, 2)))
yy = X @ np.array([1.0, 0.5, -0.2]) + gr_.standard_normal(40)
ols = sm.OLS(yy, X).fit()
tt = ols.t_test("x1 + x2 = 0")
ci_t = np.asarray(tt.conf_int()).ravel()
d_t = es.delta_method(lambda t: t[1] + t[2], ols.params, ols.cov_params(), df=ols.df_resid)
check("delta_method(df=df_resid) on a linear function: estimate, SE, t, p and the t interval equal statsmodels' t_test "
      "(1e-9 relative)",
      list(d_t.columns) == ["estimate", "se", "t", "p", "ci_low", "ci_high"]
      and np.allclose([d_t.iloc[0]["estimate"], d_t.iloc[0]["se"], d_t.iloc[0]["t"], d_t.iloc[0]["p"]],
                      [float(np.ravel(tt.effect)[0]), float(np.ravel(tt.sd)[0]), float(np.ravel(tt.tvalue)[0]),
                       float(tt.pvalue)], rtol=1e-9, atol=0)
      and np.allclose(d_t.iloc[0][["ci_low", "ci_high"]].to_numpy(float), ci_t, rtol=1e-9, atol=0),
      (d_t, tt))
tz = ols.t_test("x1 + x2 = 0", use_t=False)
d_z = es.delta_method(lambda t: t[1] + t[2], ols.params, ols.cov_params())
check("delta_method without df: column z and the normal interval and p of t_test(use_t=False) (1e-9 relative)",
      list(d_z.columns) == ["estimate", "se", "z", "p", "ci_low", "ci_high"]
      and np.allclose(d_z.iloc[0][["ci_low", "ci_high"]].to_numpy(float), np.asarray(tz.conf_int()).ravel(),
                      rtol=1e-9, atol=0) and np.isclose(d_z.iloc[0]["p"], float(tz.pvalue), rtol=1e-9, atol=0))
w_t4 = es.delta_method(lambda t: t[1], ols.params, ols.cov_params(), df=4)
w_z = es.delta_method(lambda t: t[1], ols.params, ols.cov_params())
half = lambda d_: float(d_["ci_high"].iloc[0] - d_["ci_low"].iloc[0]) / 2  # noqa: E731
check("delta_method(df=4): half-width = t(4) quantile x SE (2.776 x SE), wider than the normal 1.960 x SE",
      np.isclose(half(w_t4), 2.7764451051977934 * w_t4["se"].iloc[0], rtol=1e-12, atol=0)
      and np.isclose(half(w_z), 1.959963984540054 * w_z["se"].iloc[0], rtol=1e-12, atol=0),
      (half(w_t4), half(w_z)))
bad = []
for v in (0, -1, np.nan, np.inf):
    try:
        es.delta_method(lambda t: t[1], ols.params, ols.cov_params(), df=v)
        bad.append(v)
    except ValueError as e:
        if "df must be None or a positive number" not in str(e):
            bad.append((v, str(e)))
check("delta_method refuses df = 0, -1, NaN and inf with the skill's message", not bad, bad)
dd = " ".join(es.delta_method.__doc__.split())
check("delta_method docstring: Returns block with both column sets, and df = G - 1 with few clusters",
      dd.startswith("SE and CI of g(theta)") and '["estimate", "se", "t", "p", "ci_low", "ci_high"]' in dd
      and "df = G - 1" in dd)

# ========================================================================================= 40, 41: var_analysis
gv = np.random.default_rng(40)
dv = pd.DataFrame(gv.standard_normal((200, 2)), columns=["a", "b"])
rv, tv = run(mv.var_analysis, dv, maxlags=2, show=True)
check("var_analysis prints, under the Granger matrix, that a small p is prediction in this set of variables and that "
      "an omitted driver, measurement error or filtered or revised data can create or hide it",
      "helps predict the row in this set of variables, not that it drives it" in tv
      and "an omitted driver, measurement error, or filtered, adjusted or revised data can create or hide it" in tv
      and tv.index("Granger p-values") < tv.index("helps predict the row"))
dvd = " ".join(mv.var_analysis.__doc__.split())
check("var_analysis docstring: subset VAR (infinite order, not the shocks), measurement and filtered or revised data",
      "a VAR of infinite order" in dvd and "x helps predict y in this set of variables" in dvd
      and "revised series" in dvd and "evidence about measurement" in dvd)

# ================================================================================================ 42: lr_test
U = {"loglik": -100.0, "n": 500, "k": 4, "converged": True}
Rr = {"loglik": -101.6, "n": 500, "k": 2, "converged": True}
lr = 3.2
o1, t1 = run(es.lr_test, U, Rr, df=1, boundary=True, show=True)
w1 = o1["warnings"][0]
check("lr_test boundary, df = 1: p is still the 50:50 mixture (half the chi2(1) p)",
      np.isclose(o1["p"], 0.5 * stats.chi2.sf(lr, 1), rtol=1e-12, atol=0))
check("lr_test boundary, df = 1: the notice says the mixture needs every other parameter identified under the null, "
      "names GARCH(1,1) against constant variance with the measured 20.6% to 22.0%, and the action bootstraps",
      w1["level"] == "notice" and "only when every other parameter is identified under the null" in w1["message"]
      and "GARCH(1,1) against constant variance" in w1["message"] and "20.6% to 22.0%" in w1["message"]
      and "bootstrap the LR from the restricted fit" in w1["action"]
      and "GARCH(1,1) against constant variance" in t1, w1)
o2, t2 = run(es.lr_test, U, Rr, df=2, boundary=True, show=True)
w2 = o2["warnings"][0]
check("lr_test boundary, df = 2: p is still chi2(2); the warning calls it approximate, conservative only when every "
      "parameter is identified, a supremum otherwise",
      np.isclose(o2["p"], stats.chi2.sf(lr, 2), rtol=1e-12, atol=0) and w2["level"] == "warning"
      and "is approximate" in w2["message"] and "a supremum" in w2["message"]
      and "an upper bound only in the identified case" in w2["action"] and "a supremum" in t2, w2)
dl = " ".join(es.lr_test.__doc__.split())
check("lr_test docstring: the measured sizes (mixture 22.0% and 20.6%, chi2(1) 12.3% and 11.5%, chi2(2) 4.5% and "
      "4.1%, ARCH(1) 4.7% and 4.0%) and the supremum",
      all(s in dl for s in ("22.0% (n 500) and 20.6% (n 2000)", "chi2(1) 12.3% and 11.5%", "chi2(2) 4.5% and 4.1%",
                            "4.7% and 4.0%", "Andrews and Ploberger 1994")))

# ============================================================================================ 44: initial condition
di = " ".join(tu.ts_identify.__doc__.split())
da = " ".join(tu.arfima.__doc__.split())
check("ts_identify docstring: the stationary initial condition with the numbers of ARIMA with a constant (0.88 vs 0.49)",
      "Initial condition (v2.12.8)" in di and "averaged 0.88" in di and "AutoReg with a constant 0.49" in di)
check("arfima docstring: dropping the first 10% moves the first value, not the assumption",
      "Initial condition (v2.12.8)" in da and "moves that first value, not the assumption" in da)

# ==================================================================================== E: EGARCH names the coefficients
ge = np.random.default_rng(7)
re_ = pd.Series(stats.t.rvs(6, size=300, random_state=ge) * 1.2)
fe = vo.garch_fit(re_, vol="egarch", show=False)
we = [w for w in fe["warnings"] if "EGARCH with 300 returns" in w]
check("garch_fit EGARCH with n = 300: the warning says not to report the fit nor any of its coefficients (gamma)",
      len(we) == 1 and "Do not report this fit nor any of its coefficients (the asymmetry gamma included)" in we[0],
      fe["warnings"])

# ======================================================================================= version and CHANGELOG
mk = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
ver = [p_["version"] for p_ in mk["plugins"]]
chg = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
check("version 2.12.8 in SKILL_VERSION, the marketplace and the top of the CHANGELOG",
      reporting.SKILL_VERSION == "2.12.8" and ver == ["2.12.8"]
      and re.search(r"^## v(\S+)", chg, re.M).group(1) == "2.12.8", (reporting.SKILL_VERSION, ver))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
