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
HEAD_EMM = ("which score the structural model fails to reproduce, not why: the parameters adjust to every score, so a "
            "missing feature can show in another one")


def size_lines(txt):
    return [ln for ln in txt.splitlines() if ln.startswith("  m - k = 1")]


for p_aux in (2, 3):
    f, txt = run(es.emm, sim_ar1, eps_ar, y_ar, ll_arp(p_aux), [0.5, 1.0], theta=ols_arp(y_ar, p_aux), bounds=B_AR,
                 names=["rho", "sigma"], show=True)
    dfj = f["j_df"]
    qt = f["quasi_t"].to_numpy()
    line = next((ln for ln in txt.splitlines() if ln.startswith("Quasi-t of each auxiliary score")), "")
    check(f"emm, AR({p_aux}) auxiliary (m - k = {dfj}): the quasi-t header says what it reads, that a missing feature "
          f"can show in another score, and that it is not adjusted for the {f['m']} scores; the old reading is gone",
          HEAD_EMM in line and f"|t| > 2 is not adjusted for looking at {f['m']} of them" in line and QT_OLD not in txt,
          line)
    m1 = size_lines(txt)
    if dfj == 1:
        check("emm, m - k = 1, interior optimum: |quasi-t| equals sqrt(J) for every score (relative 1e-3)",
              f["converged"] and np.max(np.abs(np.abs(qt) - np.sqrt(f["j"]))) <= 1e-3 * np.sqrt(f["j"]),
              (qt, np.sqrt(f["j"])))
        check("emm, m - k = 1, interior optimum: one line gives the common size of the t and says they do not say which "
              "score fails", len(m1) == 1 and f"every |t| is {np.mean(np.abs(qt)):.2f} (one size: sqrt(J) at an interior "
              "optimum with the efficient weight, times sqrt(cov_shocks_factor) with cov_shocks=)" in m1[0]
              and "they do not say which score fails" in m1[0], m1)
    else:
        check(f"emm, m - k = {dfj}: no m - k = 1 line (the quasi-t differ)", not m1 and np.ptp(np.abs(qt)) > 1e-2, (m1, qt))

# review r1, S2-1: with a bound active the t differ; with a parameter the simulator ignores they are NaN
fb, txtb = run(es.emm, sim_ar1, eps_ar, y_ar, ll_arp(2), [0.2, 1.0], theta=ols_arp(y_ar, 2),
               bounds=[(-0.99, 0.3), (1e-6, None)], show=True)
qb = np.abs(fb["quasi_t"].to_numpy())
mb = size_lines(txtb)
check("emm, m - k = 1 with a bound active (rho <= 0.3, true 0.5): the t differ, and the line says they differ and to "
      "read them with J (it said 'every |quasi-t| equals sqrt(J)')",
      fb["j_df"] == 1 and np.ptp(qb) > 0.1 * qb.max() and len(mb) == 1 and "but the |t| differ" in mb[0]
      and "read them with J, not one by one" in mb[0] and "one size" not in txtb
      and "(a bound, no convergence, or a weight estimated at another point, as with cov_shocks=)" in mb[0], (qb, mb))
fn_, txtn = run(es.emm, lambda r, e: sim_ar1([r[0], 1.0], e), eps_ar, y_ar, ll_arp(2), [0.5, 1.0],
                theta=ols_arp(y_ar, 2), bounds=B_AR, show=True)
check("emm with a parameter the simulator ignores (not identified, quasi-t NaN): no m - k = 1 line",
      not np.all(np.isfinite(fn_["quasi_t"].to_numpy())) and not size_lines(txtn), size_lines(txtn))

# ======================================================================================= R1: indirect_inference
B_MA = [(-0.99, 0.99), (1e-6, None)]
for p_st in (2, 3):
    g, txt = run(es.indirect_inference, sim_ma1, sh_ma, y_ma, lambda y, p=p_st: ols_arp(y, p), [0.3, 0.8],
                 influence=arp_infl(p_st)(y_ma), names=["psi", "sigma"], bounds=B_MA, show=True)
    dfj, dt = g["j_df"], g["distance_t"].to_numpy()
    lines = txt.splitlines()
    tl = [i for i, ln in enumerate(lines) if ln.startswith("t = (data - simulated) / its SE")]
    jl = [i for i, ln in enumerate(lines) if ln.startswith("J = ")]
    check(f"indirect_inference, AR({p_st}) statistics (m - k = {dfj}): after the J line, a line says what the t column "
          f"reads, that a missing feature can show in another statistic, and that it is not adjusted for the {g['m']}",
          len(tl) == 1 and len(jl) == 1 and tl[0] > jl[0]
          and "which statistic the structural model fails to reproduce, not why: the parameters adjust to every "
              "statistic" in lines[tl[0]] and f"not adjusted for looking at {g['m']} of them" in lines[tl[0]], tl)
    s1 = size_lines(txt)
    if dfj == 1:
        check("indirect_inference, m - k = 1, influence=: |distance_t| equals sqrt(J) (relative 1e-3), and the line "
              "gives the common size of the t",
              g["converged"] and np.max(np.abs(np.abs(dt) - np.sqrt(g["j"]))) <= 1e-3 * np.sqrt(g["j"])
              and len(s1) == 1 and f"every |t| is {np.mean(np.abs(dt)):.2f} (one size" in s1[0]
              and "they do not say which statistic fails" in s1[0], (dt, np.sqrt(g["j"]), s1))
    else:
        check(f"indirect_inference, m - k = {dfj}: no m - k = 1 line", not s1, s1)
# without a covariance of the statistics there is no J and no t to read: no line
g0, txt0 = run(es.indirect_inference, sim_ma1, sh_ma, y_ma, lambda y: ols_arp(y, 3), [0.3, 0.8], names=["psi", "sigma"],
               bounds=B_MA, show=True)
check("indirect_inference without a covariance (j_p None): no reading line for a t column of NaN",
      g0["j_p"] is None and "t = (data - simulated) / its SE" not in txt0, g0["j_p"])
# review r1, S3-3: exactly identified with the efficient weight (J = 0, j_p None): no reading line
ge_, txte = run(es.indirect_inference, sim_ma1, sh_ma, y_ma, lambda y: ols_arp(y, 1), [0.3, 0.8],
                influence=arp_infl(1)(y_ma), names=["psi", "sigma"], bounds=B_MA, show=True)
check("indirect_inference exactly identified (m = k, efficient weight): j_p None and no reading line",
      ge_["j_df"] == 0 and ge_["j_p"] is None and "t = (data - simulated) / its SE" not in txte
      and not size_lines(txte), (ge_["j_df"], ge_["j_p"]))
# review r1, S2-1: with cov_shocks= the t are about sqrt(J times the factor); the line gives the t's own size
cs_ = [rng.standard_normal(n + 1) for _ in range(25)]
gc, txtc = run(es.indirect_inference, sim_ma1, sh_ma, y_ma, lambda y: ols_arp(y, 2), [0.3, 0.8], cov_shocks=cs_,
               names=["psi", "sigma"], bounds=B_MA, show=True)
dc_ = np.abs(gc["distance_t"].to_numpy())
sc_ = size_lines(txtc)
fcs = gc["used"]["cov_shocks_factor"]
check("indirect_inference with cov_shocks= (B = 25): the t are about sqrt(J * factor), not sqrt(J), and the line "
      "prints the t's own size (or says they differ), never sqrt(J)",
      fcs > 1.1 and np.median(np.abs(dc_ - np.sqrt(gc["j"] * fcs))) < np.median(np.abs(dc_ - np.sqrt(gc["j"])))
      and len(sc_) == 1
      and (f"every |t| is {dc_.mean():.2f} (one size" in sc_[0] or "but the |t| differ" in sc_[0])
      and f"{np.sqrt(gc['j']):.2f} (one size" not in sc_[0], (dc_, np.sqrt(gc["j"]), fcs, sc_))
gb, txtg = run(es.indirect_inference, sim_ma1, sh_ma, y_ma, lambda y: ols_arp(y, 2), [0.1, 0.8],
               influence=arp_infl(2)(y_ma), names=["psi", "sigma"], bounds=[(-0.99, 0.2), (1e-6, None)], show=True)
db_ = np.abs(gb["distance_t"].to_numpy())
check("indirect_inference with a bound active (psi <= 0.2, true 0.4): the t differ and the line says so",
      np.ptp(db_) > 0.1 * db_.max() and len(size_lines(txtg)) == 1 and "but the |t| differ" in size_lines(txtg)[0],
      (db_, size_lines(txtg)))
# the helper itself, on constructed t
L_ = es._one_size_line
try:                                       # an exception here must be a FAIL line, not a crash (lesson 13 of v2.12.7)
    empty_ok = L_(np.array([]), 1, "score") is None
except Exception:  # noqa: BLE001
    empty_ok = False
check("_one_size_line: None unless m - k = 1 and every t is finite (or none is given); one size within 3% of the "
      "largest; else 'differ'",
      L_([1.0, -1.0, 1.0], 2, "score") is None and L_([1.0, np.nan], 1, "score") is None
      and "every |t| is 2.00" in L_([2.0, -2.004, 2.002], 1, "score")
      and "every |t| is 2.02" in L_([2.0, -2.039, 2.03], 1, "score")    # spread 1.9% (review r2, S3-2): one size
      and "but the |t| differ" in L_([2.0, -2.07, 2.01], 1, "score")     # spread 3.4%: above T_ONE_SIZE = 3%
      and es.T_ONE_SIZE == 0.03 and empty_ok
      and "every |t| is 2.01 (" in L_([2.0, -2.0199, 2.0], 1, "score"))  # the mean (2.0066), not the largest (2.02)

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
          and "not why" in d and "not adjusted for looking at m" in d and "10.7%" in d and "4.5%" in d
          and "match subsets of the" in d and "compare the candidates" in d)
d_emm = " ".join(es.emm.__doc__.split())
d_ii = " ".join(es.indirect_inference.__doc__.split())
check("emm docstring (reviews r1 S2-2 and r2 S2-1): a missing feature shows in other scores (19.8% of 398, 79.6%); "
      "subsets of scores point at it (119 of 119); a wrong feature can pass J too (49 of 119, the right one 116)",
      "in 19.8% of 398 samples and in sigma's in 79.6%" in d_emm and "119 of 119 samples" in d_emm
      and "an MA(1) did in 49 of 119, the missing lag in 116" in d_emm and "with the efficient weight" in d_emm)
check("indirect_inference docstring: with cov_shocks= the t are about sqrt(J times cov_shocks_factor)",
      "with cov_shocks= the t are about sqrt(J times cov_shocks_factor)" in d_ii)
dc = " ".join(reporting.cross_check.__doc__.split())
check("cross_check docstring names emm and indirect_inference on the same simulator and shocks as not independent",
      "Not independent routes (v2.12.8)" in dc and "estimation.emm and estimation.indirect_inference run on the same "
      "simulator and the same shocks" in dc and "or two bootstraps with the same draws" in dc
      and "share simulation draws (the same shocks or the same bootstrap draws)" in dc)
ir = " ".join((ROOT / "econometrics" / "references" / "interpretation-rules.md").read_text(encoding="utf-8").split())
check("interpretation-rules.md, rule 'A quasi-t points at a score' (review r1, S2-2): a missing feature can show in "
      "another score, with the measured 19.8% and 79.6%; name the score, not the feature",
      "A quasi-t points at a score" in ir and "a missing feature can show in another one" in ir
      and "19.8% of samples and in sigma's in 79.6%" in ir and "Name the score that is not reproduced" in ir
      and "Name the feature, not a diagnosis" not in ir and "(at an interior optimum with the efficient weight;" in ir
      and "√J times √`cov_shocks_factor`" in ir and "match subsets of the scores" in ir
      and "an MA(1) did in 49 of 119, the missing lag in 116" in ir and "do not stop at the first that passes" in ir)

# ============================================================================================ 13: Basel zones
z = [risk.basel_traffic_light(k) for k in range(16)]
check("basel_traffic_light at 99% and 250 days: the Basel Committee (1996) table, 0-4 green, 5-9 yellow, 10+ red",
      z == ["green"] * 5 + ["yellow"] * 5 + ["red"] * 6, z)
check("basel_traffic_light off the 99% VaR: 'n/a' for alpha 0.025 and 0.05 (as backtest_var), whatever the count",
      {risk.basel_traffic_light(k, 250, a) for k in (0, 11, 17, 40) for a in (0.025, 0.05)} == {"n/a"})
check("basel_traffic_light near 0.01 (review r1, S3-3): 1 - 0.99 gives the zones; 0.0101 gives 'n/a'",
      [risk.basel_traffic_light(k, 250, 1 - 0.99) for k in (4, 5, 10)] == ["green", "yellow", "red"]
      and risk.basel_traffic_light(5, 250, 0.0101) == "n/a")
bad_a = []
for a_ in (0.99, 0.95, 0.5, 0.0, -0.01, 1.0, np.nan):
    try:
        risk.basel_traffic_light(5, 250, a_)
        bad_a.append(a_)
    except ValueError as e:
        conf_ = "is the confidence level, not alpha" in str(e)
        if "must be the violation probability, in (0, 0.5)" not in str(e) or conf_ != (0.5 <= a_ < 1):
            bad_a.append((a_, str(e)))
check("basel_traffic_light refuses alpha outside (0, 0.5); it names the confidence level only for alpha in [0.5, 1) "
      "(reviews r1 S3-5 and r2 S3-5)", not bad_a, bad_a)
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
for v in (0, -1, np.nan, np.inf, True, np.bool_(True), "5", b"5", [5], np.array([3.0, 4.0]), 0.5, 1 + 0j,
          np.complex128(4 + 0j)):
    try:
        es.delta_method(lambda t: t[1], ols.params, ols.cov_params(), df=v)
        bad.append(v)
    except ValueError as e:
        if "df must be None or a real number of degrees of freedom of at least 1" not in str(e):
            bad.append((v, str(e)))
    except Exception as e:  # noqa: BLE001
        bad.append((v, "OTHER " + repr(e)))
check("delta_method refuses df = 0, -1, NaN, inf, True, '5', b'5', [5], an array, 0.5 and complex numbers (Python and numpy) with "
      "the skill's message (review r1, S3-1: True was read as t(1), df = 1e-3 gave intervals of +-6e151)", not bad, bad)
from fractions import Fraction  # noqa: E402

ok_kinds = []
for v in (np.int64(4), np.float64(4.0), np.array(4.0), Fraction(4), np.longdouble(4.0), 4):
    try:
        r4 = es.delta_method(lambda t: t[1], ols.params, ols.cov_params(), df=v)
        ok_kinds.append(bool(np.isclose(half(r4), 2.7764451051977934 * r4["se"].iloc[0], rtol=1e-12, atol=0)))
    except Exception as e:  # noqa: BLE001
        ok_kinds.append(repr(e))
check("delta_method takes any real scalar df float() converts, as t(4): numpy int and float, a 0-d array, a Fraction, "
      "np.longdouble, int (review r2, S3-5)", ok_kinds == [True] * 6, ok_kinds)
w75 = es.delta_method(lambda t: t[1], ols.params, ols.cov_params(), df=7.5)
check("delta_method(df=7.5), a non-integer df: half-width = t(7.5) quantile x SE and p = 2 t(7.5) tail (review r1, "
      "S3-3: df was never fractional in the tests)",
      np.isclose(half(w75), stats.t.ppf(0.975, 7.5) * w75["se"].iloc[0], rtol=1e-12, atol=0)
      and np.isclose(w75["p"].iloc[0], 2 * stats.t.sf(abs(w75["t"].iloc[0]), 7.5), rtol=1e-12, atol=0)
      and not np.isclose(stats.t.ppf(0.975, 7.5), stats.t.ppf(0.975, 7), rtol=1e-3))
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
      "names GARCH(1,1) against constant variance with the measured 20% to 23%, and the action bootstraps",
      w1["level"] == "notice" and "only when every other parameter is identified under the null" in w1["message"]
      and "GARCH(1,1) against constant variance" in w1["message"] and "about 20% to 23%" in w1["message"]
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
check("lr_test docstring (review r1, S3-2): the measured sizes over one or five starts and two sets of seeds (mixture "
      "20.2% to 23.4%, chi2(1) 10.6% to 12.3%, chi2(2) 3.8% to 4.6%, ARCH(1) 4.7% and 4.0%) and the supremum",
      all(s_ in dl for s_ in ("mixture p rejected 20.2% to 23.4% at 5%", "chi2(1) 10.6% to 12.3%",
                              "chi2(2) 3.8% to 4.6%", "4.7% and 4.0%", "five starts", "Andrews and Ploberger 1994")))

# ============================================================================================ 44: initial condition
di = " ".join(tu.ts_identify.__doc__.split())
da = " ".join(tu.arfima.__doc__.split())
check("ts_identify docstring: the stationary initial condition with the numbers of ARIMA with a constant (0.88 vs 0.49)",
      "Initial condition (v2.12.8)" in di and "averaged 0.88" in di and "AutoReg with a constant 0.49" in di
      and "a first value of 10 and 50 values after it" in di and di.count("v2.12.8") == 1)
check("arfima docstring: dropping the first 10% moves the first value, not the assumption",
      "Initial condition (v2.12.8)" in da and "moves that first value, not the assumption" in da
      and "when the first value kept is far from the mean" in da)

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
# v2.12.9: "2.12.8 or later" (a test that fixes the latest version breaks in the next one; lessons of v2.6.8 and v2.12.7)
_vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.12.8 or later in SKILL_VERSION and the marketplace (equal); the CHANGELOG has the v2.12.8 entry, and "
      "its top entry is the version in SKILL_VERSION",
      _vt(reporting.SKILL_VERSION) >= (2, 12, 8) and ver == [reporting.SKILL_VERSION] and "\n## v2.12.8 — " in chg
      and re.search(r"^## v(\S+)", chg, re.M).group(1) == reporting.SKILL_VERSION, (reporting.SKILL_VERSION, ver))

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
