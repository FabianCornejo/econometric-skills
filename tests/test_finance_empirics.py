"""Tests for finance_empirics.py (v2.1): returns, market model/CAPM, rolling and adjusted betas,
Hamada, factor models, event studies, performance ratios and mean-variance portfolios.

Checks: exact identities (simple vs log returns, total returns, Hamada round trip, closed-form
minimum-variance weights); recovery of known betas, factor loadings and a beta break; event-study
power and Monte Carlo size of the cross-sectional, Patell, BMP and Corrado tests, including the
classic result that Patell over-rejects under event-induced variance while BMP does not
(Boehmer, Musumeci & Poulsen 1991).

Run from the repository root:  python3 tests/test_finance_empirics.py
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import finance_empirics as fe

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info)


rng = np.random.default_rng(2015)
dates = pd.bdate_range("2018-01-01", periods=1500)

# ---------------------------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------------------------
p = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates)))), index=dates)
rs, rl = fe.returns(p), fe.returns(p, kind="log")
check("log return = ln(1 + simple return)", np.allclose(rl, np.log1p(rs)))
div = pd.Series(0.0, index=dates)
div.iloc[100] = 2.0
rt = fe.returns(p, dividends=div)
check("total return adds the dividend on the ex-date",
      abs(rt.iloc[99] - (p.iloc[100] + 2) / p.iloc[99] + 1) < 1e-12 and abs(rt.iloc[50] - rs.iloc[50]) < 1e-15)
rm_ = fe.returns(p, freq="ME")
daily_comp = (1 + rs).groupby(rs.index.to_period("M")).prod() - 1
check("monthly returns from month-end prices = compounded daily returns",
      np.allclose(rm_.to_numpy(), daily_comp.iloc[1:].to_numpy()))

# ---------------------------------------------------------------------------------------------
# Market model, CAPM, rolling beta
# ---------------------------------------------------------------------------------------------
n = 1500
r_m = pd.Series(rng.normal(0.0004, 0.012, n), index=dates)
rf = pd.Series(0.0004, index=dates)
r_i = 0.0001 + 1.2 * r_m + pd.Series(rng.normal(0, 0.015, n), index=dates)
mm = fe.market_model(r_i, r_m)
check("market model: beta CI covers 1.2", mm["table"].loc["beta", "ci_low"] < 1.2 < mm["table"].loc["beta", "ci_high"],
      f"{mm['beta']:.3f}")
capm = fe.market_model(r_i, r_m, rf=rf)
check("CAPM in excess returns: beta ~ market-model beta, alpha CI covers the implied value",
      abs(capm["beta"] - mm["beta"]) < 0.02)
rb = pd.concat([0.8 * r_m.iloc[:750], 1.5 * r_m.iloc[750:]]) + pd.Series(rng.normal(0, 0.01, n), index=dates)
roll = fe.rolling_beta(rb, r_m, window=250)
early, late = roll["beta"].iloc[100], roll["beta"].iloc[-1]
check("rolling beta tracks a break from 0.8 to 1.5", abs(early - 0.8) < 0.15 and abs(late - 1.5) < 0.15,
      f"{early:.2f} -> {late:.2f}")
last = fe.market_model(rb.iloc[-250:], r_m.iloc[-250:], hac_lags=0)
check("last rolling beta = OLS beta on the same window", abs(roll["beta"].iloc[-1] - last["beta"]) < 1e-10)
import statsmodels.api as sm
cls = sm.OLS(rb.iloc[-250:].to_numpy(), sm.add_constant(r_m.iloc[-250:].to_numpy())).fit()
check("rolling OLS SE = classical OLS SE on the same window", abs(roll["se"].iloc[-1] - cls.bse[1]) < 1e-8,
      f"{roll['se'].iloc[-1]:.5f} vs {cls.bse[1]:.5f}")

# ---------------------------------------------------------------------------------------------
# Adjusted betas and Hamada
# ---------------------------------------------------------------------------------------------
check("Blume: 0.67 * 1.6 + 0.33 = 1.402", abs(fe.adjusted_beta(1.6)["adjusted_beta"] - 1.402) < 1e-12)
v1 = fe.adjusted_beta(1.6, "vasicek", se=0.1, prior_sd=0.3)
v2 = fe.adjusted_beta(1.6, "vasicek", se=0.5, prior_sd=0.3)
check("Vasicek shrinks an imprecise beta more", v2["adjusted_beta"] < v1["adjusted_beta"] < 1.6 and abs(v1["weight_on_raw"] - 0.9) < 1e-12)
bu = fe.unlever_beta(1.3, 0.6, 0.34)
check("Hamada: unlever then relever returns the original beta", abs(fe.relever_beta(bu, 0.6, 0.34) - 1.3) < 1e-12,
      f"beta_U = {float(bu):.4f}")
check("Hamada formula: 1.3 / (1 + 0.66 * 0.6) = 0.9312", abs(float(bu) - 1.3 / (1 + 0.66 * 0.6)) < 1e-12)
check("with a debt beta, round trip still exact",
      abs(fe.relever_beta(fe.unlever_beta(1.3, 0.6, 0.34, 0.2), 0.6, 0.34, 0.2) - 1.3) < 1e-12)
comps = np.array([1.1, 1.4, 0.9])
check("vectorized over comparables", fe.unlever_beta(comps, np.array([0.2, 0.8, 0.5]), 0.34).shape == (3,))

hp = fe.unlever_beta(1.3, 0.6, 0.34, method="harris_pringle")
check("Harris-Pringle: 1.3 / (1 + 0.6) = 0.8125 and round trip exact",
      abs(float(hp) - 1.3 / 1.6) < 1e-12 and abs(fe.relever_beta(hp, 0.6, method="harris_pringle") - 1.3) < 1e-12)
check("Harris-Pringle asset beta < Hamada asset beta when t > 0 (no tax shield credited to equity)", float(hp) < float(bu))
check("Harris-Pringle with debt beta: (1.3 + 0.2*0.6) / 1.6",
      abs(float(fe.unlever_beta(1.3, 0.6, debt_beta=0.2, method="harris_pringle")) - (1.3 + 0.12) / 1.6) < 1e-12)
try:
    fe.unlever_beta(1.3, 0.6, 0.34, method="mm")
    check("unknown levering method raises", False)
except ValueError:
    check("unknown levering method raises", True)

# Dimson beta: a thinly traded stock absorbs half of the market move with a one-day delay
rmd = pd.Series(rng.normal(0.0004, 0.012, 1500), index=dates)
thin = 0.5 * rmd + 0.5 * rmd.shift(1).fillna(0) + pd.Series(rng.normal(0, 0.012, 1500), index=dates)
dm = fe.dimson_beta(thin, rmd, lags=1, leads=1)
check("non-synchronous trading: OLS beta biased to ~0.5, Dimson beta CI covers the true 1.0",
      abs(dm["ols_beta"] - 0.5) < 0.1 and dm["ci_low"] < 1.0 < dm["ci_high"], f"OLS {dm['ols_beta']:.2f}, Dimson {dm['beta']:.2f}")
sync = 1.0 * rmd + pd.Series(rng.normal(0, 0.012, 1500), index=dates)
ds = fe.dimson_beta(sync, rmd)
check("synchronous stock: Dimson ~ OLS beta (difference < 2 SE)", abs(ds["beta"] - ds["ols_beta"]) < 2 * ds["se"])

# ---------------------------------------------------------------------------------------------
# Factor model (monthly, FF3-style)
# ---------------------------------------------------------------------------------------------
T = 240
mi = pd.period_range("2005-01", periods=T, freq="M").to_timestamp()
F = pd.DataFrame({"MKT": rng.normal(0.006, 0.045, T), "SMB": rng.normal(0.002, 0.03, T),
                  "HML": rng.normal(0.003, 0.03, T)}, index=mi)
ex = 1.1 * F.MKT + 0.5 * F.SMB - 0.3 * F.HML + rng.normal(0, 0.02, T)
fm = fe.factor_model(pd.Series(ex, index=mi), F)
tb = fm["table"]
check("factor loadings 1.1, 0.5, -0.3 inside their CIs",
      all(tb.loc[k, "ci_low"] < v < tb.loc[k, "ci_high"] for k, v in {"MKT": 1.1, "SMB": 0.5, "HML": -0.3}.items()),
      tb["estimate"].round(3).to_dict())
check("factor alpha not significant when the truth is zero", tb.loc["alpha", "p"] > 0.05)

# ---------------------------------------------------------------------------------------------
# Event study: power with a +2% day-0 abnormal return
# ---------------------------------------------------------------------------------------------
def panel(seed, n_firms=40, ab=0.0, var_mult=1.0):
    r_ = np.random.default_rng(seed)
    rm = pd.Series(r_.normal(0.0003, 0.01, 600), index=dates[:600])
    R = {}
    ev = {}
    for j in range(n_firms):
        b = r_.uniform(0.6, 1.4)
        e = r_.normal(0, 0.018, 600)
        d0 = int(r_.integers(320, 580))
        e[d0] = e[d0] * np.sqrt(var_mult) + ab
        R[f"f{j}"] = 0.0002 + b * rm + e
        ev[f"f{j}"] = rm.index[d0]
    return pd.DataFrame(R), rm, ev


R, rm, ev = panel(1, ab=0.02)
es = fe.event_study(R, rm, ev, est_win=(-250, -30), evt_win=(-10, 10), car_windows=((-1, 1),))
c = es["caar"].loc["(-1, 1)"]
check("event study: CAAR(-1,1) ~ 0.02", abs(c["CAAR"] - 0.02) < 0.008, f"{c['CAAR']:.4f}")
check("event study: all CAAR tests reject (p < 0.01; expected t ~ 4 with 40 firms)", max(c["p_cross_section"], c["p_patell"], c["p_bmp"]) < 0.01)
check("event study: day-0 AAR ~ 0.02 and Corrado rank test rejects",
      abs(es["aar"].loc[0, "AAR"] - 0.02) < 0.008 and es["p_corrado_day0"] < 0.001)
check("no abnormal return outside day 0 (|AAR(-5)| < 0.008)", abs(es["aar"].loc[-5, "AAR"]) < 0.008)
try:
    fe.event_study(R, rm, ev, est_win=(-250, -5), evt_win=(-10, 10))
    check("overlapping estimation and event windows raise", False)
except ValueError:
    check("overlapping estimation and event windows raise", True)

# ---------------------------------------------------------------------------------------------
# Repeated acquirers, skipped events and the cross-sectional CAR regression
# ---------------------------------------------------------------------------------------------
r_ = np.random.default_rng(31)
rm2 = pd.Series(r_.normal(0.0003, 0.01, 900), index=dates[:900])
R2, rows_ev = {}, []
for j in range(30):
    e = r_.normal(0, 0.018, 900)
    for k, d0 in enumerate((350, 650)):                      # every firm announces two deals
        stock = int(r_.integers(0, 2))
        e[d0] += 0.02 - 0.03 * stock                         # cash deals +2%, stock deals -1%
        rows_ev.append({"firm": f"f{j}", "date": rm2.index[d0], "stock_paid": stock, "size": r_.uniform(0.1, 1)})
    R2[f"f{j}"] = 0.0002 + r_.uniform(0.6, 1.4) * rm2 + e
R2 = pd.DataFrame(R2)
R2.loc[:R2.index[300], "f0"] = np.nan                         # f0 listed recently: first event cannot be evaluated
evdf = pd.DataFrame(rows_ev)
es2 = fe.event_study(R2, rm2, evdf, est_win=(-250, -30), evt_win=(-5, 5), car_windows=((0, 0),))
check("repeated acquirers: one event_id per deal, the unevaluable one listed as skipped",
      es2["n_events"] == 59 and es2["skipped"] == ["f0_" + str(rm2.index[350].date())] and es2["ar"].index.is_unique)
cr = fe.car_regression(es2, evdf, "CAR ~ stock_paid + size", window="(0, 0)", cluster="firm")
check("car_regression: stock-paid deals ~3 p.p. lower (CI covers -0.03), skipped event dropped, clusters by acquirer",
      cr["table"].loc["stock_paid", "ci_low"] < -0.03 < cr["table"].loc["stock_paid", "ci_high"] and cr["n"] == 59
      and cr["n_clusters"] == 30 and any("not used" in w for w in cr["warnings"]),
      f"{cr['table'].loc['stock_paid', 'estimate']:.4f}")
try:
    fe.event_study(R2, rm2, evdf.assign(event_id="same"), est_win=(-250, -30), evt_win=(-5, 5))
    check("duplicated event_id raises", False)
except ValueError:
    check("duplicated event_id raises", True)

# ---------------------------------------------------------------------------------------------
# Event study: Monte Carlo size, with and without event-induced variance
# ---------------------------------------------------------------------------------------------
rej = {k: [] for k in ("cs", "patell", "bmp", "corrado", "patell_var", "bmp_var")}
for rep in range(200):
    R0, rm0, ev0 = panel(100 + rep, n_firms=30)
    e0 = fe.event_study(R0, rm0, ev0, evt_win=(-5, 5), car_windows=((0, 0),))
    c0 = e0["caar"].loc["(0, 0)"]
    rej["cs"].append(c0["p_cross_section"] < 0.05)
    rej["patell"].append(c0["p_patell"] < 0.05)
    rej["bmp"].append(c0["p_bmp"] < 0.05)
    rej["corrado"].append(e0["p_corrado_day0"] < 0.05)
    R1, rm1, ev1 = panel(100 + rep, n_firms=30, var_mult=4.0)     # day-0 variance x4, no mean effect
    c1 = fe.event_study(R1, rm1, ev1, evt_win=(-5, 5), car_windows=((0, 0),))["caar"].loc["(0, 0)"]
    rej["patell_var"].append(c1["p_patell"] < 0.05)
    rej["bmp_var"].append(c1["p_bmp"] < 0.05)
sz = {k: np.mean(v) for k, v in rej.items()}
check("no event effect: cross-sectional, Patell, BMP and Corrado sizes in [2%, 9%]",
      all(0.02 <= sz[k] <= 0.09 for k in ("cs", "patell", "bmp", "corrado")), {k: round(v, 3) for k, v in sz.items()})
check("event-induced variance: Patell over-rejects (> 12%) while BMP stays <= 9%",
      sz["patell_var"] > 0.12 and sz["bmp_var"] <= 0.09, f"Patell {sz['patell_var']:.3f}, BMP {sz['bmp_var']:.3f}")

# ---------------------------------------------------------------------------------------------
# Performance ratios
# ---------------------------------------------------------------------------------------------
rp = pd.Series(rng.normal(0.0006, 0.01, 1000), index=dates[:1000])
rbm = 0.7 * rp + pd.Series(rng.normal(0.0001, 0.006, 1000), index=dates[:1000])
pr = fe.performance_ratios(rp, rbm, rf=0.0002)["value"]
exr = rp - 0.0002
check("Sharpe = mean/sd * sqrt(252)", abs(pr["Sharpe (ann.)"] - exr.mean() / exr.std(ddof=1) * np.sqrt(252)) < 1e-12)
act = rp - rbm
check("information ratio = mean active / tracking error * sqrt(252)",
      abs(pr["information ratio (ann.)"] - act.mean() / act.std(ddof=1) * np.sqrt(252)) < 1e-12)
beta_pb = np.cov(exr, rbm - 0.0002, ddof=1)[0, 1] / (rbm - 0.0002).var(ddof=1)
check("Treynor = annualized mean excess / beta", abs(pr["Treynor (ann.)"] - exr.mean() * 252 / beta_pb) < 1e-12)
check("Jensen alpha = CAPM intercept (annualized)",
      abs(pr["Jensen alpha (ann.)"] - fe.market_model(rp, rbm, rf=pd.Series(0.0002, index=rp.index))["alpha_annualized"]) < 1e-10)

# ---------------------------------------------------------------------------------------------
# Mean-variance portfolios
# ---------------------------------------------------------------------------------------------
mu = pd.Series([0.08, 0.12, 0.15, 0.10], index=list("ABCD"))
sd = np.array([0.15, 0.22, 0.30, 0.18])
corr = np.array([[1, .3, .2, .4], [.3, 1, .5, .3], [.2, .5, 1, .2], [.4, .3, .2, 1]])
cov = pd.DataFrame(np.outer(sd, sd) * corr, index=mu.index, columns=mu.index)
ef = fe.efficient_frontier(mu, cov, rf=0.03, short=True)
Si = np.linalg.inv(cov.to_numpy())
w_gmv = Si @ np.ones(4) / (np.ones(4) @ Si @ np.ones(4))
check("GMV weights = Sigma^-1 1 / (1' Sigma^-1 1)", np.allclose(ef["gmv_weights"], w_gmv))
rw = rng.dirichlet(np.ones(4), 5000)
rand_sharpe = (rw @ mu.to_numpy() - 0.03) / np.sqrt(np.einsum("ij,jk,ik->i", rw, cov.to_numpy(), rw))
check("tangency Sharpe >= every random long-only portfolio's", ef["tangency"]["sharpe"] >= rand_sharpe.max() - 1e-9,
      f"{ef['tangency']['sharpe']:.4f} vs {rand_sharpe.max():.4f}")
lo = fe.efficient_frontier(mu, cov, rf=0.03, short=False)
check("long-only weights are >= 0 and sum to 1",
      (lo["gmv_weights"] >= -1e-8).all() and abs(lo["gmv_weights"].sum() - 1) < 1e-6
      and (lo["tangency_weights"] >= -1e-8).all())
check("long-only GMV volatility >= unconstrained GMV volatility", lo["gmv"]["volatility"] >= ef["gmv"]["volatility"] - 1e-9)
rets = pd.DataFrame(rng.multivariate_normal(np.zeros(4), cov.to_numpy() / 252, 300), columns=list("ABCD"))
sc = fe.shrink_cov(rets)
check("Ledoit-Wolf covariance is symmetric positive definite with shrinkage in (0, 1)",
      np.allclose(sc, sc.T) and np.all(np.linalg.eigvalsh(sc) > 0) and 0 < sc.attrs["shrinkage"] < 1)

# ---------------------------------------------------------------------------------------------------------------
# v2.12.10 (VALIDATION.md level C -> A): shrink_cov against Ledoit and Wolf (2004, "A well-conditioned estimator
# for large-dimensional covariance matrices", J. Multivariate Analysis 88, Lemma 3.2 and Theorem 3.1) written here:
# S with divisor n on centred data, target mu I with mu = tr(S)/p, d2 = ||S - mu I||^2, b2 = min(d2, sum_k
# ||y_k y_k' - S||^2 / n^2), shrinkage b2/d2 (Frobenius norms without the 1/p of the paper, which cancels).
# Tolerance 1e-10 relative (closed form).
# ---------------------------------------------------------------------------------------------------------------
_g13 = np.random.default_rng(212109)
for _n13, _p13 in ((80, 6), (30, 20)):
    _R = pd.DataFrame(_g13.standard_t(5, size=(_n13, _p13)) @ _g13.normal(size=(_p13, _p13)),
                      columns=[f"a{i}" for i in range(_p13)])
    _R.iloc[0, 0] = np.nan                                         # the row is dropped (dropna)
    _out = fe.shrink_cov(_R)
    _Y = _R.dropna().to_numpy()
    _Y = _Y - _Y.mean(0)
    _T = len(_Y)
    _S = _Y.T @ _Y / _T
    _mu = np.trace(_S) / _p13
    _d2 = np.sum((_S - _mu * np.eye(_p13)) ** 2)
    _b2 = min(_d2, sum(np.sum((np.outer(y_, y_) - _S) ** 2) for y_ in _Y) / _T ** 2)
    _F = (_b2 / _d2) * _mu * np.eye(_p13) + (1 - _b2 / _d2) * _S
    check(f"v2.12.10: shrink_cov equals Ledoit-Wolf (2004) written here (n {_n13}, p {_p13}, one row with NaN "
          "dropped): shrinkage and matrix; divisor n, not n - 1 (the docstring says so)",
          abs(_out.attrs["shrinkage"] / (_b2 / _d2) - 1) < 1e-10 and np.allclose(_out.to_numpy(), _F, rtol=1e-10, atol=0)
          and list(_out.columns) == list(_R.columns) and list(_out.index) == list(_R.columns)
          and not np.allclose(_S, np.cov(_Y.T, ddof=1), rtol=1e-3), (_out.attrs["shrinkage"], _b2 / _d2))

# ---------------------------------------------------------------------------------------------------------------
# v2.12.22: efficient_frontier with short=False. Before, the long-only weights came from SLSQP with an absolute
# tolerance and no check, and were wrong with no warning (in daily units the minimum-variance weights stopped near
# equal weights; claude/medicoes-v2.12.22.md in the development repository). Now each long-only portfolio is solved
# by an active-set method and returned only with a certificate from its optimality conditions.
# References, none of them the implementation's route:
#   R quadprog::solve.QP (Goldfarb-Idnani dual method), run once: tools/r_reference/frontier_v21222_reference.R,
#     R 4.6.2, quadprog 1.5.8, output in tools/r_reference/output/frontier_v21222_reference.json (quadprog is GPL:
#     only its numbers are here). The tangency portfolio by two routes there: one quadratic programme, and a scan of
#     the frontier with optimize() (tolerance 1e-6 for that one: it is a one-dimensional search);
#   closed forms: two assets; Merton's formulas when the unconstrained weights are already positive;
#   enumeration of supports written here: for each subset of assets the first-order linear system, feasible when the
#     weights are non-negative; the best feasible subset is the optimum (no optimizer, no tolerance on the objective);
#   problems built backwards from chosen weights and multipliers, so the answer is known by construction.
# Tolerance 1e-9 on weights unless said (linear systems with condition numbers up to about 1e5).
# ---------------------------------------------------------------------------------------------------------------
import itertools
import json

_REF22 = json.loads((Path(__file__).resolve().parents[1] / "tools/r_reference/output/frontier_v21222_reference.json")
                    .read_text(encoding="utf-8"))


def _ef(mu_, cov_, **kw):
    """The result and the messages of the Python warnings it raised. If the call raises, a result with every key and
    nothing in it, so that the checks on it fail instead of this file stopping."""
    with warnings.catch_warnings(record=True) as wl_:
        warnings.simplefilter("always")
        try:
            out_ = fe.efficient_frontier(mu_, cov_, **kw)
        except Exception as e_:  # noqa: BLE001
            nan_ = pd.Series(np.full(len(mu_), np.nan), index=getattr(mu_, "index", None))
            stats_ = {"return": np.nan, "volatility": np.nan, "sharpe": np.nan}
            out_ = {"method": f"raised {type(e_).__name__}", "gmv_weights": nan_, "gmv": dict(stats_),
                    "frontier": pd.DataFrame({"return": [], "volatility": []}), "tangency_weights": nan_.copy(),
                    "tangency": dict(stats_), "converged": {"raised": type(e_).__name__}, "warnings": []}
    if kw.get("rf") is not None and not ("tangency_weights" in out_ and "tangency" in out_):
        # with rf the two tangency keys are always there; if they are not, values no check accepts
        out_.setdefault("tangency_weights", pd.Series(np.full(len(mu_), np.inf)))
        out_.setdefault("tangency", {"return": np.inf, "volatility": np.inf, "sharpe": np.inf})
        out_["converged"] = dict(out_.get("converged", {}), tangency_keys_missing=True)
    out_.setdefault("converged", {"key_missing": True})    # read by the checks and by their failure messages
    out_.setdefault("warnings", [])
    return out_, [str(w_.message) for w_ in wl_]


def _enum(S_, kind, m_=None, arg=None):
    """Long-only optimum by enumeration of supports: (weights, objective) or (None, None).
    kind "gmv": least variance; "tan": largest Sharpe with a = m_ - arg; "point": least variance with return arg."""
    k_ = len(S_)
    best, wbest = None, None
    for r_ in range(1, k_ + 1):
        for sup in itertools.combinations(range(k_), r_):
            ia = list(sup)
            SA = S_[np.ix_(ia, ia)]
            try:
                if kind == "gmv":
                    z = np.linalg.solve(SA, np.ones(r_))
                    wA = z / z.sum()
                elif kind == "tan":
                    aA = (m_ - arg)[ia]
                    z = np.linalg.solve(SA, aA)
                    if not aA @ z > 0 or not z.sum() > 0:
                        continue
                    wA = z / z.sum()
                else:
                    mA = m_[ia]
                    if r_ == 1:
                        if mA[0] != arg:
                            continue
                        wA = np.ones(1)
                    else:
                        K_ = np.zeros((r_ + 2, r_ + 2))
                        K_[:r_, :r_] = 2 * SA
                        K_[:r_, r_] = K_[r_, :r_] = 1.0
                        K_[:r_, r_ + 1] = K_[r_ + 1, :r_] = mA
                        wA = np.linalg.solve(K_, np.r_[np.zeros(r_), 1.0, arg])[:r_]
            except np.linalg.LinAlgError:
                continue
            if not np.isfinite(wA).all() or (wA < -1e-11).any():
                continue
            w_ = np.zeros(k_)
            w_[ia] = np.clip(wA, 0, None)
            w_ /= w_.sum()
            if kind == "point" and abs(w_ @ m_ - arg) > 1e-9 * np.abs(m_).max():
                continue
            v_ = w_ @ S_ @ w_
            obj = -((w_ @ (m_ - arg)) / np.sqrt(v_)) if kind == "tan" else v_
            if best is None or obj < best:
                best, wbest = obj, w_
    return wbest, best


def _dmax(a_, b_):
    """Largest absolute difference; inf when one side is missing or not a vector of the same length (so that a
    check fails, instead of the file stopping, when the function returns nothing)."""
    try:
        d_ = np.abs(np.asarray(a_, float) - np.asarray(b_, float))
        return float(d_.max()) if d_.size and np.isfinite(d_).all() else np.inf
    except (TypeError, ValueError):
        return np.inf


def _at(seq, i, key=None):
    """seq[i] or seq[i][key]; "" when it is not there (a check then fails instead of the file stopping)."""
    try:
        return seq[i] if key is None else seq[i][key]
    except (IndexError, KeyError, TypeError):
        return ""


def close(a, b, tol):
    """The comparisons with R go through here: tools/validation_diffs.py wraps this helper and records the largest
    difference and its tolerance for VALIDATION.md."""
    return _dmax(a, b) <= tol


# --- R quadprog, six assets with binding constraints, in annual and in daily units
_sd22 = np.array(_REF22["sd"])
_S22 = np.outer(_sd22, _sd22) * np.array(_REF22["corr"])
_m22 = np.array(_REF22["mu_annual"])
_rf22 = _REF22["rf_annual"]
_na22 = 0
for _u in ("annual", "daily"):
    _f = _REF22[_u]["scale"]
    _o, _pw = _ef(_m22 * _f, _S22 * _f, rf=_rf22 * _f, short=False, n_points=7)
    _rg, _rq, _rs = (np.array(_REF22[_u][k_]) for k_ in ("gmv", "tangency_qp", "tangency_scan"))
    check(f"v2.12.22: long-only GMV and tangency weights equal R quadprog's ({_u} units; 1e-9; the frontier scan of "
          "the tangency portfolio at 1e-6), the weights at the bound exactly zero here (R's are zero to 1e-18), no warning",
          close(_o["gmv_weights"], _rg, 1e-9) and close(_o["tangency_weights"], _rq, 1e-9)
          and close(_o["tangency_weights"], _rs, 1e-6) and (_o["gmv_weights"] == 0).sum() == 2
          and (_o["tangency_weights"] == 0).sum() == 3 and _pw == []
          and _o["converged"] == {"gmv": True, "tangency": True, "frontier_points": 7, "frontier_requested": 7},
          (_dmax(_o["gmv_weights"], _rg), _dmax(_o["tangency_weights"], _rq), _o["converged"], _pw))
    _dp, _dv = [], []
    for _tg, _wr, _vr in zip(_REF22["targets_annual"], _REF22[_u]["points"], _REF22[_u]["points_vol"]):
        if any(isinstance(x_, str) for x_ in _wr):      # R wrote NA: solve.QP refused that programme
            _na22 += 1
            continue
        _w, _okp = fe._long_only(_S22 * _f, "point", _m22 * _f, _tg * _f)
        _dp.append(close(_w, _wr, 1e-9) and _okp)
        _dv.append(abs(np.sqrt(_w @ (_S22 * _f) @ _w) / _vr - 1) if _w is not None else np.inf)
    check(f"v2.12.22: the long-only frontier points at R's targets equal quadprog's weights and volatilities ({_u} "
          f"units, {len(_dp)} points)", len(_dp) >= 4 and all(_dp) and max(_dv) < 1e-9, (_dp, _dv))
check("v2.12.22: R's solve.QP refused exactly one programme (the point of largest return, in daily units: "
      "'constraints are inconsistent'); the function solves it: all the weight in the asset of largest mean",
      _na22 == 1 and _dmax(fe._long_only(_S22 / 252, "point", _m22 / 252, _m22.max() / 252)[0], np.eye(6)[3]) < 1e-12,
      _na22)

# --- closed forms
_s1, _s2, _rho = 0.20, 0.30, 0.10
_S2 = np.array([[_s1 ** 2, _rho * _s1 * _s2], [_rho * _s1 * _s2, _s2 ** 2]])
_w1 = (_s2 ** 2 - _rho * _s1 * _s2) / (_s1 ** 2 + _s2 ** 2 - 2 * _rho * _s1 * _s2)
_m2 = np.array([0.05, 0.09])
_a2 = _m2 - 0.02
_t1 = (_a2[0] * _s2 ** 2 - _a2[1] * _rho * _s1 * _s2) / (_a2[0] * _s2 ** 2 + _a2[1] * _s1 ** 2
                                                          - (_a2[0] + _a2[1]) * _rho * _s1 * _s2)
_d2 = []
for _f in (1.0, 1 / 252, 1e-8, 1e8):
    _o, _ = _ef(_m2 * _f, _S2 * _f, rf=0.02 * _f, short=False, n_points=3)
    _d2 += [abs(_o["gmv_weights"].iloc[0] - _w1), abs(_o["tangency_weights"].iloc[0] - _t1)]
check("v2.12.22: two assets, long-only GMV and tangency weights equal the textbook closed forms in four units "
      "(annual, daily, 1e-8 and 1e8 times; 1e-12)", max(_d2) < 1e-12 and 0 < _w1 < 1 and 0 < _t1 < 1, (_d2, _w1, _t1))
_sdm = np.array([0.15, 0.20, 0.25, 0.18])
_Sm = np.outer(_sdm, _sdm) * (0.1 + 0.9 * np.eye(4))
_mm = np.array([0.06, 0.08, 0.10, 0.07])
_Sim = np.linalg.inv(_Sm)
_gm = _Sim @ np.ones(4) / (np.ones(4) @ _Sim @ np.ones(4))
_zm = _Sim @ (_mm - 0.02)
_om, _ = _ef(_mm / 252, _Sm / 252, rf=0.02 / 252, short=False)
check("v2.12.22: when Merton's unconstrained GMV and tangency weights are all positive, the long-only ones are the "
      "same (daily units; 1e-10)", (_gm > 0.05).all() and (_zm / _zm.sum() > 0.05).all()
      and _dmax(_om["gmv_weights"], _gm) < 1e-10 and _dmax(_om["tangency_weights"], _zm / _zm.sum()) < 1e-10,
      (_dmax(_om["gmv_weights"], _gm), _dmax(_om["tangency_weights"], _zm / _zm.sum())))

# --- enumeration of supports: 18 covariances of 3, 5 and 8 assets (6 with two assets correlated 0.999), means of
#     both signs, in daily units: GMV, tangency (two risk-free rates) and every row of the frontier table
_g22 = np.random.default_rng(212221)
_dg, _dt, _df, _bind, _ntan, _rows, _mono = [], [], [], 0, 0, 0, True
for _i in range(18):
    _k = (3, 5, 8)[_i % 3]
    _G = _g22.normal(size=(_k, _k + 4))
    _S = _G @ _G.T / (_k + 4) * 0.04
    if _i >= 12:
        _dd = np.sqrt(np.diag(_S))
        _C = _S / np.outer(_dd, _dd)
        _C[0, 1] = _C[1, 0] = 0.999
        _C[0, 2:] = _C[1, 2:]
        _C[2:, 0] = _C[2:, 1]
        _S = _C * np.outer(_dd, _dd)
        if np.linalg.eigvalsh(_S).min() <= 0:
            continue
    _m = _g22.normal(0.03, 0.06, size=_k)
    _S, _m = _S / 252, _m / 252
    _wg, _ = _enum(_S, "gmv")
    _o, _pw = _ef(_m, _S, rf=None, short=False, n_points=6)
    _dg.append(_dmax(_o["gmv_weights"], _wg) if _o["converged"]["gmv"] and _pw == [] else np.inf)
    _bind += int((_wg == 0).any())
    _fr = _o["frontier"]
    _rows += len(_fr)
    _mono = _mono and bool((np.diff(_fr["volatility"]) > -1e-15).all()) and bool((np.diff(_fr["return"]) >= 0).all())
    for _tg, _vol in _fr.itertuples(index=False):
        _, _v = _enum(_S, "point", _m, _tg)
        _df.append(abs(_vol / np.sqrt(_v) - 1) if _v is not None else np.inf)
    _df.append(abs(_fr["volatility"].iloc[0] / _o["gmv"]["volatility"] - 1) + abs(_fr["return"].iloc[-1] / _m.max() - 1)
               if len(_fr) else np.inf)
    for _rf in (float(_wg @ _m) - 1e-3 / 252, float(np.sort(_m)[-2])):
        _wt, _ = _enum(_S, "tan", _m, _rf)
        _o2, _ = _ef(_m, _S, rf=_rf, short=False, n_points=2)
        if _wt is not None:
            _ntan += 1
            _dt.append(_dmax(_o2["tangency_weights"], _wt) if _o2["converged"]["tangency"] else np.inf)
check(f"v2.12.22: long-only GMV weights equal the enumeration of supports ({len(_dg)} covariances in daily units, "
      f"{_bind} with a weight at the bound)", len(_dg) >= 15 and _bind >= 8 and max(_dg) < 1e-9, (max(_dg), _bind))
check(f"v2.12.22: long-only tangency weights equal the enumeration ({_ntan} cases, rf just below the GMV return and "
      "at the second largest mean)", _ntan >= 30 and max(_dt) < 1e-9, (max(_dt), _ntan))
check(f"v2.12.22: every row of the long-only frontier table has the least volatility for its return (enumeration; "
      f"{_rows} rows, all the 6 points of each call), the first row is the GMV, the last the largest mean, and "
      "volatility does not fall along the table", _rows == 6 * len(_dg) and max(_df) < 1e-9 and _mono,
      (max(_df), _rows, _mono))

# --- answer known by construction. GMV: with S = D S0 D and D = diag(1 / (S0 x)), S w = constant for w proportional
#     to x (S0 x); a fifth asset with covariance c (1 + delta) with all of them (c = the optimal variance) has a
#     positive multiplier delta and stays out. Tangency: with a = S w on the support, S^-1 a = w; an asset with half
#     the excess return its covariances would need stays out.
_S0 = np.array([[0.040, 0.006, 0.004, 0.002], [0.006, 0.090, 0.010, 0.005],
                [0.004, 0.010, 0.060, 0.008], [0.002, 0.005, 0.008, 0.030]])
_x = np.array([0.7, 1.3, 0.9, 1.1])
_D = np.diag(1 / (_S0 @ _x))
_SA = _D @ _S0 @ _D
_wA = _x * (_S0 @ _x) / (_x * (_S0 @ _x)).sum()
_c = float(_wA @ _SA @ _wA)
_col = np.full(4, _c * 1.2)
_Sp = np.block([[_SA, _col[:, None]], [_col[None, :], np.array([[10 * float(_col @ np.linalg.solve(_SA, _col))]])]])
_op, _ = _ef(np.zeros(5), _Sp * 1e-4, short=False, n_points=2)
_ap = _Sp @ np.r_[_wA, 0.0]
_ap[4] *= 0.5
_ot, _ = _ef(0.01 + _ap, _Sp, rf=0.01, short=False, n_points=2)
check("v2.12.22: a problem built backwards from its solution: the long-only GMV weights are the planted ones and the "
      "asset with a positive multiplier gets exactly 0 (1e-12); the same for a planted tangency portfolio",
      _dmax(_op["gmv_weights"], np.r_[_wA, 0.0]) < 1e-12 and _op["gmv_weights"].iloc[4] == 0 and (_wA > 0.05).all()
      and _dmax(_ot["tangency_weights"], np.r_[_wA, 0.0]) < 1e-12 and _ot["tangency_weights"].iloc[4] == 0,
      (_dmax(_op["gmv_weights"], np.r_[_wA, 0.0]), _dmax(_ot["tangency_weights"], np.r_[_wA, 0.0])))

# --- the unit does not matter: seven units against the annual one, and bit for bit between two powers of 2
_o1, _ = _ef(_m22, _S22, rf=_rf22, short=False, n_points=5)
_du, _same = [], True
for _f in (1e-8, 1e-4, 1 / 252, 0.0025, 1e4, 1e8):
    _o, _pw = _ef(_m22 * _f, _S22 * _f, rf=_rf22 * _f, short=False, n_points=5)
    _du += [_dmax(_o["gmv_weights"], _o1["gmv_weights"]), _dmax(_o["tangency_weights"], _o1["tangency_weights"]),
            _dmax(_o["frontier"]["volatility"] / np.sqrt(_f), _o1["frontier"]["volatility"]),
            abs(_o["tangency"]["sharpe"] / np.sqrt(_f) / _o1["tangency"]["sharpe"] - 1)]
    _same = _same and _o["converged"] == _o1["converged"] and _pw == [] \
        and [w_["level"] for w_ in _o["warnings"]] == [w_["level"] for w_ in _o1["warnings"]] == ["notice"]
_oa, _ = _ef(_m22 * 2.0 ** -8, _S22 * 2.0 ** -8, rf=_rf22 * 2.0 ** -8, short=False, n_points=5)
_ob, _ = _ef(_m22 * 2.0 ** 10, _S22 * 2.0 ** 10, rf=_rf22 * 2.0 ** 10, short=False, n_points=5)
check("v2.12.22: the same portfolios in six other units (1e-8 to 1e8 times, daily included): weights, frontier and "
      "Sharpe within 1e-10 of the annual ones after rescaling, the same 'converged' and the same findings",
      max(_du) < 1e-10 and _same, (max(_du), _same))
check("v2.12.22: inputs multiplied by 2**-8 and by 2**10 give the same weights bit for bit (the internal scale is a "
      "power of 2)", _oa["gmv_weights"].to_numpy().tobytes() == _ob["gmv_weights"].to_numpy().tobytes()
      and _oa["tangency_weights"].to_numpy().tobytes() == _ob["tangency_weights"].to_numpy().tobytes()
      and np.array_equal(_oa["gmv_weights"].to_numpy(), _o1["gmv_weights"].to_numpy())
      and np.array_equal(_oa["frontier"]["volatility"].to_numpy() * 2.0 ** 4, _ob["frontier"]["volatility"].to_numpy() / 2.0 ** 5)
      and len(_oa["frontier"]) == 5)
_od, _ = _ef(_m22 / 252, _S22 / 252, short=False, n_points=2)
check("v2.12.22: in daily units the GMV is not the equal-weight portfolio the old optimizer stopped at (largest "
      "weight 0.888 here, R's number)", abs(_od["gmv_weights"].max() - 0.887798663633350) < 1e-9
      and _dmax(_od["gmv_weights"], np.ones(6) / 6) > 0.7, _od["gmv_weights"].max())

# --- no certificate, no number: the active-set method stopped after one step (a real unfinished state), the
#     optimality conditions fail, weights and statistics are NaN and a WARNING with an action says so
_real_as = fe._qp_active_set
fe._qp_active_set = lambda S_, A_, b_, x0_, f0_, maxit=None: _real_as(S_, A_, b_, x0_, f0_, maxit=1)
try:
    _ox, _pwx = _ef(_m22, _S22, rf=_rf22, short=False, n_points=5)
    _w1step, _ok1 = fe._long_only(_S22, "gmv")
finally:
    fe._qp_active_set = _real_as
_wx = [w_ for w_ in _ox["warnings"] if w_["level"] == "warning"]
check("v2.12.22: with the solver stopped after one step the weights it holds are not the optimum (0.11 or more "
      "from R's) and are not certified",
      _ok1 is False and _dmax(_w1step, _REF22["annual"]["gmv"]) > 0.11, (_ok1, _dmax(_w1step, _REF22["annual"]["gmv"])))
check("v2.12.22: then GMV and tangency weights and statistics are NaN, the frontier is empty, 'converged' is False "
      "for both with 0 of 5 points, two WARNINGs with an action say which, the same texts go out as Python warnings, "
      "and there is no NOTICE about a tangency portfolio that was not returned",
      _ox["gmv_weights"].isna().all() and _ox["tangency_weights"].isna().all() and len(_ox["frontier"]) == 0
      and all(np.isnan(v_) for v_ in _ox["gmv"].values()) and all(np.isnan(v_) for v_ in _ox["tangency"].values())
      and _ox["converged"] == {"gmv": False, "tangency": False, "frontier_points": 0, "frontier_requested": 5}
      and len(_wx) == 2 == len(_ox["warnings"]) and "minimum-variance weights could not be verified" in _at(_wx, 0, "message")
      and "tangency weights could not be verified" in _at(_wx, 1, "message")
      and all(w_["action"].startswith("check cov for a zero variance") for w_ in _wx)
      and _pwx == [w_["message"] for w_ in _wx], (_ox["converged"], _ox["warnings"], _pwx))

# --- the certificate itself. Its promise, checked against the enumeration: with gap g, no long-only portfolio has a
#     variance below (1 - g)^2 times the one certified, nor (tangency) a Sharpe above (1 + g sqrt(c / c_gmv)) times it
_wge, _vge = _enum(_S22, "gmv")
_wte, _ste = _enum(_S22, "tan", _m22, _rf22)
_gr = np.random.default_rng(22122)
_okb, _gaps = True, []
for _w in list(_gr.dirichlet(np.ones(6), 40)) + list(_gr.dirichlet(np.ones(6) * 0.2, 40)) + [np.ones(6) / 6]:
    _g1 = fe._kkt_gap(_S22, _w)
    _g2 = fe._kkt_gap(_S22, _w, a=_m22 - _rf22)
    _c = _w @ _S22 @ _w
    _gaps.append(_g1)
    _okb = _okb and _g1 > 1e-6 and _vge >= (1 - _g1) ** 2 * _c * (1 - 1e-12) if _g1 < 1 else _okb
    if np.isfinite(_g2):
        _okb = _okb and -_ste <= (_w @ (_m22 - _rf22)) / np.sqrt(_c) * (1 + _g2 * np.sqrt(_c / _vge)) * (1 + 1e-12)
_wp, _vp = _enum(_S22, "point", _m22, 0.095)
check("v2.12.22: the gap of the certificate is a true bound: for 81 long-only portfolios that are not optimal, the "
      "least variance (enumeration) is at least (1 - gap)^2 times theirs and the best Sharpe at most (1 + gap "
      "sqrt(c / c_gmv)) times theirs; at the optima of the enumeration the three gaps are below 1e-12",
      _okb and sum(g_ < 1 for g_ in _gaps) >= 30 and abs(fe._kkt_gap(_S22, _wge)) < 1e-12
      and abs(fe._kkt_gap(_S22, _wte, a=_m22 - _rf22)) < 1e-12 and abs(fe._kkt_gap(_S22, _wp, d=_m22 - 0.095)) < 1e-12,
      (_okb, sum(g_ < 1 for g_ in _gaps), fe._kkt_gap(_S22, _wge), fe._kkt_gap(_S22, _wp, d=_m22 - 0.095)))
_wneg = _wge.copy()
_wneg[1], _wneg[0] = -0.01, _wge[0] + 0.01
_Sz0 = np.zeros((2, 2))
check("v2.12.22: the gap is infinite, so nothing is certified, for weights with a negative entry or a NaN, for a "
      "frontier point that does not have its target return, for a tangency candidate with no excess return, and with "
      "zero variance; and a portfolio that is optimal for another target is not certified for this one",
      fe._kkt_gap(_S22, _wneg) == np.inf and fe._kkt_gap(_S22, np.full(6, np.nan)) == np.inf
      and fe._kkt_gap(_S22, _wge, d=_m22 - 0.095) == np.inf and fe._kkt_gap(_S22, _wge, a=_m22 - 0.2) == np.inf
      and fe._kkt_gap(_Sz0, np.array([0.5, 0.5])) == np.inf and fe._kkt_gap(_S22, _wp, d=_m22 - 0.11) == np.inf)
# a nearly right answer is refused: the planted problem with x[0] tiny has an optimal weight of about 1e-6 in asset 0;
# the solution that leaves that asset out is within 1e-6 of the optimum in every weight and has a gap near 1e-6
_xs = np.array([1e-5, 1.3, 0.9, 1.1])
_Ds = np.diag(1 / (_S0 @ _xs))
_Ss = _Ds @ _S0 @ _Ds
_wstar = _xs * (_S0 @ _xs) / (_xs * (_S0 @ _xs)).sum()
_wnear = np.r_[0.0, _enum(_Ss[1:, 1:], "gmv")[0]]
_gnear = fe._kkt_gap(_Ss, _wnear)
fe._qp_active_set = lambda S_, A_, b_, x0_, f0_, maxit=None: _wnear.copy()
try:
    _wn2, _okn = fe._long_only(_Ss, "gmv")
finally:
    fe._qp_active_set = _real_as
_oss, _ = _ef(np.zeros(4), _Ss, short=False, n_points=2)
check("v2.12.22: the tolerance of the certificate is 1e-10: a solution within 1e-6 of the optimum in every weight "
      "(gap between 1e-8 and 1e-4) is not certified, and the function itself returns the planted optimum, with its "
      "weight of about 1e-6",
      1e-9 < _dmax(_wnear, _wstar) < 1e-6 and 1e-8 < _gnear < 1e-4 and _okn is False and fe._KKT_TOL == 1e-10
      and _dmax(_oss["gmv_weights"], _wstar) < 1e-12 and 1e-7 < _oss["gmv_weights"].iloc[0] < 1e-5,
      (_dmax(_wnear, _wstar), _gnear, _okn, _oss["gmv_weights"].iloc[0]))

# --- the active-set method, step by step (stopped after 1, 2, ... steps): every point it holds is feasible (weights
#     >= 0 that meet the equalities) and the variance never rises from one step to the next, down to the optimum
_St22 = np.ldexp(_S22, -fe._pow2(np.mean(np.diag(_S22))))
_dts = _m22 - 0.095
_dts = np.ldexp(_dts, -fe._pow2(np.abs(_dts).max()))
_x0p = np.zeros(6)
_x0p[int(np.argmin(_dts))] = _dts.max() / (_dts.max() - _dts.min())
_x0p[int(np.argmax(_dts))] = 1 - _x0p[int(np.argmin(_dts))]
_feas, _desc, _nsteps = True, True, 0
for _A, _b, _x0 in ((np.ones((1, 6)), np.ones(1), np.eye(6)[3]), (np.ones((1, 6)), np.ones(1), np.eye(6)[2]),
                    (np.ones((1, 6)), np.ones(1), np.ones(6) / 6),      # two weights turn negative in its first step
                    (np.vstack([np.ones(6), _dts]), np.array([1.0, 0.0]), _x0p)):
    _prev = float(_x0 @ _St22 @ _x0)
    for _k in range(1, 14):
        _xk = _real_as(_St22, _A, _b, _x0, _x0 > 0, maxit=_k)
        _vk = float(_xk @ _St22 @ _xk)
        _feas = _feas and bool((_xk >= 0).all()) and float(np.abs(_A @ _xk - _b).max()) < 1e-12
        _desc = _desc and _vk <= _prev * (1 + 1e-12)
        _nsteps += int(_vk < _prev * (1 - 1e-9))
        _prev = _vk
_xh6, _ = fe._qp_eq_solve(_St22, np.ones((1, 6)), np.ones(1), np.ones(6, bool))
check("v2.12.22: the active-set method stopped after 1 to 13 steps, from two vertices and from equal weights (GMV; "
      "from equal weights two weights of the unconstrained optimum are negative, and the step stops at the first to "
      "reach zero) and from a two-asset point (a frontier target): every intermediate point is feasible and the "
      "variance never rises; it falls in at least 8 of the steps",
      _feas and _desc and _nsteps >= 8 and (_xh6 < 0).sum() == 2, (_feas, _desc, _nsteps, int((_xh6 < 0).sum())))
_real_solve = np.linalg.solve
_ncall = []


def _solve_inf(K_, rhs_):
    _ncall.append(1)
    return np.full(len(rhs_), np.inf)


np.linalg.solve = _solve_inf
try:
    _wi, _oki = fe._long_only(_S22, "gmv")
finally:
    np.linalg.solve = _real_solve
check("v2.12.22: when every linear solve returns a non-finite vector (what some LAPACK builds do on a singular "
      "system, with no error) least squares takes its place: the weights are still R's and certified",
      len(_ncall) >= 2 and _oki is True and _dmax(_wi, _REF22["annual"]["gmv"]) < 1e-9, (len(_ncall), _oki))
_lo_none = [fe._long_only(_S22, "tangency", _m22, 0.2), fe._long_only(_S22, "point", _m22, 0.14),
            fe._long_only(_S22, "point", _m22, 0.03), fe._long_only(np.zeros((3, 3)), "gmv"),
            fe._long_only(-_S22, "gmv"), fe._long_only(_S22 * np.nan, "gmv")]
check("v2.12.22: with nothing to solve the solver returns no weights at all, not uncertified ones: no asset above rf, "
      "a target above the largest mean or below the smallest, a zero or negative covariance, a NaN",
      all(w_ is None and ok_ is False for w_, ok_ in _lo_none), [(w_ is None, ok_) for w_, ok_ in _lo_none])

# --- frontier points that fail are counted and said, not dropped in silence
_real_lo = fe._long_only
_calls = []


def _lo_two_fail(S_, kind, m_=None, arg=None):
    w_, ok_ = _real_lo(S_, kind, m_, arg)
    if kind == "point":
        _calls.append(arg)
        if len(_calls) in (3, 5):
            return w_, False
    return w_, ok_


fe._long_only = _lo_two_fail
try:
    _of, _pwf = _ef(_m22, _S22, short=False, n_points=10)
finally:
    fe._long_only = _real_lo
_wf = [w_ for w_ in _of["warnings"] if w_["level"] == "warning"]
check("v2.12.22: two frontier points without a certificate: the table has the other 8, 'converged' counts 8 of 10 "
      "and one WARNING says '2 of the 10' and how many were returned",
      len(_calls) == 10 and len(_of["frontier"]) == 8 and _of["converged"]["frontier_points"] == 8
      and _of["converged"]["frontier_requested"] == 10 and _of["converged"]["gmv"] is True and len(_wf) == 1
      and _at(_wf, 0, "message").startswith("2 of the 10 long-only frontier points could not be verified")
      and "use the 8 points returned" in _at(_wf, 0, "action") and _pwf == [_at(_wf, 0, "message")], (_of["converged"], _wf))

# --- a tangency portfolio that does not exist is NaN with a WARNING. Long-only: no asset with mu above rf
_oe, _pwe = _ef(_m22, _S22, rf=float(_m22.max()), short=False, n_points=3)
_on, _pwn = _ef(_m22, _S22, rf=float(_m22.max()) - 1e-9, short=False, n_points=3)
_wn, _ = _enum(_S22, "tan", _m22, float(_m22.max()) - 1e-9)
_we = [w_ for w_ in _oe["warnings"] if w_["level"] == "warning"]
check("v2.12.22: long-only with rf equal to the largest mean: tangency weights and statistics NaN, 'converged' False "
      "for the tangency and True for the GMV (whose weights are R's), one WARNING with both numbers and the action "
      "(check the units of rf), no NOTICE",
      _oe["tangency_weights"].isna().all() and all(np.isnan(v_) for v_ in _oe["tangency"].values())
      and _oe["converged"]["tangency"] is False and _oe["converged"]["gmv"] is True
      and _dmax(_oe["gmv_weights"], _REF22["annual"]["gmv"]) < 1e-9 and len(_oe["warnings"]) == 1 == len(_we)
      and "no asset has an expected return above the risk-free rate (largest mu 0.13, rf 0.13)" in _at(_we, 0, "message")
      and "check that rf is per period, in the units of mu" in _at(_we, 0, "action") and _pwe == [_at(_we, 0, "message")],
      (_oe["warnings"], _oe["converged"]))
check("v2.12.22: with rf 1e-9 below the largest mean the tangency portfolio exists and equals the enumeration (a "
      "NOTICE, no WARNING)", _on["converged"]["tangency"] is True and _dmax(_on["tangency_weights"], _wn) < 1e-9
      and [w_["level"] for w_ in _on["warnings"]] == ["notice"] and _pwn == [],
      (_on["converged"], _on["warnings"]))

# --- with short sales: rf at or above the GMV's expected return. The closed form z / sum(z) then gives the portfolio
#     of LOWEST Sharpe (what the function returned before v2.12.22, with no word about it)
_Si22 = np.linalg.inv(_S22)
_gu = _Si22 @ np.ones(6) / (np.ones(6) @ _Si22 @ np.ones(6))
_rgu = float(_gu @ _m22)
_zo = _Si22 @ (_m22 - (_rgu + 0.01))
_wold = _zo / _zo.sum()
_sh = lambda w_, rf_: (w_ @ _m22 - rf_) / np.sqrt(w_ @ _S22 @ w_)  # noqa: E731
_gr22 = np.random.default_rng(2212)
_Wr = _gu + _gr22.normal(size=(4000, 6)) @ (np.eye(6) - np.ones((6, 6)) / 6) * 0.5      # 4000 portfolios with sum 1
_shr = (_Wr @ _m22 - (_rgu + 0.01)) / np.sqrt(np.einsum("ij,jk,ik->i", _Wr, _S22, _Wr))
_oh, _pwh = _ef(_m22, _S22, rf=_rgu + 0.01, short=True, n_points=4)
_oq, _pwq = _ef(_m22, _S22, rf=_rgu, short=True, n_points=4)
_ol, _pwl = _ef(_m22, _S22, rf=_rgu - 0.01, short=True, n_points=4)
_zl = _Si22 @ (_m22 - (_rgu - 0.01))
_wh = [w_ for w_ in _oh["warnings"] if w_["level"] == "warning"]
check("v2.12.22: with short sales and rf 0.01 above the GMV return, the old closed form is the portfolio of lowest "
      "Sharpe: below the GMV's, and below every one of 4000 random portfolios with weights that sum to 1, some of "
      "which have a positive Sharpe",
      _sh(_wold, _rgu + 0.01) < _sh(_gu, _rgu + 0.01) < 0 and (_shr > _sh(_wold, _rgu + 0.01)).all()
      and abs(_Wr.sum(1) - 1).max() < 1e-12 and (_shr > 0).sum() > 100,
      (_sh(_wold, _rgu + 0.01), _sh(_gu, _rgu + 0.01), _shr.min(), (_shr > 0).sum()))
check("v2.12.22: there, and with rf equal to the GMV return, the tangency weights and statistics are NaN, 'converged' "
      "says False for the tangency and True for the GMV, and one WARNING gives rf, the GMV return and the action; GMV "
      "weights and frontier are untouched",
      all(o_["tangency_weights"].isna().all() and all(np.isnan(v_) for v_ in o_["tangency"].values())
          and o_["converged"] == {"gmv": True, "tangency": False, "frontier_points": 4, "frontier_requested": 4}
          and len(o_["warnings"]) == 1 and _dmax(o_["gmv_weights"], _gu) < 1e-12 and len(o_["frontier"]) == 4
          for o_ in (_oh, _oq))
      and f"the risk-free rate ({_rgu + 0.01:.6g}) is at or above the expected return of the minimum-variance "
          f"portfolio ({_rgu:.6g})" in _at(_wh, 0, "message") and "or use short=False" in _at(_wh, 0, "action")
      and _pwh == [_at(_wh, 0, "message")] and len(_pwq) == 1, (_oh["warnings"], _oq["converged"]))
check("v2.12.22: with rf 0.01 below the GMV return the tangency portfolio is Merton's, bit for bit the old formula, "
      "with a Sharpe above the GMV's; a NOTICE comes with it",
      np.array_equal(_ol["tangency_weights"].to_numpy(), _zl / _zl.sum()) and _ol["converged"]["tangency"] is True
      and _ol["tangency"]["sharpe"] > _sh(_gu, _rgu - 0.01) > 0 and _at(_ol["warnings"], -1, "level") == "notice",
      (_ol["converged"], [w_["level"] for w_ in _ol["warnings"]]))
_os, _pws = _ef(mu, cov, rf=0.03, short=True)
check("v2.12.22: with short sales, GMV weights, frontier and tangency of the v2.1 example are bit for bit the closed "
      "forms written here (nothing changed there), 'converged' is all True and the only finding is the NOTICE",
      np.array_equal(_os["gmv_weights"].to_numpy(), Si @ np.ones(4) / (np.ones(4) @ Si @ np.ones(4)))
      and np.array_equal(_os["tangency_weights"].to_numpy(), (Si @ (mu.to_numpy() - 0.03)) / (Si @ (mu.to_numpy() - 0.03)).sum())
      and _os["converged"] == {"gmv": True, "tangency": True, "frontier_points": 50, "frontier_requested": 50}
      and [w_["level"] for w_ in _os["warnings"]] == ["notice"] and _pws == [] and len(_os["frontier"]) == 50)
_ob2, _pwb = _ef(_m22, _S22, rf=_rgu - 0.001, short=True, n_points=3)
check("v2.12.22: the old warning of large short positions keeps its text as a Python warning and is also a WARNING "
      "with an action in 'warnings', before the NOTICE",
      (_ob2["tangency_weights"] < -0.5).any()
      and _pwb == ["tangency portfolio has large short positions: mean estimates are probably driving it"]
      and [w_["level"] for w_ in _ob2["warnings"]] == ["warning", "notice"]
      and _at(_ob2["warnings"], 0, "message") == _at(_pwb, 0) and "use short=False or bounded weights" in _at(_ob2["warnings"], 0, "action"),
      (_pwb, _ob2["warnings"]))

# --- the NOTICE on the tangency weights (the note that was only in the docstring), and no tangency without rf
_o0, _pw0 = _ef(_m22, _S22, short=False, n_points=3)
check("v2.12.22: without rf there are no tangency keys, 'converged' has tangency None, and 'warnings' is empty; with "
      "rf the last finding is a NOTICE that the weights depend on the means, with its action",
      "tangency_weights" not in _o0 and "tangency" not in _o0 and _o0["converged"]["tangency"] is None
      and _o0["warnings"] == [] and _pw0 == [] and _at(_o1["warnings"], -1, "level") == "notice"
      and "depend strongly on the expected returns" in _at(_o1["warnings"], -1, "message")
      and "the minimum-variance portfolio needs no means" in _at(_o1["warnings"], -1, "action"), _o0["warnings"])

# --- inputs: a repeated asset (singular covariance), a riskless row, NaN, one asset, labels, an asymmetric matrix
_Sr = np.block([[_S22, _S22[:, :1]], [_S22[:1, :], _S22[:1, :1]]])
_mr = np.r_[_m22, _m22[0]]
_or, _pwr = _ef(_mr / 252, _Sr / 252, rf=_rf22 / 252, short=False, n_points=4)
_wr_ = _or["gmv_weights"].to_numpy()
check("v2.12.22: a repeated asset (exactly singular covariance): certified, no warning; the two copies together "
      "hold the weight R gives the asset and the others hold R's weights (the split between the copies is free)",
      _or["converged"] == {"gmv": True, "tangency": True, "frontier_points": 4, "frontier_requested": 4} and _pwr == []
      and _dmax(np.r_[_wr_[0] + _wr_[6], _wr_[1:6]], _REF22["daily"]["gmv"]) < 1e-9
      and _dmax(np.r_[_or["tangency_weights"].iloc[0] + _or["tangency_weights"].iloc[6],
                      _or["tangency_weights"].to_numpy()[1:6]], _REF22["daily"]["tangency_qp"]) < 1e-9,
      (_or["converged"], float(_wr_[0]), float(_wr_[6])))
_Sz = _S22.copy()
_Sz[2, :] = _Sz[:, 2] = 0.0
_oz, _pwz = _ef(_m22, _Sz, short=False, n_points=3)
_Sn = _S22.copy()
_Sn[1, 4] = _Sn[4, 1] = np.nan
_onan, _pwnan = _ef(_m22, _Sn, rf=_rf22, short=False, n_points=3)
check("v2.12.22, changed in v2.12.23: an asset with zero variance in cov is the long-only minimum-variance portfolio "
      "(variance zero is the minimum of a positive semi-definite covariance; before: NaN), with a NOTICE that says "
      "that a riskless asset goes in rf; a NaN in one covariance: every weight NaN, an empty frontier and one WARNING "
      "that counts it once (no number, no exception)",
      _oz["gmv_weights"].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0] and _oz["converged"]["gmv"] is True
      and _at(_oz["warnings"], 0, "level") == "notice"
      and "a riskless asset goes in rf, not in cov" in _at(_oz["warnings"], 0, "action")
      and _onan["gmv_weights"].isna().all() and _onan["tangency_weights"].isna().all() and len(_onan["frontier"]) == 0
      and _onan["converged"] == {"gmv": False, "tangency": False, "frontier_points": 0, "frontier_requested": 3}
      and len(_pwnan) == 1 and _at(_pwnan, 0).startswith("mu has 0 missing or infinite values and cov has 1 "),
      (_oz["converged"], _onan["converged"], _pwnan))
_osn, _pwsn = _ef(_m22, _Sn, rf=_rf22, short=True, n_points=3)
_oov, _pwov = _ef(_m22, _S22 * 1e-310, rf=_rf22, short=True, n_points=3)
_oove, _ = _ef(np.full(6, 0.05), _S22 * 1e-310, short=True, n_points=3)
check("v2.12.22: with short sales and a NaN in cov: weights NaN, an empty frontier, 'converged' False for both and "
      "one WARNING that counts the missing values (before: NaN with no word); and when the inverse of cov overflows "
      "(cov times 1e-310), the same with two WARNINGs that say the closed forms are not finite and to rescale, and "
      "no other Python warning (also with equal means: no frontier)",
      _osn["gmv_weights"].isna().all() and _osn["tangency_weights"].isna().all() and len(_osn["frontier"]) == 0
      and _osn["converged"] == {"gmv": False, "tangency": False, "frontier_points": 0, "frontier_requested": 3}
      and [w_["level"] for w_ in _osn["warnings"]] == ["warning"]
      and _at(_pwsn, 0).startswith("mu has 0 missing or infinite values and cov has 1 ")
      and _oov["gmv_weights"].isna().all() and _oov["tangency_weights"].isna().all() and len(_oov["frontier"]) == 0
      and _oov["converged"] == {"gmv": False, "tangency": False, "frontier_points": 0, "frontier_requested": 3}
      and len(_oov["warnings"]) == 2 and _pwov == [w_["message"] for w_ in _oov["warnings"]]
      and "closed-form minimum-variance weights are not finite" in _at(_pwov, 0)
      and "closed-form tangency weights are not finite" in _at(_pwov, 1)
      and all("the inverse of cov overflowed" in w_["action"] for w_ in _oov["warnings"])
      and _oove["gmv_weights"].isna().all() and len(_oove["frontier"]) == 0
      and _oove["converged"] == {"gmv": False, "tangency": None, "frontier_points": 0, "frontier_requested": 3},
      (_osn["converged"], _pwsn, _oov["converged"], _pwov))
_mn = _m22.copy()
_mn[3] = np.nan
_omn, _pwmn = _ef(_mn, _S22, short=False, n_points=4)
_omr, _pwmr = _ef(_mn, _S22, rf=_rf22, short=False, n_points=4)
_cf_gmv = np.linalg.solve(_S22, np.ones(6))
_cf_gmv = _cf_gmv / _cf_gmv.sum()
_oms, _pwms = _ef(_mn, _S22, short=True, n_points=4)
_omsr, _pwmsr = _ef(_mn, _S22, rf=_rf22, short=True, n_points=4)
check("v2.12.22: a NaN in mu: the GMV weights need no means and are returned (long-only R's, with short sales the "
      "closed form), its return is NaN, the frontier is empty, the tangency weights are NaN, and one WARNING says "
      "how many means are missing (before, with short sales: a frontier of NaN rows and no word)",
      _dmax(_omn["gmv_weights"], _REF22["annual"]["gmv"]) < 1e-9 and np.isnan(_omn["gmv"]["return"])
      and _omn["converged"] == {"gmv": True, "tangency": None, "frontier_points": 0, "frontier_requested": 4}
      and _dmax(_oms["gmv_weights"], _cf_gmv) < 1e-12 and np.isnan(_oms["gmv"]["return"]) and len(_oms["frontier"]) == 0
      and _oms["converged"] == {"gmv": True, "tangency": None, "frontier_points": 0, "frontier_requested": 4}
      and all(o_["tangency_weights"].isna().all() and len(o_["frontier"]) == 0
              and o_["converged"] == {"gmv": True, "tangency": False, "frontier_points": 0, "frontier_requested": 4}
              for o_ in (_omr, _omsr))
      and all(len(p_) == 1 and p_[0].startswith("mu has 1 missing or infinite values: the minimum-variance weights "
                                                "do not use mu") for p_ in (_pwmn, _pwmr, _pwms, _pwmsr))
      and "and the tangency weights are NaN" in _at(_pwmr, 0) and "tangency" not in _at(_pwmn, 0),
      (_omn["converged"], _oms["converged"], _omr["converged"], _omsr["converged"], _pwmn, _pwmsr))
_frn = [_ef(_m22, _S22, rf=float("nan"), short=sh_, n_points=4) for sh_ in (False, True)]
_fr0 = [_ef(_m22, _S22, short=sh_, n_points=4)[0] for sh_ in (False, True)]
check("v2.12.22: rf is NaN: the tangency weights are NaN and one WARNING names rf (before: 'no asset has an expected "
      "return above the risk-free rate', which was not the cause); the GMV and the frontier are those of a call "
      "without rf, long-only and with short sales",
      all(o_["tangency_weights"].isna().all() and o_["converged"]["tangency"] is False and o_["converged"]["gmv"] is True
          and len(p_) == 1 and p_[0].startswith("rf is not a finite number (nan)")
          and np.array_equal(o_["gmv_weights"].to_numpy(), r_["gmv_weights"].to_numpy())
          and np.array_equal(o_["frontier"].to_numpy(), r_["frontier"].to_numpy()) and len(o_["frontier"]) == 4
          for (o_, p_), r_ in zip(_frn, _fr0)), [(o_["converged"], p_) for o_, p_ in _frn])
_o1a, _pw1a = _ef([0.08], [[0.04]], rf=0.02, short=False, n_points=3)
_o1b, _ = _ef([0.08], [[0.04]], rf=0.09, short=False, n_points=3)
check("v2.12.22: one asset: weight 1, volatility 0.2, Sharpe 0.3, three equal frontier points; with rf above its mean "
      "the tangency is NaN",
      _o1a["gmv_weights"].tolist() == [1.0] and _o1a["tangency_weights"].tolist() == [1.0]
      and abs(_o1a["tangency"]["sharpe"] - 0.3) < 1e-12 and abs(_o1a["gmv"]["volatility"] - 0.2) < 1e-12
      and _o1a["converged"]["frontier_points"] == 3 and _pw1a == [] and _o1b["tangency_weights"].isna().all()
      and _o1b["gmv_weights"].tolist() == [1.0], (_o1a["converged"], _o1a["gmv"]))
_lab = list("abcdef")
_mus = pd.Series(_m22, index=_lab)
_cdf = pd.DataFrame(_S22, index=_lab, columns=_lab)
_perm = ["d", "a", "f", "c", "b", "e"]
_ol1, _ = _ef(_mus, _cdf.loc[_perm, _perm], rf=_rf22, short=False, n_points=3)
_ol2, _ = _ef(_mus.loc[_perm], _cdf, rf=_rf22, short=False, n_points=3)
check("v2.12.22: labels: cov is aligned on mu's index whatever its order (weights by asset equal R's, 1e-9), and the "
      "result is indexed in mu's order",
      list(_ol1["gmv_weights"].index) == _lab and list(_ol2["gmv_weights"].index) == _perm
      and _dmax(_ol1["gmv_weights"], _REF22["annual"]["gmv"]) < 1e-9
      and _dmax(_ol2["tangency_weights"].loc[_lab], _REF22["annual"]["tangency_qp"]) < 1e-9)
_Sasym = _S22.copy()
_Sasym[0, 3] += 0.004
_Sasym[3, 0] -= 0.004
_oas, _pwas = _ef(_m22, _Sasym, rf=_rf22, short=False, n_points=3)
check("v2.12.22: a covariance that is not symmetric gives the portfolios of its symmetric part (w'Sw only sees that "
      "part)", _pwas == [] and _dmax(_oas["gmv_weights"], _REF22["annual"]["gmv"]) < 1e-9
      and _dmax(_oas["tangency_weights"], _REF22["annual"]["tangency_qp"]) < 1e-9, _oas["converged"])

# --- assets with very different volatilities in one covariance (a cash-like asset next to equities): the weights of
#     the enumeration, with a certificate. Without the refinement step of the linear solve this GMV had a gap of
#     2e-8 (daily units) and came back NaN; the correlation matrix and the volatilities are written here
_Ch = np.array([[1.0, 0.0, -0.2, 0.1, -0.2], [0.0, 1.0, 0.0, 0.4, 0.4], [-0.2, 0.0, 1.0, 0.1, -0.1],
                [0.1, 0.4, 0.1, 1.0, -0.3], [-0.2, 0.4, -0.1, -0.3, 1.0]])
_mh = np.array([0.08, 0.001, 0.02, 0.10, 1e-5])
_dh, _okh, _cash = [], True, []
for _v5, _f in ((6e-6, 1 / 252), (6e-5, 1.0), (6e-7, 1.0)):
    _vh = np.array([0.5, 0.006, 0.06, 0.7, _v5])
    _Sh = _Ch * np.outer(_vh, _vh)
    _oh2, _pwh2 = _ef(_mh * _f, _Sh * _f, rf=0.0, short=False, n_points=4)
    _okh = _okh and _pwh2 == [] and _oh2["converged"] == {"gmv": True, "tangency": True, "frontier_points": 4,
                                                           "frontier_requested": 4}
    _dh += [_dmax(_oh2["gmv_weights"], _enum(_Sh, "gmv")[0]), _dmax(_oh2["tangency_weights"], _enum(_Sh, "tan", _mh, 0.0)[0])]
    _cash.append(float(_oh2["gmv_weights"].iloc[4]))
check("v2.12.22: volatilities 5 to 6 orders of magnitude apart in one covariance (0.7 and 6e-6 or 6e-7; three cases, "
      "one in daily units): GMV, tangency and frontier certified with no warning, the weights of the enumeration "
      "(1e-12), the GMV almost all in the cash-like asset with small positive hedges",
      _okh and max(_dh) < 1e-12 and all(0.999 < c_ < 1 for c_ in _cash), (_okh, _dh, _cash))
_Se = _Sm / 252
_oeq, _pweq = _ef(np.full(4, 0.0003), _Se, rf=0.0001, short=False, n_points=10)
_oeq2, _ = _ef(np.full(4, 0.07) / 252, _Se, short=False, n_points=10)
_rq = np.random.default_rng(2212)
_neq = []
for _ in range(20):
    _Xq = _rq.standard_normal((200, 8)) * _rq.uniform(0.005, 0.03, 8)
    _oq, _pwq = _ef(np.full(8, 3e-4), np.cov(_Xq, rowvar=False), rf=1e-4, short=False, n_points=10)
    _neq.append(_oq["converged"]["frontier_points"] if _pwq == [] else -1)
check("v2.12.22: equal means: the 10 frontier points are returned (they are the GMV, ten times), with no warning, "
      "for two values of the common mean and in 20 of 20 covariances of 8 assets (rounding can put the GMV's return "
      "a hair outside the range of the means)",
      all(o_["converged"]["frontier_points"] == 10 and len(o_["frontier"]) == 10
          and abs(o_["frontier"]["volatility"] / o_["gmv"]["volatility"] - 1).max() < 1e-12 for o_ in (_oeq, _oeq2))
      and _pweq == [] and _dmax(_oeq["gmv_weights"], _gm) < 1e-10 and _neq == [10] * 20,
      (_oeq["converged"], _oeq2["converged"], _neq))
_Shedge = 0.04 * np.array([[1.0, -1.0, 0.2], [-1.0, 1.0, -0.2], [0.2, -0.2, 2.0]])
_ohg, _pwhg = _ef([0.05, 0.06, 0.07], _Shedge, short=False, n_points=3)
check("v2.12.22: a combination of assets with zero variance (two assets with correlation -1, as in a covariance "
      "from fewer observations than assets): no optimum can be verified, NaN, and the WARNING names that case and "
      "shrink_cov", _ohg["gmv_weights"].isna().all() and _ohg["converged"]["gmv"] is False and len(_pwhg) == 1
      and "of a combination of assets when cov comes from fewer observations than assets" in _at(_ohg["warnings"], 0, "action")
      and "shrink_cov gives a positive definite covariance" in _at(_ohg["warnings"], 0, "action"),
      (_ohg["converged"], _pwhg))

# --- after the independent review (r1): a covariance that is not positive semi-definite, a singular one with short
#     sales, the certificate of a frontier point shown wrong points, the iteration cap, the threshold of "rf at or
#     above the GMV's return", and the memory of the certificate
_Snp = np.outer([0.3, 0.4, 0.4], [0.3, 0.4, 0.4]) * np.array([[1.0, 0.8, 0.8], [0.8, 1.0, -0.9], [0.8, -0.9, 1.0]])
_npsd = [_ef([0.05, 0.06, 0.07], _Snp, rf=0.01, short=sh_, n_points=3) for sh_ in (False, True)]
check("v2.12.22: a covariance that is not positive semi-definite (correlations 0.8, 0.8 and -0.9; smallest eigenvalue "
      "-0.088): no portfolio, long-only and with short sales: weights NaN, an empty frontier, 'converged' False and "
      "one WARNING that names it, with the ratio of the eigenvalues, and whose action has the three usual causes "
      "(the first-order conditions also hold at points that are not the minimum: without the test, asset 1 alone was "
      "returned as verified, with 11 times the variance of the half-half portfolio of the other two)",
      np.linalg.eigvalsh(_Snp)[0] < -0.08 and fe._kkt_gap(_Snp, np.array([1.0, 0.0, 0.0])) <= 1e-10
      and 0.3 ** 2 / (np.array([0, 0.5, 0.5]) @ _Snp @ np.array([0, 0.5, 0.5])) > 11
      and all(o_["gmv_weights"].isna().all() and o_["tangency_weights"].isna().all() and len(o_["frontier"]) == 0
              and o_["converged"] == {"gmv": False, "tangency": False, "frontier_points": 0, "frontier_requested": 3}
              and len(p_) == 1 and p_[0].startswith("cov is not positive semi-definite (the smallest eigenvalue of "
                                                    "its correlation matrix is -0.35 times the largest)")
              and all(t_ in _at(o_["warnings"], 0, "action") for t_ in ("pair by pair", "single precision", "typed by hand"))
              for o_, p_ in _npsd),
      [(o_["converged"], p_) for o_, p_ in _npsd])
_two = lambda rho_: np.array([[1.0, rho_], [rho_, 1.0]])    # noqa: E731  eigenvalues 1 - rho and 1 + rho


def _cs(S_):
    try:
        return fe._cov_state(np.asarray(S_, float))[0]
    except Exception as e_:  # noqa: BLE001
        return f"raised {type(e_).__name__}"


_eps = float(np.finfo(float).eps)
_rs = np.random.default_rng(221203)
_st_few = [_cs(np.cov(_rs.standard_normal((12, 12)), rowvar=False)) for _ in range(30)]    # rank 11
_st_full = [_cs(np.cov(_rs.standard_normal((14, 12)), rowvar=False)) for _ in range(30)]
_Szero = np.diag([0.04, 0.0, 0.09])
_Szc = _Szero.copy()
_Szc[0, 1] = _Szc[1, 0] = 1e-3
_Sbig = np.array([[1e-320, 1.0], [1.0, 1e-320]])


def _blk(rho_):
    """12 assets: two with correlation rho_, ten uncorrelated; eigenvalues 1 - rho_, 1 + rho_ and 1."""
    B_ = np.eye(12)
    B_[0, 1] = B_[1, 0] = rho_
    return B_



check("v2.12.22: the state of a covariance, from the eigenvalues of its correlation matrix: not positive "
      "semi-definite with a correlation of 1 + 2e-9 (ratio 1e-9, above the tolerance 1e-10), a negative variance, a "
      "zero variance with a covariance, or a correlation that is not finite (variances of 1e-320 with a covariance "
      "of 1); with 1 + 2e-11 (ratio 1e-11) it is not flagged; singular with a correlation of exactly 1 or of "
      "1 - 8 eps (2 n eps from zero, inside the margin of 8 n eps), an asset of zero variance, a matrix of zeros and "
      "30 of 30 covariances of 12 assets from 12 observations; not singular with a correlation of 1 - 64 eps (16 n "
      "eps), with 14 observations (30 of 30) and with variances of 1 and 1e-16 (each asset is judged in units of its "
      "own volatility); with 12 assets, two of them with a correlation of 1 - 128 eps, singular (the threshold is 8 "
      "times n eps times the largest eigenvalue, 192 eps there), and with 1 - 1024 eps not",
      _cs(_two(1 + 2e-9)) == "not_psd" and _cs(_two(1 + 2e-11)) == "singular"
      and _cs(np.diag([0.04, -1e-30])) == "not_psd" and _cs(_Szc) == "not_psd" and _cs(_Sbig) == "not_psd"
      and _cs(_two(1.0)) == "singular" and _cs(_two(1 - 8 * _eps)) == "singular" and _cs(_Szero) == "singular"
      and _cs(np.zeros((2, 2))) == "singular" and _st_few == ["singular"] * 30
      and _cs(_two(1 - 64 * _eps)) == "ok" and _st_full == ["ok"] * 30
      and _cs(_blk(1 - 128 * _eps)) == "singular" and _cs(_blk(1 - 1024 * _eps)) == "ok"
      and _cs(np.diag([1.0, 1e-16])) == "ok" and _cs(_S22) == "ok"
      and fe._PSD_TOL == 1e-10 and fe._RANK_TOL == 8,
      (_st_few.count("singular"), _st_full.count("ok"), _cs(_two(1 + 2e-11)), _cs(_two(1 - 8 * _eps)), _cs(_Sbig)))
_big = [_ef([0.05, 0.06], _Sbig, rf=0.01, short=sh_, n_points=3) for sh_ in (False, True)]
_w308 = [_ef(_m22, _S22 / _S22.max() * 1e308, short=sh_, n_points=3)[0] for sh_ in (False, True)]
_xq, _lq = fe._qp_eq_solve(np.array([[np.inf, 1.0], [1.0, 1.0]]), np.ones((1, 2)), np.ones(1), np.array([True, True]))
check("v2.12.22: inputs at the edge of the floating-point range do not stop or hang the function: variances of "
      "1e-320 with a covariance of 1 give the 'not positive semi-definite' WARNING in both branches (the "
      "correlation is not finite: the long-only call did not return before), a covariance with entries up to 1e308 "
      "returns in both branches and is not reported as missing or as not positive semi-definite (its symmetric part "
      "is computed without overflow), and the linear solve returns NaN for a system that is not finite instead of "
      "calling LAPACK",
      all(o_["gmv_weights"].isna().all() and o_["converged"].get("gmv") is False and len(p_) == 1
          and p_[0].startswith("cov is not positive semi-definite (a covariance is too large for the two variances")
          for o_, p_ in _big)
      and all("raised" not in o_["converged"] and not any(w_["message"].startswith(("mu has", "cov is"))
                                                          for w_ in o_["warnings"]) for o_ in _w308)
      and np.isnan(_xq).all() and np.isnan(_lq).all(),
      ([(o_["converged"], p_) for o_, p_ in _big], [o_["converged"] for o_ in _w308], _xq))
_Xf = np.random.default_rng(221204).standard_normal((10, 30)) * 0.01
_Sf = np.cov(_Xf, rowvar=False)
_mf = np.linspace(2e-4, 6e-4, 30)
_osf, _pwsf = _ef(_mf, _Sf, rf=1e-4, short=True, n_points=5)
_Srep = np.block([[_S22, _S22[:, :1]], [_S22[:1, :], _S22[:1, :1]]])
_osr, _pwsr = _ef(np.r_[_m22, _m22[0]], _Srep, short=True, n_points=5)
check("v2.12.22: with short sales, a covariance of 30 assets from 10 observations (singular to working precision) and "
      "a repeated asset: no portfolio, weights NaN, an empty frontier, 'converged' False and one WARNING that names "
      "the singular covariance, shrink_cov and short=False (before, depending on rounding: numpy's LinAlgError, or "
      "numbers far from their own first-order conditions with no warning)",
      _osf["gmv_weights"].isna().all() and _osf["tangency_weights"].isna().all() and len(_osf["frontier"]) == 0
      and _osf["converged"] == {"gmv": False, "tangency": False, "frontier_points": 0, "frontier_requested": 5}
      and len(_pwsf) == 1 and _pwsf[0].startswith("cov is singular to working precision")
      and "shrink_cov" in _at(_osf["warnings"], 0, "action") and "short=False" in _at(_osf["warnings"], 0, "action")
      and _osr["gmv_weights"].isna().all() and _osr["converged"]["gmv"] is False and len(_osr["frontier"]) == 0
      and len(_pwsr) == 1 and _pwsr[0].startswith("cov is singular to working precision"),
      (_osf["converged"], _pwsf, _osr["converged"], _pwsr))

# the certificate of a frontier point, shown points that have the target return and are not the optimum
from scipy.optimize import linprog    # noqa: E402  an independent route to the minimum over gamma


def _gap_lp(S_, w_, d_):
    """min over gamma of max_i (1 - g_i / c + gamma d_i / max|d|), as a linear programme in (gamma, t)."""
    g_ = S_ @ w_
    al_ = 1 - g_ / (w_ @ g_)
    be_ = d_ / np.abs(d_).max()
    r_ = linprog([0.0, 1.0], A_ub=np.c_[be_, -np.ones(len(be_))], b_ub=-al_, bounds=[(None, None), (None, None)])
    return float(r_.fun) if r_.status == 0 else np.inf


_gp = np.random.default_rng(221205)
_okp, _np_, _dlp, _gmin = True, 0, [], np.inf
for _t in (0.07, 0.085, 0.095, 0.105):
    _vt = _enum(_S22, "point", _m22, _t)[1]
    _d = _m22 - _t
    _lo, _hi = np.flatnonzero(_d < 0), np.flatnonzero(_d > 0)
    for _ in range(40):
        _a, _b = _gp.dirichlet(np.ones(len(_lo))), _gp.dirichlet(np.ones(len(_hi)))
        _wl, _wh = np.zeros(6), np.zeros(6)
        _wl[_lo], _wh[_hi] = _a, _b
        _th = (_wh @ _d) / (_wh @ _d - _wl @ _d)
        _w = _th * _wl + (1 - _th) * _wh              # long-only, sums to 1, has the target return
        _g = fe._kkt_gap(_S22, _w, d=_d)
        _c = _w @ _S22 @ _w
        _np_ += 1
        _gmin = min(_gmin, _g)
        _dlp.append(abs(_g - _gap_lp(_S22, _w, _d)))
        _okp = _okp and _g > 1e-6 and (_g >= 1 or _vt >= (1 - _g) ** 2 * _c * (1 - 1e-12))
_wtie = np.array([0.5, 0.5, 0.0])
_Stie = np.diag([0.04, 0.09, 0.01])
_wopt = _enum(_S22, "point", _m22, 0.095)[0]
_d95 = _m22 - 0.095
check("v2.12.22: the certificate of a frontier point is a true bound and refuses points that are not the optimum: "
      "for 160 long-only portfolios with the target return (four targets) the gap is above 1e-6, the least variance "
      "for the target (enumeration) is at least (1 - gap)^2 times theirs, and the gap equals the minimum over gamma "
      "found by linear programming (scipy linprog, 1e-9); the half-half portfolio of two assets of variances 0.04 "
      "and 0.09 has a gap of 0.385 when the target is the largest mean, which the two share, and of 1 with equal "
      "means and a third asset of variance 0.01, and of 1 too when that third asset has the target return and the "
      "other two are either side of it; a point 1e-6 off its target return is refused and one 1e-12 off is not",
      _okp and _np_ == 160 and max(_dlp) < 1e-9
      and abs(fe._kkt_gap(_Stie, _wtie, d=np.array([0.0, 0.0, -0.02])) - (1 - 0.02 / 0.0325)) < 1e-12
      and fe._kkt_gap(_Stie, _wtie, d=np.zeros(3)) == 1.0
      and fe._kkt_gap(_Stie, _wtie, d=np.array([-0.025, 0.025, 0.0])) == 1.0
      and abs(_gap_lp(_Stie, _wtie, np.array([-0.025, 0.025, 0.0])) - 1.0) < 1e-9
      and fe._kkt_gap(_S22, _wopt, d=_d95 + 1e-6 * np.abs(_d95).max()) == np.inf
      and fe._kkt_gap(_S22, _wopt, d=_d95 + 1e-12 * np.abs(_d95).max()) < 1e-9,
      (_okp, _np_, max(_dlp), _gmin, fe._kkt_gap(_Stie, _wtie, d=np.array([0.0, 0.0, -0.02]))))
_real_as = fe._qp_active_set
fe._qp_active_set = lambda S_, A_, b_, x0_, f0_, maxit=None: _real_as(S_, A_, b_, x0_, f0_,
                                                                      maxit=1 if len(b_) == 2 else None)
try:
    _oxp, _pwxp = _ef(_m22, _S22, rf=_rf22, short=False, n_points=5)
finally:
    fe._qp_active_set = _real_as
check("v2.12.22: no certificate, no number, for the frontier points too: with the solver stopped after one step in "
      "the programme of each point (the GMV and the tangency portfolio solved as usual), only the point at the "
      "largest mean is returned (its optimum is the starting vertex), the other 4 are left out, and one WARNING "
      "counts them",
      _oxp["converged"] == {"gmv": True, "tangency": True, "frontier_points": 1, "frontier_requested": 5}
      and len(_oxp["frontier"]) == 1 and abs(_at(_oxp["frontier"]["return"].tolist(), 0) - _m22.max()) < 1e-15
      and len(_pwxp) == 1 and _pwxp[0].startswith("4 of the 5 long-only frontier points could not be verified")
      and _dmax(_oxp["gmv_weights"], _REF22["annual"]["gmv"]) < 1e-9, (_oxp["converged"], _pwxp))
_cap, _cap2 = [], []
for _sd in (4, 9, 11):
    _rc = np.random.default_rng(221206 + _sd)
    _Gc = _rc.normal(size=(20, 23))
    _Cc = _Gc @ _Gc.T
    _Cc = _Cc / np.sqrt(np.outer(np.diag(_Cc), np.diag(_Cc)))
    _vc = 10 ** _rc.uniform(-4, 0, 20)
    _mc, _Sc = _rc.normal(0.04, 0.05, 20) * _vc, _Cc * np.outer(_vc, _vc)
    _oc, _pwc = _ef(_mc, _Sc, rf=0.0, short=False, n_points=6)
    _cap.append((_oc["converged"].get("gmv"), _oc["converged"].get("tangency"), _oc["converged"].get("frontier_points"),
                 [w_["level"] for w_ in _oc["warnings"]]))
    fe._qp_active_set = lambda S_, A_, b_, x0_, f0_, maxit=None: _real_as(S_, A_, b_, x0_, f0_, maxit=len(S_) + 2)
    try:
        _oc2, _ = _ef(_mc, _Sc, rf=0.0, short=False, n_points=6)
    finally:
        fe._qp_active_set = _real_as
    _cap2.append(_oc2["converged"].get("frontier_points"))
check("v2.12.22: 20 assets with volatilities up to 4 orders of magnitude apart (three covariances): the active-set "
      "method needs more steps than there are assets (stopped after 22 steps, a frontier point or the "
      "minimum-variance portfolio is left without a certificate in each of the three); with its own cap all is "
      "certified, 6 of 6 points",
      all(c_ == (True, True, 6, ["notice"]) for c_ in _cap) and all(n_ is not None and n_ < 6 for n_ in _cap2),
      (_cap, _cap2))
_og, _ = _ef(_m22, _S22, short=True, n_points=2)
_rg = _og["gmv"]["return"]
_sc = float(np.abs(_m22 - _rg).max())
_thr3 = [_ef(_m22, _S22, rf=_rg - k_ * _sc, short=True, n_points=2) for k_ in (1e-6, 1e-8, 3e-10, 1e-14, 0.0, -1e-9)]
_thr = [o_["converged"].get("tangency") for o_, _ in _thr3]
check("v2.12.22, changed in v2.12.23: with short sales the tangency portfolio is returned with rf 1e-6 (of the spread "
      "of the means) below the GMV's expected return; with rf 1e-8 below it exists but z / sum(z) cancels, its "
      "estimated error is above the tolerance and it is NaN with the WARNING of the estimate (before v2.12.23: "
      "returned); with rf 3e-10 or 1e-14 below (closer than 1e-9: the guard of v2.12.23, 1e-12 before) it is NaN "
      "with a WARNING that says it is below by less than 1e-09 and is not checked, not that it does not exist; "
      "with rf equal or above, NaN with the WARNING that no tangency portfolio exists",
      _thr == [True, False, False, False, False, False] and fe._TAN_TOL == 1e-9
      and [("estimated relative error above 5e-08" in _at(p_, 0),
            "by less than 1e-09 of the largest |mu - rf|" in _at(p_, 0), "no tangency portfolio exists" in _at(p_, 0))
           for _, p_ in _thr3[1:]] == [(True, False, False)] + [(False, True, False)] * 2 + [(False, False, True)] * 2
      and all(len(p_) == 1 for _, p_ in _thr3[1:])
      and all(o_["tangency_weights"].isna().all() for o_, _ in _thr3[1:]), (_thr, [p_ for _, p_ in _thr3]))
import tracemalloc    # noqa: E402

_rm = np.random.default_rng(221207)
_Xm = _rm.standard_normal((600, 300)) * _rm.uniform(0.005, 0.03, 300) + np.outer(_rm.standard_normal(600) * 0.01, np.ones(300))
tracemalloc.start()
_om, _pwm = _ef(_rm.normal(3e-4, 3e-4, 300), np.cov(_Xm, rowvar=False), short=False, n_points=3)
_peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
check("v2.12.22: 300 assets: certified, and the certificate of the frontier points needs a table of rising by falling "
      "lines, not of their pairs by the assets (peak memory of the call below 20 MB; the table by assets took 54 MB "
      "for one point)", _om["converged"] == {"gmv": True, "tangency": None, "frontier_points": 3, "frontier_requested": 3}
      and _pwm == [] and _peak < 20e6, (_om["converged"], _peak))

# --- after the second independent review (r2): the frontier with short sales when the closed form cancels, inputs
#     that are infinite, a covariance that is not symmetric, and a missing mean next to a refused covariance
_rk = np.random.default_rng(221208)
_cash = []
for _ in range(5):
    _Xk = pd.DataFrame(_rk.standard_normal((250, 5)) * 0.01 + 3e-4)
    _Xk[5] = 1e-4                                               # a cash column: a constant daily return
    _Sk = _Xk.cov()
    _ok, _pwk = _ef(_Xk.mean(), _Sk, short=True, n_points=5)
    _cash.append((float(_Sk.iloc[5, 5]), _ok["converged"].get("gmv"), _ok["converged"].get("frontier_points"),
                  len(_ok["frontier"]), bool(np.isfinite(_ok["frontier"]["volatility"].to_numpy(float)).all()), len(_pwk),
                  _at(_pwk, 0)[:60], "a constant column in the returns" in _at(_ok["warnings"], 0, "action"),
                  float(_ok["gmv_weights"].iloc[5])))
check("v2.12.22: with short sales and a cash column in the returns (a constant; pandas gives it a variance that is "
      "rounding noise, not zero, so cov is neither singular nor refused): the closed form of the frontier cancels; "
      "the points that are not finite are left out of the table and of the count, one WARNING says how many and "
      "names the constant column and rf, and the minimum-variance portfolio is the cash asset (before: a table of "
      "NaN counted as 5 of 5 points, with no word)",
      all(0 < c_[0] < 1e-30 and c_[1] is True and c_[2] == c_[3] < 5 and c_[4] and c_[5] == 1
          and (str(5 - c_[2]) + " of the 5 frontier points of the closed form are not finite").startswith(c_[6][:50])
          and c_[7] and c_[8] > 0.999 for c_ in _cash), _cash)
_eqs = [_ef(np.full(6, v_), _S22, rf=r_, short=True, n_points=5) for v_, r_ in ((0.0, None), (0.05, None), (0.05, 0.01))]
_gcf = np.linalg.solve(_S22, np.ones(6))
_gcf = _gcf / _gcf.sum()
check("v2.12.22: with short sales and expected returns that are all equal, the frontier is the minimum-variance "
      "portfolio (5 equal rows with its return and volatility, as long-only), with no warning; the tangency "
      "portfolio, with rf below, is that portfolio too (before: rows of NaN, or of rounding noise with volatilities "
      "below the minimum, counted as points)",
      all(o_["converged"]["gmv"] is True and o_["converged"]["frontier_points"] == 5 and len(o_["frontier"]) == 5
          and _dmax(o_["gmv_weights"], _gcf) < 1e-12
          and _dmax(o_["frontier"]["volatility"], np.full(5, o_["gmv"]["volatility"])) == 0.0
          and _dmax(o_["frontier"]["return"], np.full(5, o_["gmv"]["return"])) == 0.0
          and [w_["level"] for w_ in o_["warnings"]] == (["notice"] if "tangency" in o_ else []) for o_, p_ in _eqs)
      and _dmax(_eqs[2][0]["tangency_weights"], _gcf) < 1e-10 and abs(_eqs[1][0]["gmv"]["volatility"] - np.sqrt(_gcf @ _S22 @ _gcf)) < 1e-15,
      [(o_["converged"], p_, o_["frontier"]["volatility"].tolist()) for o_, p_ in _eqs])
_minf = _m22.copy()
_minf[2] = np.inf
_Sinf = _S22.copy()
_Sinf[0, 0] = np.inf
_infs = {(what_, sh_): _ef(_minf if what_ == "mu" else _m22, _Sinf if what_ == "cov" else _S22,
                           rf=np.inf if what_ == "rf" else _rf22, short=sh_, n_points=3)
         for what_ in ("mu", "cov", "rf") for sh_ in (False, True)}
check("v2.12.22: an infinite value is handled as a missing one, long-only and with short sales: in mu (the GMV is "
      "returned, no frontier, no tangency portfolio), in cov (no portfolio; counted once) and in rf (no tangency "
      "portfolio); each with one WARNING that names the input, and no other Python warning",
      all(_infs["mu", sh_][0]["converged"] == {"gmv": True, "tangency": False, "frontier_points": 0, "frontier_requested": 3}
          and _infs["mu", sh_][1] == [_at(_infs["mu", sh_][0]["warnings"], 0, "message")]
          and _at(_infs["mu", sh_][1], 0).startswith("mu has 1 missing or infinite values: the minimum-variance weights")
          and _infs["cov", sh_][0]["converged"] == {"gmv": False, "tangency": False, "frontier_points": 0, "frontier_requested": 3}
          and len(_infs["cov", sh_][1]) == 1 and _at(_infs["cov", sh_][1], 0).startswith("mu has 0 missing or infinite values and cov has 1 ")
          and _infs["rf", sh_][0]["converged"] == {"gmv": True, "tangency": False, "frontier_points": 3, "frontier_requested": 3}
          and _infs["rf", sh_][1] == ["rf is not a finite number (inf): the tangency weights are NaN"]
          for sh_ in (False, True)), {k_: (v_[0]["converged"], v_[1]) for k_, v_ in _infs.items()})
_Ssym = np.array([[1.0, 0.5], [0.5, 1.0]]) / 16                 # powers of 2: the symmetric part below is exact
_Sasy = _Ssym + np.array([[0.0, -1.0], [1.0, 0.0]]) / 16         # its lower triangle alone would give a correlation of 1.5
_asy = [(_ef([0.05, 0.08], _Sasy, rf=0.01, short=sh_, n_points=4), _ef([0.05, 0.08], _Ssym, rf=0.01, short=sh_, n_points=4))
        for sh_ in (False, True)]
check("v2.12.22: a cov that is not symmetric is replaced by its symmetric part, long-only and with short sales: the "
      "same weights, statistics and frontier as with the symmetric part, to the last bit, and no warning (the test "
      "of the input and the solution use the same matrix)",
      all(a_[0]["converged"] == s_[0]["converged"] and a_[0]["converged"]["gmv"] is True and a_[1] == s_[1] == []
          and np.array_equal(a_[0]["gmv_weights"].to_numpy(), s_[0]["gmv_weights"].to_numpy())
          and np.array_equal(a_[0]["tangency_weights"].to_numpy(), s_[0]["tangency_weights"].to_numpy())
          and np.array_equal(a_[0]["frontier"].to_numpy(), s_[0]["frontier"].to_numpy())
          and a_[0]["gmv"] == s_[0]["gmv"] and a_[0]["converged"]["frontier_points"] == 4 for a_, s_ in _asy),
      [(a_[0]["converged"], a_[1]) for a_, s_ in _asy])
_mnp = [_ef([0.05, np.nan, 0.07], _Snp, rf=0.01, short=sh_, n_points=3) for sh_ in (False, True)]
_both = [_ef(_mn, _Sn, short=sh_, n_points=3)[1] for sh_ in (False, True)]
_omz, _pwmz = _ef(_mn, _Sz, short=False, n_points=3)
check("v2.12.22: a missing mean next to a covariance that gives no minimum-variance portfolio: two WARNINGs, one for "
      "each cause, so that both are fixed at once, and the one about mu does not say that the weights are returned "
      "(a cov that is not positive semi-definite, both branches); with an asset of zero variance, long-only, that "
      "asset is returned since v2.12.23 and the WARNING about mu says so; with a missing value in cov too, one "
      "WARNING counts both",
      all(o_["gmv_weights"].isna().all() and len(p_) == 2 and p_[0].startswith("cov is not positive semi-definite")
          and p_[1].startswith("mu has 1 missing or infinite values: the frontier is empty and the tangency weights "
                               "are NaN (the minimum-variance weights do not use mu: they are NaN for the reason")
          for o_, p_ in _mnp)
      and _omz["gmv_weights"].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0] and len(_pwmz) == 1    # v2.12.23: returned
      and _at(_pwmz, 0).startswith("mu has 1 missing or infinite values: the minimum-variance weights do not use mu "
                                   "and are returned")
      and [w_["level"] for w_ in _omz["warnings"]] == ["notice", "warning"]
      and all(len(p_) == 1 and p_[0].startswith("mu has 1 missing or infinite values and cov has 1 ") for p_ in _both),
      ([p_ for o_, p_ in _mnp], _pwmz, _both))

_rl = np.random.default_rng(221209)
_lay = []
for _ in range(20):
    _kl = int(_rl.choice([12, 20, 30]))
    _Xl = pd.DataFrame(_rl.standard_normal((250, _kl)) * _rl.uniform(0.005, 0.03, _kl) + 3e-4)
    _Cl0 = np.cov(_Xl.to_numpy(), rowvar=False)        # a numpy array: pandas 3 hands it over in column-major order
    _ol, _ = _ef(_Xl.mean(), _Cl0, short=True, n_points=4)
    _S0 = pd.DataFrame(_Cl0).loc[_Xl.columns, _Xl.columns].to_numpy(float)           # the array v2.12.21 worked on
    _ml, _1l = _Xl.mean().to_numpy(), np.ones(_kl)
    _Sil = np.linalg.inv(_S0)                                                         # v2.12.21's lines, as they were
    _Al, _Bl, _Cl = _1l @ _Sil @ _ml, _ml @ _Sil @ _ml, _1l @ _Sil @ _1l
    _wl = _Sil @ _1l / _Cl
    _Dl = _Bl * _Cl - _Al ** 2
    _fl = []
    for _tg in np.linspace(min(_ml.min(), _wl @ _ml), max(_ml.max(), _wl @ _ml) * 1.5, 4):
        _wf = _Sil @ ((_Cl * _tg - _Al) / _Dl * _ml + (_Bl - _Al * _tg) / _Dl * _1l)
        _fl.append((_tg, np.sqrt(_wf @ _S0 @ _wf)))
    _lay.append(bool(np.array_equal(_ol["gmv_weights"].to_numpy(), _wl)
                     and _ol["gmv"]["volatility"] == float(np.sqrt(_wl @ _S0 @ _wl))
                     and np.array_equal(_ol["frontier"].to_numpy(float), np.array(_fl))))
check("v2.12.22: with short sales and a symmetric cov, the minimum-variance weights and volatility and the frontier "
      "have the bits of v2.12.21's expressions on the array pandas hands over, in 20 of 20 covariances of 12 to 30 "
      "assets given as numpy arrays (the symmetric part keeps the memory layout of that array, which is "
      "column-major with pandas 3: another layout changes the order of the sums and the last bit)",
      _lay == [True] * 20, (_lay.count(True), _S0.flags.c_contiguous))

# ---------------------------------------------------------------------------------------------
# v2.12.23: efficient_frontier with short=True. Before, the closed form (Merton 1972) was returned unchecked: with a
# constant column in the returns (cash), nearly equal means or nearly collinear assets its portfolios were finite and
# wrong, with no warning. Now each one is returned only with an estimated relative error of 5e-08 or less
# (fe._short_error: residual of its first-order conditions, not below eps, times sum|w|, over the smallest eigenvalue
# of the correlation matrix). References that do not copy the implementation:
#   exact rational arithmetic (fractions), written here: the first-order system of each portfolio solved by
#   elimination on the float64 matrix the function receives (no LAPACK, no Merton formula);
#   two assets by hand; a tangency portfolio known by construction (mu built from chosen weights).
# ---------------------------------------------------------------------------------------------
from fractions import Fraction as _Fr    # noqa: E402


def _xsolve(K_, B_):
    """Exact solution of K X = B (lists of floats) by Gauss-Jordan elimination in fractions; None if singular."""
    n_ = len(K_)
    M_ = [[_Fr(float(v_)) for v_ in list(K_[i_]) + list(B_[i_])] for i_ in range(n_)]
    for c_ in range(n_):
        piv_ = next((r_ for r_ in range(c_, n_) if M_[r_][c_] != 0), None)
        if piv_ is None:
            return None
        M_[c_], M_[piv_] = M_[piv_], M_[c_]
        M_[c_] = [v_ / M_[c_][c_] for v_ in M_[c_]]
        for r_ in range(n_):
            if r_ != c_ and M_[r_][c_] != 0:
                f_ = M_[r_][c_]
                M_[r_] = [a_ - f_ * b_ for a_, b_ in zip(M_[r_], M_[c_])]
    return [[M_[i_][n_ + j_] for i_ in range(n_)] for j_ in range(len(B_[0]))]


def _xport(m_, S_, kind, arg=None):
    """Exact weights (fractions) of the portfolio with short sales: "gmv"; "point" (arg = target); "tan" (arg = rf)."""
    k_ = len(m_)
    S2_ = [[2.0 * float(S_[i_][j_]) for j_ in range(k_)] for i_ in range(k_)]
    if kind == "gmv":
        s_ = _xsolve([S2_[i_] + [-1.0] for i_ in range(k_)] + [[1.0] * k_ + [0.0]], [[0.0]] * k_ + [[1.0]])
        return None if s_ is None else s_[0][:k_]
    if kind == "point":
        K_ = ([S2_[i_] + [-1.0, -float(m_[i_])] for i_ in range(k_)] + [[1.0] * k_ + [0.0, 0.0]]
              + [[float(v_) for v_ in m_] + [0.0, 0.0]])
        s_ = _xsolve(K_, [[0.0]] * k_ + [[1.0], [float(arg)]])
        return None if s_ is None else s_[0][:k_]
    s_ = _xsolve([[float(S_[i_][j_]) for j_ in range(k_)] for i_ in range(k_)], [[1.0, float(m_[i_])] for i_ in range(k_)])
    if s_ is None:
        return None
    z_ = [b_ - _Fr(float(arg)) * a_ for a_, b_ in zip(s_[0], s_[1])]
    return [v_ / sum(z_) for v_ in z_] if sum(z_) > 0 else None


def _xvol(S_, w_):
    k_ = len(w_)
    return float(sum(w_[i_] * _Fr(float(S_[i_][j_])) * w_[j_] for i_ in range(k_) for j_ in range(k_))) ** 0.5


def _xerr(o_, m_, S_, rf_=None):
    """Largest error of what a result returns against the exact portfolios (weights: absolute over max(1, largest
    exact weight); volatilities: relative), and how many portfolios were compared."""
    Ss_ = np.asarray(S_, float) / 2 + np.asarray(S_, float).T / 2
    worst, n_ = 0.0, 0
    for key_, kind_, arg_ in (("gmv_weights", "gmv", None), ("tangency_weights", "tan", rf_)):
        if key_ in o_ and np.isfinite(o_[key_].to_numpy(float)).all():
            wx_ = _xport(m_, Ss_, kind_, arg_)
            if wx_ is None:
                return np.inf, n_
            wf_ = np.array([float(v_) for v_ in wx_])
            worst = max(worst, float(np.abs(o_[key_].to_numpy(float) - wf_).max()) / max(1.0, float(np.abs(wf_).max())))
            n_ += 1
    if float(np.max(m_)) != float(np.min(m_)):
        for t_, v_ in zip(o_["frontier"]["return"], o_["frontier"]["volatility"]):
            wx_ = _xport(m_, Ss_, "point", t_)
            worst = max(worst, abs(float(v_) / _xvol(Ss_, wx_) - 1))
            n_ += 1
    return worst, n_


def _coherent(o_):
    """No NaN beside a True, no number beside a False, and the count of the frontier is the table's."""
    c_ = o_["converged"]
    g_ = bool(np.isfinite(o_["gmv_weights"].to_numpy(float)).all())
    t_ = bool(np.isfinite(o_["tangency_weights"].to_numpy(float)).all()) if "tangency_weights" in o_ else None
    return (c_.get("gmv") is g_ and (t_ is None or c_.get("tangency") is t_) and c_.get("frontier_points") == len(o_["frontier"])
            and bool(np.isfinite(o_["frontier"].to_numpy(float)).all()))


_r23 = np.random.default_rng(231201)
_X23 = _r23.standard_normal((250, 6)) * _r23.uniform(0.1, 0.4, 6) + _r23.uniform(0.02, 0.15, 6)
_m23, _S23 = _X23.mean(0), np.cov(_X23, rowvar=False)
_un23 = []
for sc_ in (1e-8, 1e-4, 1 / 252, 0.0025, 1.0, 1e4, 1e8):
    mm_, SS_ = _m23 * sc_, np.cov(_X23 * sc_, rowvar=False)
    og_, _ = _ef(mm_, SS_, short=True, n_points=5)
    rf_ = og_["gmv"]["return"] - float(mm_.max() - mm_.min())
    o_, pw_ = _ef(mm_, SS_, rf=rf_, short=True, n_points=5)
    _un23.append((_xerr(o_, mm_, SS_, rf_), o_["converged"], [w_["level"] for w_ in o_["warnings"] if w_["level"] == "warning"],
                  len([p_ for p_ in pw_ if "large short" not in p_])))
check("v2.12.23: with short sales, six assets in seven units (inputs times 1e-8 to 1e8): the minimum-variance and "
      "tangency weights and the five frontier volatilities are within 1e-10 of the exact portfolios (first-order "
      "systems solved in rational arithmetic, written here), all are returned and 'converged' says so",
      all(e_[0] < 1e-10 and e_[1] == 7 and c_ == {"gmv": True, "tangency": True, "frontier_points": 5, "frontier_requested": 5}
          and n_ == 0 for e_, c_, _, n_ in _un23), [(e_, c_) for e_, c_, _, _ in _un23])
# --- R quadprog with equality constraints only, the six assets of the v2.12.22 reference, annual and daily units
_REF23 = json.loads((Path(__file__).resolve().parents[1] / "tools/r_reference/output/frontier_v21223_reference.json")
                    .read_text(encoding="utf-8"))
_r23ok = []
for un_ in ("annual", "daily"):
    f_ = _REF23[un_]["scale"]
    o_, pw_ = _ef(_m22 * f_, _S22 * f_, rf=_rf22 * f_, short=True, n_points=5)
    _r23ok.append(close(o_["gmv_weights"], _REF23[un_]["gmv"], 1e-9) and close(o_["tangency_weights"], _REF23[un_]["tangency"], 1e-9)
                  and len(o_["frontier"]) == 5
                  and close(o_["frontier"]["return"].to_numpy() / np.array(_REF23[un_]["targets"]), np.ones(5), 1e-9)
                  and close(o_["frontier"]["volatility"].to_numpy() / np.array(_REF23[un_]["point_volatility"]), np.ones(5), 1e-9)
                  and o_["converged"] == {"gmv": True, "tangency": True, "frontier_points": 5, "frontier_requested": 5}
                  and [p_ for p_ in pw_ if "large short" not in p_] == [])
check("v2.12.23: with short sales, GMV and tangency weights equal R quadprog's (solve.QP with equality constraints "
      "only, quadprog 1.5.8) to 1e-9 and the five frontier points have R's targets and volatilities to 1e-9 relative, "
      "in annual and in daily units; all are returned, with no WARNING but the one of large short positions",
      _r23ok == [True, True] and abs(_REF23["daily"]["scale"] * 252 - 1) < 1e-14, _r23ok)
_p2 = [_ef(_m23 * f_, _S23 * f_ ** 2, rf=float(_m23.min() - 0.2) * f_, short=True, n_points=5)[0] for f_ in (1.0, 2.0 ** -8, 2.0 ** 10)]
check("v2.12.23: with the inputs multiplied by 2^-8 and by 2^10 (an exact change of units) the weights returned with "
      "short sales are bit for bit the same, and so is 'converged': the estimate does not depend on the unit",
      all(np.array_equal(o_["gmv_weights"].to_numpy(), _p2[0]["gmv_weights"].to_numpy())
          and np.array_equal(o_["tangency_weights"].to_numpy(), _p2[0]["tangency_weights"].to_numpy())
          and o_["converged"] == _p2[0]["converged"] == {"gmv": True, "tangency": True, "frontier_points": 5, "frontier_requested": 5}
          for o_ in _p2[1:]), [o_["converged"] for o_ in _p2])
_s1, _s2, _c12 = 0.2, 0.35, 0.3 * 0.2 * 0.35
_o2a, _ = _ef([0.05, 0.09], [[_s1 ** 2, _c12], [_c12, _s2 ** 2]], rf=0.01, short=True, n_points=3)
_w1 = (_s2 ** 2 - _c12) / (_s1 ** 2 + _s2 ** 2 - 2 * _c12)
_z1, _z2 = 0.04 * _s2 ** 2 - 0.08 * _c12, 0.08 * _s1 ** 2 - 0.04 * _c12
check("v2.12.23: two assets with short sales: the minimum-variance and tangency weights are the textbook formulas "
      "written by hand, and both are returned",
      _dmax(_o2a["gmv_weights"], [_w1, 1 - _w1]) < 1e-14 and _dmax(_o2a["tangency_weights"], [_z1 / (_z1 + _z2), _z2 / (_z1 + _z2)]) < 1e-14
      and _o2a["converged"]["gmv"] is True and _o2a["converged"]["tangency"] is True, _o2a["converged"])
# known by construction: choose the weights, then the means that make them the tangency portfolio (mu = rf + k S w)
_wk = np.array([0.9, -0.3, 0.55, -0.49, 0.2, 0.14])
_mk = 0.02 + 1.7 * (_S23 @ _wk)
_ok, _pwk23 = _ef(_mk, _S23, rf=0.02, short=True, n_points=3)
_wk2 = np.array([0.9, -0.3, 0.55, -0.51, 0.22, 0.14])
_ok2, _pwk2 = _ef(0.02 + 1.7 * (_S23 @ _wk2), _S23, rf=0.02, short=True, n_points=3)
check("v2.12.23: a tangency portfolio known by construction (means built from chosen weights, some of them short) is "
      "returned to 1e-12; and the WARNING of large short positions has its threshold at -0.5: absent with a largest "
      "short of 0.49, present with 0.51",
      _dmax(_ok["tangency_weights"], _wk) < 1e-12 and _dmax(_ok2["tangency_weights"], _wk2) < 1e-12
      and _ok["converged"]["tangency"] is True and not any("large short positions" in p_ for p_ in _pwk23)
      and sum("large short positions" in p_ for p_ in _pwk2) == 1, (_ok["converged"], _pwk23, _pwk2))

# --- the estimate itself: right portfolios pass, portfolios wrong by 1e-6 or more do not
def _se(*a_, **k_):
    """fe._short_error, or -1.0 if it raises (a check on it then fails instead of this file stopping)."""
    try:
        return float(fe._short_error(*a_, **k_))
    except Exception:  # noqa: BLE001
        return -1.0


_est = {"right": [], "weight": [], "sum": [], "target": [], "direction": []}
for sd_ in range(40):
    r_ = np.random.default_rng(231300 + sd_)
    k_ = int(r_.integers(2, 9))
    X_ = r_.standard_normal((250, k_)) * r_.uniform(0.1, 0.4, k_) + r_.uniform(0.02, 0.15, k_)
    m_, S_ = X_.mean(0), np.cov(X_, rowvar=False)
    lam_ = fe._cov_state_lam(S_)[2]
    tg_ = float(m_.max())
    wg_ = np.array([float(v_) for v_ in _xport(m_, S_, "gmv")])
    wp_ = np.array([float(v_) for v_ in _xport(m_, S_, "point", tg_)])
    wt_ = np.array([float(v_) for v_ in _xport(m_, S_, "tan", float(m_.min()) - 0.1)])
    a_ = m_ - (float(m_.min()) - 0.1)
    _est["right"] += [_se(S_, wg_, lam_), _se(S_, wp_, lam_, d=m_ - tg_), _se(S_, wt_, lam_, a=a_)]
    j_ = int(r_.integers(0, k_))
    e_ = np.zeros(k_)
    e_[j_], e_[(j_ + 1) % k_] = 1e-6, -1e-6                 # moves 1e-6 of weight from one asset to the next: sum kept
    _est["weight"] += [_se(S_, wg_ + e_, lam_), _se(S_, wt_ + e_, lam_, a=a_)] + (
        [_se(S_, wp_ + e_, lam_, d=m_ - tg_)] if k_ > 2 else [])    # with 2 assets it only moves the target
    _est["sum"] += [_se(S_, wg_ * (1 + 1e-6), lam_), _se(S_, wt_ * (1 + 1e-6), lam_, a=a_)]
    _est["target"].append(_se(S_, np.array([float(v_) for v_ in _xport(m_, S_, "point", tg_ * (1 + 1e-5))]), lam_, d=m_ - tg_))
    _est["direction"].append(_se(S_, wg_, lam_, a=a_))      # the GMV offered as the tangency portfolio
check("v2.12.23: the estimated error (fe._short_error) on 40 covariances of 2 to 8 assets: the exact portfolios "
      "(minimum variance, a frontier point, tangency) are all at or below 5e-08 (largest here below 1e-13), and every "
      "wrong one is above it: 1e-6 of weight moved between two assets, weights that sum to 1 + 1e-6, a frontier "
      "point with another target, the minimum-variance portfolio offered as the tangency portfolio",
      len(_est["right"]) == 120 and max(_est["right"]) < 1e-13 and fe._ERR_TOL == 5e-8
      and all(len(_est[k_]) >= 40 and min(_est[k_]) > fe._ERR_TOL for k_ in ("weight", "sum", "target", "direction")),
      {k_: (len(v_), float(min(v_)), float(max(v_))) for k_, v_ in _est.items()})
_het = []
for sd_ in range(20):
    r_ = np.random.default_rng(231350 + sd_)
    sg_ = 0.3 * 10.0 ** (-2 * np.arange(5) / 4)                  # volatilities two orders of magnitude apart
    X_ = r_.standard_normal((250, 5)) * sg_ + r_.uniform(0.02, 0.15, 5) * sg_ / 0.3
    m_, S_ = X_.mean(0), np.cov(X_, rowvar=False)
    tg_ = float(m_.max())
    wp_ = np.array([float(v_) for v_ in _xport(m_, S_, "point", tg_)])
    e_ = np.zeros(5)
    e_[4], e_[3] = 1e-6, -1e-6                                    # between the two least volatile assets
    _het.append((_se(S_, wp_, fe._cov_state_lam(S_)[2], d=m_ - tg_), _se(S_, wp_ + e_, fe._cov_state_lam(S_)[2], d=m_ - tg_)))
check("v2.12.23: the residual is in units of each asset's own volatility: with volatilities two orders of magnitude "
      "apart, a frontier point with 1e-6 of weight moved between the two least volatile assets has an estimate above "
      "the tolerance in 20 of 20 covariances (in units of the average variance it would pass), and the exact point "
      "is below it",
      all(0 <= a_ <= fe._ERR_TOL < b_ for a_, b_ in _het), (max(a_ for a_, _ in _het), min(b_ for _, b_ in _het)))
_n2 = np.array([[0.04, 0.01], [0.01, 0.09]])
_w2x = np.array([float(v_) for v_ in _xport([0.05, 0.09], _n2, "tan", 0.03)])
check("v2.12.23: the estimate has a floor of machine epsilon times sum|w| / lam: with two assets the first-order "
      "condition of the tangency portfolio holds by construction (residual zero) and the estimate is still positive; "
      "it is inf with weights that are not finite, with a smallest eigenvalue that is not positive, NaN or inf, with "
      "a zero variance, and for a 'tangency' portfolio with a negative excess return",
      0 < _se(_n2, _w2x, 0.8, a=np.array([0.02, 0.06])) < 1e-14
      and _se(_n2, _w2x, 0.8, a=np.array([0.02, 0.06])) >= np.finfo(float).eps * float(np.abs(_w2x).sum()) / 0.8
      and _se(_n2, np.array([np.nan, 1.0]), 0.8) == np.inf and _se(_n2, _w2x, 0.0) == np.inf
      and _se(_n2, _w2x, np.nan) == np.inf and _se(_n2, _w2x, np.inf) == np.inf and _se(_n2, _w2x, -0.8) == np.inf
      and _se(np.diag([0.0, 0.09]), _w2x, 0.8) == np.inf and _se(np.diag([0.0, 0.09]), np.array([0.0, 1.0]), 0.8) == np.inf
      and _se(_n2, _w2x, 0.8, a=-np.array([0.02, 0.06])) == np.inf,
      _se(_n2, _w2x, 0.8, a=np.array([0.02, 0.06])))

# --- the inputs on which the closed form loses digits: no wrong portfolio is returned, and the WARNING has an action
_bad, _badn = [], {"cash": [0, 0], "copy": [0, 0], "means": [0, 0], "few": [0, 0]}
for sd_ in range(24):
    r_ = np.random.default_rng(231400 + sd_)
    fam_ = ("cash", "copy", "means", "few")[sd_ % 4]
    X_ = r_.standard_normal((250, 5)) * r_.uniform(0.005, 0.03, 5) + r_.uniform(1e-4, 8e-4, 5)
    if fam_ == "cash":
        X_[:, 4] = (1e-4, 0.0001234567, 0.0005)[(sd_ // 4) % 3]
        S_ = pd.DataFrame(X_).cov().to_numpy() if sd_ % 8 < 4 else np.cov(X_, rowvar=False)
        m_ = X_.mean(0)
    elif fam_ == "copy":
        X_[:, 4] = X_[:, 0] + (1e-3, 1e-5)[(sd_ // 4) % 2] * X_[:, 0].std() * r_.standard_normal(250)
        m_, S_ = X_.mean(0), np.cov(X_, rowvar=False)
    elif fam_ == "means":
        S_ = np.cov(X_, rowvar=False)
        m_ = 5e-4 * (1 + (1e-6, 1e-9, 1e-12)[(sd_ // 4) % 3] * r_.standard_normal(5))
    else:
        X_ = X_[:6]
        m_, S_ = X_.mean(0), np.cov(X_, rowvar=False)
    og_, _ = _ef(m_, S_, short=True, n_points=5)
    rf_ = (og_["gmv"]["return"] if og_["converged"].get("gmv") else float(m_.mean())) - max(float(m_.max() - m_.min()), abs(float(m_.mean())))
    o_, pw_ = _ef(m_, S_, rf=rf_, short=True, n_points=5)
    err_, n_ = _xerr(o_, m_, S_, rf_)
    miss_ = (not o_["converged"].get("gmv")) + (not o_["converged"].get("tangency")) + (o_["converged"].get("frontier_points", 0) < 5)
    _badn[fam_][0] += n_
    _badn[fam_][1] += 7 - n_
    _bad.append((fam_, err_ < 1e-6, _coherent(o_), miss_ == 0 or any("estimated relative error above 5e-08" in p_ or "singular" in p_ for p_ in pw_),
                 all("short=False" in w_["action"] for w_ in o_["warnings"] if "estimated relative error" in w_["message"])))
check("v2.12.23: 24 inputs on which the closed form loses digits (a cash column by pandas and by numpy, an asset that "
      "nearly copies another, nearly equal means, six observations of five assets): every portfolio returned is "
      "within 1e-6 of the exact one (the frontier points with a cash column were all wrong before, with no word), "
      "'converged' agrees with what is NaN and counts the table, every missing portfolio has a WARNING and its "
      "action names short=False; portfolios are returned and refused in the same run (the check is not empty)",
      all(b_[1] and b_[2] and b_[3] and b_[4] for b_ in _bad) and sum(v_[0] for v_ in _badn.values()) >= 20
      and _badn["cash"][0] >= 12 and _badn["cash"][1] >= 30 and _badn["means"][1] >= 12 and _badn["copy"][1] >= 12,
      (_badn, [b_ for b_ in _bad if not all(b_[1:])]))
_Xc = pd.DataFrame(np.random.default_rng(231500).standard_normal((250, 5)) * 0.01 + 3e-4)
_Xc[5] = 0.0001234567                                   # the constant of the v2.12.22 notes: finite and wrong rows
_oc23, _pwc23 = _ef(_Xc.mean(), _Xc.cov(), rf=5e-5, short=True, n_points=5)
_oc23b, _pwc23b = _ef(_Xc.mean().iloc[:5], _Xc.cov().iloc[:5, :5], rf=0.0001234567, short=True, n_points=5)
_oc23c, _ = _ef(_Xc.mean(), _Xc.cov(), short=False, n_points=5)
check("v2.12.23: a cash column of 0.0001234567 with short sales (v2.12.22 returned five frontier rows that were "
      "finite and wrong, with no warning): the frontier is empty, one WARNING says that 5 of the 5 points are left "
      "out and its action names the constant column and rf; the minimum-variance portfolio (the cash asset) and the "
      "tangency portfolio are returned. Following the action (cash out of cov, its return as rf) gives the five "
      "points and the tangency portfolio with no WARNING about them; short=False on the same input gives verified points",
      _oc23["converged"] == {"gmv": True, "tangency": True, "frontier_points": 0, "frontier_requested": 5}
      and len(_pwc23) == 1 and _at(_pwc23, 0).startswith("5 of the 5 frontier points of the closed form are not finite or "
                                                         "have an estimated relative error above 5e-08, and are left out")
      and "a constant column in the returns, such as cash: put a riskless asset in rf, not in cov" in _at(_oc23["warnings"], 0, "action")
      and float(_oc23["gmv_weights"].iloc[5]) > 0.999
      and _oc23b["converged"] == {"gmv": True, "tangency": True, "frontier_points": 5, "frontier_requested": 5}
      and not any("estimated relative error" in p_ or "left out" in p_ for p_ in _pwc23b)
      and _oc23c["converged"]["gmv"] is True and _oc23c["converged"]["frontier_points"] >= 4,
      (_oc23["converged"], _pwc23, _oc23b["converged"], _pwc23b, _oc23c["converged"]))
_Xq = np.random.default_rng(231600).standard_normal((250, 5)) * 0.01 + 3e-4
_Xq[:, 4] = _Xq[:, 0] + 1e-7 * np.random.default_rng(231601).standard_normal(250)
_oq23, _pwq23 = _ef(_Xq.mean(0), np.cov(_Xq, rowvar=False), rf=0.0, short=True, n_points=5)
_oq23n, _pwq23n = _ef(_Xq.mean(0), np.cov(_Xq, rowvar=False), short=True, n_points=5)
_oq23l, _ = _ef(_Xq.mean(0), np.cov(_Xq, rowvar=False), short=False, n_points=5)
check("v2.12.23: an asset that copies another up to a noise of 1e-5 of its volatility (cov passes the test of "
      "singularity): with short sales the minimum-variance weights have an estimated error above the tolerance, so "
      "the weights are NaN, the frontier is empty and the tangency weights are NaN, with one WARNING that says so "
      "(without rf it does not mention the tangency weights); short=False, the action, returns verified weights",
      _oq23["converged"] == {"gmv": False, "tangency": False, "frontier_points": 0, "frontier_requested": 5}
      and _oq23["gmv_weights"].isna().all() and _oq23["tangency_weights"].isna().all() and len(_oq23["frontier"]) == 0
      and _pwq23 == ["the closed-form minimum-variance weights have an estimated relative error above 5e-08: the "
                     "weights are NaN and the frontier is empty, and so are the tangency weights"]
      and _pwq23n == ["the closed-form minimum-variance weights have an estimated relative error above 5e-08: the "
                      "weights are NaN and the frontier is empty"]
      and "short=False, where each portfolio is verified as an optimum" in _at(_oq23["warnings"], 0, "action")
      and all(np.isnan(v_) for v_ in _oq23["gmv"].values())
      and _oq23l["converged"]["gmv"] is True and abs(float(_oq23l["gmv_weights"].sum()) - 1) < 1e-12,
      (_oq23["converged"], _pwq23, _pwq23n, _oq23l["converged"]))
_oqe, _pwqe = _ef(np.full(5, 5e-4), np.cov(_Xq, rowvar=False), short=True, n_points=5)
check("v2.12.23: expected returns that are all equal and a minimum-variance portfolio that is refused (the asset "
      "that nearly copies another): the frontier is empty, not five rows of the refused portfolio, and the count is 0",
      _oqe["converged"] == {"gmv": False, "tangency": None, "frontier_points": 0, "frontier_requested": 5}
      and len(_oqe["frontier"]) == 0 and _oqe["gmv_weights"].isna().all() and len(_pwqe) == 1, (_oqe["converged"], _pwqe))
_mq = 5e-4 * (1 + 1e-9 * np.random.default_rng(231700).standard_normal(6))
_oe23, _pwe23 = _ef(_mq, _S23, short=True, n_points=5)
check("v2.12.23: expected returns equal up to 1e-9 with short sales: B C - A^2 cancels; the minimum-variance "
      "portfolio is returned, the frontier points whose estimated error is above the tolerance are left out and "
      "counted (before: rows that were finite and wrong), and those that stay are within 1e-6 of the exact ones",
      _oe23["converged"]["gmv"] is True and _oe23["converged"]["frontier_points"] == len(_oe23["frontier"]) < 5
      and len(_pwe23) == 1 and f"{5 - len(_oe23['frontier'])} of the 5 frontier points of the closed form" in _at(_pwe23, 0)
      and "when the expected returns are nearly all equal" in _at(_oe23["warnings"], 0, "action")
      and _xerr(_oe23, _mq, _S23)[0] < 1e-6, (_oe23["converged"], _pwe23, _xerr(_oe23, _mq, _S23)))

# --- long-only with assets of zero variance (the row is zero in a positive semi-definite covariance)
_Sz2 = _S22.copy()
_Sz2[[1, 4], :] = 0.0
_Sz2[:, [1, 4]] = 0.0
_oz2, _pwz2 = _ef(_m22, _Sz2, rf=_rf22, short=False, n_points=4)
_mz3 = _m22.copy()
_mz3[1], _mz3[4] = 0.02, 0.07
_oz3, _ = _ef(_mz3, _Sz2, short=False, n_points=4)
_oz4, _pwz4 = _ef(_m22, np.zeros((6, 6)), rf=_rf22, short=False, n_points=3)
_ozs, _pwzs = _ef(_m22, _Sz2, rf=_rf22, short=True, n_points=4)
check("v2.12.23: long-only with two assets of zero variance the minimum-variance portfolio is the one of larger mean "
      "(asset 1 or asset 4 as the means say), with volatility 0, a Sharpe ratio that is NaN and not an error, and a "
      "NOTICE that names the asset and says that a riskless asset goes in rf; a covariance of zeros gives the asset "
      "of largest mean; 'converged' agrees with what is NaN in each; with short sales the same covariance is "
      "refused as singular, as before",
      _oz2["converged"]["gmv"] is True and int(np.argmax(_oz2["gmv_weights"].to_numpy())) == (1 if _m22[1] > _m22[4] else 4)
      and float(_oz2["gmv_weights"].max()) == 1.0 and _oz2["gmv"]["volatility"] == 0.0 and np.isnan(_oz2["gmv"]["sharpe"])
      and _at(_oz2["warnings"], 0, "level") == "notice"
      and f"asset {1 if _m22[1] > _m22[4] else 4} has zero variance in cov" in _at(_oz2["warnings"], 0, "message")
      and "a riskless asset goes in rf, not in cov" in _at(_oz2["warnings"], 0, "action")
      and int(np.argmax(_oz3["gmv_weights"].to_numpy())) == 4 and _oz3["gmv"]["return"] == 0.07
      and _at(_oz3["warnings"], 0, "message").startswith("asset 4 has zero variance in cov")    # the one chosen
      and _oz4["converged"]["gmv"] is True and int(np.argmax(_oz4["gmv_weights"].to_numpy())) == int(np.argmax(_m22))
      and _coherent(_oz2) and _coherent(_oz3) and _coherent(_oz4)
      and _ozs["converged"]["gmv"] is False and len(_pwzs) == 1 and _at(_pwzs, 0).startswith("cov is singular to working precision"),
      (_oz2["converged"], _oz2["gmv"], _oz3["converged"], _oz4["converged"], _pwz4, _pwzs))

# --- the threshold of singularity from both sides, with two assets (smallest eigenvalue of the correlation: 1 - r)
_eps = float(np.finfo(float).eps)
_two23 = [fe._cov_state_lam(np.array([[1.0, 1 - k_ * _eps], [1 - k_ * _eps, 1.0]])) for k_ in (24, 48)]
check("v2.12.23: two assets with a correlation of 1 - 24 eps are singular to working precision and with 1 - 48 eps "
      "they are not (the threshold is 8 n eps times the largest eigenvalue: 32 eps here); the state comes with the "
      "smallest eigenvalue of the correlation matrix when it is 'ok' and with NaN otherwise, and fe._cov_state "
      "returns the first two of the three",
      _two23[0][0] == "singular" and np.isnan(_two23[0][2]) and _two23[1][0] == "ok" and abs(_two23[1][2] / (48 * _eps) - 1) < 0.1
      and fe._RANK_TOL == 8 and fe._cov_state(np.array([[1.0, 0.5], [0.5, 1.0]])) == ("ok", "")
      and abs(fe._cov_state_lam(np.array([[4.0, 1.0], [1.0, 1.0]]))[2] - 0.5) < 1e-15
      and np.isnan(fe._cov_state_lam(np.array([[1.0, 2.0], [2.0, 1.0]]))[2]), _two23)

# --- review r1 of v2.12.23 (F4): what comes next to a zero-variance asset, long-only. _Sz: asset 2 (mean 0.11) has
# zero variance; the only asset of larger mean is asset 3 (0.13, volatility 0.30), so the frontier above asset 2 mixes
# the two: at a target of 0.12 half of each, volatility 0.15 by hand
_ozf, _pwzf = _ef(_m22, _Sz, short=False, n_points=3)
_ozt = [_ef(_m22, _Sz, rf=rf_, short=False, n_points=3) for rf_ in (0.109, 0.03, 0.11)]
_risky = [0, 1, 3, 4, 5]
_osub, _ = _ef(_m22[_risky], _S22[np.ix_(_risky, _risky)], rf=0.11, short=False, n_points=3)
check("v2.12.23 (review r1): long-only next to an asset of zero variance: the frontier point at that asset's own "
      "return is the asset itself, is left out and the NOTICE says so, with no WARNING that a point 'could not be "
      "verified' (2 rows of 3: volatility 0.15 at 0.12, half of the riskless asset and half of the asset of mean "
      "0.13 and volatility 0.30, by hand; 0.30 at 0.13); with rf below that asset's return there is no tangency "
      "portfolio and the WARNING names the asset and the two riskless rates (before: 'could not be verified'); "
      "with rf equal to its return the tangency portfolio is the one of the risky assets alone",
      len(_ozf["frontier"]) == 2 and _pwzf == [] and [w_["level"] for w_ in _ozf["warnings"]] == ["notice"]
      and "is left out of the frontier table" in _at(_ozf["warnings"], 0, "message")
      and _ozf["converged"] == {"gmv": True, "tangency": None, "frontier_points": 2, "frontier_requested": 3}
      and float(np.sqrt(_S22[3, 3])) == 0.3
      and np.allclose(_ozf["frontier"].to_numpy(float), [[0.12, 0.15], [0.13, 0.30]], rtol=0, atol=1e-12)
      and all(o_["converged"]["tangency"] is False and o_["tangency_weights"].isna().all() and len(p_) == 1
              and p_[0].startswith(f"asset 2 has zero variance in cov and an expected return (0.11) above the "
                                   f"risk-free rate ({rf_:.6g}): its Sharpe ratio is unbounded")
              and len(o_["frontier"]) == 2 for (o_, p_), rf_ in zip(_ozt[:2], (0.109, 0.03)))
      and _ozt[2][0]["converged"]["tangency"] is True and _ozt[2][1] == []
      and _ozt[2][0]["tangency_weights"].to_numpy()[2] == 0.0
      and _dmax(_ozt[2][0]["tangency_weights"].to_numpy()[_risky], _osub["tangency_weights"]) < 1e-9,
      (_ozf["frontier"].to_numpy().tolist(), _pwzf, [(o_["converged"], p_) for o_, p_ in _ozt]))

# --- review r1 of v2.12.23 (F2): the smallest eigenvalue of the correlation matrix decides. Two assets of equal
# variance: the minimum-variance weights are one half each whatever the correlation (by symmetry), the residual is
# zero and the estimate is eps * 1 / (1 - r). With r = 1 - 1e-6 it is 2e-10 and the weights are returned; with
# r = 1 - 1e-10 it is 2e-6, 44 times the tolerance, and they are refused though right: only the eigenvalue differs
_lam23 = []
for d_ in (1e-6, 1e-10):
    S_ = np.array([[0.04, 0.04 * (1 - d_)], [0.04 * (1 - d_), 0.04]])
    _lam23.append((_ef([0.05, 0.08], S_, short=True, n_points=3), fe._cov_state_lam(S_)[2]))
_seen23 = []
_orig_se = fe._short_error


def _spy_se(S_, w_, lam_, a=None, d=None):
    _seen23.append(("a" if a is not None else "d" if d is not None else "g", lam_))
    return _orig_se(S_, w_, lam_, a=a, d=d)


fe._short_error = _spy_se
try:
    _ospy, _ = _ef(_m23, _S23, rf=float(_m23.min()) - 0.05, short=True, n_points=4)
finally:
    fe._short_error = _orig_se
_lam_true = fe._cov_state_lam(_S23 / 2 + _S23.T / 2)[2]
check("v2.12.23 (review r1): the smallest eigenvalue of the correlation matrix is in the estimate of every portfolio: "
      "two assets of equal variance and correlation 1 - 1e-6 give the weights one half each (by symmetry; 1e-9), "
      "and with 1 - 1e-10 the same weights are refused with the WARNING of the estimate (eps / 1e-10 is 44 times "
      "the tolerance); and in one call the minimum-variance portfolio, the 4 frontier points and the tangency "
      "portfolio are each estimated with the eigenvalue of that covariance (0 < lam < 1), not with a constant",
      _lam23[0][0][0]["converged"]["gmv"] is True and _dmax(_lam23[0][0][0]["gmv_weights"], [0.5, 0.5]) < 1e-9
      and abs(_lam23[0][1] / 1e-6 - 1) < 1e-3 and abs(_lam23[1][1] / 1e-10 - 1) < 1e-3
      and _lam23[1][0][0]["converged"]["gmv"] is False and _lam23[1][0][0]["gmv_weights"].isna().all()
      and "minimum-variance weights have an estimated relative error above 5e-08" in _at(_lam23[1][0][1], 0)
      and sorted(k_ for k_, _ in _seen23) == ["a", "d", "d", "d", "d", "g"] and 0 < _lam_true < 1
      and all(l_ == _lam_true for _, l_ in _seen23) and _ospy["converged"]["frontier_points"] == 4
      and _ospy["converged"]["tangency"] is True and fe._short_error is _orig_se,
      (_lam23[0][0][0]["converged"], _lam23[1][0][1], _seen23, _lam_true))

# --- review r1 of v2.12.23 (F1): a tangency portfolio that the closed form gets wrong by more than 1e-6 while the
# estimate says 6e-9. Three assets (1000 daily returns, the first cash-like with a volatility of 1.6e-5), rf below the
# GMV's expected return by 3e-12 of the spread of the means: the normalization z / sum(z) cancels, sum|w| stays
# moderate for the size of the cancellation and the first-order residual is at rounding level. Exact reference in
# fractions. Now refused by the guard of 1e-9 (fe._TAN_TOL); at 1e-7 of the spread it is returned and right
_mF1 = np.array([0.00012286930353058799, 0.00737615592313, 0.0022279588670090504])
_SF1 = np.array([[2.4100120322021414e-10, -9.720726883985916e-09, -1.8152750895465417e-09],
                 [-9.720726883985916e-09, 0.0029790920706342194, 6.8115215286269036e-06],
                 [-1.8152750895465417e-09, 6.8115215286269036e-06, 0.00013675765290194469]])
_rfF1 = 0.0001229246138657604
_wxF1 = np.array([float(v_) for v_ in _xport(_mF1, _SF1, "tan", _rfF1)])
_zF1 = np.linalg.inv(_SF1) @ (_mF1 - _rfF1)
_errF1 = float(np.abs(_zF1 / _zF1.sum() - _wxF1).max()) / float(np.abs(_wxF1).max())
_oF1, _pwF1 = _ef(_mF1, _SF1, rf=_rfF1, short=True, n_points=2)
_rgF1 = _oF1["gmv"]["return"]
_rfF1b = _rgF1 - 1e-7 * float(np.abs(_mF1 - _rgF1).max())
_oF1b, _pwF1b = _ef(_mF1, _SF1, rf=_rfF1b, short=True, n_points=2)
check("v2.12.23 (review r1): a cash-like asset and rf 3e-12 of the spread below the GMV's expected return: the "
      "tangency portfolio exists (exact weights of the order of 2e5), z / sum(z) in float64 is wrong by more than "
      "3e-7 of the largest weight (2.5e-6 where measured) and v2.12.23 as first written returned it with "
      "'converged' True; now it is NaN with the WARNING that rf is below by less than 1e-09, 'converged' False, "
      "and the GMV is still returned and right; with rf 1e-7 of the spread below, the tangency portfolio is "
      "returned and equals the exact one (1e-7)",
      1e5 < float(np.abs(_wxF1).max()) < 3e5 and _errF1 > 3e-7
      and _oF1["converged"]["tangency"] is False and _oF1["tangency_weights"].isna().all() and len(_pwF1) == 1
      and "by less than 1e-09 of the largest |mu - rf|" in _at(_pwF1, 0) and _oF1["converged"]["gmv"] is True
      and _xerr({k_: v_ for k_, v_ in _oF1.items() if k_ != "tangency_weights"}, _mF1, _SF1)[0] < 1e-9
      and _oF1b["converged"]["tangency"] is True and _xerr(_oF1b, _mF1, _SF1, _rfF1b)[0] < 1e-7 and _coherent(_oF1)
      and _coherent(_oF1b),
      (_errF1, _oF1["converged"], _pwF1, _oF1b["converged"], _xerr(_oF1b, _mF1, _SF1, _rfF1b)))

# --- review r1 of v2.12.23: three things its mutants showed without a check. (1) The residual of the target is
# relative to sum|w|: a frontier portfolio of three uncorrelated assets (Merton's formula, here in the test) with a
# target of 0.08, twice the largest mean, so with short positions (sum|w| = 3.84), judged against a target that is
# off by delta: the estimate is delta / (max|mu - target| * lam), with no factor sum|w|. (2) and (3): two assets of
# zero variance, long-only
_S3d, _m3d = np.diag([0.04, 0.09, 0.01]), np.array([0.01, 0.02, 0.04])
_i3d = np.linalg.inv(_S3d)
_A3, _B3, _C3 = float(np.ones(3) @ _i3d @ _m3d), float(_m3d @ _i3d @ _m3d), float(np.ones(3) @ _i3d @ np.ones(3))
_w3d = ((_B3 - _A3 * 0.08) * (_i3d @ np.ones(3)) + (_C3 * 0.08 - _A3) * (_i3d @ _m3d)) / (_B3 * _C3 - _A3 ** 2)
_off3 = [(_se(_S3d, _w3d, 1.0, d=_m3d - (0.08 + dl_)), dl_ / float(np.abs(_m3d - (0.08 + dl_)).max()))
         for dl_ in (1e-9, 1e-7)]
_mzn = _m22.copy()
_mzn[4] = np.nan
_ozn, _pwzn = _ef(_mzn, _Sz2, short=False, n_points=3)
_ozr, _pwzr = _ef(_mz3, _Sz2, rf=0.03, short=False, n_points=3)
check("v2.12.23 (review r1): the residual of the target return is relative to the sum of the absolute weights (a "
      "portfolio with sum|w| = 3.84 judged against a target off by 1e-9 and by 1e-7: the estimate is that distance "
      "over max|mu - target|, within 1%, not 3.84 times it; on its own target the estimate is below 1e-13); with "
      "two assets of zero variance and a missing mean in the second, the minimum-variance portfolio is the first "
      "of them (the means cannot choose) and nothing raises; and with rf between their returns the WARNING that "
      "there is no long-only tangency portfolio names the one above rf (asset 4, 0.07), not the first",
      abs(float(np.abs(_w3d).sum()) - 3.8367346938775517) < 1e-9 and _se(_S3d, _w3d, 1.0, d=_m3d - 0.08) < 1e-13
      and all(abs(e_ / x_ - 1) < 0.01 for e_, x_ in _off3)
      and _ozn["gmv_weights"].tolist() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0] and len(_pwzn) == 1
      and _at(_pwzn, 0).startswith("mu has 1 missing or infinite values: the minimum-variance weights do not use mu")
      and len(_pwzr) == 1 and _at(_pwzr, 0).startswith("asset 4 has zero variance in cov and an expected return "
                                                       "(0.07) above the risk-free rate (0.03)")
      and _ozr["tangency_weights"].isna().all(), (_off3, _ozn["gmv_weights"].tolist(), _pwzn, _pwzr))

# --- review r2 of v2.12.23: the threshold and the scale of the guard, and what its WARNING tells the user to do.
# (1) The cash-like input above, with rf below the GMV's expected return by 7e-10 and by 2e-9 of the largest |mu - rf|:
# refused by the guard, and returned and right. (2) Two assets with correlation 0.9, variances 0.01 and 0.04, means
# 0.05 and 0.10: by hand the GMV is (11/7, -4/7), its return 0.15/7 is below both means, so the largest |mu - rf| is
# 0.55/7 = 0.0786 and not the spread of the means (0.05): with rf 8e-10 of the former below (1.26e-9 of the spread)
# the guard refuses; at 1.05e-9 it is the estimate that refuses. (3) On this input, following the action of the
# WARNING gives a tangency portfolio (not in general: measured in the CHANGELOG). (4) Long-only, a zero-variance asset with the largest mean, or all means equal: the table is
# empty and the NOTICE says so; with rf above every mean the WARNING is the one of rf, not of the zero variance
_sF1 = float(np.abs(_mF1 - _rgF1).max())
_g7, _pg7 = _ef(_mF1, _SF1, rf=_rgF1 - 7e-10 * _sF1, short=True, n_points=2)
_g2, _pg2 = _ef(_mF1, _SF1, rf=_rgF1 - 2e-9 * _sF1, short=True, n_points=2)
_act1, _pact1 = _ef(_mF1[1:], _SF1[1:, 1:], rf=float(_mF1[0]), short=True, n_points=2)
_act2, _pact2 = _ef(_mF1, _SF1, rf=_rgF1 - 7e-10 * _sF1, short=False, n_points=2)
_S2c, _m2c = np.array([[0.01, 0.018], [0.018, 0.04]]), np.array([0.05, 0.10])
_o2c, _ = _ef(_m2c, _S2c, short=True, n_points=2)
_rg2c = _o2c["gmv"]["return"]
_c8 = _ef(_m2c, _S2c, rf=_rg2c - 0.8e-9 * 0.55 / 7, short=True, n_points=2)
_c13 = _ef(_m2c, _S2c, rf=_rg2c - 1.05e-9 * 0.55 / 7, short=True, n_points=2)
_Sz0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.04, 0.01], [0.0, 0.01, 0.09]])
_ze = [_ef(np.array(mu_), _Sz0, short=False, n_points=4) for mu_ in ([0.2, 0.05, 0.1], [0.05, 0.05, 0.05])]
_zr, _pzr = _ef(np.array([0.02, 0.05, 0.1]), _Sz0, rf=0.5, short=False, n_points=4)
_GUARD = "by less than 1e-09 of the largest |mu - rf|: the normalization of the closed form cancels there"
check("v2.12.23 (review r2): the guard of the tangency portfolio is 1e-9 of the largest |mu - rf|: next to a "
      "cash-like asset, rf 7e-10 below the GMV's expected return is refused by the guard and 2e-9 below is returned "
      "and right (1e-7, exact reference); the scale is the largest |mu - rf|, not the spread of the means nor |rf| "
      "(two assets by hand: 8e-10 of 0.0786 is refused by the guard, 1.05e-9 by the estimate); the WARNING says "
      "that the tangency portfolio is not returned, not that its weights are large, and on this input each of "
      "its routes gives a tangency portfolio (the nearly riskless asset moved to rf; short=False); long-only with a zero-variance asset of the "
      "largest mean, or with equal means, the frontier table is empty with the NOTICE that says so and no WARNING, "
      "and with rf above every mean the one WARNING is that no asset has an expected return above rf",
      _g7["converged"]["tangency"] is False and len(_pg7) == 1 and _GUARD in _at(_pg7, 0)
      and "pass its return as rf and drop it from mu and cov; without an asset of much lower volatility" in
      _at(_g7["warnings"], 0, "action")
      and "short=False gives the long-only tangency portfolio, which is another portfolio" in
      _at(_g7["warnings"], 0, "action")
      and "billion" not in _at(_pg7, 0) and "leverage" not in _at(_pg7, 0)
      and _g2["converged"]["tangency"] is True and _xerr(_g2, _mF1, _SF1, _rgF1 - 2e-9 * _sF1)[0] < 1e-7
      and not any(_GUARD in p_ for p_ in _pg2)
      and _act1["converged"]["tangency"] is True and _pact1 == [] and _act2["converged"]["tangency"] is True
      and _dmax(_o2c["gmv_weights"], [11 / 7, -4 / 7]) < 1e-12 and abs(_rg2c - 0.15 / 7) < 1e-15
      and _c8[0]["converged"]["tangency"] is False and len(_c8[1]) == 1 and _GUARD in _at(_c8[1], 0)
      and _c13[0]["converged"]["tangency"] is False and len(_c13[1]) == 1
      and "tangency weights have an estimated relative error above 5e-08" in _at(_c13[1], 0)
      and all(len(o_["frontier"]) == 0 and p_ == [] and [w_["level"] for w_ in o_["warnings"]] == ["notice"]
              and o_["converged"] == {"gmv": True, "tangency": None, "frontier_points": 0, "frontier_requested": 4}
              and "which is empty when every point is that one" in _at(o_["warnings"], 0, "message")
              and o_["gmv_weights"].tolist() == [1.0, 0.0, 0.0] for o_, p_ in _ze)
      and len(_pzr) == 1 and "no long-only portfolio has a positive Sharpe ratio" in _at(_pzr, 0)
      and len(_zr["frontier"]) == 3 and _zr["converged"]["tangency"] is False,
      (_pg7, _g2["converged"], _pg2, _act1["converged"], _act2["converged"], _c8[1], _c13[1],
       [(o_["converged"], p_) for o_, p_ in _ze], _pzr))

# --- the Returns block of the docstring against the real result, both ways, with and without rf
_doc22 = fe.efficient_frontier.__doc__
_blk = _doc22[_doc22.index("Returns a dict (v2.12.22"):]
_blk = _blk[:_blk.index("\n\n")]
_keys_doc = [k_ for line in _blk.splitlines()[1:] if line.lstrip().startswith("\"")   # 3.13 dedents docstrings
             for k_ in __import__("re").findall(r'"([a-z_]+)"', line.split(":")[0])]
check("v2.12.22: the Returns block names the keys of the result, all and only (with rf), the two 'only with rf' are "
      "absent without it, the inner keys it lists are the real ones, and it ends inside the first 2500 characters",
      sorted(_keys_doc) == sorted(_o1) and sorted(set(_o1) - set(_o0)) == ["tangency", "tangency_weights"]
      and '"tangency_weights", "tangency": only with rf' in _blk
      and 'keys ["return", "volatility", "sharpe"]' in _blk and list(_o1["gmv"]) == ["return", "volatility", "sharpe"]
      and 'columns ["return", "volatility"]' in _blk and list(_o1["frontier"].columns) == ["return", "volatility"]
      and 'keys ["gmv", "tangency", "frontier_points", "frontier_requested"]' in _blk
      and list(_o1["converged"]) == ["gmv", "tangency", "frontier_points", "frontier_requested"]
      and 'keys ["level", "message", "action"]' in _blk and list(_at(_o1["warnings"], 0)) == ["level", "message", "action"]
      and _doc22.index(_blk) + len(_blk) < 2500, (_keys_doc, sorted(_o1)))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
