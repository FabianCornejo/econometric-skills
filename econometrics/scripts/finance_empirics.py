"""
Empirical finance for valuation, transactions and portfolio work (Ang, *Analyzing Financial Data
and Implementing Financial Models Using R*, 2015; Tsay, *An Introduction to Analysis of Financial
Data with R*, 2013; Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets*, 1997).

Returns
    returns(prices, kind, dividends, freq)        simple or log, price or total return, resampled

Betas and cost of equity
    market_model(r_i, r_m, rf)                    alpha, beta (CAPM if rf is given), HAC SEs, R2, idiosyncratic vol
    rolling_beta(r_i, r_m, window, rf)            beta over a moving window with a 95% band
    adjusted_beta(beta, method, ...)              Blume (0.67 b + 0.33) or Vasicek (Bayesian shrinkage by SE)
    unlever_beta / relever_beta                   Hamada/Conine or Harris-Pringle (optional debt beta): comparables
    dimson_beta(r_i, r_m, lags, leads)            beta for thinly traded stocks (sum of lead/lag coefficients)
    factor_model(r_i, factors, rf)                Fama-French 3/5, Carhart, NEFIN (Brazil) loadings and alpha
    fama_macbeth(...)                             cross-sectional risk premia: characteristics (panel) or
                                                  first-pass betas (returns + factors); Newey-West SEs of the
                                                  premia and, for estimated betas, the Shanken correction

Events and performance
    car_regression(es, events, formula)          CARs on deal characteristics, skipped events dropped, clustered
    event_study(r, r_m, events, ...)              abnormal returns, CAR/CAAR, cross-sectional t, Patell,
                                                  BMP (robust to event-induced variance) and Corrado rank tests
    performance_ratios(r_p, r_b, rf)              Sharpe (with Lo SE), Sortino, Treynor, information ratio,
                                                  Jensen's alpha, Roy safety-first

Portfolios
    shrink_cov(returns)                           Ledoit-Wolf covariance (less estimation error than the sample one)
    efficient_frontier(mu, cov, rf, short)        minimum-variance and tangency portfolios, frontier points;
                                                  long-only weights verified by their optimality conditions

Conventions: returns as decimals (0.012 = 1.2%), aligned on the same dates; rf per period in the
same frequency (e.g. daily CDI for daily returns; SGS series 12 is the daily CDI rate in % per day).
Annualization uses periods_per_year (252 daily, 52 weekly, 12 monthly).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
import _console  # noqa: F401  (Windows-safe console output, see _console.py)

ALPHA = 0.05


def _nw_lags(n):
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def _align(*series):
    d = pd.concat(series, axis=1, join="inner").dropna()
    return [d.iloc[:, i] for i in range(d.shape[1])]


# =============================================================================
# Returns
# =============================================================================
def returns(prices, kind: str = "simple", dividends=None, freq: str | None = None):
    """Returns from a price Series or DataFrame (one column per asset).

    kind "simple" (P_t / P_{t-1} - 1: aggregates across assets in a portfolio) or "log"
    (ln P_t - ln P_{t-1}: aggregates over time). dividends (same shape, paid on the ex-date) turn
    price returns into total returns: (P_t + D_t) / P_{t-1} - 1. freq resamples prices first
    ("W-FRI" weekly, "ME" month-end) using the last price of each period, so multi-day returns
    compound correctly. Use total returns for betas and performance, adjusted prices or dividends."""
    p = prices.copy()
    if freq is not None:
        if dividends is not None:
            dividends = dividends.resample(freq).sum()
        p = p.resample(freq).last()
    num = p + (dividends.reindex(p.index).fillna(0) if dividends is not None else 0)
    r = num / p.shift(1) - 1
    if kind == "log":
        r = np.log1p(r)
    elif kind != "simple":
        raise ValueError("kind must be 'simple' or 'log'")
    return r.iloc[1:]


# =============================================================================
# Betas and cost of equity
# =============================================================================
def market_model(r_i, r_m, rf=None, hac_lags: int | None = None, periods_per_year: int = 252,
                 beta_null: float = 1.0) -> dict:
    """OLS of the asset's return on the market's: r_i = alpha + beta r_m + e (market model);
    with rf, the CAPM regression in excess returns (alpha = Jensen's alpha). SEs are
    Newey-West HAC (default lag rule floor(4 (n/100)^(2/9))).

    Choices that move the beta more than the estimator does (Ang ch. 5; Damodaran): the market
    proxy (Ibovespa vs IBrX-100 vs MSCI), frequency (daily betas of illiquid stocks are biased
    toward zero by non-synchronous trading: use weekly or monthly), and window (2 years weekly or
    5 years monthly are common). Report them with the beta.

    result["tests"]: t-tests (HAC) of H0: α = 0 (no abnormal return; Jensen's alpha with rf) and
    H0: β = beta_null (default 1: the asset moves one-for-one with the market), plus the joint Wald test
    of both. Not rejecting β = 1 is not evidence that β = 1: read the confidence interval."""
    import statsmodels.api as sm
    if rf is not None:
        ri, rm, f = _align(r_i, r_m, rf if isinstance(rf, pd.Series) else pd.Series(rf, index=r_i.index))
        y, x = ri - f, rm - f
    else:
        y, x = _align(r_i, r_m)
    n = len(y)
    lags = _nw_lags(n) if hac_lags is None else hac_lags
    fit = sm.OLS(y.to_numpy(), sm.add_constant(x.to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ci = fit.conf_int(ALPHA)
    tab = pd.DataFrame({"estimate": fit.params, "se": fit.bse, "t": fit.tvalues, "p": fit.pvalues,
                        "ci_low": ci[:, 0], "ci_high": ci[:, 1]}, index=["alpha", "beta"])
    R = np.eye(2)
    t_rows = []
    for name, i, null in (("alpha = 0", 0, 0.0), (f"beta = {beta_null:g}", 1, float(beta_null))):
        tt = (fit.params[i] - null) / fit.bse[i]
        t_rows.append({"H0": name, "estimate": float(fit.params[i]), "null": null, "statistic": float(tt),
                       "p": float(2 * stats.norm.sf(abs(tt)))})
    jw = fit.wald_test((R, np.array([0.0, float(beta_null)])), scalar=True)
    t_rows.append({"H0": f"alpha = 0 and beta = {beta_null:g} (Wald χ²(2))", "estimate": np.nan, "null": np.nan,
                   "statistic": float(jw.statistic), "p": float(jw.pvalue)})
    tests = pd.DataFrame(t_rows).set_index("H0")
    resid_sd = float(np.std(fit.resid, ddof=2))
    warn = []
    if n < 36:
        warn.append(f"only {n} observations: beta is imprecise")
    return {"method": "CAPM (excess returns)" if rf is not None else "market model", "table": tab,
            "beta": float(fit.params[1]), "beta_se": float(fit.bse[1]), "r2": float(fit.rsquared),
            "alpha_annualized": float(fit.params[0] * periods_per_year),
            "idiosyncratic_vol_annualized": resid_sd * np.sqrt(periods_per_year), "hac_lags": lags, "n": n,
            "tests": tests,
            "warnings": warn, "model": fit}


def rolling_beta(r_i, r_m, window: int = 60, rf=None) -> pd.DataFrame:
    """Beta over a moving window (Ang 5.3) with an OLS standard error and 95% band. Use it to see
    whether the beta is stable before choosing an estimation window; a trend or a break (merger,
    new capital structure) means older data describe a different company."""
    if rf is not None:
        ri, rm, f = _align(r_i, r_m, rf if isinstance(rf, pd.Series) else pd.Series(rf, index=r_i.index))
        y, x = ri - f, rm - f
    else:
        y, x = _align(r_i, r_m)
    cov = y.rolling(window).cov(x)
    var = x.rolling(window).var()
    beta = cov / var
    alpha = y.rolling(window).mean() - beta * x.rolling(window).mean()
    resid_var = (y.rolling(window).var() - beta ** 2 * var) * (window - 1) / (window - 2)
    se = np.sqrt(resid_var / (var * (window - 1)))
    out = pd.DataFrame({"beta": beta, "se": se, "ci_low": beta - 1.96 * se, "ci_high": beta + 1.96 * se,
                        "alpha": alpha})
    return out.dropna()


def adjusted_beta(beta: float, method: str = "blume", se: float | None = None, prior_mean: float = 1.0,
                  prior_sd: float | None = None) -> dict:
    """Shrink a raw beta toward the market (betas mean-revert; extreme estimates are partly noise).

    blume:   0.67 * beta + 0.33 * 1 (Blume 1971/1975; the Bloomberg 'adjusted beta').
    vasicek: weight on the raw beta = prior_sd^2 / (prior_sd^2 + se^2): imprecise betas are shrunk
             more (Vasicek 1973). prior_mean and prior_sd: mean and cross-sectional SD of betas in the
             industry or market (e.g. from the comparables)."""
    if method == "blume":
        w = 0.67
        adj = w * beta + (1 - w) * 1.0
    elif method == "vasicek":
        if se is None or prior_sd is None:
            raise ValueError("Vasicek needs se (of the raw beta) and prior_sd (cross-sectional SD of betas)")
        w = prior_sd ** 2 / (prior_sd ** 2 + se ** 2)
        adj = w * beta + (1 - w) * prior_mean
    else:
        raise ValueError("method must be 'blume' or 'vasicek'")
    return {"method": method, "raw_beta": float(beta), "adjusted_beta": float(adj), "weight_on_raw": float(w)}


def _lever_factor(debt_to_equity, tax_rate, method):
    de = np.asarray(debt_to_equity, float)
    if method == "hamada":
        return (1 - tax_rate) * de
    if method == "harris_pringle":
        return de
    raise ValueError("method must be 'hamada' or 'harris_pringle'")


def unlever_beta(beta_levered, debt_to_equity, tax_rate: float = 0.0, debt_beta: float = 0.0,
                 method: str = "hamada"):
    """Asset (unlevered) beta from an equity beta.

    method "hamada" (fixed amount of debt, tax shield as risky as the debt; with debt_beta > 0 this
    is Conine's 1980 extension): beta_U = (beta_L + beta_D (1 - t) D/E) / (1 + (1 - t) D/E).
    method "harris_pringle" (debt rebalanced to a constant D/E, tax shield as risky as the assets;
    tax_rate is ignored): beta_U = (beta_L + beta_D D/E) / (1 + D/E).
    Use market values of D and E averaged over the beta's estimation window, and each comparable's
    own D/E and marginal tax rate (34% for Brazilian companies under lucro real: 25% IRPJ + 9% CSLL).
    Use the same method to unlever and to relever."""
    k = _lever_factor(debt_to_equity, tax_rate, method)
    return (np.asarray(beta_levered, float) + debt_beta * k) / (1 + k)


def relever_beta(beta_unlevered, debt_to_equity, tax_rate: float = 0.0, debt_beta: float = 0.0,
                 method: str = "hamada"):
    """Equity beta at a target capital structure (same methods as unlever_beta):
    beta_L = beta_U + (beta_U - beta_D) k, with k = (1 - t) D/E (Hamada/Conine) or D/E (Harris-Pringle)."""
    k = _lever_factor(debt_to_equity, tax_rate, method)
    return np.asarray(beta_unlevered, float) + (np.asarray(beta_unlevered, float) - debt_beta) * k


def dimson_beta(r_i, r_m, lags: int = 1, leads: int = 1, rf=None, hac_lags: int | None = None) -> dict:
    """Dimson (1979) beta for thinly traded stocks: regress r_i on the market return at t and its
    lags and leads; beta = sum of the coefficients (SE of the sum from the HAC covariance).
    When a stock does not trade every day (many zero returns, common among Brazilian small caps),
    its price reacts to market news with a delay and the plain OLS beta is biased toward zero.
    Compare with market_model: a Dimson beta well above the OLS beta signals that bias; weekly or
    monthly returns are the other remedy."""
    import statsmodels.api as sm
    if rf is not None:
        ri, rm, f = _align(r_i, r_m, rf if isinstance(rf, pd.Series) else pd.Series(rf, index=r_i.index))
        y, x = ri - f, rm - f
    else:
        y, x = _align(r_i, r_m)
    cols = {"m(t)": x}
    for k in range(1, lags + 1):
        cols[f"m(t-{k})"] = x.shift(k)
    for k in range(1, leads + 1):
        cols[f"m(t+{k})"] = x.shift(-k)
    X = pd.DataFrame(cols)
    d = pd.concat([y.rename("_y"), X], axis=1).dropna()
    n = len(d)
    hl = _nw_lags(n) if hac_lags is None else hac_lags
    fit = sm.OLS(d["_y"], sm.add_constant(d[list(cols)])).fit(cov_type="HAC", cov_kwds={"maxlags": hl})
    a = np.array([0.0] + [1.0] * len(cols))
    b = float(a @ fit.params.to_numpy())
    se = float(np.sqrt(a @ fit.cov_params().to_numpy() @ a))
    ols = market_model(y, x, hac_lags=hl)
    return {"method": f"Dimson beta ({lags} lag(s), {leads} lead(s))", "beta": b, "se": se,
            "ci_low": b - 1.96 * se, "ci_high": b + 1.96 * se, "coefficients": fit.params.drop("const"),
            "ols_beta": ols["beta"], "share_zero_returns": float((y == 0).mean()), "n": n}


def factor_model(r_i, factors: pd.DataFrame, rf=None, hac_lags: int | None = None,
                 periods_per_year: int = 12) -> dict:
    """Time-series factor regression: (r_i - rf) = alpha + sum_k b_k f_k + e, HAC SEs.

    factors: DataFrame of factor returns on the same dates (e.g. Fama-French Mkt-RF, SMB, HML,
    RMW, CMA, Mom from Kenneth French's library; for Brazil, NEFIN-USP's Market, SMB, HML, WML, IML
    and its risk-free rate). Pass rf=None when r_i is already an excess return. A significant alpha
    is abnormal performance relative to the factors, or a missing factor."""
    import statsmodels.api as sm
    y = r_i if rf is None else r_i - (rf if isinstance(rf, pd.Series) else rf)
    d = pd.concat([y.rename("_y"), factors], axis=1, join="inner").dropna()
    n = len(d)
    lags = _nw_lags(n) if hac_lags is None else hac_lags
    fit = sm.OLS(d["_y"], sm.add_constant(d[factors.columns])).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ci = fit.conf_int(ALPHA)
    tab = pd.DataFrame({"estimate": fit.params, "se": fit.bse, "t": fit.tvalues, "p": fit.pvalues,
                        "ci_low": ci[0], "ci_high": ci[1]}).rename(index={"const": "alpha"})
    return {"method": "factor model", "table": tab, "r2": float(fit.rsquared),
            "alpha_annualized": float(fit.params["const"] * periods_per_year), "hac_lags": lags, "n": n, "model": fit}


def fama_macbeth(panel: pd.DataFrame | None = None, y: str | None = None, x: list | None = None,
                 time: str | None = None, returns: pd.DataFrame | None = None, factors: pd.DataFrame | None = None,
                 nw_lags: int | None = None, shanken: bool = True, show: bool = True) -> dict:
    """Fama-MacBeth (1973) two-pass regressions: one cross-sectional OLS per period, then the time series of
    the slopes λ_t. The premium is mean(λ_t); its SE is the Newey-West SE of that mean (the λ_t are
    autocorrelated when characteristics are persistent; lags 0 gives the classic FM SE).

    Two inputs: (a) a long panel with columns time, y (excess return) and x (characteristics known at the
    start of the period: size, book-to-market, momentum); (b) returns (T x N excess returns) and factors
    (T x K): the first pass estimates each asset's betas on the whole sample, the second regresses returns
    on the betas each period. With estimated betas the SEs ignore that the betas are estimated
    (errors-in-variables); shanken=True applies the Shanken (1992) correction
    Var = (1 + λ'Σ_f⁻¹λ)·Var + Σ_f/T to the factor premia, with Var the Newey-West variance (the zero-beta
    intercept is left uncorrected). Few assets or betas with little
    dispersion make the premia imprecise whatever the SE."""
    import statsmodels.api as sm
    betas = None
    if panel is not None:
        d = panel[[time, y] + list(x)].dropna()
        groups = [(t, g) for t, g in d.groupby(time, sort=True) if len(g) > len(x) + 1]
        names = ["const"] + list(x)
        lam, r2, nn, idx = [], [], [], []
        for t, g in groups:
            fit = sm.OLS(g[y].to_numpy(), sm.add_constant(g[list(x)].to_numpy(), has_constant="add")).fit()
            lam.append(fit.params), r2.append(fit.rsquared), nn.append(len(g)), idx.append(t)
        mode = "characteristics"
    elif returns is not None and factors is not None:
        R = pd.DataFrame(returns).astype(float)
        F = pd.DataFrame(factors).astype(float).reindex(R.index)
        ok = F.notna().all(axis=1)
        R, F = R.loc[ok], F.loc[ok]
        XF = sm.add_constant(F.to_numpy())
        rows = {}
        for c in R.columns:
            m = R[c].notna().to_numpy()
            if m.sum() > F.shape[1] + 5:
                b = np.linalg.lstsq(XF[m], R[c].to_numpy()[m], rcond=None)[0]
                rows[c] = b[1:]
        betas = pd.DataFrame(rows, index=F.columns).T
        names = ["const"] + list(F.columns)
        lam, r2, nn, idx = [], [], [], []
        for t in R.index:
            yv = R.loc[t, betas.index]
            m = yv.notna().to_numpy()
            if m.sum() <= len(names):
                continue
            fit = sm.OLS(yv.to_numpy()[m], sm.add_constant(betas.to_numpy()[m], has_constant="add")).fit()
            lam.append(fit.params), r2.append(fit.rsquared), nn.append(int(m.sum())), idx.append(t)
        mode = "betas"
    else:
        raise ValueError("pass either panel, y, x and time, or returns and factors")
    L = pd.DataFrame(lam, index=idx, columns=names)
    T = len(L)
    lags = _nw_lags(T) if nw_lags is None else int(nw_lags)
    rows = []
    for c in names:
        fit = sm.OLS(L[c].to_numpy(), np.ones((T, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        se_fm = float(L[c].std(ddof=1) / np.sqrt(T))
        rows.append({"premium": float(L[c].mean()), "se_fm": se_fm, "se_nw": float(fit.bse[0])})
    tab = pd.DataFrame(rows, index=names)
    tab["t_nw"] = tab["premium"] / tab["se_nw"]
    tab["p_nw"] = 2 * stats.t.sf(np.abs(tab["t_nw"]), T - 1)
    if mode == "betas" and shanken:
        Sf = np.atleast_2d(np.cov(F.to_numpy(), rowvar=False))
        lf = tab.loc[list(F.columns), "premium"].to_numpy()
        c_ = float(lf @ np.linalg.solve(Sf, lf))
        # Shanken on the Newey-West variance of the premia (the SE the table leads with)
        V_nw = np.diag(tab.loc[list(F.columns), "se_nw"].to_numpy() ** 2)
        V_sh = (1 + c_) * V_nw + Sf / T
        se_sh = np.sqrt(np.diag(V_sh))
        tab["se_shanken"] = np.nan
        tab.loc[list(F.columns), "se_shanken"] = se_sh
        tab["t_shanken"] = tab["premium"] / tab["se_shanken"]
        tab["shanken_c"] = c_
    out = {"table": tab, "lambdas": L, "avg_r2": float(np.mean(r2)), "avg_n": float(np.mean(nn)), "periods": T,
           "nw_lags": lags, "betas": betas, "mode": mode,
           "method": f"Fama-MacBeth two-pass ({mode}), Newey-West SE with {lags} lags"
                     + (", Shanken correction" if mode == "betas" and shanken else "")}
    if show:
        print(f"\n{out['method']}: {T} periods, {out['avg_n']:.0f} assets per period on average, "
              f"average cross-sectional R² {out['avg_r2']:.3f}")
        print(tab.to_string(float_format=lambda v: f"{v:.5f}"))
    return out


# =============================================================================
# Event study
# =============================================================================
def event_study(r: pd.DataFrame, r_m: pd.Series | None, events, est_win=(-250, -30), evt_win=(-5, 5),
                model: str = "market", car_windows=((-1, 1),)) -> dict:
    """Short-run event study (MacKinlay 1997; Campbell, Lo & MacKinlay ch. 4; Ang 5.5).

    r: returns, one column per firm, indexed by trading date; r_m: market returns (None for the
    constant-mean model); events: dict {firm: date} or DataFrame with columns firm, date and
    optionally event_id (needed when a firm has several events; built as firm_date otherwise). The
    event day is the first trading day on or after the date: shift announcements made after the
    close to the next day before calling. Results (ar, car) are indexed by event_id; events that
    cannot be evaluated are listed in "skipped". For a cross-sectional regression of CARs on deal
    characteristics use car_regression, which aligns events, drops skipped ones and clusters. Windows are in trading days relative to
    day 0; the estimation window must end before the event window starts.
    model "market" (alpha + beta r_m), "market_adjusted" (r - r_m, no estimation) or "mean".

    Tests of the cumulative average abnormal return (CAAR):
      cross-sectional t  : uses the dispersion of CARs across events (robust to event-induced variance);
      Patell Z           : standardizes each AR by its estimation-window SD; over-rejects if the event
                           itself raises volatility;
      BMP (Boehmer, Musumeci & Poulsen 1991): standardized CARs with cross-sectional variance; the
                           default for announcements, which typically raise volatility;
      Corrado rank       : nonparametric test of the day-0 average AR (robust to non-normal returns).
    Overlapping event windows of firms in the same industry and date (clustering) make all of these
    over-reject: use a portfolio approach or calendar-time regressions then."""
    if isinstance(events, dict):
        ev = pd.DataFrame({"firm": list(events), "date": pd.to_datetime(list(events.values()))})
    else:
        ev = events.rename(columns=str.lower).copy()
        ev["date"] = pd.to_datetime(ev["date"])
    if "event_id" not in ev.columns:
        dup = ev["firm"].duplicated(keep=False)
        ev["event_id"] = np.where(dup, ev["firm"].astype(str) + "_" + ev["date"].dt.strftime("%Y-%m-%d"),
                                  ev["firm"].astype(str))
    if ev["event_id"].duplicated().any():
        raise ValueError("event_id must be unique (one row per event)")
    if est_win[1] >= evt_win[0]:
        raise ValueError("the estimation window must end before the event window starts")
    idx = r.index
    days = np.arange(evt_win[0], evt_win[1] + 1)
    L1 = est_win[1] - est_win[0] + 1
    rows, ar_mat, sar_mat, rank_day0, skipped = [], [], [], [], []
    for _, e in ev.iterrows():
        f, eid = e["firm"], e["event_id"]
        pos = idx.searchsorted(e["date"])
        if f not in r.columns or pos + evt_win[1] >= len(idx) or pos + est_win[0] < 0:
            skipped.append(eid)
            continue
        est = slice(pos + est_win[0], pos + est_win[1] + 1)
        evw = slice(pos + evt_win[0], pos + evt_win[1] + 1)
        ye, yv = r[f].iloc[est].to_numpy(float), r[f].iloc[evw].to_numpy(float)
        if np.isnan(ye).mean() > 0.2 or np.isnan(yv).any():
            skipped.append(eid)
            continue
        if model == "market":
            xe, xv = r_m.iloc[est].to_numpy(float), r_m.iloc[evw].to_numpy(float)
            ok = ~np.isnan(ye) & ~np.isnan(xe)
            X = np.column_stack([np.ones(ok.sum()), xe[ok]])
            b = np.linalg.lstsq(X, ye[ok], rcond=None)[0]
            res_e = ye[ok] - X @ b
            s2 = res_e @ res_e / (ok.sum() - 2)
            ar = yv - (b[0] + b[1] * xv)
            xbar, sxx = xe[ok].mean(), ((xe[ok] - xe[ok].mean()) ** 2).sum()
            adj = 1 + 1 / ok.sum() + (xv - xbar) ** 2 / sxx          # prediction-error correction
            ar_est = res_e
        elif model == "market_adjusted":
            ar_est = ye - r_m.iloc[est].to_numpy(float)
            ar = yv - r_m.iloc[evw].to_numpy(float)
            s2 = np.nanvar(ar_est, ddof=1)
            adj = np.ones(len(days))
        elif model == "mean":
            mu = np.nanmean(ye)
            ar_est = ye - mu
            ar = yv - mu
            s2 = np.nanvar(ye, ddof=1)
            adj = np.ones(len(days)) * (1 + 1 / L1)
        else:
            raise ValueError("model must be 'market', 'market_adjusted' or 'mean'")
        sar = ar / np.sqrt(s2 * adj)
        ar_mat.append(ar)
        sar_mat.append(sar)
        allar = np.concatenate([ar_est[~np.isnan(ar_est)], ar])
        rk = stats.rankdata(allar)
        rank_day0.append((rk[len(allar) - len(ar) + list(days).index(0)] - (len(allar) + 1) / 2,
                          rk - (len(allar) + 1) / 2, len(ar)))
        rows.append({"event_id": eid, "firm": f, "event_date": idx[pos], "s2": s2, "L1": int(np.sum(~np.isnan(ar_est)))})
    if not ar_mat:
        raise ValueError("no event could be evaluated (check dates, windows and data coverage)")
    AR = pd.DataFrame(ar_mat, columns=days, index=pd.Index([x["event_id"] for x in rows], name="event_id"))
    SAR = pd.DataFrame(sar_mat, columns=days, index=AR.index)
    N = len(AR)
    aar = AR.mean()
    aar_t = aar / (AR.std(ddof=1) / np.sqrt(N))
    aar_tab = pd.DataFrame({"AAR": aar, "t_cross_section": aar_t, "p": 2 * stats.t.sf(np.abs(aar_t), N - 1)})

    def caar_tests(w):
        cols = [d for d in days if w[0] <= d <= w[1]]
        car = AR[cols].sum(1)
        T = len(cols)
        scar = SAR[cols].sum(1) / np.sqrt(T)
        caar = car.mean()
        t_cs = caar / (car.std(ddof=1) / np.sqrt(N))
        L = np.array([x["L1"] for x in rows])
        patell = scar.sum() / np.sqrt(np.sum((L - 2) / (L - 4)))
        bmp = scar.mean() / (scar.std(ddof=1) / np.sqrt(N))
        return {"window": f"({w[0]}, {w[1]})", "CAAR": float(caar), "N": N,
                "t_cross_section": float(t_cs), "p_cross_section": float(2 * stats.t.sf(abs(t_cs), N - 1)),
                "patell_z": float(patell), "p_patell": float(2 * stats.norm.sf(abs(patell))),
                "bmp_t": float(bmp), "p_bmp": float(2 * stats.t.sf(abs(bmp), N - 1))}, car

    caar_rows, cars = [], {}
    for w in [tuple(evt_win)] + [tuple(x) for x in car_windows]:
        res, car = caar_tests(w)
        caar_rows.append(res)
        cars[res["window"]] = car
    # Corrado (1989) rank test for day 0, with the SD of average ranks over the whole sample period
    K0 = np.array([x[0] for x in rank_day0])
    maxlen = max(len(x[1]) for x in rank_day0)
    Kbar = np.nanmean(np.array([np.pad(x[1], (maxlen - len(x[1]), 0), constant_values=np.nan) for x in rank_day0]), axis=0)
    s_k = np.sqrt(np.nanmean(Kbar ** 2))
    corrado = K0.mean() / s_k
    return {"method": f"event study ({model} model)", "caar": pd.DataFrame(caar_rows).set_index("window"),
            "aar": aar_tab, "ar": AR, "car": pd.DataFrame(cars), "corrado_day0_z": float(corrado),
            "p_corrado_day0": float(2 * stats.norm.sf(abs(corrado))), "n_events": N, "skipped": skipped}


def car_regression(es: dict, events: pd.DataFrame, formula: str, window: str = "(-1, 1)",
                   cluster: str | None = None, id_col: str = "event_id") -> dict:
    """Cross-sectional regression of CARs on event characteristics (deal size, payment, target
    listed, same industry...), e.g. formula = "CAR ~ np.log(rel_size) + C(payment) + listed_target".
    events: the same events table passed to event_study plus the characteristics (with event_id,
    or firm/date from which event_study built it). CARs are matched by event_id, events skipped
    by event_study are dropped, and the clustered covariance uses the groups of the rows actually
    used (cluster by acquirer when firms announce several deals). HC3 when cluster is None."""
    import statsmodels.formula.api as smf
    ev = events.rename(columns=str.lower).copy()
    if id_col not in ev.columns:
        ev["date"] = pd.to_datetime(ev["date"])
        dup = ev["firm"].duplicated(keep=False)
        ev[id_col] = np.where(dup, ev["firm"].astype(str) + "_" + ev["date"].dt.strftime("%Y-%m-%d"),
                              ev["firm"].astype(str))
    if window not in es["car"].columns:
        raise KeyError(f"window {window!r} not in event_study output {list(es['car'].columns)}")
    car = es["car"][window].rename("CAR")
    d = ev.merge(car, left_on=id_col, right_index=True, how="inner")
    import patsy
    y, X = patsy.dmatrices(formula, d, return_type="dataframe", NA_action="drop")
    used = d.loc[X.index]
    if cluster:
        fit = smf.ols(formula, used).fit(cov_type="cluster", cov_kwds={"groups": used[cluster]})
        n_cl = int(used[cluster].nunique())
    else:
        fit = smf.ols(formula, used).fit(cov_type="HC3")
        n_cl = None
    ci = fit.conf_int(ALPHA)
    tab = pd.DataFrame({"estimate": fit.params, "se": fit.bse, "z": fit.tvalues, "p": fit.pvalues,
                        "ci_low": ci[0], "ci_high": ci[1]})
    warn = []
    if n_cl is not None and n_cl < 40:
        warn.append(f"only {n_cl} clusters: consider estimation.wild_cluster_bootstrap")
    dropped = len(ev) - len(used)
    if dropped:
        warn.append(f"{dropped} events not used (skipped by event_study or missing characteristics)")
    return {"method": f"cross-sectional regression of CAR{window}", "table": tab, "n": int(fit.nobs),
            "n_clusters": n_cl, "r2": float(fit.rsquared), "warnings": warn, "model": fit}


# =============================================================================
# Performance
# =============================================================================
def performance_ratios(r_p: pd.Series, r_b: pd.Series | None = None, rf=0.0, periods_per_year: int = 252,
                       mar: float = 0.0) -> pd.DataFrame:
    """Risk-adjusted performance (Ang ch. 6), annualized.

    Sharpe = mean excess / SD (with the Lo 2002 i.i.d. SE: sqrt((1 + SR^2/2)/n) per period);
    Sortino = mean excess / downside deviation below mar; Treynor = mean excess / beta vs the
    benchmark; information ratio = mean active return / tracking error; Jensen's alpha from the
    CAPM regression on the benchmark; Roy safety-first = (mean - mar) / SD.
    For a strategy's full performance table (drawdowns, turnover) see backtest.performance."""
    k = periods_per_year
    rp = r_p.dropna()
    if r_b is not None:
        rp, rb = _align(r_p, r_b)
    f = rf.reindex(rp.index) if isinstance(rf, pd.Series) else rf
    ex = rp - f
    n = len(ex)
    sr = ex.mean() / ex.std(ddof=1)
    rows = {"mean excess return (ann.)": ex.mean() * k, "volatility (ann.)": rp.std(ddof=1) * np.sqrt(k),
            "Sharpe (ann.)": sr * np.sqrt(k), "Sharpe SE (ann., Lo 2002)": np.sqrt((1 + sr ** 2 / 2) / n) * np.sqrt(k)}
    down = np.minimum(rp - mar, 0)
    rows["Sortino (ann.)"] = (ex.mean() * k) / (np.sqrt((down ** 2).mean()) * np.sqrt(k))
    rows["Roy safety-first"] = (rp.mean() - mar) / rp.std(ddof=1)
    if r_b is not None:
        exb = rb - f
        beta = np.cov(ex, exb, ddof=1)[0, 1] / exb.var(ddof=1)
        alpha = ex.mean() - beta * exb.mean()
        active = rp - rb
        rows.update({"beta vs benchmark": beta, "Treynor (ann.)": ex.mean() * k / beta,
                     "Jensen alpha (ann.)": alpha * k,
                     "tracking error (ann.)": active.std(ddof=1) * np.sqrt(k),
                     "information ratio (ann.)": active.mean() / active.std(ddof=1) * np.sqrt(k)})
    out = pd.Series(rows, name="value").to_frame()
    out.attrs["n"] = n
    return out


# =============================================================================
# Portfolios
# =============================================================================
def shrink_cov(rets: pd.DataFrame) -> pd.DataFrame:
    """Ledoit-Wolf shrinkage covariance: the sample covariance of many assets is noisy and its
    inverse (used by mean-variance weights) amplifies the noise. Shrinkage toward a structured
    target gives more stable weights.

    Ledoit-Wolf (2004) through scikit-learn: rows with any NaN dropped, the data centred, and the sample covariance
    divided by n, not n - 1, so the result is smaller than DataFrame.cov() by (n - 1)/n before shrinking (1.3% with
    n = 80; v2.12.10). The target is the identity times the average variance; attrs["shrinkage"] is the weight on it."""
    from sklearn.covariance import LedoitWolf
    d = rets.dropna()
    lw = LedoitWolf().fit(d.to_numpy())
    out = pd.DataFrame(lw.covariance_, index=d.columns, columns=d.columns)
    out.attrs["shrinkage"] = float(lw.shrinkage_)
    return out


# Long-only portfolios (v2.12.22): quadratic programmes solved by an active-set method on an internal scale, each
# solution accepted only with a certificate from its optimality (KKT) conditions.
_KKT_TOL = 1e-10      # relative gap; measured for v2.12.22 on 800 covariances of 2 to 50 assets: reference solutions at
                      # most 1.1e-13, wrong ones at least 1.07e-7 (right ones reach 5.8e-11 with volatilities 6 orders apart)
_PSD_TOL = 1e-10      # smallest eigenvalue of the correlation matrix over the largest; measured for v2.12.22: positive
                      # semi-definite covariances at most 1.33e-15 below zero, wrongly verified ones at least 8.7e-7
_RANK_TOL = 8         # times n eps: singular below it; measured for v2.12.22: collinear assets at most 2.1, covariances
                      # of full rank at least 4.5e4 (119 in the independent review, 500 assets from 501 observations)
_ERR_TOL = 5e-8       # estimated relative error of a closed-form portfolio (`_short_error`); measured for v2.12.23 against
                      # exact rational arithmetic: portfolios wrong by more than 1e-6 had an estimate of 3.7e-7 or more
                      # (489943 portfolios of fresh seeds); the largest error among those returned was 7.3e-8.
                      # Not a bound: outside those designs two independent reviews found frontier points wrong by
                      # 1.2e-6 next to a cash-like column
_TAN_TOL = 1e-9       # times max|mu - rf|: with rf closer than this below the GMV's expected return the tangency
                      # portfolio is refused. The normalization z / sum(z) cancels there and the estimate does not see
                      # it when an asset has a much lower volatility: with 1e-12, 144 of 61903 tangency portfolios
                      # returned were wrong by more than 1e-6 (the largest by 3.5e-5); with 1e-9, none of 33525 (the
                      # largest error 6.8e-8), in 4791 designs measured against exact rational arithmetic


def _pow2(x) -> int:
    """Exponent e with x / 2**e in [0.5, 1): dividing by 2**e changes exponents only, so it is exact."""
    return int(np.frexp(float(x))[1])


def _qp_eq_solve(S, A, b, free):
    """Minimizer of x'Sx subject to A x = b with x = 0 outside `free`, and the multipliers of A (first-order system,
    with one step of iterative refinement: without it, covariances whose assets differ by 4 or more orders of
    magnitude in volatility lost digits and their optimum could not be verified; least squares when the system is
    singular, e.g. a repeated asset)."""
    idx = np.flatnonzero(free)
    r, p = len(idx), A.shape[0]
    K = np.zeros((r + p, r + p))
    K[:r, :r] = 2 * S[np.ix_(idx, idx)]
    K[:r, r:] = -A[:, idx].T
    K[r:, :r] = A[:, idx]
    rhs = np.r_[np.zeros(r), b]
    if not (np.isfinite(K).all() and np.isfinite(rhs).all()):    # LAPACK's least squares does not return on these
        return np.full(len(S), np.nan), np.full(p, np.nan)
    sol = None
    try:
        sol = np.linalg.solve(K, rhs)
        sol = sol + np.linalg.solve(K, rhs - K @ sol)
        if not np.isfinite(sol).all():
            sol = None
    except np.linalg.LinAlgError:
        sol = None
    if sol is None:
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
    x = np.zeros(len(S))
    x[idx] = sol[:r]
    return x, sol[r:]


def _qp_active_set(S, A, b, x0, free0, maxit: int | None = None):
    """min x'Sx subject to A x = b and x >= 0 by a primal active-set method, from the feasible point x0 with support
    free0: solve on the free set; a negative component shortens the step and leaves the set; with none, the most
    negative multiplier enters. Stops when no multiplier is negative or after maxit steps; the caller does not trust
    the stopping reason: it checks the result with `_kkt_gap`."""
    k = len(S)
    x, free = x0.copy(), free0.copy()
    for _ in range(20 * k + 50 if maxit is None else maxit):
        xh, lam = _qp_eq_solve(S, A, b, free)
        neg = np.flatnonzero(free & (xh < -1e-13))
        if len(neg):
            step = x[neg] / (x[neg] - xh[neg])
            j = int(np.argmin(step))
            x = np.clip(x + float(step[j]) * (xh - x), 0, None)
            x[neg[j]] = 0.0
            free[neg[j]] = False
            continue
        x = np.where(free, np.clip(xh, 0, None), 0.0)
        if free.all():
            break
        g = 2 * (S @ x)
        mult = g - A.T @ lam
        out = np.flatnonzero(~free)
        j = out[int(np.argmin(mult[out]))]
        if mult[j] >= -1e-13 * max(float(np.abs(g).max()), 1e-300):
            break
        free[j] = True
    return x


def _kkt_gap(S, w, a=None, d=None) -> float:
    """Relative optimality gap of long-only weights w (>= 0, sum 1), unit-free; inf when it cannot be computed.
    With g = S w and c = w'S w:
      minimum variance      max_i (1 - g_i / c): every long-only portfolio v then has v'S v >= (1 - gap)^2 c;
      tangency (a = mu-rf)  max_i (a_i / (w'a) - g_i / c): every long-only v has Sharpe(v) <= Sharpe(w) (1 + gap sqrt(c / c_gmv));
      frontier point (d = mu - target, with d'w = 0)  min over gamma of max_i (1 - g_i / c + gamma d_i): the same bound
        as the minimum variance, among portfolios with that target.
    The bounds follow from the first-order conditions and Cauchy-Schwarz, which needs S positive semi-definite (the
    caller checks it: with an indefinite S a small gap proves nothing); they do not depend on how w was found."""
    if not (np.isfinite(w).all() and (w >= 0).all()):
        return np.inf
    g = S @ w
    c = float(w @ g)
    if not (np.isfinite(g).all() and c > 0):
        return np.inf
    if a is not None:
        e = float(w @ a)
        return float(np.max(a / e - g / c)) if e > 0 else np.inf
    al = 1 - g / c
    if d is None:
        return float(np.max(al))
    dmax = float(np.abs(d).max())
    if not np.isfinite(dmax):
        return np.inf
    if dmax == 0:
        return float(np.max(al))
    be = d / dmax
    if abs(float(w @ be)) > 1e-9:
        return np.inf
    pos, neg, zero = np.flatnonzero(be > 0), np.flatnonzero(be < 0), be == 0
    if not (len(pos) and len(neg)):     # the target is the smallest or the largest mean: only those assets are feasible
        return float(np.max(al[zero])) if zero.any() else np.inf
    # min over gamma of the largest line = largest crossing of a rising and a falling line (linear-programming duality)
    up, down = be[pos][:, None], -be[neg][None, :]
    cross = float(((al[pos][:, None] * down + al[neg][None, :] * up) / (up + down)).max())
    return max(cross, float(np.max(al[zero]))) if zero.any() else cross


def _cov_state(S):
    """`_cov_state_lam` without the eigenvalue."""
    return _cov_state_lam(S)[:2]


def _cov_state_lam(S):
    """("not_psd", "singular" or "ok", why, smallest eigenvalue of the correlation matrix or NaN) for a finite symmetric
    covariance, from the eigenvalues of its correlation
    matrix (each asset in units of its own volatility, so assets of very different volatilities are judged alike).
    Not positive semi-definite: a negative variance, a zero variance with a non-zero covariance, a correlation that
    is not finite, or a smallest eigenvalue below -_PSD_TOL times the largest. Singular: an asset of zero variance,
    or a smallest eigenvalue within _RANK_TOL n eps of zero relative to the largest (numpy.linalg.matrix_rank uses
    n eps; the margin is for assets that are exact combinations of others)."""
    d = np.diag(S)
    pos = d > 0
    if (S[~pos] != 0).any():
        return "not_psd", "an asset whose variance is not positive has a non-zero entry in its row", np.nan
    if not pos.any():
        return "singular", "", np.nan
    sd = np.sqrt(d[pos])
    with np.errstate(all="ignore"):
        R = S[np.ix_(pos, pos)] / sd[:, None] / sd[None, :]
    if not np.isfinite(R).all():
        return "not_psd", "a covariance is too large for the two variances: the correlation is not finite", np.nan
    ev = np.linalg.eigvalsh(R)
    if ev[0] < -_PSD_TOL * ev[-1]:
        return ("not_psd", f"the smallest eigenvalue of its correlation matrix is {ev[0] / ev[-1]:.2g} times the largest",
                np.nan)
    singular = not pos.all() or ev[0] <= _RANK_TOL * len(ev) * np.finfo(float).eps * ev[-1]
    return ("singular" if singular else "ok"), "", (np.nan if singular else float(ev[0]))


def _short_error(S, w, lam, a=None, d=None) -> float:
    """Estimated relative error of a closed-form portfolio w with short sales allowed (v2.12.23); inf when it cannot
    be computed. With g = S w, c = w'S w and u_i = g_i / (sd_i sqrt(c)) (the correlation of asset i with the portfolio):
      residual = the largest of: |u - its projection on the constraints| (the first-order conditions say that u is a
                 combination of 1 / (sd sqrt(c)) for the minimum variance, of that and d / (sd sqrt(c)) for the frontier
                 point with d = mu - target, of a / (sd sqrt(c)) for the tangency portfolio with a = mu - rf);
                 |sum(w) - 1| / sum|w|; and, for the frontier point, |d'w| / (max|d| sum|w|);
      estimate = max(residual, eps) x sum|w| / lam, with lam the smallest eigenvalue of the correlation matrix.
    The floor of eps is there because the residual can be exactly zero in a wrong portfolio (two assets: the
    conditions hold by construction and the error is in the normalization); sum|w| and 1 / lam are what magnifies a
    rounding error. An estimate measured against exact arithmetic (`_ERR_TOL`), not a bound. The projection uses sums
    and products only (Gram-Schmidt, two passes)."""
    with np.errstate(all="ignore"):
        if not (np.isfinite(w).all() and np.isfinite(lam) and lam > 0):
            return np.inf
        g = S @ w
        c = float(w @ g)
        s2 = np.diag(S)
        if not (np.isfinite(g).all() and c > 0 and (s2 > 0).all()):
            return np.inf
        sc = np.sqrt(s2) * np.sqrt(c)
        aw = float(np.abs(w).sum())
        res = abs(float(w.sum()) - 1.0) / aw
        cols = [np.ones(len(w))]
        if a is not None:
            amax = float(np.abs(a).max())
            if not (np.isfinite(amax) and amax > 0 and float(w @ a) > 0):
                return np.inf
            cols = [a / amax]
        elif d is not None:
            dmax = float(np.abs(d).max())
            if not np.isfinite(dmax):
                return np.inf
            if dmax > 0:
                cols.append(d / dmax)
                res = max(res, abs(float(d @ w)) / (dmax * aw))
        basis = []
        for col in cols:
            v = col / sc
            n0 = float(np.sqrt(v @ v))
            for _ in range(2):
                for q in basis:
                    v = v - (q @ v) * q
            n1 = float(np.sqrt(v @ v))
            if n0 > 0 and n1 > 1e-13 * n0:
                basis.append(v / n1)
        r = g / sc
        for _ in range(2):
            for q in basis:
                r = r - (q @ r) * q
        est = max(res, float(np.abs(r).max()), float(np.finfo(float).eps)) * aw / lam
        return est if np.isfinite(est) else np.inf


def _long_only(S, kind: str, m=None, arg: float | None = None):
    """Long-only weights of the minimum-variance portfolio (kind "gmv"), the tangency portfolio ("tangency", arg = rf)
    or the frontier point with expected return arg ("point"), and whether the optimality gap is within _KKT_TOL.
    S positive semi-definite (`_cov_state`). Returns (weights or None, certified)."""
    k = len(S)
    try:
        with np.errstate(all="ignore"):
            scale = float(np.mean(np.diag(S)))
            if not (np.isfinite(S).all() and scale > 0):
                return None, False
            St = np.ldexp(S, -_pow2(scale))
            x0 = np.zeros(k)
            a = d = None
            if kind == "gmv":
                A, b = np.ones((1, k)), np.ones(1)
                x0[int(np.argmin(np.diag(St)))] = 1.0
            elif kind == "tangency":
                a = m - arg
                if not (a > 0).any():
                    return None, False
                at = np.ldexp(a, -_pow2(np.abs(a).max()))
                A, b = at[None, :].copy(), np.ones(1)
                j = int(np.argmax(np.where(at > 0, at / np.sqrt(np.diag(St)), -np.inf)))
                x0[j] = 1.0 / at[j]
            else:
                d = m - arg
                if not np.isfinite(d).all() or d.max() < 0 or d.min() > 0:
                    return None, False
                dmax = float(np.abs(d).max())
                dt = np.ldexp(d, -_pow2(dmax)) if dmax > 0 else d
                A, b = np.vstack([np.ones(k), dt]), np.array([1.0, 0.0])
                i, j = int(np.argmin(dt)), int(np.argmax(dt))
                if dt[i] == dt[j]:
                    x0[int(np.argmin(np.diag(St)))] = 1.0
                else:
                    x0[i] = dt[j] / (dt[j] - dt[i])
                    x0[j] = 1.0 - x0[i]
            x = _qp_active_set(St, A, b, x0, x0 > 0)
            if not (np.isfinite(x).all() and x.sum() > 0):
                return None, False
            w = x / x.sum()
            return w, bool(_kkt_gap(St, w, a=a, d=d) <= _KKT_TOL)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError):
        return None, False


def efficient_frontier(mu, cov, rf: float | None = None, short: bool = True, n_points: int = 50) -> dict:
    """Markowitz mean-variance frontier (Ang ch. 7): minimum-variance (GMV) and tangency portfolios, frontier points.

    Returns a dict (v2.12.22: keys exact):
      "method": str;
      "gmv_weights": Series (index = the assets of mu);
      "gmv": dict, keys ["return", "volatility", "sharpe"] (sharpe NaN without rf);
      "frontier": DataFrame, columns ["return", "volatility"], one row per frontier point;
      "tangency_weights", "tangency": only with rf; the same shapes as the GMV pair, the portfolio of largest Sharpe;
      "converged": dict, keys ["gmv", "tangency", "frontier_points", "frontier_requested"]: gmv and tangency True when
            the weights are returned (tangency None without rf), and how many of the n_points are in "frontier".
            Long-only, True means verified as the optimum; with short sales (v2.12.23) it means that the estimated
            relative error of the closed form is 5e-08 or less (see below);
      "warnings": list of dicts, keys ["level", "message", "action"]; relay each one. Weights and statistics are NaN
            when "converged" is False for them: a WARNING says why. Never report a NaN portfolio or replace it.

    short=True: closed form (Merton 1972). short=False: long-only weights. mu and cov in the same period units, rf
    per period like mu; any unit gives the same weights (daily, monthly, annualized).

    Long-only (v2.12.22): each portfolio is a quadratic programme solved by an active-set method on an internal scale,
    and is returned only if its optimality (KKT) conditions hold with a relative gap of 1e-10 or less, which bounds
    how far it can be from the optimum whatever the route: for the minimum-variance portfolio and the frontier points,
    variance within a factor (1 - gap)^2 of the minimum; for the tangency portfolio, a bound on the Sharpe ratio (in
    `_kkt_gap`). Before v2.12.22 the weights came from SLSQP with an absolute tolerance and no check: with daily
    returns the minimum-variance weights stopped near equal weights (the largest error in a weight had a median of
    0.14 and was above 0.01 in 519 of 520 portfolios of 2 to 50 assets; annualized inputs, above 0.01 in 215 of 520),
    with no warning. With an exactly singular covariance (a repeated asset) the minimum variance is unique and the
    weights are not: one optimum is returned. Measured with volatilities up to 6 orders of magnitude apart across the
    assets (1 tangency portfolio of 300 not verified at 6 orders); 8 orders apart, part of the portfolios cannot be
    verified and come as NaN with the WARNING.

    Inputs that give no portfolio, with a WARNING that names the cause: a missing or infinite value in cov; a cov
    that is not positive semi-definite (smallest eigenvalue of its correlation matrix below -1e-10 times the
    largest: a covariance computed pair by pair on returns with missing values, one of fewer observations than
    assets that was stored with few digits or computed in single precision, correlations typed by hand); with short
    sales, a cov that is singular to working precision (fewer observations than assets, an asset that repeats or
    combines others, an asset of zero variance: put a riskless asset in rf, not in cov). A missing value in mu leaves
    the minimum-variance weights and no frontier. cov is replaced by its symmetric part.

    With short sales (v2.12.23) each portfolio of the closed form (minimum variance, tangency, each frontier point) is
    returned only if its estimated relative error is 5e-08 or less; otherwise it is NaN, or left out of the frontier
    table, with a WARNING. The estimate (`_short_error`) is the residual of the portfolio's first-order conditions, not
    below machine epsilon, times the sum of the absolute weights, over the smallest eigenvalue of the correlation
    matrix. It is an estimate measured against exact rational arithmetic, not a bound: of 235054 portfolios of 2 to 50
    assets that were returned and compared, none was wrong by more than 1e-6 (in a weight or in the volatility) and
    the largest error was 7.3e-08; outside those designs two independent reviews found frontier points wrong by
    1.2e-06, next to a cash-like column of small variance. So `converged` True says that the estimate is within the
    tolerance, not that the portfolio is proven, and an input near the tolerance can be returned on one machine and
    refused on another. Before v2.12.23 nothing was checked: the closed form lost digits with no warning.
    What is refused now: every frontier point when the returns behind cov have a constant column, such as cash (its
    variance is rounding noise, not zero, and all of those points were wrong: put a riskless asset in rf, never in
    cov); most frontier points when the expected returns are nearly equal; nearly every portfolio when an asset
    nearly repeats or combines others; the tangency portfolio with rf below the GMV's expected return by less than
    1e-09 of the largest |mu - rf| (unchecked: with 1e-12 as the limit and an asset of much lower volatility, 144
    of 61903 tangency portfolios returned were wrong by more than 1e-6, up to 3.5e-05, with estimates below the
    tolerance; with 1e-09, none of 33525, largest error 6.8e-08). Also refused, though right, at rates that are those of the
    designs measured and grow with the number of assets: from n + 1 observations of n assets, 1.0% of the portfolios
    with 2 assets and 24.3% with 50 (from n + 2: none up to 10 assets, 1.7% with 50; from 2n: none); with volatilities
    6 orders of magnitude apart, none with 2 or 3 assets and 56.9% with 50, all of them frontier points (none with 4
    orders). Without a minimum-variance portfolio there is no frontier and no tangency portfolio. With
    expected returns that are all equal the frontier is the minimum-variance portfolio, in both branches (long-only
    with an asset of zero variance the table is then empty: see below).

    Long-only, an asset of zero variance in a positive semi-definite cov is the minimum-variance portfolio (v2.12.23;
    with several, the one of largest mean), with a NOTICE: its volatility is 0 and its Sharpe ratio NaN. The frontier
    table starts above it (a point at that asset's own return is the asset and is left out; the table is empty when
    every point is that one), and with rf below its
    return there is no long-only tangency portfolio (two riskless rates), with a WARNING.

    The tangency portfolio does not always exist, and then its weights are NaN with a WARNING: long-only, when no asset
    has mu above rf; with short sales, when rf is at or above the GMV's expected return (the closed form would give
    the portfolio of lowest Sharpe); it is also NaN when rf is below that return by less than 1e-09 of the largest
    |mu - rf| (it exists, and the closed form is unchecked there. Without an asset of much lower volatility its
    positions are enormous. With a nearly riskless asset in cov and rf equal to its mean return, 218 of 760 right
    tangency portfolios were refused, each with more than 99.9% in that asset: put its return in rf and drop it from
    mu and cov). Check first that rf is per period, like mu.

    Estimated means are very noisy and the optimizer magnifies their errors ("error maximization"): a NOTICE says so
    whenever tangency weights are returned. Prefer shrink_cov for the covariance, long-only weights, and treat the
    tangency portfolio as illustrative unless the mean estimates are well founded."""
    from reporting import _finding
    mu = pd.Series(mu, dtype=float)
    S = pd.DataFrame(cov).loc[mu.index, mu.index].to_numpy(float)
    m = mu.to_numpy()
    k = len(m)
    names = list(mu.index)
    one = np.ones(k)
    nan_w = np.full(k, np.nan)
    found = []
    conv = {"gmv": True, "tangency": None, "frontier_points": 0, "frontier_requested": int(n_points)}
    check_inputs = ("check cov for a zero variance (of an asset: a riskless asset goes in rf, not in cov; or of a "
                    "combination of assets when cov comes from fewer observations than assets: shrink_cov gives a "
                    "positive definite covariance) and for volatilities many orders of magnitude apart, fix it and "
                    "run again")
    same_units = "check that rf is per period, in the units of mu (a daily rf for daily means)"

    def stats_of(w):
        ret, vol = float(w @ m), float(np.sqrt(w @ S @ w))
        return ret, vol, (ret - rf) / vol if rf is not None and vol != 0 else np.nan

    w_tan = None
    with np.errstate(all="ignore"):         # the symmetric part, in both branches; halving first: no overflow; the
        S = np.array(S / 2 + S.T / 2, order="F" if S.flags.f_contiguous else "C")    # layout kept: same bits as before
    n_bad = (int((~np.isfinite(m)).sum()), int(np.triu(~np.isfinite(S)).sum()))
    state, why, lam = ("not_finite", "", np.nan) if n_bad[1] else _cov_state_lam(S)
    no_cov = state == "not_finite" or state == "not_psd" or (short and state == "singular")
    mu_ok = n_bad[0] == 0
    rf_ok = rf is None or bool(np.isfinite(rf))
    if rf is not None and not rf_ok:
        found.append(_finding("warning", f"rf is not a finite number ({rf}): the tangency weights are NaN",
                              "pass rf as a finite number per period, in the units of mu"))
    if no_cov:
        w_gmv, front, conv["gmv"] = nan_w, [], False
        nothing = "no portfolio is computed: the weights are NaN and the frontier is empty"
        if state == "not_finite":
            found.append(_finding(
                "warning", f"mu has {n_bad[0]} missing or infinite values and cov has {n_bad[1]} (variances and "
                f"covariances, each pair of assets counted once): {nothing}",
                "drop or fill the assets or periods with missing values and run again"))
        elif state == "not_psd":
            found.append(_finding(
                "warning",
                f"cov is not positive semi-definite ({why}): some combination of assets would have a negative "
                f"variance; {nothing}",
                "the usual causes: (1) a covariance computed pair by pair on returns with missing values (pandas "
                ".cov()): drop the assets or periods with most gaps and use shrink_cov, which keeps the complete "
                "rows; (2) a covariance of fewer observations than assets, or with a repeated asset, that was stored "
                "with few digits or computed in single precision: compute it again in double precision from the "
                "returns, or use shrink_cov; (3) correlations typed by hand that are not a correlation matrix: "
                "correct them. Then run again"))
        else:
            found.append(_finding(
                "warning",
                "cov is singular to working precision (fewer observations than assets, an asset that repeats or "
                "combines others, or an asset of zero variance): with short sales the minimum-variance portfolio is "
                f"not defined; {nothing}",
                "use shrink_cov for the covariance, or short=False (long-only portfolios are verified one by one), "
                "and run again; a riskless asset goes in rf, not in cov"))
        if rf is not None:
            w_tan, conv["tangency"] = nan_w, False
    elif short:
        overflow = "the inverse of cov overflowed: rescale mu and cov to ordinary units (returns per period) and run again"
        loses = ("the closed form loses digits when cov is nearly singular (assets that nearly repeat or combine others, "
                 "about as many observations as assets), when an asset has a variance that is rounding noise (a constant "
                 "column in the returns, such as cash: put a riskless asset in rf, not in cov), when the expected "
                 "returns are nearly all equal, when volatilities are many orders of magnitude apart, or when rf is "
                 "within rounding of the expected return of the minimum-variance portfolio: remove the cause, or use "
                 "short=False, where each portfolio is verified as an optimum")
        est = f"an estimated relative error above {_ERR_TOL:g}"
        front = []
        with np.errstate(all="ignore"):
            Si = np.linalg.inv(S)
            C = one @ Si @ one
            w_gmv = Si @ one / C
            closed_ok = bool(np.isfinite(w_gmv).all())
            gmv_ok = closed_ok and _short_error(S, w_gmv, lam) <= _ERR_TOL
            ret_gmv = float(w_gmv @ m)
            if gmv_ok and mu_ok and m.max() == m.min():
                # equal means: every portfolio has that return; B C - A^2 below is zero up to rounding
                front = [(float(w_gmv @ m), float(np.sqrt(w_gmv @ S @ w_gmv)))] * n_points
            elif gmv_ok and mu_ok:
                A, B = one @ Si @ m, m @ Si @ m
                targets = np.linspace(min(m.min(), w_gmv @ m), max(m.max(), w_gmv @ m) * 1.5, n_points)
                D = B * C - A ** 2
                for tgt in targets:
                    lam_, gam = (C * tgt - A) / D, (B - A * tgt) / D
                    w = Si @ (lam_ * m + gam * one)
                    vol = np.sqrt(w @ S @ w)
                    if np.isfinite(vol) and _short_error(S, w, lam, d=m - tgt) <= _ERR_TOL:
                        front.append((tgt, vol))
                if len(front) < n_points:
                    found.append(_finding(
                        "warning",
                        f"{n_points - len(front)} of the {n_points} frontier points of the closed form are not "
                        f"finite or have {est}, and are left out of the frontier table",
                        loses))
        conv["frontier_points"] = len(front)
        if not closed_ok:
            conv["gmv"] = False
            found.append(_finding("warning", "the closed-form minimum-variance weights are not finite: the weights and "
                                  "the frontier are NaN", overflow))
        elif not gmv_ok:
            w_gmv, conv["gmv"] = nan_w, False
            found.append(_finding(
                "warning",
                f"the closed-form minimum-variance weights have {est}: the weights are NaN and the frontier is empty"
                + (", and so are the tangency weights" if rf is not None else ""), loses))
        if rf is not None:
            if not (rf_ok and mu_ok):
                w_tan, conv["tangency"] = nan_w, False
            elif not closed_ok:
                w_tan, conv["tangency"] = nan_w, False
                found.append(_finding("warning", "the closed-form tangency weights are not finite: the tangency "
                                      "weights are NaN", overflow))
            elif not gmv_ok:
                w_tan, conv["tangency"] = nan_w, False
            elif ret_gmv - rf > _TAN_TOL * float(np.abs(m - rf).max()):
                z = Si @ (m - rf * one)
                w_tan = z / z.sum()
                conv["tangency"] = bool(_short_error(S, w_tan, lam, a=m - rf) <= _ERR_TOL)
                if not conv["tangency"]:
                    w_tan = nan_w
                    found.append(_finding(
                        "warning", f"the closed-form tangency weights have {est}: the tangency weights are NaN", loses))
            elif ret_gmv - rf > 0:
                w_tan = nan_w
                conv["tangency"] = False
                found.append(_finding(
                    "warning",
                    f"the risk-free rate ({rf:.6g}) is below the expected return of the minimum-variance portfolio "
                    f"({ret_gmv:.6g}) by less than {_TAN_TOL:g} of the largest |mu - rf|: the normalization of the "
                    "closed form cancels there and the estimate of its error may not see it (it does not next to an "
                    "asset of much lower volatility), so the tangency portfolio is not returned; the tangency "
                    "weights are NaN",
                    f"{same_units}; if an asset in cov is nearly riskless (cash, a money-market fund), pass its "
                    "return as rf and drop it from mu and cov; without an asset of much lower volatility the "
                    "tangency portfolio has enormous positions there: report the minimum-variance portfolio; "
                    "short=False gives the long-only tangency portfolio, which is another portfolio"))
            else:
                w_tan = nan_w
                conv["tangency"] = False
                found.append(_finding(
                    "warning",
                    f"the risk-free rate ({rf:.6g}) is at or above the expected return of the minimum-variance "
                    f"portfolio ({ret_gmv:.6g}): with short sales no tangency portfolio exists (the closed form gives "
                    "the portfolio of lowest Sharpe ratio, on the inefficient branch); the tangency weights are NaN",
                    f"{same_units}; if it is, report the minimum-variance portfolio, or use short=False (a long-only "
                    "tangency portfolio exists when some asset has mu above rf)"))
    else:
        Sc = np.ascontiguousarray(S)        # row-major for the solver, whatever the layout pandas handed over
        zero = np.flatnonzero(np.diag(S) == 0)
        if len(zero):
            # cov is positive semi-definite here, so the row of a zero variance is zero: that asset alone has variance
            # zero, the minimum (v2.12.23); with several, the one of largest mean
            j = int(zero[int(np.argmax(m[zero]))]) if mu_ok else int(zero[0])
            w_gmv, ok = np.zeros(k), True
            w_gmv[j] = 1.0
            found.append(_finding(
                "notice",
                f"asset {names[j]!r} has zero variance in cov: alone it is the long-only minimum-variance portfolio "
                "(volatility 0; its Sharpe ratio is not defined); a frontier point at this asset's own expected "
                "return is that same portfolio and is left out of the frontier table, which is empty when every "
                "point is that one (no asset with a larger expected return, or n_points=1)",
                "a riskless asset goes in rf, not in cov: pass its return as rf and drop it from mu and cov to get the "
                "frontier and the tangency portfolio of the risky assets"))
        else:
            w_gmv, ok = _long_only(Sc, "gmv")
        front = []
        if not ok:
            w_gmv = nan_w
            conv["gmv"] = False
            found.append(_finding(
                "warning",
                "the long-only minimum-variance weights could not be verified as an optimum (their optimality "
                f"conditions fail at a relative gap of {_KKT_TOL:g}): the weights and the frontier are NaN or empty",
                check_inputs))
        elif mu_ok:
            # clipped: with equal means, rounding can put the GMV's return a hair outside their range
            at_zero = 0     # targets at the return of a zero-variance GMV: that asset itself, named in the NOTICE
            for tgt in np.clip(np.linspace(w_gmv @ m, m.max(), n_points), m.min(), m.max()):
                if len(zero) and tgt == m[j]:
                    at_zero += 1
                    continue
                w, okp = _long_only(Sc, "point", m, float(tgt))
                if okp:
                    front.append((tgt, np.sqrt(w @ S @ w)))
            conv["frontier_points"] = len(front)
            if len(front) < n_points - at_zero:
                found.append(_finding(
                    "warning",
                    f"{n_points - at_zero - len(front)} of the {n_points} long-only frontier points could not be "
                    "verified as optima and are left out of the frontier table",
                    f"use the {len(front)} points returned; to recover the others, {check_inputs}"))
        if rf is not None:
            w_tan, okt = None, False
            if not (rf_ok and mu_ok):
                pass
            elif not (m - rf > 0).any():
                found.append(_finding(
                    "warning",
                    f"no asset has an expected return above the risk-free rate (largest mu {float(m.max()):.6g}, rf "
                    f"{rf:.6g}): no long-only tangency portfolio exists (no long-only portfolio has a positive "
                    "Sharpe ratio); the tangency weights are NaN",
                    f"{same_units}; if it is, no risky portfolio beats the risk-free asset on these means: report "
                    "the minimum-variance portfolio"))
            elif len(zero) and (m[zero] > rf).any():
                jz = int(zero[int(np.argmax(m[zero]))])
                found.append(_finding(
                    "warning",
                    f"asset {names[jz]!r} has zero variance in cov and an expected return ({float(m[jz]):.6g}) above "
                    f"the risk-free rate ({rf:.6g}): its Sharpe ratio is unbounded, so no long-only tangency "
                    "portfolio exists (these inputs hold two riskless rates); the tangency weights are NaN",
                    "a riskless asset goes in rf, not in cov: pass its return as rf and drop it from mu and cov"))
            else:
                w_tan, okt = _long_only(Sc, "tangency", m, float(rf))
                if not okt:
                    found.append(_finding(
                        "warning",
                        "the long-only tangency weights could not be verified as an optimum (their optimality "
                        f"conditions fail at a relative gap of {_KKT_TOL:g}): the tangency weights are NaN",
                        check_inputs))
            conv["tangency"] = bool(okt)
            if not okt:
                w_tan = nan_w
    if not mu_ok and state != "not_finite":
        rest = "the frontier is empty" + (" and the tangency weights are NaN" if rf is not None else "")
        found.append(_finding(
            "warning",
            f"mu has {n_bad[0]} missing or infinite values: " + (
                f"the minimum-variance weights do not use mu and are returned (their expected return is NaN); {rest}"
                if conv["gmv"] else
                f"{rest} (the minimum-variance weights do not use mu: they are NaN for the reason in the other WARNING)"),
            "drop or fill the assets with a missing mean and run again"))
    out = {"method": "mean-variance (" + ("short sales allowed" if short else "long only") + ")",
           "gmv_weights": pd.Series(w_gmv, index=names), "frontier": pd.DataFrame(front, columns=["return", "volatility"])}
    g = stats_of(w_gmv)
    out["gmv"] = {"return": g[0], "volatility": g[1], "sharpe": g[2]}
    if w_tan is not None:
        t = stats_of(w_tan)
        out["tangency_weights"] = pd.Series(w_tan, index=names)
        out["tangency"] = {"return": t[0], "volatility": t[1], "sharpe": t[2]}
        if conv["tangency"]:
            if short and (w_tan < -0.5).any():
                found.append(_finding(
                    "warning", "tangency portfolio has large short positions: mean estimates are probably driving it",
                    "do not read these weights as a recommendation: use short=False or bounded weights, and "
                    "shrink_cov for the covariance"))
            found.append(_finding(
                "notice",
                "the tangency weights depend strongly on the expected returns: small errors in mu move them a lot, and "
                "nothing in this output measures the error of mu",
                "treat the tangency portfolio as illustrative unless the means come from a model you trust; the "
                "minimum-variance portfolio needs no means"))
    out["converged"] = conv
    out["warnings"] = found
    for w_ in found:
        if w_["level"] == "warning":
            warnings.warn(w_["message"])
    return out
