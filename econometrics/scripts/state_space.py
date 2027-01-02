"""
State-space tools: Kalman-filter regression with time-varying coefficients
(dynamic hedge ratio), maximum-likelihood estimation of its noise variances,
mean-reversion diagnostics and a pairs-trading layer built on top.

Model (Chan, 2013; Durbin & Koopman, 2012):
    y_t = a_t + b_t x_t + e_t,          e_t ~ N(0, R)          (observation)
    [a_t, b_t]' = [a_{t-1}, b_{t-1}]' + w_t,  w_t ~ N(0, Q),  Q = delta/(1-delta) * I

Key point: the trading signal must use the ONE-STEP-AHEAD prediction error
e_t = y_t - (a_{t|t-1} + b_{t|t-1} x_t) and its variance S_t. Using the residual
after updating with y_t (the filtered spread) mechanically shrinks it towards zero
and inflates backtests.

Functions
---------
kalman_regression(y, x, delta, R)          filter: predicted/filtered coefficients, innovations, z-scores, loglik
fit_kalman_regression(y, x)                MLE of delta and R (prediction-error decomposition)
half_life(spread)                          AR(1)/Ornstein-Uhlenbeck half-life of mean reversion
hurst_exponent(series)                     <0.5 mean-reverting, 0.5 random walk, >0.5 trending
pairs_position(z, entry, exit, stop)       long/short/flat state machine on z-scores
pairs_returns(y, x, hedge, position, cost) returns of the hedged spread portfolio (one-bar lag)
cointegration_pretest(y, x)                Engle-Granger both directions + Johansen trace

General state space (v2.9.0), notation x_{t+1} = A x_t + C w_{t+1}, y_t = G x_t + H v_t:
unobserved_components(y, trend, ar, seasonal, exog)
                                           local level / local linear trend / smooth trend / constant, plus latent
                                           AR, stochastic seasonal, regressors and measurement error, by maximum
                                           likelihood (exact diffuse, scale equivariant), with missing values;
                                           filtered and smoothed states, innovation checks, boundary and weak-
                                           identification findings
level_change(y, start, end, seasonal, exog)
                                           how much the level changed between two dates, with an interval that does
                                           not treat the estimated variances as known (v2.12.41)
kalman_steady_state(A, C, G, H, var_lags)  Riccati fixed point, gain, detectability, and the coefficients of the
                                           infinite VAR that y follows when only part of the state is observed
kalman_filter(y, A, C, G, H, x0, P0)       filter, smoother and log-likelihood of a system with known matrices,
                                           missing values and a time-varying G

Which one: a hedge ratio or beta that drifts -> fit_kalman_regression; the level or trend of a noisy series, with
gaps or measurement error -> unobserved_components; a system whose matrices come from theory or another
estimator (teaching, a model of your own maximized with estimation.mle) -> kalman_filter / kalman_steady_state.
Rule (interpretation-rules.md, v2.9.0): filtered states (data up to t) for decisions; smoothed states (whole
sample) only to describe the past.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize
import _console  # noqa: F401  (Windows-safe console output, see _console.py)
import _quiet


def kalman_regression(y, x, delta: float = 1e-4, R: float | None = None, init: int = 20,
                      P0: float = 1.0) -> pd.DataFrame:
    """Kalman filter for y_t = a_t + b_t x_t + e_t with random-walk coefficients.

    init : observations used for the OLS starting values (they get no z-score).
    R    : observation noise variance; default = OLS residual variance on the init window.
    Returns a DataFrame with predicted (a_pred, b_pred) and filtered (a_filt, b_filt)
    coefficients, innovation e, its std sqrt_S, z = e / sqrt_S, and the log-likelihood
    in df.attrs['loglik'].
    """
    ys = pd.Series(y).astype(float)
    xs = pd.Series(x, index=ys.index).astype(float)
    Y, X = ys.to_numpy(), xs.to_numpy()
    n = len(Y)
    Xi = np.column_stack([np.ones(init), X[:init]])
    theta, *_ = np.linalg.lstsq(Xi, Y[:init], rcond=None)
    if R is None:
        R = float(np.var(Y[:init] - Xi @ theta, ddof=2))
    P = np.eye(2) * P0 * max(R, 1e-12)
    Q = delta / (1 - delta) * np.eye(2)
    cols = {k: np.full(n, np.nan) for k in ["a_pred", "b_pred", "a_filt", "b_filt", "e", "sqrt_S", "z"]}
    ll = 0.0
    for t in range(init, n):
        th_p = theta                          # random walk: predicted state = last filtered
        P_p = P + Q
        F = np.array([1.0, X[t]])
        e = Y[t] - F @ th_p
        S = F @ P_p @ F + R
        K = P_p @ F / S
        theta = th_p + K * e
        P = (np.eye(2) - np.outer(K, F)) @ P_p
        P = 0.5 * (P + P.T)
        cols["a_pred"][t], cols["b_pred"][t] = th_p
        cols["a_filt"][t], cols["b_filt"][t] = theta
        cols["e"][t], cols["sqrt_S"][t] = e, np.sqrt(S)
        cols["z"][t] = e / np.sqrt(S)
        ll += -0.5 * (np.log(2 * np.pi * S) + e ** 2 / S)
    out = pd.DataFrame(cols, index=ys.index)
    out.attrs.update({"loglik": ll, "delta": delta, "R": R})
    return out


def fit_kalman_regression(y, x, init: int = 20, show: bool = True):
    """Choose delta and R by maximum likelihood instead of hand-tuning (which overfits
    if tuned on backtest P&L). Returns (filter_output, params)."""
    def nll(p):
        d = 1 / (1 + np.exp(-p[0]))           # delta in (0,1)
        r = np.exp(p[1])
        return -kalman_regression(y, x, delta=d, R=r, init=init).attrs["loglik"]
    ys = pd.Series(y).astype(float).to_numpy()
    r0 = np.log(np.var(np.diff(ys[: max(init * 3, 60)])) + 1e-12)
    best = None
    for d0 in (1e-6, 1e-5, 1e-4, 1e-3):
        res = optimize.minimize(nll, [np.log(d0 / (1 - d0)), r0], method="Nelder-Mead",
                                options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 400})
        if best is None or res.fun < best.fun:
            best = res
    d = 1 / (1 + np.exp(-best.x[0]))
    r = float(np.exp(best.x[1]))
    out = kalman_regression(y, x, delta=d, R=r, init=init)
    if show:
        bp = out["b_pred"].dropna()
        print(f"\nKalman regression (MLE): delta = {d:.2e}, R = {r:.4g}, loglik = {out.attrs['loglik']:.1f}")
        print(f"Hedge ratio b_t: start {bp.iloc[0]:.3f}, end {bp.iloc[-1]:.3f}, "
              f"range [{bp.min():.3f}, {bp.max():.3f}]")
        z = out["z"].dropna()
        print(f"Standardized innovations: mean {z.mean():.3f}, sd {z.std():.3f} "
              "(≈0 and ≈1 if the model is well specified)")
    return out, {"delta": d, "R": r, "loglik": out.attrs["loglik"]}


def half_life(spread: pd.Series) -> dict:
    """Δs_t = c + phi s_{t-1} + u_t ; half-life = -ln 2 / ln(1 + phi)."""
    import statsmodels.api as sm
    s = pd.Series(spread).dropna()
    ds = s.diff().dropna()
    lag = s.shift(1).loc[ds.index]
    res = sm.OLS(ds, sm.add_constant(lag)).fit()
    phi = res.params.iloc[1]
    hl = -np.log(2) / np.log(1 + phi) if -1 < phi < 0 else np.inf
    return {"phi": phi, "t_phi": res.tvalues.iloc[1], "half_life": hl,
            "note": "t_phi follows Dickey-Fuller, not normal, critical values (≈ -2.86 at 5%)"}


def hurst_exponent(series, max_lag: int = 100) -> float:
    s = np.asarray(pd.Series(series).dropna(), float)
    lags = np.arange(2, min(max_lag, len(s) // 4))
    tau = [np.std(s[l:] - s[:-l]) for l in lags]
    return float(np.polyfit(np.log(lags), np.log(tau), 1)[0])


def pairs_position(z: pd.Series, entry: float = 2.0, exit: float = 0.5,
                   stop: float | None = 4.0) -> pd.Series:
    """+1 = long spread (long y, short b*x) when z < -entry; -1 = short spread when
    z > entry; flat when |z| < exit or (optional) |z| > stop (relationship breaking)."""
    pos = np.zeros(len(z))
    cur = 0.0
    zz = z.to_numpy()
    for t, v in enumerate(zz):
        if np.isnan(v):
            pos[t] = cur = 0.0
            continue
        if stop is not None and abs(v) > stop:
            cur = 0.0
        elif cur == 0:
            cur = 1.0 if v < -entry else (-1.0 if v > entry else 0.0)
        elif cur == 1 and v > -exit:
            cur = 0.0
        elif cur == -1 and v < exit:
            cur = 0.0
        pos[t] = cur
    return pd.Series(pos, index=z.index, name="spread_position")


def pairs_returns(y_price: pd.Series, x_price: pd.Series, hedge: pd.Series, position: pd.Series,
                  cost_bps: float = 5.0) -> pd.DataFrame:
    """Hedged spread: 1 unit of y against hedge_t units of x, decided at t, held over t+1.
    Return = P&L / gross exposure at t. hedge should be b_pred or b_filt at t (known at t)."""
    pos = position.shift(1).fillna(0.0)
    h = hedge.shift(1)
    py, px = y_price.shift(1), x_price.shift(1)
    pnl = pos * (y_price.diff() - h * x_price.diff())
    gross = py.abs() + (h * px).abs()
    ret = (pnl / gross).fillna(0.0)
    turnover = (pos.diff().abs().fillna(pos.abs()) * 2)        # two legs
    ret = ret - turnover * cost_bps / 1e4
    return pd.DataFrame({"position_held": pos, "hedge_ratio": h, "strategy_return": ret,
                         "turnover": turnover})


def cointegration_pretest(y: pd.Series, x: pd.Series, show: bool = True) -> dict:
    """Engle-Granger is not symmetric: run it both ways and confirm with Johansen.

    v2.6.11: each Engle-Granger direction runs with the residual-ADF lags chosen by AIC (the EG_p_* keys, as
    before) and by BIC (EG_p_*_bic). A direction counts as evidence only when both criteria reject at 5%; when
    they disagree (EG_lag_sensitive) the pretest says so. Johansen uses det_order=0, which declares full rank
    too often for driftless random walks (time-series.md §7): johansen_full_rank flags that case, and then
    cointegrated_5% is False and the pretest gives no verdict (two I(0) series also make Engle-Granger reject).
    """
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    from diagnostics import FULL_RANK_DET0, _engle_granger
    d = pd.concat([y, x], axis=1).dropna()
    eg = {(a, b, crit): _engle_granger(d.iloc[:, a], d.iloc[:, [b]], "c", crit)
          for a, b in ((0, 1), (1, 0)) for crit in ("aic", "bic")}
    p_yx, p_xy = eg[(0, 1, "aic")]["p"], eg[(1, 0, "aic")]["p"]
    p_yx_b, p_xy_b = eg[(0, 1, "bic")]["p"], eg[(1, 0, "bic")]["p"]
    robust = (max(p_yx, p_yx_b) < 0.05) or (max(p_xy, p_xy_b) < 0.05)
    sensitive = any((pa < 0.05) != (pb < 0.05) for pa, pb in ((p_yx, p_yx_b), (p_xy, p_xy_b)))
    j = coint_johansen(d, det_order=0, k_ar_diff=1)
    trace, cv95 = j.lr1[0], j.cvt[0, 1]
    full_rank = bool(j.lr1[0] > j.cvt[0, 1] and j.lr1[-1] > j.cvt[-1, 1])   # rank k: every trace H0 rejected (r2)
    out = {"EG_p_y_on_x": p_yx, "EG_p_x_on_y": p_xy, "EG_p_y_on_x_bic": p_yx_b, "EG_p_x_on_y_bic": p_xy_b,
           "EG_lag_sensitive": sensitive, "Johansen_trace_r0": trace, "Johansen_cv95": cv95,
           "johansen_full_rank": full_rank, "cointegrated_5%": bool(robust and trace > cv95 and not full_rank)}
    if show:
        print(f"\nCointegration pretest: EG p (y~x) = {p_yx:.3f} AIC / {p_yx_b:.3f} BIC, "
              f"EG p (x~y) = {p_xy:.3f} AIC / {p_xy_b:.3f} BIC, "
              f"Johansen trace r=0: {trace:.2f} vs 5% cv {cv95:.2f} → "
              + ("cointegrated" if out["cointegrated_5%"] else
                 "no verdict: Johansen gives full rank, so cointegration is not established (see below)" if full_rank
                 else "NOT clearly cointegrated: a mean-reversion strategy rests on an unproven relationship"))
        if sensitive:
            print("Engle-Granger changes conclusion with the lag choice of the residual ADF (AIC vs BIC): "
                  "only a direction where both reject counts.")
        if full_rank:
            print(FULL_RANK_DET0)
    return out


# ===================================================================== general state space (v2.9.0, proposal E4)
# Structural time-series models (Harvey 1989; Durbin and Koopman 2012) and linear Gaussian systems given by their
# matrices, in the notation of QuantEcon's "Kalman Filter" lectures:
#     x_{t+1} = A x_t + C w_{t+1},   y_t = G x_t + H v_t,   w, v ~ N(0, I);  Q = C C', R = H H'.
# The engine is statsmodels' state-space code; the references that check it are written in the tests.

_TRENDS = {"local level": dict(level=True, stochastic_level=True),
           "local linear trend": dict(level=True, stochastic_level=True, trend=True, stochastic_trend=True),
           "local level with drift": dict(level=True, stochastic_level=True, trend=True, stochastic_trend=False),
           "smooth trend": dict(level=True, stochastic_level=False, trend=True, stochastic_trend=True),
           "constant": dict(level=True, stochastic_level=False)}
_BOUNDARY = 1e-6          # a variance below this share of the largest one is "at zero" (claude/medicoes-v2.9.0.md, M5)
_CORR_WEAK = 0.9          # |corr| between an AR coefficient and a variance that flags weak identification (M6)
_BAND_MIN_N = 100         # below this many observations in the likelihood the bands of the states get a NOTICE (v2.12.41)


def _sv():
    from reporting import SKILL_VERSION
    return SKILL_VERSION


def _as_series(y, name="y") -> pd.Series:
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f"{name} has {y.shape[1]} columns: pass one series (unobserved_components is univariate)")
        y = y.iloc[:, 0]
    if isinstance(y, pd.Series):
        s = y.copy()
    else:
        a = np.asarray(y)
        if a.ndim > 1 and sum(d > 1 for d in a.shape) > 1:
            raise ValueError(f"{name} is a matrix: pass one series")
        s = pd.Series(a.ravel())
    if s.dtype.kind in "mMcSUV" or isinstance(s.dtype, pd.DatetimeTZDtype):
        raise ValueError(f"{name} is not a real-valued series (dates, durations, complex or text): convert it")
    raw = s.copy()
    s = pd.to_numeric(s, errors="coerce").astype(float)
    bad = int((s.isna() & raw.notna()).sum())
    if bad:
        raise ValueError(f"{name} has {bad} non-numeric values: convert them (or set them to NaN if they are missing)")
    if np.isinf(s.to_numpy()).any():
        raise ValueError(f"{name} has infinite values: replace them with NaN (missing) or fix them")
    return s


def _diff_scale(v: np.ndarray) -> float:
    """SD of the first differences between consecutive observed values (the scale used to standardize y)."""
    v = v[~np.isnan(v)]
    d = np.diff(v)
    s = float(np.std(d)) if len(d) > 1 else 0.0
    if not np.isfinite(s) or s <= 0:
        s = float(np.std(v))
    return s


def unobserved_components(y, trend: str = "local level", ar: int = 0, seasonal: int | None = None, exog=None,
                          stochastic_seasonal: bool = True, alpha: float = 0.05, maxiter: int = 1000,
                          show: bool = True) -> dict:
    """Structural time-series model by maximum likelihood: level or trend + latent AR + seasonal + measurement error.

    Returns a dict (v2.9.0: keys exact):
      "table"             DataFrame, index = parameters ("sigma2.irregular", "sigma2.level", "sigma2.trend",
                          "sigma2.seasonal", "sigma2.ar", "ar.L1".., "beta.<column>"), columns ["estimate", "se", "z",
                          "p", "ci_low", "ci_high"]; variances: p NaN (a test of 0 is on the boundary), CI on the log
                          scale, NaN when the variance is at zero or its SE exceeds it; in the units of y
      "signal_to_noise"   dict, component variance / irregular variance (NaN if it is at zero)
      "states"            DataFrame, index of y, columns "<state>_filtered", "<state>_filtered_se", "<state>_smoothed",
                          "<state>_smoothed_se" for state in level, trend, seasonal, ar (those in the model);
                          "level_smoothed_ci_low", "level_smoothed_ci_high"
      "innovations"       Series, standardized one-step-ahead prediction errors (NaN where y is missing or diffuse)
      "diagnostics"       dict, keys ["ljung_box_p", "ljung_box_robust_p", "ljung_box_robust_caution",
                          "ljung_box_lags", "normality_p", "heteroskedasticity_p"] ("ljung_box_p" is the classical
                          one, as before v2.12.19; the caution is a bool)
      "loglik"            float, log-likelihood (exact diffuse) in the units of y
      "n"                 int, observed values minus the diffuse states (what LR tests compare)
      "k"                 int, estimated parameters
      "converged"         bool
      "missing"           dict, keys ["n_missing", "positions"] (positions = index labels)
      "used"              dict, keys ["trend", "ar", "seasonal", "stochastic_seasonal", "exog", "scale", "exog_scale",
                          "initialization", "n_obs", "n_missing", "n_diffuse", "optimizer", "fallbacks", "alpha",
                          "level_interval", "skill_version"]
      "warnings"          list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r["states"]["level_filtered"].iloc[-1]; r["table"].loc["sigma2.level", "estimate"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    y       : Series (or one-column DataFrame) with a regular frequency: one row for each date, NaN where the value is
              missing (the update is skipped there). Neighbouring rows are taken as neighbouring dates, and the season
              of a row comes from its position. So since v2.12.42 the index is read as level_change reads it: a missing
              label, monthly, quarterly, weekly or yearly periods with one missing, and dates that come twice or are
              out of order are refused; dates or numbers that are not equally spaced, and an index that is not read as
              dates (text), get a NOTICE. Measured with the rows of a block of months taken out of a series of 120, and
              nothing put in their place: without a seasonal (6 or 24 months out) the 95% band of the smoothed level
              next to the block held the true level in 67% to 85% of series (92% to 94% with those months as rows with
              NaN); with a seasonal of period 12 and 6 months out, in 16% to 47% (91% to 92%), with the variance of the
              level 36 times as large.
    trend   : "local level" (random walk + noise), "local linear trend" (level and slope random walks), "local level
              with drift" (level moves, fixed slope), "smooth trend" (only the slope moves), "constant" (a fixed
              mean, for a stationary latent AR + noise).
    ar      : order of a latent stationary AR component (0 = none). AR(p) + noise is an ARMA(p, p): with low AR
              coefficients the AR and noise variances are weakly identified (warning).
    seasonal: period of a seasonal component (12 monthly, 4 quarterly), or None; stochastic_seasonal=False fixes it.
    exog    : regressors (DataFrame, Series or array; same rows as y, aligned on y's index when both have one; no missing value where y has one: since v2.12.42 a NaN where y is NaN is
              accepted, no number that stands there is used, and a column that does not move, or repeats another, at the
              dates where y has a value is refused); each column is divided by its SD before fitting and the coefficient converted
              back.
    Initialization: exact diffuse (Durbin and Koopman). y is divided by the SD of its first differences before
    fitting and the results are converted back: statsmodels' defaults are not scale equivariant (on the Nile they
    give 15078 and 1479, on the Nile x 1000 variances of 17041 and 10157 in the original units, with converged =
    True; claude/medicoes-v2.9.0.md, M4, in the development repository).
    Filtered states use data up to and including t (usable for decisions at t); smoothed states use the whole
    sample (description of the past only: never in a signal, forecast or backtest). Two fits with a different
    number of diffuse states (local level and local linear trend) are not nested in this likelihood: n differs,
    estimation.lr_test refuses them, and their LR changes with the units of y; compare them by one-step-ahead
    forecast errors on the same window. A variance against zero, same n: local level against "constant", the
    slope of a local linear trend against "local level with drift", its level against "smooth trend", a seasonal
    against stochastic_seasonal=False; the LR of such a pair does not follow the 50:50 mixture of chi2(0) and chi2(1)
    (at 5% it rejected 1.5% to 6.5% of the time under the null, review r2 of v2.9.0): use a parametric bootstrap of
    the LR from the nested fit. Extra starts (each component variance near zero) guard against local optima.
    The bands of the states (v2.12.41): the "_se" columns come from the smoother run at the estimated variances, as if
    they were known, and are too narrow in a short series. Measured in the local level with normal errors (1000 series
    for each n and each signal-to-noise ratio of 0.01, 0.1 and 1; the 95% band of the smoothed level at the last
    date, where it is also the filtered one): it held the true level in 81% to 88% of series with n = 40, 81% to 93%
    with n = 80, 89% to 95% with n = 200 and 94% to 96% with n = 500 (at the middle date: 86% to 90%, 87% to 93%, 91% to
    94% and 94% to 95%). A NOTICE says so when the likelihood has fewer than 100 observations or the variance of a state
    is at zero or imprecise: with it the band held in 81% to 93% (and in 62% of the 125 series of n = 200 that got it),
    without it in 93% to 96%; with t(5) errors, 78% to 92% (66% of the 174 of n = 200) and 93% to 97%; with a
    seasonal of period 12 in the data and in the model, 79% to 94% and 93% to 95%. Models with a slope or a latent
    AR: not measured. With regressors (v2.12.42) the smoother takes their coefficients as known too, and the band of
    the level, which is the level with the regressors at zero, is too narrow in long series as well: with one regressor
    that is a random walk it held in 58% to 91% with n = 40 and 80 and in 72% to 93% with n = 200. Other regressors can
    be far worse (last date): with a step, a dummy of 0 and 1, in 45% to 62% with n = 80 and 60% to 70% with n = 200;
    with one whose mean is 20 times its SD, in 30% and 46%. So with regressors the NOTICE always comes, also with
    trend="constant": there, with no latent AR and no seasonal or a fixed one, least squares gives the level with its SE (with a
    latent AR or a seasonal that moves it does not). Not covered by the NOTICE: a level that moves much more than the error. With a ratio of 10 the band held in
    62% to 81% (79% to 81% with n = 200), because the variance of the error is then often estimated at zero or is
    imprecise; the function says so in a finding of its own ("sigma2.irregular").
    The interval of the smoothed level (v2.12.42): with trend="local level", ar=0 and no seasonal or a fixed one
    (stochastic_seasonal=False), with or without exog, "level_smoothed_ci_low" and "level_smoothed_ci_high" are the
    limits at 1 - alpha for each date, made as in level_change: given the ratio of the variances the level is a Student
    t (the first level, the coefficients, the seasonal pattern and the error variance integrated out), and the interval
    is the equal-tailed one of the mixture over the ratio, with a half-Cauchy(0, 1) prior on its square root. It is the
    interval of the same level as "level_smoothed" (regressors at zero, averaged over the seasons), which stays the
    estimate at the most likely variances and need not be at the centre, nor always inside. Measured (1000 series in
    each of 36 designs: the level alone, with 15% of the dates missing, with a fixed seasonal of 12, with one regressor
    that is a random walk; n = 40, 80, 200; ratio 0.01, 0.1, 1; at the first, the middle and the last date; alpha
    0.05): it held the true level in 91% to 98% of series, and its median width was 0.97 to 1.51 times that of someone
    who knew the variances. With t(5) errors, 93% to 95%; with a ratio of 10, 93% to 97%. It fails when the model does:
    with a measurement error that is an AR(1) of 0.5 it held in 72% to 76%, and with a level that drifts by one SD of
    the error per date in 49% to 69% (a slope belongs in the model then). Read the innovation checks first, but one
    that does not reject is no proof: with that AR(1) the WARNING came in 6% to 32% of series (n = 40 to 200; 83% with
    500), and with up to 200 dates the interval held as little without it. One date at a time: the whole path is inside
    less often. For the change between two dates level_change gives an interval; two of these do not. It uses the whole
    sample (a description of the past; at the last date it is also the interval of the filtered level).
    used["level_interval"] says how the two columns were made or why they are NaN; None: the model has no such columns.
    Identification (v2.12.42): a WARNING, in every model, names what the dates where y has a value do not determine among
    the level, the slope, the seasonal pattern and the coefficients (a season never observed, a regressor that the
    seasonal reproduces, a straight line as regressor next to a slope): other values of them fit equally well. The standard error
    of a coefficient that it names is NaN. With a season never observed every innovation is NaN, and a WARNING says that
    no check of the innovations was made.
    Coefficients of exog (v2.12.42): the search ends at the ones of generalized least squares at the variances it found (a
    WARNING when it does not). Their standard errors in the table come from the scores, and are far too large for a
    regressor that moves at few dates (the dummy of one date: 4.1 times in the median of 108 series): a NOTICE then gives
    the coefficient, the standard error and the p of generalized least squares. Those take the variances as known: with 120
    dates their 95% interval held the true coefficient in 88% to 95% of simulated series.
    Autocorrelation of the innovations (v2.12.19): the warning comes from "ljung_box_robust_p", the robust
    Ljung-Box of volatility._robust_q on the standardized innovations (each lag with only the pairs of dates that
    are both observed), read against chi2(lags) with nothing discounted for the estimated parameters.
    "ljung_box_p" is the classical statistic (statsmodels, chi2(lags - k + 1)), printed next to it: it assumes
    innovations with a constant variance. Measured without autocorrelation (v2.12.19; 69 cells of 400 or 1000
    series: local level, local linear trend, latent AR and seasonal of 12; n = 60 to 2000; measurement error iid
    normal, t(5) or GARCH(1,1)-t(6), a stochastic volatility or a threefold break in the scale of every shock;
    with 10% of the dates missing): the robust test rejected 1.5% to 6.8% at 5% (1.5% to 3.8% with a latent AR:
    conservative); the classical one 4.0% to 10.0% with a constant variance and 8.1% to 55.0% with a variance
    that changes, more as n grew. Discounting the parameters took the robust test up to 10.0% (chi2(lags - k + 1))
    and 13.0% (chi2(lags - k)). Power of the robust test for a local level, n = 300: 53% with an AR(1) measurement
    error of 0.5 (34% when that error is also GARCH) and 84% with a fixed seasonal of period 12 left out; with
    n = 1000, 93% to 100%. Not rejecting is not evidence of no autocorrelation.
    Limits of that test (reviews r1 and r2 of v2.12.19; 400 series per cell):
    - a series that is mostly one value (a count with a rare event, an indicator, intermittent demand), or
      innovations that are very skewed: the robust statistic rejects without any autocorrelation. Of 123
      simulated designs of counts, indicators and intermittent series (n = 120 to 1000), the caution described
      next held in most series of 71, and in those the robust statistic rejected 5.8% to 95.5% of series at 5%
      and the classical one 3.5% to 13.5% (in the other 52: 2.8% to 12.5% and 3.8% to 13.0%); with errors that
      are only skewed, lognormal, it rejected 1.0% to 2.8%, and 70% to 74% of those series pass the skewness limit.
      "ljung_box_robust_caution" is True when skewness² / sqrt(n) of the innovations is above 0.15 or more than
      75% of the observed values of y are the same number (the two limits of volatility.stylized_facts). Under
      caution the warning needs the two statistics to reject, and a rejection by one of them alone is a NOTICE
      that needs confirmation. The warning then came in 2.0% to 13.2% of the series of those 71 designs, and in
      1.2% to 3.0% of series that were 80% zeros with a variance that changes in the rest, where the classical
      statistic rejected 24.2% to 53.0%. The cost, with real dynamics left out: on counts with 90% zeros (INAR(1)
      of 0.3 and of 0.5), intermittent demand with clustered events and a seasonal indicator the warning came in
      54.0% to 59.0% of series with n = 300 (the classical statistic rejected 62.0% to 79.8%, the robust one
      58.8% to 92.2%) and in 91.0% to 100% with n = 1000; with an AR(1) error of 0.5 and lognormal shocks,
      n = 300, in 33.8% (the robust statistic: 36.5%); with a seasonal of period 12 left out next to one value 30
      standard deviations away, in 1.8% (15.8%).
      With few observations the skewness limit is passed by chance (18.6% of samples of 12 independent normal
      values, 8.2% of 20 and 3.0% of 30); and where the classical p is not computed (too few lags for the
      parameters: a local level with about 10 observations) the warning cannot come under caution, and the
      NOTICE says that the classical statistic was not computed.
    - heavy-tailed or skewed errors with a constant variance: the classical statistic sees more there (an AR(1)
      measurement error of 0.5 with t(3), t(5), exponential or lognormal shocks, n = 300: the robust test rejected
      in 36.5% to 51.2% of series, the classical one in 50.0% to 61.0%; n = 1000: 93.0% to 99.8% and 99.8% to
      100%). When only the classical one rejects, no date is missing and nothing points to a changing variance,
      that is some evidence of dynamics left out in a short or medium sample: with errors of constant variance
      and n = 120 and 300 only the classical one rejected in 5.5% to 17.5% of series with that AR(1) error and in
      0.5% to 3.5% without it; with n = 1000, in 0.0% to 6.8% and in 1.8% to 5.0%.
    - missing dates: where y is observed only every second or third date, the lags in between have no pair of
      observed dates, the robust statistic is not computed (the printed line says so) and the classical one
      decides, as before v2.12.19; with most dates missing the robust one has few pairs per lag and can hardly
      reject; with a third of the sample missing in one block and a constant variance the classical one rejected
      17.2% (n = 120) and 29.2% (n = 300) of series without autocorrelation, the robust one 3.2% and 4.5%."""
    import warnings as _w
    import statsmodels.api as sm
    from scipy import stats
    from reporting import _finding, _print_findings
    from volatility import _robust_q, _SKEW_RATIO_MAX, _ZERO_SHARE_MAX
    import _ties
    if trend not in _TRENDS:
        raise ValueError(f"trend must be one of {list(_TRENDS)}")
    if int(ar) != ar or ar < 0:
        raise ValueError("ar must be a non-negative integer")
    ar = int(ar)
    if seasonal is not None and (int(seasonal) != seasonal or seasonal < 2):
        raise ValueError("seasonal must be an integer period >= 2, or None")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    ys = _as_series(y)
    spacing = _lc_spacing(ys.index, "unobserved_components")     # v2.12.42 (SS-05): refuses what is certainly wrong
    v = ys.to_numpy()
    n_obs, miss = len(v), np.isnan(v)
    s = _diff_scale(v)
    if not np.isfinite(s) or s <= 0:
        raise ValueError("y is constant (or has fewer than two observed values): there is nothing to decompose")
    X, xnames, xsd = None, [], []
    if exog is not None:
        if isinstance(exog, pd.Series):
            Xd = exog.to_frame(name=exog.name if exog.name is not None else "x1")
        elif isinstance(exog, pd.DataFrame):
            Xd = exog
        else:
            Xa = np.asarray(exog)
            if Xa.ndim == 1:
                Xa = Xa.reshape(-1, 1)
            if Xa.ndim != 2 or Xa.shape[0] != n_obs:
                raise ValueError(f"exog has shape {Xa.shape}: it needs one row per value of y ({n_obs} rows, one "
                                 "column per regressor); transpose it if the regressors are in rows, and give it the rows "
                                 "that y got if y was reindexed (NaN is accepted where y has no value)")
            Xd = pd.DataFrame(Xa, index=ys.index)
            Xd.columns = [f"x{i + 1}" for i in range(Xd.shape[1])]
        if len(Xd) != n_obs:
            raise ValueError("exog must have the same number of rows as y (when y was reindexed to put dates back, reindex exog "
                             "too, exog.reindex(y.index): a NaN in exog where y has no value is accepted, and is not used)")
        if Xd.columns.duplicated().any():
            raise ValueError(f"exog has more than one column with the name of {_lc_names(Xd.columns[Xd.columns.duplicated()].unique())}: "
                             "give each regressor its own name")
        for c_ in Xd.columns:
            if Xd[c_].dtype.kind in "mMcSUV" or isinstance(Xd[c_].dtype, pd.DatetimeTZDtype):
                raise ValueError(f"exog column {c_!r} is not a real number (dates, durations, complex or text): "
                                 "convert it")
        if isinstance(y, (pd.Series, pd.DataFrame)) and isinstance(exog, (pd.Series, pd.DataFrame)) \
                and not Xd.index.equals(ys.index):
            raise ValueError("exog and y have different indexes: align them (exog.reindex(y.index)) so that each "
                             "regressor is matched to its own date")
        X = Xd.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        X = _lc_unused(Xd, X, miss)
        if not np.isfinite(X).all():
            raise ValueError("exog has missing, non-numeric or infinite values: every value has to be a finite number, and a NaN "
                             "is accepted only at a date where y has no value")
        xsd = np.std(X, axis=0)
        if _lc_constant(X).any():
            raise ValueError(f"exog is constant at the dates where y has a value in {_lc_names(Xd.columns[_lc_constant(X)])} (a dummy "
                             "of a date with no value is such a column): the level already holds the mean, and the data do not tell "
                             f"the coefficient; drop it (if it does move, by less than {_LC_FLAT:.0e} of its size, subtract its "
                             "mean first)")
        Z = (X - X.mean(axis=0)) / xsd                   # centred and scaled: the level absorbs a constant
        sv_ = np.linalg.svd(Z, compute_uv=False)
        if sv_[-1] < 1e-6 * sv_[0]:
            raise ValueError(f"exog columns are collinear or nearly so at the dates where y has a value (smallest/largest singular value "
                             f"{sv_[-1] / sv_[0]:.1e} of the standardized columns): their coefficients are not "
                             "identified; drop or combine columns (review r2 of v2.9.0, S2-5)")
        xnames = [str(c) for c in Xd.columns]
    kw = dict(_TRENDS[trend], irregular=True, use_exact_diffuse=True)
    if ar:
        kw["autoregressive"] = ar
    if seasonal:
        kw["seasonal"] = int(seasonal)
        kw["stochastic_seasonal"] = bool(stochastic_seasonal)
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        model = sm.tsa.UnobservedComponents(v / s, exog=None if X is None else X / xsd, **kw)
    names = list(model.param_names)
    k = len(names)
    n_diffuse = int(model.ssm.k_states) - ar          # level, slope and seasonal states are diffuse; AR stationary
    n_seen = int((~miss).sum())
    if n_seen < k + n_diffuse + 3:
        raise ValueError(f"{n_seen} observed values are too few for {k} parameters and {n_diffuse} diffuse states")
    fallbacks = []
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        res = model.fit(disp=False, maxiter=maxiter)
        # extra starts: each component variance near zero in turn (the likelihood of a structural model can have a
        # local optimum away from a boundary; review r2 of v2.9.0, S2-3: a local linear trend stopped below the drift
        # model it contains in 3 of 400 samples, with converged = True)
        sp0 = np.asarray(model.start_params, dtype=float)
        for i_, nm_ in enumerate(names):
            if nm_.startswith("sigma2.") and nm_ != "sigma2.irregular":
                sp = sp0.copy()
                sp[i_] = sp0[i_] * 1e-3
                try:
                    ra = model.fit(start_params=sp, disp=False, maxiter=maxiter)
                except Exception:
                    continue
                if ra.llf > res.llf + 1e-8 and ra.mle_retvals.get("converged", False):
                    if ra.llf > res.llf + 1e-4:
                        fallbacks.append(f"a start with {nm_} near zero reached a higher likelihood "
                                         f"(+{ra.llf - res.llf:.3g})")
                    res = ra
        if not res.mle_retvals.get("converged", False):
            fallbacks.append("Nelder-Mead from the L-BFGS point, then L-BFGS again")
            r2 = model.fit(start_params=res.params, method="nm", maxiter=20 * maxiter, disp=False)
            r3 = model.fit(start_params=r2.params, disp=False, maxiter=maxiter)
            res = r3 if r3.llf >= res.llf else res
    parts, lost, kept = _uc_apart(X, miss, trend, int(seasonal or 0), xnames)
    ib = [i for i, nm in enumerate(names) if nm.startswith("beta.")]
    gls, out = None, np.zeros(len(ib))                 # out: what has been taken out of y, in the coefficients of the fit
    if ib and kept.shape[1]:
        # v2.12.42 (review r6): at given variances the best coefficients have a formula, and the search can stop far from them with
        # converged = True (a regressor with a trend; one with a value thousands of SDs from the rest). Start again from them, with
        # their fit taken out of y: with a large coefficient that the level cancels the search ends in an abnormal line search
        for _ in range(6):
            with _w.catch_warnings():
                _w.simplefilter("ignore")
                gls = _uc_gls(v / s, X / xsd, kw, np.delete(res.params, ib), kept)
                step = gls[0] - kept.T @ (out + res.params[ib])
                away = np.abs(step) / gls[1]
                if not np.isfinite(away).all() or away.max() < _UC_NEAR:
                    break
                new = out + res.params[ib] + kept @ step
                left = sm.tsa.UnobservedComponents(v / s - X / xsd @ new, exog=X / xsd, **kw)
                for start in (res.params, sp0, 0.5 * (res.params + sp0)):        # at its own maximum the search can fail: then from elsewhere
                    sp = np.array(start, dtype=float)
                    sp[ib] = 0.0
                    ra = left.fit(start_params=sp, disp=False, maxiter=maxiter)
                    better = ra.llf > res.llf + 1e-8 and ra.mle_retvals.get("converged", False)
                    if better:
                        break
            if not better:
                break
            if ra.llf > res.llf + 1e-4:
                fallbacks.append(f"a start with the coefficients of generalized least squares reached a higher likelihood (+{ra.llf - res.llf:.3g})")
            res, out = ra, new
    converged = bool(res.mle_retvals.get("converged", False))
    # back to the units of y (and of each regressor)
    fac = []
    for nm in names:
        if nm.startswith("sigma2."):
            fac.append(s ** 2)
        elif nm.startswith("beta.x") and nm[6:].isdigit():
            fac.append(s / xsd[int(nm[6:]) - 1])
        else:
            fac.append(1.0)
    fac = np.array(fac)
    est = np.asarray(res.params) + 0.0
    est[ib] += out
    est = est * fac
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        cov = _uc_cov(res, None if X is None else kept) * np.outer(fac, fac)
    se = np.sqrt(np.where(np.diag(cov) >= 0, np.diag(cov), np.nan))
    if lost.any():
        se[np.flatnonzero([nm.startswith("beta.") for nm in names])[lost]] = np.nan     # a coefficient that the data do not determine has none
    z = stats.norm.ppf(1 - alpha / 2)
    var_idx = [i for i, nm in enumerate(names) if nm.startswith("sigma2.")]
    vmax = max(est[i] for i in var_idx)
    at_zero = [names[i] for i in var_idx if est[i] < _BOUNDARY * vmax]
    imprecise = [names[i] for i in var_idx if names[i] not in at_zero and np.isfinite(se[i]) and se[i] > est[i]]
    rows = []
    for i, nm in enumerate(names):
        if nm.startswith("sigma2."):
            if nm in at_zero or nm in imprecise or not np.isfinite(se[i]) or est[i] <= 0:
                lo = hi = np.nan
            else:
                lo, hi = est[i] * np.exp(-z * se[i] / est[i]), est[i] * np.exp(z * se[i] / est[i])
            rows.append([est[i], se[i], np.nan, np.nan, lo, hi])
        else:
            zz = est[i] / se[i] if se[i] > 0 else np.nan
            rows.append([est[i], se[i], zz, 2 * stats.norm.sf(abs(zz)), est[i] - z * se[i], est[i] + z * se[i]])
    clean = [("beta." + xnames[int(nm[6:]) - 1]) if nm.startswith("beta.x") and nm[6:].isdigit() and xnames
             else nm for nm in names]
    table = pd.DataFrame(rows, index=clean, columns=["estimate", "se", "z", "p", "ci_low", "ci_high"])
    irr = table.loc["sigma2.irregular", "estimate"]
    irr_zero = "sigma2.irregular" in at_zero
    snr = {nm.split(".", 1)[1]: (np.nan if irr_zero else float(table.loc[nm, "estimate"] / irr))
           for nm in clean if nm.startswith("sigma2.") and nm != "sigma2.irregular"}
    # states
    st = {}
    for lab, c in (("level", res.level), ("trend", res.trend), ("seasonal", res.seasonal),
                   ("ar", res.autoregressive)):
        if c is None:
            continue
        st[f"{lab}_filtered"] = np.asarray(c["filtered"]) * s
        st[f"{lab}_filtered_se"] = np.sqrt(np.maximum(np.asarray(c["filtered_cov"]), 0)) * s
        st[f"{lab}_smoothed"] = np.asarray(c["smoothed"]) * s
        st[f"{lab}_smoothed_se"] = np.sqrt(np.maximum(np.asarray(c["smoothed_cov"]), 0)) * s
    band_why = None
    covered = trend == "local level" and not ar and (not seasonal or not stochastic_seasonal)
    if covered:                                        # v2.12.42 (SS-04): an interval that averages over the ratio of the variances
        low, high, band_why = _uc_level_interval(v, X, int(seasonal or 0), alpha)
        st["level_smoothed_ci_low"], st["level_smoothed_ci_high"] = low, high
    states = pd.DataFrame(st, index=ys.index)
    nd_periods = int(res.nobs_diffuse)                 # periods of the diffuse filter (not states, not observations)
    innov = np.asarray(res.filter_results.standardized_forecasts_error[0], dtype=float).copy()
    innov[:nd_periods] = np.nan
    innov[miss] = np.nan
    innovations = pd.Series(innov, index=ys.index, name="innovation")
    n_eff = n_seen - n_diffuse
    # Ljung-Box lags: 24 (two years of monthly data, so an unmodelled seasonal of 12 shows), or 2 x the seasonal
    # period, capped at n/5
    lags = int(max(1, min(max(24, 2 * int(seasonal or 0)), n_eff // 5)))
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        try:
            lb = float(np.asarray(res.test_serial_correlation("ljungbox", df_adjust=True, lags=[lags]))[0, 1, -1])
        except Exception:
            lb = np.nan
        # v2.12.19 (SS-01): the classical statistic gives each autocorrelation the variance 1/n of innovations with a
        # constant variance; the robust one decides the warning. The products of a lag are those of two observed
        # dates (the diffuse periods and the missing dates are NaN in innov)
        try:
            q_rob = _robust_q(innov, lags, pairwise=True)[0]
            lb_rob = float(stats.chi2.sf(q_rob, lags)) if np.isfinite(q_rob) else np.nan
        except ValueError:
            lb_rob = np.nan
        try:
            nrm = float(np.asarray(res.test_normality("jarquebera"))[0, 1])
        except Exception:
            nrm = np.nan
        try:
            het = float(np.asarray(res.test_heteroskedasticity("breakvar"))[0, 1])
        except Exception:
            het = np.nan
    # review r1 of v2.12.19 (F1): the two limits of volatility.stylized_facts for the robust statistic, here on the
    # observed innovations (skewness) and on y (the share of its most frequent value: a count, an indicator or an
    # intermittent series). Past either, a rejection of the robust test is a NOTICE that needs confirmation
    v_seen, y_seen = innov[np.isfinite(innov)], v[~miss]
    skew_ratio = float(stats.skew(v_seen) ** 2 / np.sqrt(len(v_seen))) if len(v_seen) > 2 else np.nan
    rep_share = float(np.unique(y_seen, return_counts=True)[1].max() / len(y_seen))
    why_caution = (([f"very skewed innovations for this n (skewness² / √n = {skew_ratio:.2f} > {_SKEW_RATIO_MAX:g})"]
                    if skew_ratio > _SKEW_RATIO_MAX else [])
                   + ([f"{100 * rep_share:.0f}% of the observed values of y are the same number"]
                      if rep_share > _ZERO_SHARE_MAX else []))
    diagnostics = {"ljung_box_p": lb, "ljung_box_robust_p": lb_rob, "ljung_box_robust_caution": bool(why_caution),
                   "ljung_box_lags": lags, "normality_p": nrm, "heteroskedasticity_p": het}
    loglik = float(res.llf) - n_eff * np.log(s)
    warns = _uc_spacing(spacing, seasonal)
    if not converged:
        warns.append(_finding("warning", "the optimizer did not converge (also after a Nelder-Mead restart)",
                              "do not report these estimates: simplify the model (fewer components), check the "
                              "data for breaks and outliers, or give a longer sample"))
    if parts:
        warns.append(_finding(
            "warning", f"the dates where y has a value do not determine {', '.join(parts[:-1])} and {parts[-1]}: other values of them "
                       "fit y equally well",
            "report none of these from this fit, nor a band or a standard error of them (the coefficients, the slope and the level that "
            "are not named here are determined). A season that is never observed, a regressor that the seasonal pattern reproduces and, "
            "in a model with a slope, a regressor that is a straight line have this effect: fit without the seasonal, without the slope "
            "or without that regressor, or get the dates that are missing"))
    if not np.isfinite(innov).any():
        warns.append(_finding(
            "warning", "no check of the innovations was made: the filter never leaves its start (some season is never observed), so "
                       "every innovation is NaN",
            "do not read the absence of a finding on autocorrelation, on normality or on the variance as a pass: fit without the seasonal "
            "or get the dates that are missing, and read the checks of that fit"))
    if gls is not None:
        warns += _uc_coefficients(xnames, lost, kept, gls, est[ib], se[ib], s / xsd)
    for nm in at_zero:
        comp = nm.split(".", 1)[1]
        val = table.loc[nm, "estimate"]
        head = f"{nm} is estimated at zero ({val:.3g}, below {_BOUNDARY:g} of the largest variance): "
        pile = ("the MLE of a variance falls on zero with positive probability even when it is small and positive "
                "(pile-up: about a third of samples with q = 0.01 and T = 50), so say 'no evidence of variation in "
                "this sample', not 'the component is fixed'")
        if comp == "irregular":
            msg, act = head + "the series shows no measurement error beyond the components in this sample", \
                "read the filtered states as nearly the observations; check that y is not already smoothed, " \
                "interpolated or revised (that removes the noise the model expects)"
        elif comp == "ar":
            msg, act = head + "the latent AR adds no variation in this sample", \
                pile + "; the AR coefficient is not identified when its variance is zero, so the 50:50 mixture does " \
                "not apply: drop the AR component and compare the two models by one-step-ahead forecast errors"
        else:
            nested = {("level", "local level"): 'trend="constant"',
                      ("level", "local linear trend"): 'trend="smooth trend"',
                      ("level", "local level with drift"): None,
                      ("trend", "local linear trend"): 'trend="local level with drift"',
                      ("trend", "smooth trend"): None,
                      ("seasonal", trend): "stochastic_seasonal=False"}.get((comp, trend))
            msg = head + f"the {comp} component does not vary in this sample"
            act = pile + (f"; to test it, refit with {nested} (same n, nested) and compare the two log-likelihoods "
                          "by a parametric bootstrap of the LR simulated from that fit: the 50:50 chi-square mixture "
                          "of estimation.lr_test(boundary=True) is not accurate here (1.5% to 6.5% rejections at 5% "
                          "in simulations)" if nested else "; no nested model with the same n is offered for this "
                          "combination: compare by one-step-ahead forecast errors")
        warns.append(_finding("warning", msg, act))
    for nm in imprecise:
        warns.append(_finding("notice", f"{nm} is imprecise (SE {table.loc[nm, 'se']:.3g} > estimate "
                                        f"{table.loc[nm, 'estimate']:.3g}): no informative interval",
                              "read that component as weakly determined by these data; do not interpret its size"))
    ar_idx = [i for i, nm in enumerate(names) if nm.startswith("ar.L")]
    if ar_idx and np.all(np.isfinite(cov)):
        dd = np.sqrt(np.diag(cov))
        worst = 0.0
        for i in ar_idx:
            for j in var_idx:
                if dd[i] > 0 and dd[j] > 0:
                    worst = max(worst, abs(cov[i, j] / (dd[i] * dd[j])))
        if worst > _CORR_WEAK:
            warns.append(_finding(
                "warning", f"the latent AR coefficients and a variance are almost confounded (|correlation of the "
                           f"estimates| = {worst:.2f}): AR({ar}) plus noise is an ARMA({ar},{ar}), weakly identified "
                           "when the AR coefficients are not high",
                "do not interpret the AR coefficients or the split of the variance between AR and noise; report the "
                "profile of the log-likelihood over the AR coefficient, or drop the AR component and compare by "
                "one-step-ahead forecast errors"))
    # the robust statistic decides; the classical one only when the robust one could not be computed
    lb_dec, lb_name = (lb_rob, "robust Ljung-Box") if np.isfinite(lb_rob) else \
        (lb, "classical Ljung-Box, the robust one could not be computed")
    # review r1 of v2.12.19 (F1): on a count, an indicator or an intermittent series the robust statistic rejected
    # in up to 96% of simulated series without autocorrelation (the classical one in 4% to 14%). Under
    # caution the WARNING therefore needs the two statistics to reject; the robust one alone gives a NOTICE
    under_caution = bool(why_caution) and np.isfinite(lb_rob)
    both = np.isfinite(lb) and lb < alpha
    if np.isfinite(lb_dec) and lb_dec < alpha and (not under_caution or both):
        also = (f" (the robust statistic is under caution, {' and '.join(why_caution)}; the classical one rejects "
                f"too, p = {lb:.3g})" if under_caution else "")
        warns.append(_finding("warning", f"the standardized innovations are autocorrelated ({lb_name} p = "
                                         f"{lb_dec:.3g}, {lags} lags): the model leaves dynamics out{also}",
                              "add a component (AR, seasonal, slope) or a regressor and refit; until then the bands "
                              "and the variances are not reliable"))
    elif under_caution and lb_rob < alpha:
        # review r2 (F3): with too few lags for the parameters the classical p is NaN, and the message says so
        cl_txt = (f"the classical one does not (p = {lb:.3g})" if np.isfinite(lb) else
                  "the classical one was not computed (too few lags for the parameters of the model), so it cannot "
                  "confirm the rejection")
        warns.append(_finding(
            "notice", f"the robust Ljung-Box on the innovations rejects (p = {lb_rob:.3g}, {lags} lags) and "
            f"{cl_txt}, and the robust one is under caution: " + " and ".join(why_caution) + ". At level 5%, in "
            "simulated counts, indicators and intermittent series without autocorrelation of which most were under "
            "this caution, the robust statistic rejected in 6% to 96% of series (the classical one in 4% to 14%); "
            "with errors that were only skewed it kept its level (1% to 3%), and the function cannot tell the two "
            "apart. This rejection needs confirmation",
            "look at the series before adding a component. A count with a rare event, an indicator or an "
            "intermittent series is not what this model with normal errors describes, and on it this test rejects "
            "with or without dynamics: the rejection alone is no reason to add a component, and this skill has no "
            "model for counts. What confirms it there is the classical statistic rejecting too, usually with more "
            "data (with real dynamics left out of such series the two rejected together in 54% to 59% of "
            "simulated series with n = 300 and in 91% to 100% with n = 1000). A single extreme value also passes "
            "the skewness limit: refit with that date as an intervention (a dummy in exog) and read the test "
            "again. Errors that are only skewed (a series that a log makes symmetric): fit the transformed series "
            "and read the test again"))
    elif under_caution and np.isfinite(lb) and lb < alpha:
        # review r2 (F1): only the classical statistic rejects and the robust one is under caution. The NOTICE of
        # the branch below says "read the robust one", which is the statistic the function declares unreliable
        # on this series; measured (claude/scripts/v21219/tri2/t9_agregado.txt in the development repository):
        # this case came in 0.5% of independent rare-event counts, in 23% to 50% of series that were 80% zeros
        # with a changing variance in the rest and no autocorrelation, and in 3% to 26% of counts and indicators
        # with real dynamics left out (n = 300); with lognormal errors and n = 300, in 3.5% and 16.8%
        # (tri2/t8_so_classico.log there)
        warns.append(_finding(
            "notice", f"the classical Ljung-Box on the innovations rejects (p = {lb:.3g}) and the robust one does "
            f"not (p = {lb_rob:.3g}, {lags} lags), and the robust one is under caution: "
            + " and ".join(why_caution) + ". Neither statistic settles it on such a series. At level 5%, the "
            "classical one alone rejected in 0.5% of simulated independent counts with a rare event, in 23% to "
            "50% of series that were 80% zeros with a changing variance in the rest and no autocorrelation, and in "
            "3% to 26% of counts, intermittent series and indicators with real dynamics left out (n = 300); with "
            "errors that were only skewed, in 3.5% of series without autocorrelation and in 16.8% with an AR(1) "
            "error of 0.5 left out (n = 300). This rejection needs confirmation",
            "do not read the robust p as the answer here, and do not add a component yet. On a count or an "
            "intermittent series the variance of the innovations moves with the level, so the heteroskedasticity p "
            "and volatility.stylized_facts on the innovations usually find a changing variance and do not tell "
            "the cases apart. If the part of the series that is not the repeated value has a variance that changes "
            "(returns of an illiquid asset), the rejection is likely the variance; if the series is a count with a "
            "rare event and a constant rate, it is more likely real dynamics. More data settle it (with real "
            "dynamics the two statistics rejected together in 91% to 100% of simulated series with n = 1000); "
            "this skill has no model for counts. Errors that are only skewed (a series that a log makes "
            "symmetric): fit the transformed series and read the test again"))
    elif np.isfinite(lb) and lb < alpha:           # here the robust p is finite, not below alpha, and not cautioned
        gap = (" With missing dates the classical statistic is unreliable too (with a third of the sample missing "
               "in one block and a constant variance it rejected 17% to 29% of series without autocorrelation, the "
               "robust one 3% to 5%)." if miss.any() else "")
        warns.append(_finding(
            "notice", f"the classical Ljung-Box on the innovations rejects (p = {lb:.3g}) and the robust one does "
            f"not (p = {lb_rob:.3g}, {lags} lags): the classical statistic assumes innovations with a constant "
            "variance, and with a variance that changes over time it rejects without any autocorrelation (at "
            "level 5%: 8% to 55% of simulated series, where the robust one rejected 1.5% to 6.8%); with a constant "
            "variance the two disagree in this way in 1% to 6% of series." + gap,
            "read the robust one, and check the variance of the innovations before adding an AR, seasonal or slope "
            "term: volatility.stylized_facts on the innovations without their missing values looks for clustering "
            "(Ljung-Box on the squares, ARCH-LM), and the heteroskedasticity p compares the variance of the first "
            "and of the last third of the sample. If neither finds a changing variance and no date is missing, the "
            "classical rejection is some evidence of dynamics left out in a short or medium sample: with errors of "
            "constant variance and n of 120 to 300, only the classical statistic rejected in 5.5% to 17.5% of "
            "simulated series with an AR(1) measurement error of 0.5 left out and in 0.5% to 3.5% without it (with "
            "n = 1000, in 0.0% to 6.8% and in 1.8% to 5.0%: no evidence either way). Not rejecting is not evidence "
            "of no autocorrelation"))
    if np.isfinite(nrm) and nrm < alpha:
        warns.append(_finding("notice", f"the standardized innovations are not normal (Jarque-Bera p = {nrm:.3g})",
                              "look for outliers or level breaks in the innovations (values beyond 3) and model them "
                              "as interventions (exog dummies); the point estimates of the states remain usable"))
    if np.isfinite(het) and het < alpha:
        warns.append(_finding("notice", f"the innovation variance changes over the sample (p = {het:.3g})",
                              "the bands are too narrow in the volatile part and too wide in the calm one; consider "
                              "a subsample or a model with time-varying variance"))
    if miss.any():
        warns.append(_finding("notice", f"{int(miss.sum())} missing values: the filter skips the update there, so the "
                                        "filtered state at those dates is a prediction and its band is wider",
                              "report the missing dates and read the states there with their bands"))
    # v2.12.41 (SS-04): the bands come from the smoother run at the estimated variances, as if they were known. Measured
    # in the local level (claude/medicoes-v2.12.41.md in the development repository, M3): the condition below is the one
    # that left no cell under 92.5% among the series it does not flag, in two sets of 12,000 series
    state_var = [nm for nm in names if nm.startswith("sigma2.") and nm != "sigma2.irregular"]
    loose = [nm for nm in state_var if nm in at_zero or nm in imprecise]
    if xnames or (state_var and (n_eff < _BAND_MIN_N or loose)):
        why = ([f"the likelihood has {n_eff} observations, fewer than {_BAND_MIN_N}"] if n_eff < _BAND_MIN_N else []) + \
              ([f"{', '.join(loose)} {'is' if len(loose) == 1 else 'are'} at zero or imprecise"] if loose else [])
        # v2.12.42 (claude/medicoes-v2.12.42.md, M2): the smoother takes the coefficients of exog as known too
        known = "variances and the coefficients of the regressors" if xnames else "variances"
        measured = (". In simulated local levels with one regressor that is a random walk, the 95% band of the smoothed level (with "
                    "the regressor at zero) held the true level in 58% to 91% of series with 40 and 80 observations and in 72% to "
                    "93% with 200. With other regressors it can hold in far less (last date): with a step (a dummy of 0 and 1), in 45% to 62% with 80 and "
                    "60% to 70% with 200; with one whose mean is 20 times its standard deviation, in 30% and 46%. With a slope or a latent AR it was not measured" if xnames else None)
        warns.append(_finding(
            "notice", f"the bands of the states (the columns that end in _se) treat the estimated {known} as known"
            + (", and " + " and ".join(why) if why else "") + (measured or ". In simulated local levels in that case, the 95% band of the smoothed level at the "
            "last date held the true level in 81% to 93% of series with 40 and 80 observations (in 62% of those of 200 "
            "with such a variance); in the series outside that case, in 93% to 96% (200 and 500 observations). With a "
            "seasonal of period 12 in the model: 79% to 94% and 93% to 95%. With a slope or a latent AR it was not measured"),
            # a constant level and no latent AR is a regression: least squares has the covariance of the level and the coefficients
            "settle first what the warning on the dates where y has a value says, and read the bands of the fit that comes out of it"
            if trend == "constant" and parts else
            "read the band of the level as too narrow, and say so when it carries the conclusion: with a constant level and no latent "
            "AR, least squares of y on a constant, the regressors and, with a fixed seasonal, contrasts that add up to zero over the "
            "seasons gives the same level with its standard error" if trend == "constant" and not ar and not (seasonal and stochastic_seasonal) else
            "read each band as too narrow, and say so when a band carries the conclusion: the interval of the smoothed level, which "
            "does not treat the variances as known, could not be computed here (the next finding says why)" if band_why else
            ("for the smoothed level at each date give the interval of the columns level_smoothed_ci_low and "
             "level_smoothed_ci_high, which does not treat the variances as known (at the last date the filtered level is the "
             "smoothed one); the filtered level of an earlier date and every other state have no such interval: read their _se "
             "as too narrow" if covered else
             "read each band as too narrow, and say so when a band carries the conclusion: no column of this model corrects it. "
             "With a local level, no latent AR and a seasonal that is fixed (stochastic_seasonal=False) the function gives an "
             "interval of the smoothed level that does not treat the variances as known")
            + ". For how much the level changed between two dates, use state_space.level_change (local level, with a fixed "
            "seasonal and regressors)"))
    if band_why:
        warns.append(_finding("notice", f"the interval of the smoothed level was not computed (level_smoothed_ci_low and _ci_high are NaN): "
                                        f"{band_why}", _UC_NO_INTERVAL.get(band_why, _UC_NO_INTERVAL[""])
                              + "; do not read the _se columns as an interval of the level"))
    used = {"trend": trend, "ar": ar, "seasonal": seasonal, "stochastic_seasonal": bool(stochastic_seasonal),
            "exog": xnames, "scale": s, "exog_scale": [float(x) for x in xsd],
            "initialization": "exact diffuse", "n_obs": n_obs, "n_missing": int(miss.sum()), "n_diffuse": n_diffuse,
            "optimizer": "L-BFGS (statsmodels MLE)", "fallbacks": fallbacks, "alpha": alpha,
            "level_interval": (None if not covered else f"not computed: {band_why}" if band_why else
                               f"averaged over q, half-Cauchy(0, {_LC_PRIOR:g}) on sqrt(q)"),
            "skill_version": _sv()}
    out = {"table": table, "signal_to_noise": snr, "states": states, "innovations": innovations,
           "diagnostics": diagnostics, "loglik": loglik, "n": n_eff, "k": k, "converged": converged,
           "missing": {"n_missing": int(miss.sum()), "positions": list(ys.index[miss])},
           "used": used, "warnings": warns}
    if show:
        comp_txt = trend + (f" + AR({ar})" if ar else "") + (f" + seasonal({seasonal})" if seasonal else "") + \
            (f" + regressors {xnames}" if xnames else "") + " + measurement error (irregular)"
        print(f"\nUnobserved components: {comp_txt}")
        print(f"n = {n_obs} ({int(miss.sum())} missing, {n_diffuse} diffuse states), log-likelihood = {loglik:.2f} "
              f"(n in the likelihood = {n_eff}), converged = {converged}")
        print(table.to_string(float_format=lambda x: f"{x:.4g}"))
        if snr:
            print("Signal-to-noise (component variance / measurement-error variance): "
                  + ", ".join(f"{k_} {v_:.3g}" for k_, v_ in snr.items()))
        rob_txt = (f"robust Ljung-Box p = {lb_rob:.3g}" + (", under caution" if under_caution else "")
                   if np.isfinite(lb_rob) else
                   "robust Ljung-Box not computed (" + (
                       "at some lag no two observed dates are that far apart, or the innovations do not vary)"
                       if np.isfinite(innov).any() else "every innovation is NaN: see the findings)"))
        print(f"Innovations: {rob_txt} ({lags} lags; classical p = {lb:.3g}, valid only with a constant variance), "
              f"normality p = {nrm:.3g}, heteroskedasticity p = {het:.3g}")
        for lab in ("level", "trend"):
            if f"{lab}_filtered" in states:
                print(f"Last {lab}: filtered {states[f'{lab}_filtered'].iloc[-1]:.4g} (SE "
                      f"{states[f'{lab}_filtered_se'].iloc[-1]:.3g}; data up to the last date), smoothed "
                      f"{states[f'{lab}_smoothed'].iloc[-1]:.4g}")
        if covered and band_why is None:
            print(f"{100 * (1 - alpha):g}% interval of the level at the last date, averaged over the ratio of the variances: "
                  f"[{_ties.general(float(st['level_smoothed_ci_low'][-1]), 4)}, {_ties.general(float(st['level_smoothed_ci_high'][-1]), 4)}]"
                  " (each date: level_smoothed_ci_low, level_smoothed_ci_high)")
        print("Filtered states use data up to each date; smoothed states use the whole sample: describe the past "
              "with them, never trade or forecast with them.")
        _print_findings(warns)
    return _quiet.tell(out, show, "state_space.unobserved_components")


# ---------------------------------------------------------------------------------------------- level_change (v2.12.41)
_LC_R = (1e-3, 100.0)            # range of r = sqrt(q), q = variance of the level's shock / variance of the error
_LC_PRIOR = 1.0                  # scale of the half-Cauchy prior on r: one choice, measured (claude/medicoes-v2.12.41.md, M1)
_LC_GRID = 60                    # points of the grid, uniform in log r
_LC_PASSES = 5                   # passes over the grid, each on the window that holds the weight
_LC_DROP = 20.0                  # log-weight this far below the largest: outside the next window
_LC_SPAN = 12                    # grid points inside that window for the grid to be fine enough
_LC_INFO = 0.5                   # below this share of the model's variance removed by the data, a NOTICE
_LC_FLAT = 1e-10                 # a column of exog that moves by less than this share of its size is constant (v2.12.42)
_LC_NOINFO = 1e-9                # an information below this is zero up to rounding: nothing is detectable (v2.12.42)
_LC_POWER = 0.8                  # the power that "detectable" aims at; measured: 72% to 79% (M2b)
_LC_EXACT = 1e5 * float(np.finfo(float).eps)   # 2.2e-11: relative size below which what the fixed part of the model leaves of
#                                  y is not told from rounding: at the limit the rounding of the terms of the fit is 1e-5 of
#                                  it (measured after the review r5: 1.5e-15 at most in 3500 series that the fixed part
#                                  reproduces, of 60 to 8000 dates; a series just above the limit is answered)
_LC_FINE = ("D", "B", "h", "H", "min", "T", "s", "S", "ms", "L", "us", "U", "ns", "N")   # period frequencies of a day or finer
_LC_CLOCK = _LC_FINE[2:]         # of an hour or finer: a period can come twice when the clocks go back


def _lc_position(index, label, name: str) -> int:
    try:
        loc = index.get_loc(label)
    except (KeyError, TypeError, ValueError, IndexError):
        plain = isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1
        how = ("positions 0 to n - 1, because y has no index of its own" if plain
               else f"labels of the index of y, from {index[0]!r} to {index[-1]!r}")
        raise ValueError(f"level_change: {name} = {label!r} is not a date of y ({how})") from None
    if isinstance(loc, (int, np.integer)):
        return int(loc)
    hits = np.arange(len(index))[loc]
    if len(hits) != 1:
        raise ValueError(f"level_change: {name} = {label!r} matches {len(hits)} rows of y: give the label of one row "
                         "(with repeated labels, pass y with a unique index)")
    return int(hits[0])


def _lc_regular(stamps, step: bool = True) -> bool:
    """Whether dates without a time zone, already in order, are equally spaced: a constant step in their own resolution
    (left out with step=False, for the local time of a zone, where an hour can come twice); or one row every so many
    days, weeks, months, quarters or years, wherever inside them; or consecutive business days."""
    raw = np.diff(stamps.asi8)
    if step and (raw == raw[0]).all():
        return True
    for unit in ("D", "W", "M", "Q", "Y"):
        steps = np.diff(stamps.to_period(unit).asi8)
        if steps[0] > 0 and (steps == steps[0]).all():
            return True
    days = stamps.to_numpy().astype("datetime64[D]")
    return bool(np.is_busday(days).all() and (np.busday_count(days[:-1], days[1:]) == 1).all())


def _lc_spacing(index, who: str = "level_change"):
    """The model takes neighbouring rows as neighbouring dates, and the function says nothing about the index only when it
    has checked that the rows are equally spaced (v2.12.41, reviews r1 to r4). The index is read by its type, never by
    the content of text. Returns None when checked and regular. Refused, because it is certain: a label that is missing,
    periods of a week or coarser with one missing, dates or periods that come twice or are not in increasing order
    (periods of a day or finer are judged as dates). Returned, for a NOTICE:
    ("dates", smallest, largest distance in days) for dates that are not regular (_lc_regular; with a time zone, a
    constant step counts in real time only, and the calendar in local time or in UTC); ("numbers", smallest, largest
    step, unit) for increasing numbers or durations with unequal steps (whole numbers, also held as decimals, compared
    exactly; other decimals up to the rounding of their type); ("unread", what) for every other index (text, also text that looks like dates; a
    CategoricalIndex; a MultiIndex; intervals; mixed objects; numbers that do not increase or whose steps are within
    their rounding), which the function takes in the order of the rows and cannot check. pandas' own warnings (a
    deprecated frequency) are not passed on."""
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("ignore")
        return _lc_read(index, who)


def _lc_read(index, who: str = "level_change"):
    n = len(index)
    if n < 3:
        return None
    if isinstance(index, pd.MultiIndex):
        return ("unread", "a MultiIndex")
    lost = int(np.asarray(index.isna()).sum())
    if lost:
        raise ValueError(f"{who}: the index of y has {lost} label{'' if lost == 1 else 's'} missing (NaN or NaT), and "
                         "every row needs its date: the function takes neighbouring rows as neighbouring dates. Give the "
                         "date back to a row whose date was not read; a row that is not an observation (a line of totals) "
                         "has to go")
    kind, periods, dates = index.inferred_type, None, None
    try:
        if isinstance(index, pd.PeriodIndex) or (index.dtype == object and kind == "period"):
            periods = pd.PeriodIndex(index)
        elif isinstance(index, pd.DatetimeIndex) or (index.dtype == object and kind in ("datetime", "date", "datetime64")):
            dates = pd.DatetimeIndex(index)
    except (ValueError, TypeError):
        return ("unread", "objects that are not dates of one kind")
    rows = "The function takes neighbouring rows as neighbouring dates"
    order = (f"{who}: the dates of the index of y are not in the order of time. If the rows of y are in that order, "
             "the dates were read wrong (a day-first date read month-first does this): make the index again, stating the "
             f"format of the dates. If they are not, sort y by date (y.sort_index()) and the rows of exog with it. {rows}")

    def twice(labels, line):
        k = int(pd.Index(labels[labels.duplicated()]).nunique())
        hour = ("If the index is local time and an hour comes twice because the clocks went back, give the index its time zone "
                f"({line}) and keep both hours: with one of them dropped the rows look "
                "equally spaced and the function cannot see the gap. ") if line else ""        # `line` runs on that kind of index
        return (f"{who}: {k} date{'' if k == 1 else 's'} of the index of y come{'s' if k == 1 else ''} more than once, "
                "and each date needs one row. If the rows of y are different dates, the dates were read wrong (a day-first "
                "date read month-first does this): make the index again, stating the format of the dates. "
                f"{hour}Otherwise keep one row for each date. {rows}")
    if periods is not None:
        steps = np.diff(periods.asi8)
        if not periods.is_unique:
            raise ValueError(twice(periods, "pd.PeriodIndex(index).to_timestamp().tz_localize(zone, ambiguous='infer')"
                                   if periods.freqstr.lstrip("0123456789") in _LC_CLOCK else ""))   # a day or coarser has no hour
        if (steps < 0).any():
            raise ValueError(order)
        if (steps == steps[0]).all():
            return None
        if periods.freqstr.lstrip("0123456789") in _LC_FINE:
            try:
                dates = periods.to_timestamp()         # a day or finer: judged as dates (a trading calendar is legitimate)
            except (ValueError, OverflowError):        # pandas 2 holds dates from 1677 to 2262 only (review r6)
                return ("unread", "periods outside the years that this pandas holds as dates")
        else:
            each = periods.freq.n                      # ordinals between the periods of a range of this frequency
            k = int(np.gcd.reduce(steps)) // each if (steps % each == 0).all() else 0
            how = ("reindex y to every period of its calendar" if k == 0 else
                   f"y.reindex(pd.period_range(y.index[0], y.index[-1], freq={periods.freqstr!r}){f'[::{k}]' if k > 1 else ''})")
            raise ValueError(f"{who}: the index of y, from {index[0]} to {index[-1]}, has periods missing ({n} rows). "
                             f"{rows}: put each missing period back as a row with NaN, {how}")
    if dates is not None:
        utc = dates if dates.tz is None else dates.tz_convert("UTC").tz_localize(None)
        if not utc.is_unique:
            raise ValueError(twice(utc, "pd.DatetimeIndex(index).tz_localize(zone, ambiguous='infer')" if dates.tz is None else ""))
        if not utc.is_monotonic_increasing:
            raise ValueError(order)
        if _lc_regular(utc) or (dates.tz is not None and _lc_regular(dates.tz_localize(None), step=False)):
            return None
        gap = np.diff(utc.to_numpy()) / np.timedelta64(1, "D")
        return ("dates", float(gap.min()), float(gap.max()))
    if kind in ("integer", "floating", "timedelta64"):
        whole, per, unit = None, 1.0, ""
        if kind == "floating":
            v = np.asarray(index, dtype=float)
            if not np.isfinite(v).all():
                return ("unread", "numbers that do not increase")
            if (np.abs(v) < 2.0 ** 53).all() and (v == np.rint(v)).all():
                whole = [int(x) for x in v]            # whole numbers held as decimals are exact too
        elif kind == "timedelta64":
            whole, unit = [int(x) for x in index.asi8], " days"
            per = float(pd.Timedelta(1, unit=index.unit) / pd.Timedelta(days=1))
        else:
            whole = [int(x) for x in index]
        if whole is not None:                          # exact arithmetic, no tolerance
            steps = [b - a for a, b in zip(whole[:-1], whole[1:])]
            if min(steps) <= 0:
                return ("unread", "numbers that do not increase")
            if min(steps) == max(steps):
                return None
            return ("numbers", float(min(steps) * per), float(max(steps) * per), unit)
        steps = np.diff(v)
        if not (steps > 0).all():
            return ("unread", "numbers that do not increase")
        kept = np.dtype(getattr(index.dtype, "numpy_dtype", index.dtype))            # float32 labels round as float32
        tol = 4 * float(np.spacing(np.abs(v).max().astype(kept if kept.kind == "f" else float)))
        if tol >= steps.min() / 2:
            return ("unread", "numbers whose steps are within the rounding of the labels")
        if (np.abs(steps - steps[0]) <= tol).all():
            return None
        return ("numbers", float(steps.min()), float(steps.max()), "")
    return ("unread", {"string": "text", "categorical": "a CategoricalIndex", "interval": "an IntervalIndex"}.get(
        kind, "labels of a kind that the function does not read"))


def _lc_left(yz: np.ndarray, X, miss):
    """What a constant level and the columns of X (the regressors and the seasonal contrasts) leave of y at the observed
    dates, by another route than the engine's, least squares by SVD: the remainder, the coefficients (the constant
    first) and the relative backward error of the system, ||remainder|| / (||A|| ||coefficients|| + ||y||). In a series
    that they reproduce that number stays near the machine epsilon whatever the conditioning (the sum of squares of
    the engine does not: its rounding grows with the number of dates and with a regressor that drifts, review r5)."""
    seen = ~miss
    A = np.column_stack([np.ones(int(seen.sum()))] + ([X[seen]] if X is not None else []))
    coef = np.linalg.lstsq(A, yz[seen], rcond=None)[0]
    left = yz[seen] - A @ coef
    size = float(np.linalg.norm(A) * np.linalg.norm(coef) + np.linalg.norm(yz[seen]))
    return left, coef, float(np.linalg.norm(left)) / size


def _lc_unused(Xd, X: np.ndarray, miss: np.ndarray) -> np.ndarray:
    """A regressor does not enter the model where y has no value, so what stands there must not enter anything: a number, a
    code for a missing value or a NaN gives way to the mean of the column at the other dates. Left there, it entered the
    scale of the column: with -9999 in six dates of a rate the optimizer stopped where it started, a coefficient of 0.7
    for 99, converged and with no warning (v2.12.42, review r3); and it hid a column that does not move where y has a
    value, whose coefficient the data do not tell and which then moved the level by many standard errors (review r4).
    Infinite values and text stay, and are refused."""
    out = np.array(X)                                  # never the caller's own array
    for j in range(X.shape[1]):
        here = miss & (Xd.iloc[:, j].isna().to_numpy() | np.isfinite(X[:, j]))
        out[here, j] = X[~miss, j].mean() if np.isfinite(X[~miss, j]).all() else np.nan
    return out


def _lc_constant(X: np.ndarray) -> np.ndarray:
    """Columns that do not move but for rounding: the SD of 0.07 repeated is 1e-17 and not zero, and a column divided by
    it gave a level of 1e13 (v2.12.42, review r2). A constant that comes out of a calculation (the growth rate of an index
    that grows at a fixed rate) moves by 1e-14 to 1e-11 of its size, and there the coefficient of a column that does move
    is not exact either (review r3). A small difference of large numbers moves by more, and passes (review r4)."""
    return np.ptp(X, axis=0) <= _LC_FLAT * np.abs(X).max(axis=0)


def _lc_names(columns) -> str:
    """The names of columns of exog in a message: the first five, and how many more."""
    got = [repr(str(c)) for c in columns]
    return ("column " if len(got) == 1 else "columns ") + ", ".join(got[:5]) + (f" and {len(got) - 5} more" if len(got) > 5 else "")


def _lc_contrasts(n: int, period: int) -> np.ndarray:
    """The period - 1 contrasts of a fixed seasonal: they add up to zero over the seasons."""
    seas = np.arange(n) % period
    return (seas[:, None] == np.arange(period - 1)[None, :]).astype(float) - (seas == period - 1)[:, None]


def _lc_identified(X, miss) -> bool:
    """Whether the level's start, the regressors and the contrasts are told apart at the dates where y is observed."""
    M = np.column_stack([np.ones(int((~miss).sum())), X[~miss]])
    if M.shape[0] < M.shape[1]:
        return False
    norms = np.linalg.norm(M, axis=0)
    sv_ = np.linalg.svd(M / np.where(norms > 0, norms, 1.0), compute_uv=False) if (norms > 0).all() else np.zeros(1)
    return bool(sv_[-1] >= 1e-6 * max(sv_[0], 1e-300))


def _lc_ready(X, miss, start: int, end: int, shift, left, coef):
    """The engine's pieces for what the fixed part leaves of y at unit scale, that scale, and the level that went out
    with the fit (the regressors at zero)."""
    unit = float(np.sqrt(np.mean(left ** 2)))
    ye = np.full(len(miss), np.nan)
    ye[~miss] = left / unit
    return _lc_setup(ye, start, end, X, shift), unit, float(coef[0] - shift @ coef[1:])


def _lc_setup(yz: np.ndarray, start: int, end: int, X, shift=None) -> dict:
    """The pieces of the posterior precision of the levels (level_1..n) that do not depend on the variance ratio, in
    the lower band form of scipy.linalg.cholesky_banded (the precision is tridiagonal)."""
    n = len(yz)
    obsb = ~np.isnan(yz)
    obs = obsb.astype(float)
    y0 = np.where(obsb, yz, 0.0)
    q_level, e_obs = np.zeros((2, n)), np.zeros((2, n))
    d0 = np.full(n, 2.0)
    d0[0] = d0[-1] = 1.0
    q_level[0] = d0                                   # D'D, D = first differences: the random walk of the level
    q_level[1, :n - 1] = -1.0
    e_obs[0] = obs
    c = np.zeros(n)
    c[end] += 1.0
    c[start] -= 1.0
    k = 0 if X is None else X.shape[1]
    rhs, B, xtx, bx = [y0, c], None, None, None
    if k:
        B = X * obs[:, None]
        xtx, bx = B.T @ B, B.T @ y0
        rhs += list(B.T)
    nu = int(obs.sum()) - 1 - k
    return {"q_level": q_level, "e_obs": e_obs, "n": n, "rhs": np.column_stack(rhs), "c": c, "k": k, "B": B,
            "xtx": xtx, "bx": bx, "X": X, "y0": y0, "obsb": obsb, "nu": nu, "start": start, "end": end,
            "shift": np.zeros(k) if shift is None else np.asarray(shift, dtype=float)}


def _lc_point(q: float, P: dict):
    """Given the ratio q: the log of the restricted likelihood (diffuse first level, regressors and the error variance
    integrated out; up to a constant), the level at `start` and at `end`, the variance factor of their difference, the
    sum of squares S and what to take from the two levels for them to be the level with the regressors at zero (they
    are computed at the centre of each regressor). The difference is then a Student t with P["nu"] degrees of freedom,
    centre end - start and scale sqrt(S / nu * factor). None when the precision is not positive definite."""
    from scipy import linalg
    try:
        L = linalg.cholesky_banded(P["q_level"] / q + P["e_obs"], lower=True, check_finite=False)
    except (linalg.LinAlgError, ValueError):
        return None
    Z = linalg.cho_solve_banded((L, True), P["rhs"], check_finite=False)
    logdet = 2.0 * np.log(L[0]).sum()
    mu, vfac, beta, off = Z[:, 0], float(P["c"] @ Z[:, 1]), None, 0.0
    if P["k"]:
        W = Z[:, 2:]
        try:
            Ls = linalg.cholesky(P["xtx"] - P["B"].T @ W, lower=True, check_finite=False)
        except (linalg.LinAlgError, ValueError):
            return None
        logdet += 2.0 * np.log(np.diag(Ls)).sum()
        beta = linalg.cho_solve((Ls, True), P["bx"] - P["B"].T @ mu, check_finite=False)
        mu = mu - W @ beta
        off = float(P["shift"] @ beta)
        wc = P["B"].T @ Z[:, 1]
        vfac += float(wc @ linalg.cho_solve((Ls, True), wc, check_finite=False))
    fit, pen = mu.copy(), float(np.sum(np.diff(mu) ** 2)) / q
    if P["k"]:
        fit = fit + P["X"] @ beta
    S = float(np.sum((P["y0"] - fit)[P["obsb"]] ** 2)) + pen       # residuals and shocks: no difference of large numbers
    if not (np.isfinite(S) and S > 0 and np.isfinite(logdet) and vfac > 0):
        return None
    ll = -(P["n"] - 1) / 2 * np.log(q) - 0.5 * logdet - P["nu"] / 2 * np.log(S)
    return ll, float(mu[P["start"]]), float(mu[P["end"]]), vfac, S, off


def _lc_mixture(P: dict, prior: float = _LC_PRIOR) -> dict:
    """The weights of the mixture over the ratio: restricted likelihood times a half-Cauchy(0, prior) on r = sqrt(q), on
    a grid that is uniform in log r. A pass keeps the window that holds every point within _LC_DROP of the largest
    log-weight (one cell more on each side) and the next pass spreads the grid over it, until the window has _LC_SPAN
    points or more (a likelihood that is sharp, as with a long series, takes more passes)."""
    win = tuple(float(v) for v in np.log(_LC_R))
    lp = lambda a: np.log(2.0 / (np.pi * prior)) - np.log1p((np.exp(a) / prior) ** 2) + a      # noqa: E731  (density in log r)
    for it in range(_LC_PASSES):
        a = np.linspace(win[0], win[1], _LC_GRID)
        cells = [_lc_point(float(np.exp(2 * x)), P) for x in a]
        if any(c is None for c in cells):
            return {"failed": True}
        arr = np.array(cells, dtype=float)                       # (grid, 6): ll, level at start, at end, factor, S, offset
        lw = arr[:, 0] + lp(a)
        idx = np.flatnonzero(lw >= lw.max() - _LC_DROP)
        new = (float(a[max(idx[0] - 1, 0)]), float(a[min(idx[-1] + 1, len(a) - 1)]))
        if int(idx[-1] - idx[0] + 1) >= _LC_SPAN or new == win:
            break
        win = new
    t = np.ones(len(a))
    t[0] = t[-1] = 0.5                                           # trapezoid in log r (the spacing cancels in the weights)
    w = np.exp(lw - lw.max()) * t
    w = w / w.sum()
    return {"failed": False, "w": w, "ll": arr[:, 0], "at_start": arr[:, 1], "at_end": arr[:, 2], "vfac": arr[:, 3],
            "S": arr[:, 4], "off": arr[:, 5], "q": np.exp(2 * a), "passes": it + 1, "grid": int(len(a)), "a": a}


def _lc_quantile(p: float, centre: np.ndarray, scale: np.ndarray, w: np.ndarray, nu: int) -> float:
    """Quantile p of the mixture of Student t(nu) with those centres, scales and weights: it lies between the smallest
    and the largest quantile p of the components."""
    from scipy import stats
    tq = centre + scale * stats.t.ppf(p, nu)
    lo, hi = float(tq.min()), float(tq.max())
    if hi - lo <= 1e-14 * max(1.0, abs(lo), abs(hi)):
        return lo
    return float(optimize.brentq(lambda x: float(w @ stats.t.cdf((x - centre) / scale, nu)) - p, lo, hi, xtol=1e-13,
                                 rtol=1e-13))


def _lc_path(P: dict, q: np.ndarray):
    """Level and variance factor at every date for each ratio of q, with the regressors at zero: two arrays (dates,
    ratios). The variances are the diagonal of the inverse of the tridiagonal precision, by the backward recursion on
    its Cholesky factor, plus what the coefficients add."""
    from scipy import linalg
    n, G = P["n"], len(q)
    mu, extra, diag, sub = np.empty((n, G)), np.zeros((n, G)), np.empty((n, G)), np.zeros((n, G))
    for g, q_ in enumerate(q):
        L = linalg.cholesky_banded(P["q_level"] / q_ + P["e_obs"], lower=True, check_finite=False)
        diag[:, g], sub[:, g] = L[0], L[1]
        mu[:, g] = linalg.cho_solve_banded((L, True), P["y0"], check_finite=False)
        if P["k"]:
            W = linalg.cho_solve_banded((L, True), P["B"], check_finite=False)
            Ls = linalg.cholesky(P["xtx"] - P["B"].T @ W, lower=True, check_finite=False)
            beta = linalg.cho_solve((Ls, True), P["bx"] - P["B"].T @ mu[:, g], check_finite=False)
            W = W + P["shift"]                         # the level with the regressors at zero, not at their centre
            mu[:, g] -= W @ beta
            extra[:, g] = np.sum(linalg.solve_triangular(Ls, W.T, lower=True, check_finite=False) ** 2, axis=0)
    var = np.empty((n, G))
    var[-1] = 1.0 / diag[-1] ** 2
    for i in range(n - 2, -1, -1):
        var[i] = 1.0 / diag[i] ** 2 + (sub[i] / diag[i]) ** 2 * var[i + 1]
    return mu, var + extra


def _lc_quantiles(p: float, centre: np.ndarray, scale: np.ndarray, w: np.ndarray, nu: int) -> np.ndarray:
    """_lc_quantile for many dates at once (rows; the components are the columns): Newton's method kept inside the
    bracket of the components' quantiles, bisection where a step leaves it."""
    from scipy import stats, special
    tq = centre + scale * stats.t.ppf(p, nu)
    lo, hi = tq.min(axis=1), tq.max(axis=1)
    x, size, norm = tq @ w, scale @ w, float(stats.t.pdf(0.0, nu))
    for _ in range(200):
        u = (x[:, None] - centre) / scale
        f = special.stdtr(nu, u) @ w - p
        d = (norm * (1.0 + u ** 2 / nu) ** (-(nu + 1) / 2) / scale) @ w
        lo, hi = np.where(f < 0, x, lo), np.where(f < 0, hi, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            new = x - f / d
        new = np.where(np.isfinite(new) & (new >= lo) & (new <= hi), new, (lo + hi) / 2)
        done = bool((np.abs(new - x) <= np.maximum(1e-12 * size, 4 * np.spacing(np.abs(x)))).all())   # no finer than x itself
        x = new
        if done:
            break
    return x


_UC_NO_INTERVAL = {              # what to do for each reason that _uc_level_interval gives (v2.12.42)
    "the observed dates do not tell the level, the seasonal pattern and the regressors apart":
        "a season that is never observed, or a regressor that the seasonal pattern reproduces, has this effect: fit without the "
        "seasonal or without that regressor, or get the dates that are missing",
    "the fixed part of the model reproduces y up to rounding":
        "no level is left to estimate: check that exog is not y itself or made from it, and that y has no value many orders of magnitude "
        "larger than the rest (with a dummy of its date, its rounding hides all the others)",
    "": "give more data or drop what the data do not identify"}


def _uc_level_interval(v: np.ndarray, X, period: int, alpha: float):
    """The interval of the smoothed level at each date in the model of level_change (local level, a fixed seasonal,
    regressors): the mixture of Student t over the ratio of the variances, weighted as there. Returns (low, high, None),
    or NaN and the reason when the calculation has nothing to stand on."""
    n, miss = len(v), np.isnan(v)
    none = np.full(n, np.nan)
    centre, scale = float(np.median(v[~miss])), _diff_scale(v)
    yz, shift = (v - centre) / scale, np.zeros(0)
    if X is not None:
        xsd = np.std(X, axis=0)
        shift, X = X.mean(axis=0) / xsd, (X - X.mean(axis=0)) / xsd
    if period:
        D = _lc_contrasts(n, period)
        X, shift = D if X is None else np.column_stack([X, D]), np.concatenate([shift, np.zeros(period - 1)])
    if int((~miss).sum()) - 1 - (0 if X is None else X.shape[1]) < 3:
        return none, none, "too few observed values for the quantities with no prior"
    if X is not None and not _lc_identified(X, miss):
        return none, none, "the observed dates do not tell the level, the seasonal pattern and the regressors apart"
    left, coef, rho = _lc_left(yz, X, miss)
    if rho <= _LC_EXACT:
        return none, none, "the fixed part of the model reproduces y up to rounding"
    P, unit, lift = (_lc_setup(yz, 0, n - 1, None), 1.0, 0.0) if X is None else _lc_ready(X, miss, 0, n - 1, shift, left, coef)
    mix = _lc_mixture(P)
    if mix["failed"]:
        return none, none, "the precision of the levels is not positive definite"
    keep = mix["w"] > 1e-15
    w, S = mix["w"][keep] / mix["w"][keep].sum(), mix["S"][keep]
    mu, var = _lc_path(P, mix["q"][keep])
    sd = np.sqrt(S / P["nu"] * var)
    back = lambda x: centre + scale * (unit * x + lift)    # noqa: E731
    # the upper limit as the lower one of the mirror image: 1 - alpha / 2 has the rounding of 1, and with a small alpha the
    # search went round 200 times (review r2)
    return back(_lc_quantiles(alpha / 2, mu, sd, w, P["nu"])), back(-_lc_quantiles(alpha / 2, -mu, sd, w, P["nu"])), None


_UC_NEAR = 1e-2                  # the search goes on while a coefficient is further than this from the best one, in its SEs (v2.12.42)
_UC_AWAY = 0.1                   # beyond this the finding says that the search stopped away from it
_UC_RATIO = 1.5                  # a standard error of the table this many times that of generalized least squares gets a NOTICE


def _uc_cov(res, kept) -> np.ndarray:
    """The covariance of the estimates, the inverse of the information (the outer product of the scores, as in statsmodels), with
    the information divided by its diagonal first. A variance estimated at zero has an information 1e12 to 1e20 times that
    of a coefficient, and the pseudo-inverse of the raw matrix drops what is below 1e-15 of the largest: the standard error of
    the coefficient of a regressor with a trend came out 1e-7 to 1e-15 of the right one, with p = 0 (v2.12.42, review r5).
    kept: the directions of the coefficients that the data determine, in columns. The score of any other is rounding, and brought
    to the size of the rest it made the other standard errors up to 3.5 times as large (review r6): they are left out."""
    H = np.asarray(res.model.opg_information_matrix(res.params, transformed=True, includes_fixed=True, approx_complex_step=True,
                                                    approx_centered=False)) * res.nobs_effective
    res.model.update(res.params, transformed=True, includes_fixed=True)     # the scores leave the model at a complex point
    P = np.eye(len(H))
    if kept is not None and kept.shape[1] < kept.shape[0]:
        ib = [i for i, nm in enumerate(res.model.param_names) if nm.startswith("beta.")]
        P = np.column_stack([np.delete(P, ib, axis=1), P[:, ib] @ kept])
        H = P.T @ H @ P
    d = np.sqrt(np.diag(H))
    d = np.where(d > 0, d, 1.0)
    try:
        return P @ (np.linalg.pinv(H / np.outer(d, d)) / np.outer(d, d)) @ P.T
    except np.linalg.LinAlgError:
        return np.full((len(P), len(P)), np.nan)


def _uc_gls(y: np.ndarray, X: np.ndarray, kw: dict, variances: np.ndarray, kept: np.ndarray):
    """The coefficients by generalized least squares at the variances (and AR coefficients) of a fit, their standard errors and
    their covariance, in the directions of `kept`. They come from the filter itself (de Jong 1991): the innovations of y on those of
    the regressors, each through the same system, at the dates where the unknown start no longer enters."""
    import statsmodels.api as sm
    def through(z):
        f = sm.tsa.UnobservedComponents(np.where(np.isnan(y), np.nan, z), **kw).filter(variances).filter_results
        start = f.forecasts_error_diffuse_cov
        known = np.ones(len(z), bool) if start is None else start[0, 0] <= 1e-10        # the tolerance of statsmodels
        return np.where(known & (f.forecasts_error_cov[0, 0] > 0), f.forecasts_error[0] / np.sqrt(np.maximum(f.forecasts_error_cov[0, 0], 1e-300)), np.nan)
    E = np.column_stack([through(z) for z in (X @ kept).T] + [through(y)])
    E = E[np.isfinite(E).all(axis=1)]
    try:
        Q, R = np.linalg.qr(E[:, :-1])
        Ri = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        return np.full((2, kept.shape[1]), np.nan)
    return Ri @ (Q.T @ E[:, -1]), np.sqrt((Ri ** 2).sum(axis=1)), Ri @ Ri.T


def _uc_coefficients(xnames: list, lost: np.ndarray, kept: np.ndarray, gls, est: np.ndarray, se: np.ndarray, unit: np.ndarray) -> list:
    """The findings on the coefficients against generalized least squares at the same variances: the search stopped away from it, or
    the standard error of the table, which comes from the scores, is not near its own (review r6: for the dummy of one date the scores say
    almost nothing, and its standard error was 4.1 times as large in the median of 108 series, with p = 0.25 for an effect of 5 SDs)."""
    from scipy import stats
    from reporting import _finding
    if not np.isfinite(gls[0]).all() or not np.isfinite(gls[1]).all():
        return []
    b = kept @ gls[0] * unit
    b_se = np.sqrt(np.maximum(np.diag(kept @ gls[2] @ kept.T), 0)) * unit
    says = lambda j: f"{xnames[j]!r}: {b[j]:.4g}, standard error {b_se[j]:.3g}, p = {2 * stats.norm.sf(abs(b[j] / b_se[j])):.2g}"     # noqa: E731
    out, seen = [], [j for j in range(len(xnames)) if not lost[j]]
    away = [j for j in seen if abs(b[j] - est[j]) > _UC_AWAY * b_se[j]]
    if away:
        out.append(_finding(
            "warning", "the search stopped away from the best coefficients at the variances it found. Generalized least squares gives "
                       + "; ".join(says(j) for j in away),
            "do not report the coefficients of the table, nor the level: look for a regressor with a value very far from the rest or that is "
            "almost a combination of the others, and fit again without it"))
    wide = [j for j in seen if j not in away and not 1 / _UC_RATIO <= se[j] / b_se[j] <= _UC_RATIO]
    if wide:
        out.append(_finding(
            "notice", "the standard error of a coefficient in the table is far from its own: it comes from the scores, which say little of a "
                      "regressor that moves at few dates (the dummy of one date, a step). Generalized least squares at the estimated variances gives "
                      + "; ".join(f"{says(j)} (the table has {se[j]:.3g})" for j in wide),
            "test and give an interval of that coefficient with these numbers, and say that they take the variances as known: in simulated series "
            "of 120 dates their 95% interval held the true coefficient in 88% to 95% of them"))
    return out


def _uc_apart(X, miss: np.ndarray, trend: str, period: int, xnames: list):
    """What the dates where y has a value do not determine, by name, among what has no prior in the model (the level, the
    slope, the seasonal pattern, each coefficient): an empty list when they determine all of it. Every model with a slope,
    and every seasonal, fixed or not, starts from an unknown one, so the check is the same for all of them (v2.12.42, review
    r4: the level came out 7 to 186 standard errors away with nothing said). A direction that does not change the fit moves
    some of these and leaves the others alone (review r5): the sine and the cosine of the season repeat the seasonal pattern and
    do not touch the level; a season that is never observed moves the level and the pattern, and no coefficient. Returns the
    names, which coefficients are among them, and the directions of the coefficients that are determined, in columns."""
    n, slope = len(miss), trend in ("local linear trend", "local level with drift", "smooth trend")
    cols = ([(np.arange(n) - (n - 1) / 2)[:, None]] if slope else []) + ([_lc_contrasts(n, period)] if period else [])
    if X is not None:
        mean, sd = X[~miss].mean(axis=0), np.std(X[~miss], axis=0)
        cols.append((X - mean) / sd)
    k = len(xnames)
    if not cols:
        return [], np.zeros(k, bool), np.eye(k)
    M = np.column_stack([np.ones(n)] + cols)[~miss]
    size = np.linalg.norm(M, axis=0)
    size = np.where(size > 0, size, 1.0)
    M = np.vstack([M / size, np.zeros((max(0, M.shape[1] - len(M)), M.shape[1]))])
    _, sv_, Vt = np.linalg.svd(M, full_matrices=False)
    null = Vt[sv_ < 1e-6 * sv_[0]]                     # each row: what a direction that fits equally well puts on each column (the
                                                       # limit of _lc_identified)
    moves = lambda part: bool(np.linalg.norm(part) > 1e-6)     # noqa: E731
    first, last = 1 + slope, 1 + slope + max(period - 1, 0)           # the seasonal contrasts are the columns first to last - 1
    level = null[:, 0]                                 # the level has the regressors at zero, and the columns above are centred
    if X is not None:
        back = null[:, last:] / size[last:] * size[0] * (mean / sd)
        level = (level - back.sum(axis=1)) / (1 + np.abs(back).sum(axis=1))
    out = ["the level"] * (moves(level) or (slope and moves(null[:, 1]))) + ["the slope"] * (slope and moves(null[:, 1]))
    out += ["the seasonal pattern"] * (period > 0 and moves(null[:, first:last]))
    lost = np.array([moves(null[:, last + j]) for j in range(k)], dtype=bool)
    if not lost.any():
        return out, lost, np.eye(k)
    _, sv_, Vt = np.linalg.svd(null[:, last:])         # two regressors can lose one direction and keep the other
    return out + [f"the coefficient of {nm!r}" for nm, gone in zip(xnames, lost) if gone], lost, Vt[int((sv_ > 1e-6).sum()):].T


def _uc_spacing(spacing, seasonal) -> list:
    """The NOTICE of unobserved_components on an index that was read and is not regular, or was not read (_lc_spacing)."""
    from reporting import _finding
    if spacing is None:
        return []
    takes = "The function takes neighbouring rows as neighbouring dates" + (
        f", and the season of a row from its position (every {int(seasonal)} rows)" if seasonal else "")
    harm = ("in simulated monthly series with a block of 6 or 24 months absent from the index, the 95% band of the smoothed "
            "level next to the block held the true level in 67% to 85% of them (92% to 94% with those months as rows with NaN); with a seasonal of "
            "period 12 and 6 months absent, in 16% to 47% (91% to 92%), and the variance of the level came out 36 times as large")
    if spacing[0] == "dates":
        return [_finding(
            "notice", f"the dates of y are not equally spaced: neighbouring rows are from {spacing[1]:.4g} to {spacing[2]:.4g} "
                      f"days apart. {takes}",
            "look at the two distances first: if they are not those of the data (a monthly series has rows 28 to 31 days "
            "apart), the dates were read wrong and the index has to be made again. If dates are missing from y, put each one "
            f"back as a row with NaN (reindex y to every date of its calendar, and exog with it) and run again: {harm}. If the "
            "calendar itself is irregular (trading days, the weeks of a 4-4-5 calendar), say that time is counted in rows")]
    if spacing[0] == "numbers":
        return [_finding(
            "notice", f"the index of y is made of increasing numbers that are not equally spaced (steps from {spacing[1]:.6g} to "
                      f"{spacing[2]:.6g}{spacing[3]}). {takes}",
            "if those numbers count dates, or rows were dropped from y, put each missing date back as a row with NaN and run "
            f"again: {harm}. If they are only labels (a code such as 202412, the row numbers of a filtered table), the function "
            "cannot tell whether a date is missing: check that y has one row for each date, or give y an index of dates or "
            "periods made with the format stated (for 202412, pd.to_datetime(labels.astype(str), format='%Y%m')), which it checks")]
    return [_finding(
        "notice", f"the index of y ({spacing[1]}) is not one that the function reads as dates, so it did not check whether a "
                  f"date is missing: it took the rows in the order given. {takes}",
        "if y has one row for each date, in order, there is nothing to do. To have it checked, give y an index of dates or "
        "periods. When they are made from text, state the format (pd.to_datetime(labels, format='%d/%m/%Y')) and look at the "
        f"dates that come out: without a format pandas reads 01/02/2015 as 2 January and says nothing. Why it matters: {harm}")]


def level_change(y, start, end, seasonal: int | None = None, exog=None, stochastic_seasonal: bool = False,
                 alpha: float = 0.05, trend: str = "local level", ar: int = 0, show: bool = True) -> dict:
    """How much the level of a series changed between two dates, with an interval: level(end) - level(start) in the
    local level model (level + fixed seasonal + regressors + measurement error), given the whole series.

    Returns a dict (v2.12.41: keys exact):
      "estimate"       float, level at `end` minus level at `start`, in the units of y
      "se"             float, standard deviation of that change given the data
      "ci_low", "ci_high"  floats, interval of level 1 - alpha (equal tails)
      "excludes_zero"  bool, the interval does not contain zero
      "levels"         dict, keys ["start", "end"], the level at each date (estimate = end - start), with the
                       regressors at zero as in unobserved_components (with a step dummy: the level without the step)
                       and, with a seasonal, averaged over the seasons
      "information"    float in [0, 1], share of the variance the model gives such a change that the data removed
      "detectable"     float, the true change this interval would separate from zero in about two series out of
                       three to four out of five (inf: none); see below
      "ratio"          dict, keys ["mode", "low", "high"]: the ratio q with most weight, the 5% and 95% points
      "fixed_ratio"    dict, keys ["q", "estimate", "se", "ci_low", "ci_high"], with q fixed at its most likely value
      "n"              int, observed values
      "used"           dict, keys ["model", "seasonal", "exog", "start", "end", "positions", "distance", "n_obs",
                       "n_missing", "df", "prior", "grid", "passes", "scale", "alpha", "skill_version"]
      "warnings"       list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r["estimate"], r["ci_low"], r["ci_high"]; r["levels"]["end"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the
    skill) prints each returned warning whose text was not yet printed in the process, up to five texts of a kind
    (_quiet.py).

    y, exog: as in unobserved_components (NaN in y = missing; regressors with no missing value where y has one, standardized
    inside). Neighbouring rows are taken as neighbouring dates, and a date with no value has to be a row with NaN:
    with 30 months dropped from the index in one block and start or end next to the block, the interval held the
    true change in 36% to 86% of series (review r1; with the two dates on either side of the block and away from
    it, 95% to 97%, reviews r1 and r3). The function says nothing about the index only when it has checked that the
    rows are equally spaced: whole numbers or durations with a constant step (decimals, up to their rounding); dates
    with a constant step, or with one row every so many days, weeks, months, quarters or years (wherever inside
    them), or on consecutive business days; periods with a constant step. With a time zone a constant step counts in
    real time only (in local time an hour comes twice when the clocks go back), and the calendar in local time or in
    UTC. It refuses what is certain: a label that is missing (NaN, NaT), periods of a week, month, quarter or year
    with one missing (periods of a day or finer are judged as dates: a trading calendar is legitimate), dates or
    periods that come twice or are not in increasing order. Dates or increasing numbers that are not equally spaced get a NOTICE with the smallest and
    the largest distance, not a refusal, because a trading calendar and a code such as 202412 are legitimate. Every
    other index gets a NOTICE that it was not checked: text (also text that looks like dates: the function does not
    read text), a CategoricalIndex, a MultiIndex, mixed objects, numbers that do not increase. What it cannot see:
    local times with no zone from which the hour that came twice was dropped (the step is constant).
    seasonal: a period; the seasonal is a fixed pattern (period - 1 contrasts, treated as regressors).
    stochastic_seasonal=True is refused: it was measured and did not pass (below). start, end: labels of the index
    of y (a date), or positions 0 to n - 1 when y has no index; the change is end minus start, in whichever order.
    trend and ar are there to refuse: only trend="local level" and ar=0 are covered (with a slope or a latent AR the
    function raises a ValueError). A series that a constant level, the seasonal pattern and the regressors reproduce
    up to rounding is refused too: it gave an interval made of rounding error (reviews r4 and r5). What they leave is
    measured by least squares, outside the engine, against the size of the terms that add up to y (the level, counted
    from the median of y, and the effect of each regressor or season); below 2e-11 of that size it is not told from
    the rounding of those terms, and a value many orders of magnitude larger than the rest, or regressors whose
    effects are large and nearly cancel, have the same effect. A series far from zero that the fixed part reproduces
    up to the rounding of its own values (1e9 + 2.5 + 3.7 x) stays above that limit, because the level counts from
    the median: it is answered, and the answer is about that rounding (the interval held zero in 240 of 240 such
    series, review r7). With regressors or a seasonal the engine then takes what they leave, not y (the change of
    the level is the same whatever multiple of a regressor is added to y): with y itself, a regressor that is a
    random walk and 15000 or 20000 dates, the rounding of the engine gave an interval that excluded zero in 15 to 40
    of 100 series whose level did not change (review r6).

    Why not the difference of two smoothed levels with their two standard errors:
    - the two levels are correlated given the data, so the variance of the difference is not the sum of the two
      variances (in 200 simulated designs that sum gave 1.000 to 3.313 times the right standard error), and
      statsmodels 0.15.0 returns a wrong covariance between the first date of the series and another one
      (smoothed_state_autocovariance: in 135 of 200 other designs, all with the first date; this function does not
      use it);
    - a smoother run at the estimated variances treats them as known: in simulated local levels (54 designs of 1000
      series: 40, 80 and 200 dates; ratios of 0.01, 0.1 and 1; the change over the last date, over the last 12 and
      over the whole series; with and without 15% of the dates missing) the 95% interval that treats the most
      likely ratio as known ("fixed_ratio", which has the right covariance) held the true change in 50% to 95%.
    What the function does instead: given q = variance of the level's shock / variance of the measurement error, the
    change is a Student t (diffuse first level, regressors and the error variance integrated out; residual degrees of
    freedom); the interval is the equal-tailed one of the mixture of those t over q, weighted by the restricted
    likelihood times a half-Cauchy(0, 1) prior on sqrt(q) (on a grid uniform in log sqrt(q), refined where the weight
    is). "fixed_ratio" is the usual calculation at the most likely ratio on that grid (normal quantile), for
    comparison: do not report it as the interval.
    Measured before the release (v2.12.41; the rule was written first, its limits after a prototype had been seen):
    - in those 54 designs the interval held the true change in 91% to 100% of the series (in 4 designs in fewer than
      92.5%), with a median width 0.94 to 2.51 times that of someone who knew the ratio;
    - with a fixed seasonal of period 12 in the data and seasonal=12, in 90% to 100% (the lowest design: 92.1% in 4000
      more series); when the seasonal of the data moved (a shock of variance 0.01 and 0.1; change over 12 dates),
      in 92% to 98%;
    - it fails when the model does (1000 series each, change over 12 dates): with a measurement error that is an
      AR(1) of 0.5 it held in 68% to 80%; with a step of 3 standard deviations of the error in the level between the
      two dates, in 66% in one design (200 dates, ratio 0.01) and in 91% to 97% in the other eight. With t(5) errors:
      92% to 97%;
    - a second prior (scale 0.25) gave 0.73 to 1.03 times the width and held in 90% to 100%;
    - with a stochastic seasonal, which is why it is refused: 88.6% in one design of 40 dates (90.2% in 4000 more
      series), below the limit of the rule, and a month with no observed value stopped the calculation.
    - with little or no measurement error (review r1: 1000 series of 40 dates for each ratio of 10, 100, 1000 and
      10000, change between two neighbouring dates) it held in 95% to 100%, but was 1.1 to 27 times as wide as the
      interval of someone who knew the ratio, and the estimate was 0.72 to 0.83 of the true change (median). No NOTICE says so (the most
      likely ratio is not a reliable sign of it): if y has no measurement error, the change of y itself is the answer.
    Not measured by the rule: regressors other than the seasonal contrasts, a period other than 12, dates missing in
    blocks, an alpha other than 0.05, fewer than 40 or more than 200 dates, ratios outside 0.01 to 1, distances other
    than 1 date, 12 dates and the whole series. The review r1
    ran 22 smaller designs outside that grid (12 to 500 dates, ratios of 0.001 to 10, 30% of the dates missing, periods
    4 and 12, two regressors): 91% to 97%.
    "information": the model gives a change over h dates the variance h * q * variance of the error before seeing
    the data; "information" is the share of it that the data removed. Near 0 the interval says what the model says
    of any change over that distance, and the data add little (two neighbouring dates of a noisy series).
    "detectable": se * (z(1 - alpha/2) + z(0.80) * sqrt(information)) / information: the usual (z + z) * se when
    information is 1, without bound as it goes to 0. Measured at alpha = 0.05 without a seasonal, in six groups of
    30000 series (40, 80 and 200 dates; change over 12 dates and over the whole series; the ratios 0.01, 0.1 and 1
    together): of the series whose true change was 0.9 to 1.1 times this number, the interval excluded zero in 72%
    to 79%, not 80%. By design it varied (review r1, smaller simulations): 64% with 80 dates and a change over 3
    dates; 69% and 76% with the ratios 0.1 and 1 alone (80 dates, 12 apart); 70.9% to 75.5% with another alpha or
    with seasonal=12. With the ratio 0.01 alone almost no simulated change reached the number (none of 30000 series
    with 80 dates and 12 apart; 88 of 30000 with 40 dates and the whole series, 24 of them separated from zero):
    there, and between two neighbouring dates, it says that the data hardly speak.
    The levels are smoothed (the whole series is used): a description of the past, never a signal, a forecast or
    a backtest. A step dummy in exog between the two dates takes its jump out of the level: the change is then net
    of it (the function does not return the coefficient of the step). The function does not check the model: run
    unobserved_components on the same series (with a seasonal, stochastic_seasonal=False) and read its innovation
    checks first (an autocorrelated measurement error is the case measured above)."""
    from scipy import stats
    from reporting import _finding, _print_findings
    import _ties
    if trend != "local level" or (ar or 0) != 0:
        raise ValueError("level_change covers the local level model only (v2.12.41), with a seasonal and regressors: "
                         f"trend={trend!r}, ar={ar!r} is not covered. With a slope, a smooth trend or a latent AR the "
                         "interval of a change in the level was not measured; unobserved_components fits those models "
                         "and gives the smoothed level at each date, whose bands treat the variances as known")
    if seasonal is not None and (isinstance(seasonal, bool) or int(seasonal) != seasonal or seasonal < 2):
        raise ValueError("seasonal must be an integer period >= 2, or None")
    period = int(seasonal) if seasonal is not None else 0
    if period and stochastic_seasonal:
        raise ValueError("level_change: stochastic_seasonal=True is not covered (v2.12.41). Measured with a seasonal of "
                         "period 12, the 95% interval held the true change in 88.6% of 1000 simulated series of 40 dates "
                         "(90.2% in 4000 more), below the limit set before the measurement. Leave "
                         "stochastic_seasonal=False: the seasonal is then a fixed pattern (period - 1 contrasts), and "
                         "that interval held in 92% to 98% of simulated series whose seasonal moved (change over 12 dates)")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.integer, np.floating)) or not 0 < alpha < 1:
        raise ValueError("alpha must be a number in (0, 1)")
    ys = _as_series(y)
    spacing = _lc_spacing(ys.index)
    v = ys.to_numpy(dtype=float)
    n = len(v)
    miss = np.isnan(v)
    s_pos, e_pos = _lc_position(ys.index, start, "start"), _lc_position(ys.index, end, "end")
    if s_pos == e_pos:
        raise ValueError("level_change: start and end are the same date: there is no change to estimate")
    scale = _diff_scale(v)
    if not np.isfinite(scale) or scale <= 0 or np.ptp(v[~miss]) == 0:
        raise ValueError("y is constant (or has fewer than two observed values): there is no level change to estimate")
    centre = float(np.median(v[~miss]))
    yz = (v - centre) / scale
    X, xnames, shift = None, [], np.zeros(0)
    if exog is not None:
        if isinstance(exog, pd.Series):
            Xd = exog.to_frame(name=exog.name if exog.name is not None else "x1")
        elif isinstance(exog, pd.DataFrame):
            Xd = exog
        else:
            Xa = np.asarray(exog)
            if Xa.ndim == 1:
                Xa = Xa.reshape(-1, 1)
            if Xa.ndim != 2 or Xa.shape[0] != n:
                raise ValueError(f"exog has shape {Xa.shape}: it needs one row per value of y ({n} rows, one column "
                                 "per regressor); transpose it if the regressors are in rows, and give it the rows that y "
                                 "got if y was reindexed (NaN is accepted where y has no value)")
            Xd = pd.DataFrame(Xa, index=ys.index, columns=[f"x{i + 1}" for i in range(Xa.shape[1])])
        if len(Xd) != n:
            raise ValueError("exog must have the same number of rows as y (when y was reindexed to put dates back, reindex exog "
                             "too, exog.reindex(y.index): a NaN in exog where y has no value is accepted, and is not used)")
        if Xd.columns.duplicated().any():
            raise ValueError(f"exog has more than one column with the name of {_lc_names(Xd.columns[Xd.columns.duplicated()].unique())}: "
                             "give each regressor its own name")
        for c_ in Xd.columns:
            if Xd[c_].dtype.kind in "mMcSUV" or isinstance(Xd[c_].dtype, pd.DatetimeTZDtype):
                raise ValueError(f"exog column {c_!r} is not a real number (dates, durations, complex or text): "
                                 "convert it")
        if isinstance(y, (pd.Series, pd.DataFrame)) and isinstance(exog, (pd.Series, pd.DataFrame)) \
                and not Xd.index.equals(ys.index):
            raise ValueError("exog and y have different indexes: align them (exog.reindex(y.index)) so that each "
                             "regressor is matched to its own date")
        X = Xd.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        X = _lc_unused(Xd, X, miss)
        if not np.isfinite(X).all():
            raise ValueError("exog has missing, non-numeric or infinite values: every value has to be a finite number, and a NaN "
                             "is accepted only at a date where y has no value")
        xsd = np.std(X, axis=0)
        if _lc_constant(X).any():
            raise ValueError(f"exog is constant at the dates where y has a value in {_lc_names(Xd.columns[_lc_constant(X)])} (a dummy "
                             "of a date with no value is such a column): the level already holds the mean, and the data do not tell "
                             f"the coefficient; drop it (if it does move, by less than {_LC_FLAT:.0e} of its size, subtract its "
                             "mean first)")
        shift = X.mean(axis=0) / xsd                    # what the centring takes from the level, per unit of each coefficient
        X = (X - X.mean(axis=0)) / xsd
        sv_ = np.linalg.svd(X, compute_uv=False)
        if sv_[-1] < 1e-6 * sv_[0]:
            raise ValueError(f"exog columns are collinear or nearly so at the dates where y has a value (smallest/largest singular value "
                             f"{sv_[-1] / sv_[0]:.1e} of the standardized columns): drop or combine columns")
        xnames = [str(c) for c in Xd.columns]
    if period:                                         # a fixed seasonal is period - 1 regressors with no prior
        D = _lc_contrasts(n, period)
        X = D if X is None else np.column_stack([X, D])
        shift = np.concatenate([shift, np.zeros(period - 1)])   # the contrasts add up to zero over the seasons: not centred
    P = _lc_setup(yz, s_pos, e_pos, X, shift)
    n_seen, nu = int((~miss).sum()), P["nu"]
    if nu < 3:
        free = n_seen - nu
        raise ValueError(f"level_change: {n_seen} observed values are too few for this model, which has {free} "
                         f"quantit{'y' if free == 1 else 'ies'} with no prior (the first level, the seasonal pattern, the "
                         f"regressors): it needs {free + 3} observed values or more")
    if period and np.unique((np.arange(n) % period)[~miss]).size < period:
        why = ("a season has no observed value. Use a shorter period or give more data. In simulated series of 40 dates "
               "with 15% of them missing and seasonal=12, 1% to 3% of the series had a month with no observed value")
    elif xnames:
        why = (f"at the observed dates the {'seasonal pattern and the ' if period else ''}other regressors reproduce a regressor. "
               "Drop it or give more data")
    else:
        why = "give more data"
    unidentified = "level_change: these data do not identify the model: " + why
    if X is not None and not _lc_identified(X, miss):
        raise ValueError(unidentified)
    left, coef, rho = _lc_left(yz, X, miss)
    if rho <= _LC_EXACT:
        parts = ["a constant level"] + ["the seasonal pattern"] * bool(period) + ["the regressors"] * bool(xnames)
        raise ValueError(f"level_change: {', '.join(parts[:-1])}{' and ' if len(parts) > 1 else ''}{parts[-1]} "
                         f"reproduce{'s' if len(parts) == 1 else ''} y at the observed dates up to rounding: what is left is "
                         f"below {_LC_EXACT:.0e} of the size of the terms that add up to y (the level, counted from the median "
                         "of y, and the effect of each regressor or season), which cannot be told from the rounding of those terms, so there is no "
                         "error to estimate and no interval to give. A value many orders of magnitude larger than the rest "
                         "of the series has the same effect, and so have regressors whose effects are large and nearly "
                         "cancel: the rounding of the large terms hides the rest")
    unit, lift = 1.0, 0.0
    if X is not None:
        # The engine takes what the fixed part leaves of y, at unit scale, and not y. The change of the level is the same
        # whatever multiple of a regressor or of a contrast is added to y, and with y itself the engine subtracts numbers
        # that are almost equal when the fixed part gives nearly all of y: with a regressor that is a random walk and
        # 12000 dates or more the interval was made of that rounding (review r6). Without regressors and without a
        # seasonal the engine subtracts nothing of the kind, and takes y as before.
        P, unit, lift = _lc_ready(X, miss, s_pos, e_pos, shift, left, coef)
    back = scale * unit                                 # from the units of the engine to those of y
    mix = _lc_mixture(P)
    if mix["failed"]:
        raise ValueError(unidentified)
    w, q = mix["w"], mix["q"]
    centre_g = mix["at_end"] - mix["at_start"]
    scale_g = np.sqrt(mix["S"] / nu * mix["vfac"])
    lo = _lc_quantile(alpha / 2, centre_g, scale_g, w, nu)
    hi = _lc_quantile(1 - alpha / 2, centre_g, scale_g, w, nu)
    est = float(w @ centre_g)
    v_post = float(w @ (scale_g ** 2 * nu / (nu - 2) + centre_g ** 2)) - est ** 2
    h = abs(e_pos - s_pos)
    v_prior = float(w @ (mix["S"] / (nu - 2) * h * q))
    info = float(min(max(1.0 - v_post / v_prior, 0.0), 1.0)) if v_prior > 0 else 0.0
    se = float(np.sqrt(v_post))
    z = stats.norm.ppf(1 - alpha / 2)
    # v2.12.42 (SS-12): an information of zero up to rounding gave infinity or 1e16 standard errors as the rounding fell
    detectable = float(se * (z + stats.norm.ppf(_LC_POWER) * np.sqrt(info)) / info) if info > _LC_NOINFO else float("inf")
    a, cum = mix["a"], np.cumsum(w)
    ratio = {"mode": float(np.exp(2 * a[int(np.argmax(w))])), "low": float(np.exp(2 * a[int(np.searchsorted(cum, 0.05))])),
             "high": float(np.exp(2 * a[min(int(np.searchsorted(cum, 0.95)), len(a) - 1)]))}
    best = int(np.argmax(mix["ll"]))
    f_est, f_se = float(centre_g[best]), float(scale_g[best])
    fixed = {"q": float(q[best]), "estimate": f_est * back, "se": f_se * back, "ci_low": (f_est - z * f_se) * back,
             "ci_high": (f_est + z * f_se) * back}
    warns = []
    rows = f"(start and end are {abs(e_pos - s_pos)} rows apart)"
    absent = ("in simulated monthly series with a block of dates absent from y and start or end next to the block, the "
              "95% interval held the true change in 36% to 86% of them")
    if spacing is not None and spacing[0] == "dates":
        warns.append(_finding(
            "notice", f"the dates of y are not equally spaced: neighbouring rows are from {spacing[1]:.4g} to "
                      f"{spacing[2]:.4g} days apart. The function takes neighbouring rows as neighbouring dates {rows}",
            "look at the two distances first: if they are not those of the data (a monthly series has rows 28 to 31 days "
            "apart), the dates were read wrong and the index has to be made again. If dates are missing from y, put each "
            f"one back as a row with NaN (reindex y to every date of its calendar) and run again: {absent}. If the "
            "calendar itself is irregular (trading days, the weeks of a 4-4-5 calendar), say that the distance is "
            "counted in rows"))
    elif spacing is not None and spacing[0] == "numbers":
        warns.append(_finding(
            "notice", f"the index of y is made of increasing numbers that are not equally spaced (steps from "
                      f"{spacing[1]:.6g} to {spacing[2]:.6g}{spacing[3]}). The function takes neighbouring rows as "
                      f"neighbouring dates {rows}",
            "if those numbers count dates, or rows were dropped from y, put each missing date back as a row with NaN and "
            f"run again: {absent}. If they are only labels (a code such as 202412, the row numbers of a filtered table), "
            "the function cannot tell whether a date is missing: check that y has one row for each date, or give y an "
            "index of dates or periods made with the format stated (for 202412, pd.to_datetime(labels.astype(str), "
            "format='%Y%m')), which it checks"))
    elif spacing is not None:
        warns.append(_finding(
            "notice", f"the index of y ({spacing[1]}) is not one that the function reads as dates, so it did not check "
                      f"whether a date is missing: it took the rows in the order given, one date after the other {rows}",
            "if y has one row for each date, in order, there is nothing to do. To have it checked, give y an index of "
            "dates or periods. When they are made from text, state the format (pd.to_datetime(labels, "
            "format='%d/%m/%Y')) and look at the dates that come out: without a format pandas reads 01/02/2015 as 2 "
            f"January and says nothing. Why it matters: {absent}"))
    for nm, pos, lab in (("start", s_pos, start), ("end", e_pos, end)):
        if miss[pos]:
            warns.append(_finding("notice", f"y has no observed value at {nm} = {lab!r}: the level there comes from "
                                            "the neighbouring dates through the model, and the interval is wider for it",
                                  "say that the date has no observation of its own; if the neighbouring observed date "
                                  "serves the question, compare with it"))
    at_top = best == len(q) - 1 and abs(mix["a"][-1] - np.log(_LC_R[1])) < 1e-9
    at_bottom = best == 0 and abs(mix["a"][0] - np.log(_LC_R[0])) < 1e-9
    if info < _LC_INFO:
        warns.append(_finding(
            "notice", f"the data removed {100 * info:.0f}% of the variance that the model gives a change of the level "
                      f"over {h} date{'s' if h != 1 else ''}: the interval says mostly what the model says of any change "
                      "over that distance, and little about this one",
            "do not read the interval as a measurement of this change; compare dates further apart, or periods (the "
            "level at two dates far enough for the data to tell them apart), and say how little the data add"))
    used = {"model": "local level" + (f" + fixed seasonal({period})" if period else "")
                     + (" + regressors" if xnames else "") + " + measurement error",
            "seasonal": period or None, "exog": xnames, "start": start, "end": end,
            "positions": [s_pos, e_pos], "distance": h, "n_obs": n, "n_missing": int(miss.sum()), "df": int(nu),
            "prior": f"half-Cauchy(0, {_LC_PRIOR:g}) on sqrt(q), q = variance of the level's shock / variance of the error",
            "grid": int(mix["grid"]), "passes": int(mix["passes"]), "scale": scale, "alpha": alpha,
            "skill_version": _sv()}
    out = {"estimate": est * back, "se": se * back, "ci_low": lo * back, "ci_high": hi * back,
           "excludes_zero": bool(lo > 0 or hi < 0),
           "levels": {"start": centre + scale * (unit * float(w @ (mix["at_start"] - mix["off"])) + lift),
                      "end": centre + scale * (unit * float(w @ (mix["at_end"] - mix["off"])) + lift)},
           "information": info, "detectable": detectable * back, "ratio": ratio, "fixed_ratio": fixed,
           "n": n_seen, "used": used, "warnings": warns}
    if show:
        g = lambda x: _ties.general(float(x), 4)                # noqa: E731
        print(f"\nChange in the level from {start!r} to {end!r} ({used['model']}; n = {n_seen} observed, "
              f"{int(miss.sum())} missing)")
        conv = [c_ for c_, on in (("the regressors at zero", bool(xnames)), ("the seasonal averaged over its period", bool(period))) if on]
        print(f"level at start {g(out['levels']['start'])}, at end {g(out['levels']['end'])}"
              f"{' (with ' + ' and '.join(conv) + ')' if conv else ''}: change {g(out['estimate'])} "
              f"(SD {g(out['se'])}), {100 * (1 - alpha):g}% interval [{g(out['ci_low'])}, {g(out['ci_high'])}], which "
              + ("excludes zero" if out["excludes_zero"] else "contains zero"))
        print(f"  the interval averages over q = variance of the level's shock / variance of the error (most weight at "
              f"{ratio['mode']:.3g}; 90% of it from {ratio['low']:.3g} to {ratio['high']:.3g})")
        edge = ", the upper end of the grid" if at_top else (", the lower end of the grid" if at_bottom else "")
        print(f"  with q fixed at its most likely value ({fixed['q']:.3g}{edge}), which treats it as known: "
              f"[{g(fixed['ci_low'])}, {g(fixed['ci_high'])}] (for comparison, not the interval to report)")
        det = (f"a true change of {g(out['detectable'])} is about what this interval would separate from zero in two "
               "series out of three to four out of five (`detectable`: the docstring says where that was measured)"
               if np.isfinite(out["detectable"]) else "no size of change would be separated from zero (`detectable`)")
        print(f"  the data removed {100 * info:.0f}% of the variance the model gives a change over {h} "
              f"date{'s' if h != 1 else ''} (`information`: near 0, the interval says what the model says of any such "
              f"change); {det}")
        print("Smoothed levels (the whole series is used): describe the past with them, never trade or forecast with "
              "them. The model is not checked here: unobserved_components on the same series reads the innovations (with a "
              "seasonal, pass it stochastic_seasonal=False).")
        _print_findings(warns)
    return _quiet.tell(out, show, "state_space.level_change")


def _pbh(A, B, rows: bool) -> bool:
    """Popov-Belevitch-Hautus test on the eigenvalues of A with modulus >= 1 (detectability when rows: [lI - A; G];
    stabilizability otherwise: [lI - A, C])."""
    n = A.shape[0]
    for lam in np.linalg.eigvals(A):
        if abs(lam) >= 1 - 1e-12:
            M = np.vstack([lam * np.eye(n) - A, B]) if rows else np.hstack([lam * np.eye(n) - A, B])
            if np.linalg.matrix_rank(M, tol=1e-9 * max(1.0, np.abs(M).max())) < n:
                return False
    return True


def _system(A, C, G, H):
    A = np.atleast_2d(np.asarray(A, float))
    C = np.asarray(C, float)
    C = C.reshape(A.shape[0], -1) if C.ndim < 2 else C
    G = np.asarray(G, float)
    H = np.asarray(H, float)
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError("A must be square (n x n)")
    if C.shape[0] != n:
        raise ValueError("C must have n rows (x_{t+1} = A x_t + C w_{t+1})")
    if G.ndim < 2:
        G = G.reshape(-1, n) if G.ndim == 1 and G.size % n == 0 else np.atleast_2d(G)
    if G.ndim == 2 and G.shape[1] != n:
        raise ValueError("G must have n columns (y_t = G x_t + H v_t)")
    m = G.shape[0]
    H = H.reshape(m, -1) if H.ndim < 2 else H
    if H.shape[0] != m:
        raise ValueError("H must have as many rows as y (R = H H')")
    for nm_, M in (("A", A), ("C", C), ("G", G), ("H", H)):
        if not np.isfinite(M).all():
            raise ValueError(f"{nm_} has missing or infinite entries")
    return A, C, G, H, n, m


def kalman_steady_state(A, C, G, H, var_lags: int | None = None, show: bool = True) -> dict:
    """Steady state of the Kalman filter of x_{t+1} = A x_t + C w_{t+1}, y_t = G x_t + H v_t (QuantEcon notation).

    Returns a dict (v2.9.0: keys exact):
      "Sigma"             ndarray (n x n), steady-state covariance of x_t given y up to t-1 (Riccati fixed point)
      "Sigma_filtered"    ndarray (n x n), steady-state covariance of x_t given y up to t
      "K"                 ndarray (n x m), predictive gain A Sigma G'(G Sigma G' + R)^-1:
                          xhat_{t+1} = A xhat_t + K (y_t - G xhat_t)
      "innovation_cov"    ndarray (m x m), G Sigma G' + R, variance of the one-step-ahead prediction error of y
      "filter_root"       float, spectral radius of A - K G (how fast the filter forgets; < 1 when it is stable)
      "detectable"        bool, every unstable mode of A is seen through G (PBH test)
      "stabilizable"      bool, every unstable mode of A is hit by the shocks C (PBH test)
      "var_coefficients"  list of ndarrays (m x m), B_j = G (A - K G)^(j-1) K for j = 1..var_lags; only with var_lags
      "var_lags_to_1pct"  int or None, first j with ||B_j|| below 1% of ||B_1||; only with var_lags
      "used"              dict, keys ["n_states", "n_obs_vars", "method", "var_lags", "skill_version"]
      "warnings"          list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r["Sigma"][0, 0]; r["K"][0, 0]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    A (n x n), C (n x k), G (m x n), H (m x j): Q = C C' and R = H H'. Scalars are accepted for a scalar system.
    var_lags: the observed y follows y_t = sum_j B_j y_{t-j} + a_t with B_j = G (A - K G)^(j-1) K (a VAR of infinite
    order when only part of the state is observed; interpretation-rules.md, v2.7.4): how many lags a finite VAR
    needs is read from how fast ||B_j|| falls (the filter root). Solved by the discrete algebraic Riccati equation
    (scipy), checked by its residual; when R is singular or the equation fails, by iterating the Riccati
    difference equation from Sigma_0 = Q. Reference: QuantEcon, "The Kalman Filter and Its Implied VAR"
    (kalman_filter_var); for rho = 0.9, sigma_w = 0.5, sigma_v = 1: Sigma = 0.530899, K = 0.312110."""
    from scipy import linalg
    from reporting import _finding, _print_findings
    A, C, G, H, n, m = _system(A, C, G, H)
    if G.ndim != 2:
        raise ValueError("kalman_steady_state needs a time-invariant G (m x n)")
    Q, R = C @ C.T, H @ H.T
    det, stab = _pbh(A, G, rows=True), _pbh(A, C, rows=False)
    warns = []

    def ric(S):
        F = G @ S @ G.T + R
        return A @ S @ A.T + Q - A @ S @ G.T @ np.linalg.solve(F, G @ S @ A.T)

    Sigma, method = None, "discrete algebraic Riccati equation (scipy)"
    try:
        Sg = linalg.solve_discrete_are(A.T, G.T, Q, R)
        Sg = 0.5 * (Sg + Sg.T)
        if np.allclose(ric(Sg), Sg, rtol=1e-8, atol=1e-10 * max(1.0, np.abs(Sg).max())):
            Sigma = Sg
    except Exception:
        Sigma = None
    if Sigma is None:
        method = "iteration of the Riccati difference equation"
        S = Q.copy() if np.abs(Q).max() > 0 else np.eye(n)
        conv = False
        for _ in range(100_000):
            try:
                S1 = ric(S)
            except np.linalg.LinAlgError:
                break
            S1 = 0.5 * (S1 + S1.T)
            if np.abs(S1 - S).max() <= 1e-12 * max(1.0, np.abs(S1).max()):
                S, conv = S1, True
                break
            S = S1
        Sigma = S
        if not conv or not np.isfinite(Sigma).all():
            warns.append(_finding("warning", "the Riccati equation did not converge: there is no steady state for this "
                                             "system (an unstable mode the observations do not reveal, or no noise)",
                                  "check detectability and stabilizability below; with an unobserved unstable mode "
                                  "the uncertainty about the state grows without bound"))
    F = G @ Sigma @ G.T + R
    K = A @ Sigma @ G.T @ np.linalg.inv(F)
    Sf = Sigma - Sigma @ G.T @ np.linalg.solve(F, G @ Sigma)
    root = float(max(abs(np.linalg.eigvals(A - K @ G)))) if np.isfinite(K).all() else np.nan
    if not det:
        warns.append(_finding("warning", "the system is not detectable: an unstable mode of A is invisible in y",
                              "the steady state is not unique or does not exist; observe another variable or "
                              "remove that mode"))
    if not stab:
        warns.append(_finding("notice", "the system is not stabilizable: an unstable mode of A receives no shock",
                              "that mode is a deterministic trend; the filter learns it and its variance goes to zero"))
    out = {"Sigma": Sigma, "Sigma_filtered": Sf, "K": K, "innovation_cov": F, "filter_root": root,
           "detectable": det, "stabilizable": stab}
    if var_lags is not None:
        if int(var_lags) != var_lags or var_lags < 1:
            raise ValueError("var_lags must be a positive integer")
        M_ = A - K @ G
        B, P_ = [], np.eye(n)
        for _ in range(int(var_lags)):
            B.append(G @ P_ @ K)
            P_ = P_ @ M_
        n1 = np.linalg.norm(B[0])
        to1 = next((j + 1 for j, b in enumerate(B) if n1 > 0 and np.linalg.norm(b) < 0.01 * n1), None)
        out["var_coefficients"], out["var_lags_to_1pct"] = B, to1
        if to1 is None:
            warns.append(_finding("notice", f"the implied VAR coefficients are still above 1% of the first lag after "
                                            f"{int(var_lags)} lags (filter root {root:.3f})",
                                  "a VAR with few lags of y truncates real dynamics: the omitted part goes into the "
                                  "VAR innovations and can show up as spurious Granger causality"))
    out["used"] = {"n_states": n, "n_obs_vars": m, "method": method, "var_lags": var_lags, "skill_version": _sv()}
    out["warnings"] = warns
    if show:
        np.set_printoptions(precision=6, suppress=True)
        print(f"\nKalman steady state ({n} states, {m} observed; {method})")
        print("Sigma (state given y up to t-1):\n", Sigma)
        print("K (predictive gain):\n", K)
        print(f"Innovation variance of y:\n {F}\nFilter root |A - K G| = {root:.4f}; detectable {det}, "
              f"stabilizable {stab}")
        if var_lags is not None:
            norms = [np.linalg.norm(b) for b in out["var_coefficients"]]
            print("Implied VAR of y, ||B_j||, j = 1.." + str(len(norms)) + ": "
                  + ", ".join(f"{v_:.3g}" for v_ in norms[:12]) + (" ..." if len(norms) > 12 else ""))
            print("Lags until below 1% of lag 1: " + (str(out["var_lags_to_1pct"]) if out["var_lags_to_1pct"]
                                                      else f"more than {len(norms)}"))
        _print_findings(warns)
    return _quiet.tell(out, show, "state_space.kalman_steady_state")


def kalman_filter(y, A, C, G, H, x0=None, P0=None, state_names: list | None = None, show: bool = True) -> dict:
    """Kalman filter, smoother and log-likelihood of a system with KNOWN matrices (QuantEcon notation), with NaN.

    Returns a dict (v2.9.0: keys exact):
      "predicted"         DataFrame, index of y, columns state_names: E[x_t | y up to t-1]
      "filtered"          DataFrame, E[x_t | y up to t]
      "smoothed"          DataFrame, E[x_t | all y] (uses the future: description only)
      "predicted_se", "filtered_se", "smoothed_se"
                          DataFrames, square roots of the diagonals of the matching covariances
      "innovations"       DataFrame, y_t - G E[x_t | y up to t-1] (NaN where y is missing or in diffuse periods)
      "innovation_var"    DataFrame, diagonal of G P_t G' + R (the variance of each innovation; NaN when diffuse)
      "loglik"            float, Gaussian log-likelihood of the observed y (sum over non-missing values)
      "n"                 int, observed values of y minus the diffuse states (what a likelihood-ratio test compares)
      "used"              dict, keys ["n_states", "n_obs_vars", "T", "n_missing", "x0", "P0", "time_varying_G",
                          "skill_version"] (x0 None with P0 = "diffuse")
      "warnings"          list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r["filtered"].iloc[-1]; r["loglik"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    y  : (T,) or (T, m) array, Series or DataFrame; NaN = missing value (the update is skipped for it).
    A, C, H as in kalman_steady_state; G is (m x n) or (m x n x T) for a time-varying design (a regression
    y_t = a_t + b_t x_t has G_t = [1, x_t]). x0, P0: mean and covariance of the state at the first date before
    seeing y there (defaults: zero mean and the stationary covariance when A is stable; P0 = "diffuse" for exact
    diffuse states, which a unit root requires when the starting value is unknown).
    No parameter is estimated: to estimate parameters that enter the matrices, maximize this loglik with
    estimation.mle; for local level, trend and AR plus noise use unobserved_components. Walk-forward: estimate the
    variances with unobserved_components on the past only, then filter the data up to t here with them
    (state-space-regimes.md section 1b)."""
    import warnings as _w
    import statsmodels.api as sm
    from scipy import linalg
    from reporting import _finding, _print_findings
    A, C, G, H, n, m = _system(A, C, G, H)
    if isinstance(y, (pd.DataFrame, pd.Series)):
        idx = y.index
        Yf = y.to_frame() if isinstance(y, pd.Series) else y
        Y = np.column_stack([_as_series(Yf.iloc[:, j], f"y column {Yf.columns[j]!r}").to_numpy()
                             for j in range(Yf.shape[1])]) if Yf.shape[1] else np.empty((len(Yf), 0))
    else:
        Ya = np.asarray(y)
        Ya = Ya.reshape(-1, 1) if Ya.ndim == 1 else Ya
        Y = np.column_stack([_as_series(Ya[:, j], f"y column {j}").to_numpy() for j in range(Ya.shape[1])])
        idx = pd.RangeIndex(len(Y))
    if Y.shape[1] != m:
        raise ValueError(f"y has {Y.shape[1]} columns and G has {m} rows")
    if np.isinf(Y).any():
        raise ValueError("y has infinite values")
    T = len(Y)
    tv = G.ndim == 3
    if tv and G.shape != (m, n, T):
        raise ValueError(f"a time-varying G must have shape (m, n, T) = ({m}, {n}, {T})")
    names = list(state_names) if state_names is not None else [f"x{i + 1}" for i in range(n)]
    if len(names) != n:
        raise ValueError("state_names must have one name per state")
    Q = C @ C.T
    diffuse = isinstance(P0, str)
    if diffuse and P0 != "diffuse":
        raise ValueError('P0 must be a covariance matrix or "diffuse"')
    if diffuse and x0 is not None:
        raise ValueError('x0 has no effect with P0="diffuse" (an infinite prior variance ignores the prior mean): '
                         'drop x0, or give a finite P0')
    x0 = np.zeros(n) if x0 is None else np.asarray(x0, float).ravel()
    if x0.shape != (n,):
        raise ValueError("x0 must have n entries")
    if P0 is None:
        if max(abs(np.linalg.eigvals(A))) >= 1 - 1e-12:
            raise ValueError("A has a unit or explosive root: give P0 (a covariance) or P0=\"diffuse\"")
        P0m = linalg.solve_discrete_lyapunov(A, Q)
        p0txt = "stationary covariance"
    elif diffuse:
        P0m, p0txt = None, "exact diffuse"
    else:
        P0m = np.atleast_2d(np.asarray(P0, float))
        if P0m.shape != (n, n):
            raise ValueError("P0 must be n x n")
        p0txt = "given"

    class _Fixed(sm.tsa.statespace.MLEModel):
        def __init__(self, endog):
            init = dict(initialization="diffuse") if diffuse else dict(initialization="known", initial_state=x0,
                                                                           initial_state_cov=P0m)
            super().__init__(endog, k_states=n, k_posdef=n, **init)
            self.ssm["transition"] = A
            self.ssm["selection"] = np.eye(n)            # Q = C C' as the state covariance: any shape of C works
            self.ssm["state_cov"] = Q
            self.ssm["design"] = G
            self.ssm["obs_cov"] = H @ H.T

        @property
        def param_names(self):
            return []

        @property
        def start_params(self):
            return np.array([])

    with _w.catch_warnings():
        _w.simplefilter("ignore")
        res = _Fixed(Y).smooth(np.array([]))
    fr = res.filter_results

    def frame(a):
        return pd.DataFrame(np.asarray(a).T, index=idx, columns=names)

    def sd(a):
        return pd.DataFrame(np.sqrt(np.maximum(np.diagonal(np.asarray(a), axis1=0, axis2=1), 0)), index=idx,
                            columns=names)

    ycols = list(y.columns) if isinstance(y, pd.DataFrame) else ([y.name or "y"] if isinstance(y, pd.Series)
                                                                  else [f"y{i + 1}" for i in range(m)])
    miss = np.isnan(Y)
    innov = np.asarray(fr.forecasts_error).T.copy()
    innov[miss] = np.nan
    fvar = np.diagonal(np.asarray(fr.forecasts_error_cov), axis1=0, axis2=1).copy()
    if diffuse:                                       # the diffuse periods have no finite prediction error variance
        innov[:int(res.nobs_diffuse)] = np.nan
        fvar[:int(res.nobs_diffuse)] = np.nan
    nd = n if diffuse else 0                          # observations absorbed by the diffuse states
    out = {"predicted": frame(fr.predicted_state[:, :T]), "filtered": frame(fr.filtered_state),
           "smoothed": frame(res.smoothed_state),
           "predicted_se": sd(fr.predicted_state_cov[:, :, :T]), "filtered_se": sd(fr.filtered_state_cov),
           "smoothed_se": sd(res.smoothed_state_cov),
           "innovations": pd.DataFrame(innov, index=idx, columns=ycols),
           "innovation_var": pd.DataFrame(fvar, index=idx, columns=ycols),
           "loglik": float(res.llf), "n": int((~miss).sum()) - nd}
    warns = []
    if miss.any():
        warns.append(_finding("notice", f"{int(miss.sum())} missing values of y: the update is skipped for them, so "
                                        "the filtered state there is a prediction with a wider band",
                              "report the missing dates; the log-likelihood sums only the observed values"))
    out["used"] = {"n_states": n, "n_obs_vars": m, "T": T, "n_missing": int(miss.sum()),
                   "x0": None if diffuse else x0.tolist(),
                   "P0": p0txt, "time_varying_G": tv, "skill_version": _sv()}
    out["warnings"] = warns
    if show:
        print(f"\nKalman filter: {n} states, {m} observed, T = {T} ({int(miss.sum())} missing values), "
              f"initial covariance {p0txt}; log-likelihood {out['loglik']:.3f} (n = {out['n']})")
        last = pd.DataFrame({"filtered": out["filtered"].iloc[-1], "filtered_se": out["filtered_se"].iloc[-1],
                             "smoothed": out["smoothed"].iloc[-1]})
        print("Last date:\n" + last.to_string(float_format=lambda x: f"{x:.4g}"))
        print("Filtered = data up to each date; smoothed = whole sample (never in a signal or a backtest).")
        _print_findings(warns)
    return _quiet.tell(out, show, "state_space.kalman_filter")
