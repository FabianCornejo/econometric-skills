"""
Market-risk econometrics: volatility estimators, Value-at-Risk / Expected Shortfall
and their statistical backtests.

Sign convention: VaR and ES are reported as POSITIVE loss numbers in return units
(0.03 = a 3% loss). A violation (exception) occurs when the realized return is below
-VaR. Every rolling estimate at date t uses returns up to t-1 only.

Functions
---------
ewma_volatility(r, lam)                      RiskMetrics EWMA sigma_t (uses r up to t-1)
var_historical(r, alpha, window)             rolling empirical quantile
var_parametric(r, alpha, window, dist)       rolling normal or Student-t VaR
var_ewma(r, alpha, lam, dist)                EWMA sigma x quantile (filtered-historical option)
var_garch(r, alpha, window, refit_every)     rolling GARCH/GJR one-step VaR and ES (any arch error distribution;
                                             several starts per refit and convergence read, v2.12.14)
expected_shortfall_historical(...)           rolling empirical ES
kupiec_pof(r, var, alpha)                    unconditional coverage (LR_uc)
christoffersen(r, var, alpha)                independence (LR_ind) and conditional coverage (LR_cc)
basel_traffic_light(n_viol, n=250)           green / yellow / red zone for 99% VaR
dq_test(r, var, alpha, lags=4)               Engle-Manganelli (2004) dynamic quantile test (hits predictable?),
                                             p simulated under H0 (v2.12.14)
backtest_var(r, var_dict, alpha)             one table for several VaR models

Extreme value theory (v2.2)
mean_excess(r, quantiles)                    mean-excess plot data for choosing the POT threshold
gpd_fit(r, q, alpha)                         peaks over threshold: GPD (xi, beta) with SEs, tail VaR/ES
                                             with delta-method CIs, and a threshold-stability table
var_evt(r, alpha, window, q, filter)         rolling EVT VaR/ES; filter='ewma' is McNeil-Frey (2000)
                                             conditional EVT (GPD on EWMA-standardized returns)

Expected Shortfall backtests and comparison (v2.2)
es_backtest(r, var, es, alpha)               McNeil-Frey exceedance residuals + Acerbi-Szekely (2014) Z2
                                             with a simulated p-value and the Basel-style zones
fz_loss(r, var, es, alpha)                   Fissler-Ziegel FZ0 loss (Patton, Ziegel & Chen 2019), per day
compare_es_models(r, models, alpha)          mean FZ0 loss per model + Diebold-Mariano vs the best

Requires: numpy, pandas, scipy; arch for var_garch.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import special, stats
import _quiet


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------
def ewma_volatility(r: pd.Series, lam: float = 0.94, init_window: int = 30,
                    demean: bool = False) -> pd.Series:
    """sigma_t^2 = lam * sigma_{t-1}^2 + (1-lam) * r_{t-1}^2  → forecast for day t.

    Initialized with the variance of the first `init_window` returns; the first
    init_window values are NaN so the seed is not used out of sample.
    lam = 0.94 (daily) / 0.97 (monthly) are the RiskMetrics (1996) values.
    """
    x = r.astype(float)
    if demean:
        x = x - x.expanding().mean().shift(1).fillna(0)
    v = np.full(len(x), np.nan)
    v[init_window] = np.var(x.iloc[:init_window], ddof=1)
    xs = x.to_numpy()
    for t in range(init_window + 1, len(x)):
        v[t] = lam * v[t - 1] + (1 - lam) * xs[t - 1] ** 2
    return pd.Series(np.sqrt(v), index=r.index, name=f"ewma_vol_{lam}")


def realized_volatility(r: pd.Series, window: int = 21) -> pd.Series:
    """Ex-post rolling standard deviation (for evaluating volatility forecasts)."""
    return r.rolling(window).std()


# ---------------------------------------------------------------------------
# VaR / ES
# ---------------------------------------------------------------------------
def _q(dist: str, alpha: float, nu: float | None = None) -> float:
    """alpha-quantile of a unit-variance distribution (negative number for small alpha)."""
    if dist == "normal":
        return stats.norm.ppf(alpha)
    if dist == "t":
        return stats.t.ppf(alpha, nu) * np.sqrt((nu - 2) / nu)
    raise ValueError(dist)


def _es_factor(dist: str, alpha: float, nu: float | None = None) -> float:
    """E[Z | Z <= q_alpha] for a unit-variance distribution (negative)."""
    if dist == "normal":
        return -stats.norm.pdf(stats.norm.ppf(alpha)) / alpha
    q = stats.t.ppf(alpha, nu)
    es = -(stats.t.pdf(q, nu) / alpha) * (nu + q ** 2) / (nu - 1)
    return es * np.sqrt((nu - 2) / nu)


def var_historical(r: pd.Series, alpha: float = 0.01, window: int = 250) -> pd.Series:
    return (-r.rolling(window).quantile(alpha).shift(1)).rename("VaR_hist")


def expected_shortfall_historical(r: pd.Series, alpha: float = 0.01, window: int = 250) -> pd.Series:
    def es(x):
        q = np.quantile(x, alpha)
        return -x[x <= q].mean()
    return r.rolling(window).apply(es, raw=True).shift(1).rename("ES_hist")


def var_parametric(r: pd.Series, alpha: float = 0.01, window: int = 250, dist: str = "normal",
                   with_mean: bool = False) -> pd.DataFrame:
    """Rolling-window variance-covariance VaR; dist='t' fits nu on each window (slower)."""
    mu = r.rolling(window).mean().shift(1) if with_mean else 0.0
    sd = r.rolling(window).std().shift(1)
    if dist == "normal":
        q, esf = _q("normal", alpha), _es_factor("normal", alpha)
        return pd.DataFrame({"VaR": -(mu + sd * q), "ES": -(mu + sd * esf)})
    nus = r.rolling(window).apply(lambda x: max(stats.t.fit(x)[0], 2.1), raw=True).shift(1)
    q = nus.apply(lambda v: _q("t", alpha, v) if pd.notna(v) else np.nan)
    esf = nus.apply(lambda v: _es_factor("t", alpha, v) if pd.notna(v) else np.nan)
    return pd.DataFrame({"VaR": -(mu + sd * q), "ES": -(mu + sd * esf), "nu": nus})


def var_ewma(r: pd.Series, alpha: float = 0.01, lam: float = 0.94, method: str = "normal",
             fhs_window: int = 500) -> pd.DataFrame:
    """EWMA VaR.

    method='normal' : RiskMetrics, VaR = -sigma_t * z_alpha.
    method='fhs'    : filtered historical simulation — empirical quantile of the past
                      standardized returns r/sigma (captures fat tails without assuming them).
    """
    sig = ewma_volatility(r, lam)
    if method == "normal":
        return pd.DataFrame({"VaR": -sig * _q("normal", alpha), "ES": -sig * _es_factor("normal", alpha),
                             "sigma": sig})
    z = (r / sig)
    qz = z.rolling(fhs_window, min_periods=100).quantile(alpha).shift(1)
    esz = z.rolling(fhs_window, min_periods=100).apply(
        lambda x: x[x <= np.quantile(x, alpha)].mean(), raw=True).shift(1)
    return pd.DataFrame({"VaR": -sig * qz, "ES": -sig * esz, "sigma": sig})


def _fitted_q_es(dist: str, alpha: float, params) -> tuple:
    """(alpha-quantile, E[Z | Z <= quantile]) of the fitted unit-variance error distribution of an arch model; dist is
    volatility._dist_name's name. Normal and t by the closed forms above; skewed t (Hansen) and GED from arch's own
    distribution objects (ppf and the first partial moment), checked in tests/test_risk.py against a numerical
    integration of the density written there (v2.12.14)."""
    if dist == "normal":
        return _q("normal", alpha), _es_factor("normal", alpha)
    if dist == "t":
        nu = float(params["nu"])
        return _q("t", alpha, nu), _es_factor("t", alpha, nu)
    from arch.univariate.distribution import GeneralizedError, SkewStudent
    D, th = ((SkewStudent(), [float(params["eta"]), float(params["lambda"])]) if dist == "skewt"
             else (GeneralizedError(), [float(params["nu"])]))
    q = float(np.asarray(D.ppf(alpha, th)).ravel()[0])
    return q, float(D.partial_moment(1, q, th)) / alpha


# the SD of scale·r that an explicit `scale` of var_garch may leave: inside _SCALE_OK nothing is said (garch_fit's
# measurement, volatility._unit_scale: from SD 0.8 to 30 at most 2% of fits wrong in a cell, no scale better than
# another); outside _SCALE_FAR a WARNING (measured at SD about 0.01: 8% to 40% of default starts not converged; at 0.08,
# up to 13% of garch_fit's fits wrong); in between a NOTICE (up to 10% wrong at SD 0.5, up to 18% at 0.3)
_SCALE_OK = (0.8, 30.0)
_SCALE_FAR = (0.1, 100.0)


def _rescaled_start(params: pd.Series, ratio: float) -> np.ndarray:
    """The parameters of a GARCH/GJR fitted to c0·r, written for c1·r (ratio = c1 / c0): the mean intercept times the
    ratio, omega times its square, the rest unchanged."""
    th = params.astype(float).copy()
    for nm in th.index:
        if nm in ("mu", "Const"):
            th[nm] *= ratio
        elif nm == "omega":
            th[nm] *= ratio ** 2
    return th.to_numpy()


def var_garch(r: pd.Series, alpha: float = 0.01, window: int = 1000, refit_every: int = 20,
              vol: str = "GARCH", o: int = 0, dist: str = "t", mean: str = "Constant",
              scale: float | None = None, expanding: bool = False, show: bool = True) -> pd.DataFrame:
    """Rolling one-step-ahead GARCH VaR and ES.

    Returns a DataFrame indexed like r, columns ["VaR", "ES", "sigma", "nu"] (positive losses in the units of r; NaN in
    the first `window` rows and in the blocks whose refit did not converge; "nu" is the fitted nu of "t" and "ged" errors,
    NaN otherwise), with
      attrs["warnings"]  list of dicts with keys ["level", "message", "action"] (v2.12.14)
      attrs["used"]      dict with keys ["alpha", "window", "refit_every", "expanding", "vol", "o", "dist", "mean",
                         "scale", "scales", "n_refits", "n_not_converged", "not_converged_at", "n_start_switched",
                         "n_default_failed", "max_start_gap", "starts_per_refit", "last_params", "skill_version"]
    Example (g = the result): g["VaR"]; g.attrs["warnings"]; g.attrs["used"]["n_not_converged"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Parameters are re-estimated every `refit_every` days on the last `window`
    returns (or all past returns if expanding=True); between refits the filter
    is run with fixed parameters, which is standard practice and ~20x faster than
    refitting daily. Returns are multiplied by `scale` for the optimizer and the
    output is converted back to return units. scale=None (v2.12.4; was 100, which assumed returns in decimals):
    at each refit, the power of ten that puts the SD of that window's returns in [1, 10), as in
    volatility.garch_fit, chosen from the window only (no look-ahead), so returns in decimals and
    in percent give the same VaR; arch's fit with t errors fails far from unit scale (measured for garch_fit: with
    SD ~0.01 the fit matched the one in percent in 2% to 42% of series).
    o=1 gives GJR-GARCH (leverage effect).
    dist (v2.12.14): any of arch's error distributions, by any of its names ("normal", "t" or "StudentsT", "skewt",
    "ged"); the VaR quantile and the ES factor are those of the fitted distribution. Before, every name but the exact
    "t" got the normal quantile.
    Measured on GARCH data, 15,000 days at 1% (150 violations expected; claude/scripts/v21214/m2_quantil.py of the
    development repository): with t(4) errors, dist="StudentsT" gave 250 violations against 173 with "t" (a VaR 12% lower
    and an ES 27% lower); with skewed-t(5, -0.5) errors, dist="skewt" gave 398 (VaR 30% lower, ES 41% lower); with
    GED(1.2) errors, dist="ged" gave 265 (VaR 12% lower).
    Several starts (v2.12.14, vol="GARCH" with o 0 or 1): each refit is run from arch's default start, from beta 0.5 and
    0.9 (volatility.garch_fit's starts), from the optimum of the constant-variance model fitted to the same window and,
    from the second refit on, from the parameters kept at the previous refit (four starts at the first refit, five
    after); another start replaces the default when its log-likelihood is more than 0.05 higher, when the default did
    not converge, or when the default stopped below that constant-variance fit (volatility._multi_start_fit's rules),
    so the numbers of earlier versions stay where no start is better.
    Measured (GARCH and GJR data; m1 and m5 of the same folder): in 3,000 refit windows (m5) the one start of earlier
    versions stopped more than 0.05 below the best of all the routes tried in 56 (36 of the 800 windows of 250 returns
    with t errors, 14 of the 800 of 500, none of the 800 of 1,000, the default); with the starts used now 2 stayed more
    than 0.05 below, none was below the one start, and the VaR was bit-identical in the 2,352 windows compared where no
    start won; garch_fit's full search left 11. Against a wider reference (review r1: 8 more starts, windows of 120 to
    500) the kept fit was more than 0.05 below in 16 of 1,380 refits and the one start in 50: what is left depends on
    the reference and grows as the window shrinks. What a lower optimum does to the VaR (m1: 2,400 windows with t
    errors, the one start against garch_fit's search): a day's VaR differed by up to 140%, by more than 5% on 517 of
    48,000 days, and the count of violations barely moved (559 against 562). Cost: var_garch takes 2.1 to 2.9 times as
    long (m6).
    The start from the previous refit uses only past returns (no look-ahead), but it makes a refit depend on the one
    before: two runs that begin at different dates can stop at different optima on the same window.
    Convergence (v2.12.14): a refit whose kept fit did not converge gives no number: VaR, ES and sigma are NaN until
    the next refit, and a WARNING says how many and where (before, the VaR of that fit was returned in silence).
    With the scale chosen from the window no refit failed in the 3,000 windows of m5. With scale=1 on returns in
    decimals arch's default start did not converge in 8% to 40% of windows (m1b), and after the starts 0 to 33 of 100
    refits still had no converged fit (m6): a WARNING then says to drop scale=. An explicit scale that leaves the SD of
    scale·r below 0.1 or at 100 or more gets a WARNING, between 0.1 and 0.8 or between 30 and 100 a NOTICE, and from 0.8
    to 30 nothing (review r1: with scale=100 on returns with a daily SD of 0.6% to 0.8%, 0 of 540 refits failed). The limits are those
    of garch_fit's measurement; in var_garch they were checked on GARCH-t data with windows of 250 and 500 only (review
    r2: no refit failed between them, and the VaR differed from the default scale's by more than 5% on at most 2% of
    days from SD 0.12 to 90).
    show=True prints the findings (nothing when there is none)."""
    from arch import arch_model
    from reporting import SKILL_VERSION, _finding, _print_findings
    from volatility import _dist_name, _multi_start_fit, _unit_scale
    if not 0 < alpha < 0.5:
        raise ValueError(f"alpha must be the violation probability, in (0, 0.5): 0.01 for a 99% VaR; got {alpha}")
    if scale is not None and not (np.isfinite(scale) and scale > 0):      # review r2, S3-7: scale=-1 gave a negative VaR
        raise ValueError(f"scale must be a positive number, or None for the scale chosen from each window; got {scale!r}")
    dist = _dist_name(dist)
    r = r.astype(float)
    n = len(r)
    out = pd.DataFrame(index=r.index, columns=["VaR", "ES", "sigma", "nu"], dtype=float)
    kind = ("gjr" if o else "garch") if str(vol).lower() == "garch" and o in (0, 1) else None
    params, c, ok, first = None, 1.0, False, True
    warm, warm_c = None, 1.0
    refits, bad_at, low_scale, high_scale, off_scale, switched, failed_default, gaps, scales, n_starts = 0, [], 0, 0, 0, 0, 0, [], [], []
    for t in range(window, n):
        lo = 0 if expanding else t - window
        if first or (t - window) % refit_every == 0:
            first = False
            x = r.iloc[lo:t]
            c = float(scale) if scale is not None else _unit_scale(x.dropna())
            sd = float(np.nanstd(x.to_numpy() * c, ddof=1))
            if scale is not None and np.isfinite(sd):
                # review r1, S2-1: the WARNING only far from unit scale; garch_fit's measurement (volatility._unit_scale)
                # found fits from SD 0.8 to 30 as reliable as at unit scale
                low_scale += int(sd < _SCALE_FAR[0])
                high_scale += int(sd >= _SCALE_FAR[1])
                off_scale += int(_SCALE_FAR[0] <= sd < _SCALE_OK[0] or _SCALE_OK[1] <= sd < _SCALE_FAR[1])
            am = arch_model(x * c, mean=mean, vol=vol, p=1, o=o, q=1, dist=dist)
            if kind is None:        # another volatility model of arch: its default start only
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = am.fit(disp="off", show_warning=False)
                info = {"tried": 1, "chosen": -1, "gap": 0.0}
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        nested = arch_model(x * c, mean=mean, vol="Constant", dist=dist).fit(disp="off", show_warning=False)
                        nested = nested if int(nested.convergence_flag) == 0 else None
                    except Exception:  # noqa: BLE001 (the nested start is one start among several)
                        nested = None
                extra = [_rescaled_start(warm, c / warm_c)] if warm is not None else []
                res, info = _multi_start_fit(am, kind, x * c, nested=nested, extra=extra)
            params = res.params
            ok = int(res.convergence_flag) == 0 and bool(np.all(np.isfinite(params.to_numpy(float))))
            refits += 1
            scales.append(c)
            n_starts.append(int(info["tried"]))
            if ok:
                warm, warm_c = params.copy(), c
                if info.get("default_failed"):       # review r1, S3-4: not a default that "stopped below"
                    failed_default += 1
                elif info["chosen"] != -1:
                    switched += 1
                    gaps.append(float(info["gap"]))
            else:
                bad_at.append(r.index[t])
        if not ok:
            continue
        # filter returns up to t-1 with fixed parameters (in the unit c of the last refit); the 1-step forecast is for
        # day t
        am = arch_model(r.iloc[lo:t] * c, mean=mean, vol=vol, p=1, o=o, q=1, dist=dist)
        fr = am.fix(params).forecast(horizon=1, reindex=False)
        mu = float(fr.mean.iloc[0, 0])
        s = float(np.sqrt(fr.variance.iloc[0, 0]))
        qz, esz = _fitted_q_es(dist, alpha, params)
        out.iloc[t] = [-(mu + s * qz) / c, -(mu + s * esz) / c, s / c,
                       float(params["nu"]) if "nu" in params else np.nan]
    warns = []
    if bad_at:
        warns.append(_finding(
            "warning", f"{len(bad_at)} of the {refits} refits did not converge (the first at {bad_at[0]}): VaR, ES and "
            f"sigma are NaN from each of them to the next refit ({int(out['VaR'].iloc[window:].isna().sum())} days)",
            "do not fill those days with another model's VaR in silence; "
            + ("drop scale= (the default picks the scale from each window); " if scale is not None else "")
            + "try a longer window or simpler errors (dist='normal'), and say how many days have no VaR"))
    if n <= window:
        warns.append(_finding(
            "warning", f"the series has {n} returns and the window is {window}: there is no day after the first window, "
            "and every row is NaN", "pass a longer series or a shorter window"))
    if low_scale:
        warns.append(_finding(
            "warning", f"scale={scale:g} leaves the SD of the returns below {_SCALE_FAR[0]:g} in {low_scale} of the "
            f"{refits} refit windows, far from unit scale, where arch's optimiser fails often (with scale=1 on returns in "
            "decimals, SD about 0.01, arch's default start did not converge in 8% to 40% of windows, and a fit that "
            "converges there can still be another optimum; v2.12.14)",
            "call var_garch with scale=None (the default), which picks the scale from each window"))
    if high_scale:
        warns.append(_finding(
            "warning", f"scale={scale:g} leaves the SD of the returns at {_SCALE_FAR[1]:g} or more in {high_scale} of the "
            f"{refits} refit windows, far from unit scale, where arch's fit converges at another optimum without failing "
            "(review r2 of v2.12.14, SD 150 and 1000: none of 720 refits failed to converge, and the VaR was more than 1% "
            "away from that of the default scale on 4% to 58% of days)",
            "call var_garch with scale=None (the default), which picks the scale from each window"))
    if off_scale:
        warns.append(_finding(
            "notice", f"scale={scale:g} leaves the SD of the returns between {_SCALE_FAR[0]:g} and {_SCALE_OK[0]:g} or "
            f"between {_SCALE_OK[1]:g} and {_SCALE_FAR[1]:g} in {off_scale} of the {refits} refit windows; garch_fit's "
            f"measurement found arch's fits as reliable from SD {_SCALE_OK[0]:g} to {_SCALE_OK[1]:g} as at unit scale, "
            "and less so outside",
            "scale=None (the default) picks the scale from each window; with an explicit scale, compare one run with it"))
    if failed_default:
        warns.append(_finding(
            "notice", f"in {failed_default} of the {refits} refits arch's default start did not converge, and a start "
            "that converged at least as high is used there",
            "nothing to do; with one start (v2.12.13 and earlier) those blocks had the VaR of a fit that did not converge"))
    if switched:
        warns.append(_finding(
            "notice", f"in {switched} of the {refits} refits arch's default start stopped below another start (by up to "
            f"{max(gaps):.3g} in the log-likelihood), and the higher fit is used there",
            "nothing to do; with one start (v2.12.13 and earlier) those blocks had the VaR of a local optimum"))
    out.attrs["warnings"] = warns
    out.attrs["used"] = {"alpha": alpha, "window": window, "refit_every": refit_every, "expanding": expanding,
                         "vol": vol, "o": o, "dist": dist, "mean": mean, "scale": scale, "scales": sorted(set(scales)),
                         "n_refits": refits, "n_not_converged": len(bad_at), "not_converged_at": bad_at,
                         "n_start_switched": switched, "n_default_failed": failed_default,
                         "max_start_gap": (max(gaps) if gaps else 0.0),
                         "starts_per_refit": (max(n_starts) if n_starts else 0),
                         "last_params": (params.to_dict() if params is not None and ok else None),
                         "skill_version": SKILL_VERSION}
    if show and warns:
        print("var_garch:")
        _print_findings(warns)
    return _quiet.tell(out, show, "risk.var_garch")


# ---------------------------------------------------------------------------
# Backtests
# ---------------------------------------------------------------------------
def _hits(r: pd.Series, var: pd.Series) -> pd.Series:
    df = pd.concat([r, var], axis=1).dropna()
    return (df.iloc[:, 0] < -df.iloc[:, 1]).astype(int)


def _logC(a, b):
    """log of the binomial coefficient C(a, b), elementwise; -inf where b < 0 or b > a."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = (b >= 0) & (b <= a)
    out = np.full(np.broadcast(a, b).shape, -np.inf)
    aa, bb = np.broadcast_to(a, out.shape)[ok], np.broadcast_to(b, out.shape)[ok]
    out[ok] = special.gammaln(aa + 1) - special.gammaln(bb + 1) - special.gammaln(aa - bb + 1)
    return out


def _lr_uc(n: int, x, alpha: float):
    """Kupiec's LR of a violation rate alpha, elementwise in x (0 <= x <= n)."""
    x = np.asarray(x, float)
    pi = x / n
    return np.maximum(0.0, -2 * (special.xlogy(n - x, 1 - alpha) + special.xlogy(x, alpha)
                                 - special.xlogy(n - x, 1 - pi) - special.xlogy(x, pi)))


def _lr_ind_counts(n00, n01, n10, n11):
    """Christoffersen's LR of independence from the four transition counts (arrays)."""
    n00, n01, n10, n11 = (np.asarray(v, float) for v in (n00, n01, n10, n11))
    # v2.12.7 (review r2, S3-5): in a 0-1 sequence |n01 - n10| <= 1, and the LR is symmetric in swapping them (exact to
    # 50 digits, claude/scripts/v2127); computed always with the smaller first, a sequence and its time reversal give
    # the same float, so their tie does not depend on rounding, which grows with n (it reached the tie tolerance near
    # n 30000)
    n01, n10 = np.minimum(n01, n10), np.maximum(n01, n10)
    with np.errstate(invalid="ignore", divide="ignore"):
        p01 = np.where(n00 + n01 > 0, n01 / np.maximum(n00 + n01, 1), 0.0)
        p11 = np.where(n10 + n11 > 0, n11 / np.maximum(n10 + n11, 1), 0.0)
        tot = n00 + n01 + n10 + n11
        pi = (n01 + n11) / np.maximum(tot, 1)
    ll1 = (special.xlogy(n00, 1 - p01) + special.xlogy(n01, p01) + special.xlogy(n10, 1 - p11)
           + special.xlogy(n11, p11))
    ll0 = special.xlogy(n00 + n10, 1 - pi) + special.xlogy(n01 + n11, pi)
    return np.maximum(0.0, -2 * (ll0 - ll1))


def _ind_null(n: int, x: int):
    """Exact distribution of the LR of independence given x violations in n days, under H0 (the x days equally likely
    anywhere: violations independent with a constant rate). The LR depends only on R, the number of runs of
    violations, and on the first and the last day, whose joint law is combinatorial: with m = n - x days without a
    violation and Rz runs of them (R - 1, R or R + 1 by the ends), C(x-1, R-1) C(m-1, Rz-1) / C(n, x).
    Returns (lr, prob) arrays; x = 0 or x = n give the single point LR = 0."""
    m = n - x
    if x == 0 or m == 0:
        return np.array([0.0]), np.array([1.0])
    R = np.arange(1, x + 1, dtype=float)
    lrs, lps = [], []
    for f in (0, 1):
        for l_ in (0, 1):
            Rz = R - 1 + (1 - f) + (1 - l_)
            lp = _logC(x - 1, R - 1) + _logC(m - 1, Rz - 1) - _logC(n, x)
            ok = np.isfinite(lp) & (Rz >= 1)
            if not ok.any():
                continue
            r_ = R[ok]
            n11 = x - r_
            n01 = (x - f) - n11
            n10 = (x - l_) - n11
            n00 = (n - 1) - n01 - n10 - n11
            lrs.append(_lr_ind_counts(n00, n01, n10, n11))
            lps.append(lp[ok])
    return np.concatenate(lrs), np.exp(np.concatenate(lps))


TIE_REL = 1e-11   # v2.12.7 (review r1, S3-2): distinct LR_cc values were found 5e-10 apart, which a tolerance of 1e-9
                  # counted as ties. The canonical counts of _lr_ind_counts (review r2) make the ties between a sequence
                  # and its time reversal exact; other algebraic ties exist (review r3: 266 with n 250 and alpha 0.5,
                  # from the swap of 0 and 1, up to 4.9e-14 apart in floating point), and this tolerance covers them
DQ_LAGS = 4       # the lags of dq_test in backtest_var


def _tail(lr, prob, obs) -> float:
    """P(LR >= obs) from a discrete law, with ties up to rounding (TIE_REL) counted as equal."""
    return float(min(1.0, prob[lr >= obs - TIE_REL * max(1.0, obs)].sum()))


def kupiec_pof(r: pd.Series, var: pd.Series, alpha: float = 0.01) -> dict:
    """Kupiec (1995) proportion-of-failures test. H0: violation rate = alpha.

    Returns a dict with keys ["n", "violations", "expected", "rate", "LR_uc", "p_uc", "p_uc_chi2"].
    p_uc (v2.12.7) is exact: the probability, under Binomial(n, alpha), of an LR at least as large as the observed one
    (the two tails ordered by the LR). p_uc_chi2 is the asymptotic chi2(1) p of earlier versions, which with few
    expected violations rejects too often or too rarely: at 5%, 9.5% with 250 days at alpha = 1% (the Basel case),
    7.1% with 500, 1.8% with 100 (exact sums over the binomial, v2.12.7)."""
    I = _hits(r, var)
    n, x = len(I), int(I.sum())
    lr = float(_lr_uc(n, x, alpha))
    xs = np.arange(n + 1)
    pm = stats.binom.pmf(xs, n, alpha)
    return {"n": n, "violations": x, "expected": alpha * n, "rate": x / n if n else np.nan, "LR_uc": lr,
            "p_uc": _tail(_lr_uc(n, xs, alpha), pm, lr), "p_uc_chi2": float(stats.chi2.sf(lr, 1))}


def christoffersen(r: pd.Series, var: pd.Series, alpha: float = 0.01) -> dict:
    """Christoffersen (1998): independence of violations (first-order Markov alternative) and conditional coverage.

    Returns kupiec_pof's keys plus ["LR_ind", "p_ind", "p_ind_chi2", "LR_cc", "p_cc", "p_cc_chi2",
    "P(viol | viol yesterday)", "warnings"] (warnings: a list of dicts with keys ["level", "message", "action"]).
    The p-values are exact (v2.12.7), never above their level under H0: p_ind given the number of violations (under
    H0 their days are equally likely anywhere, and the LR depends only on the number of runs of violations and on the
    first and last day, whose law is combinatorial); p_cc over Binomial(n, alpha) times that law; p_uc as in
    kupiec_pof. The chi2 p-values of earlier versions are kept as *_chi2. Exact sizes at 5% with VaR violations
    independent at the right rate (sums over the null law, no simulation; n 100 to 2500, alpha 1% to 5%; v2.12.7):
    chi2 p_uc 1.8% to 9.5%, p_ind 0.4% to 8.2%, p_cc 0.8% to 5.6%; exact p_uc 1.3% to 4.9%, p_ind 0.4% to 4.1%,
    p_cc 2.0% to 5.0%. The exact p_ind is conservative when violations are few (a discrete statistic): against
    violations that cluster (P(viol | viol yesterday) = 0.1 or 0.2) it had the power of the chi2 where the chi2 holds
    its level, a few points less with n 1000 and alpha 1% (35% against 40%, 2000 samples). With no violation, or
    violations every day, independence cannot be tested: p_ind is 1 and a notice says so. Cost: 0.2 s with n 10000 at
    alpha 5%; it grows with n times alpha (3.4 s with n 10000 and 27 s with n 50000 at alpha 0.5, not a VaR level)."""
    from reporting import _finding
    I = _hits(r, var).to_numpy()
    k = kupiec_pof(r, var, alpha)
    n, x = len(I), int(I.sum())
    a, b = I[:-1], I[1:]
    n00 = int(np.sum((a == 0) & (b == 0))); n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0))); n11 = int(np.sum((a == 1) & (b == 1)))
    lr_ind = float(_lr_ind_counts(n00, n01, n10, n11))
    lr_cc = k["LR_uc"] + lr_ind
    warns = []
    if x == 0 or x == n:
        p_ind = 1.0
        warns.append(_finding("notice", f"{'no violation' if x == 0 else 'a violation every day'} in {n} days: "
                              "the independence of violations cannot be tested (p_ind = 1)",
                              "judge the model by coverage (p_uc) and a longer sample"))
    else:
        p_ind = _tail(*_ind_null(n, x), lr_ind)
    xs = np.arange(n + 1)
    pm = stats.binom.pmf(xs, n, alpha)
    keep = np.flatnonzero(pm > 1e-16 * pm.max())
    luc = _lr_uc(n, xs, alpha)
    p_cc = 0.0
    for xx in keep:
        lr_, pr_ = _ind_null(n, int(xx))
        p_cc += pm[xx] * _tail(luc[xx] + lr_, pr_, lr_cc)
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0
    return {**k, "LR_ind": lr_ind, "p_ind": p_ind, "p_ind_chi2": float(stats.chi2.sf(lr_ind, 1)),
            "LR_cc": lr_cc, "p_cc": float(min(1.0, p_cc)), "p_cc_chi2": float(stats.chi2.sf(lr_cc, 2)),
            "P(viol | viol yesterday)": pi11, "warnings": warns}


DQ_SIMS = 999     # draws of dq_test's simulated null law


def _dq_design(hit01, v, alpha: float, lags: int):
    """The DQ regression of one or several 0-1 hit sequences (rows of hit01) on a constant, `lags` lags of the centred
    hit and the VaR: returns (DQ, rank), DQ an array with one value per row. The VaR column
    enters centred and divided by its largest deviation (the constant is in the regression, so the projection does not
    change, and the rank is then decided on the VaR's variation, whatever its unit; review r1, S3-2: divided by
    its level only, a VaR that varied by 1e-5 of its level was taken for constant). A VaR whose deviations are within
    1e-10 of its level (rounding) is constant. Solved by the pseudo-inverse of X'X, so a collinear column (a constant
    VaR, or lagged hits that never vary) lowers the rank instead of giving an arbitrary number."""
    H = np.atleast_2d(np.asarray(hit01, float)) - alpha
    T = H.shape[1]
    vv = np.asarray(v, float)[lags:]
    m = np.max(np.abs(vv)) if vv.size else 0.0
    dev = vv - np.mean(vv) if vv.size else vv
    span = np.max(np.abs(dev)) if vv.size else 0.0
    vv = dev / span if np.isfinite(span) and span > 1e-10 * m else np.zeros_like(vv)
    X = np.empty((H.shape[0], T - lags, lags + 2))
    X[:, :, 0] = 1.0
    for k in range(1, lags + 1):
        X[:, :, k] = H[:, lags - k:T - k]
    X[:, :, lags + 1] = vv
    h = H[:, lags:]
    G = np.einsum("bti,btj->bij", X, X)
    g = np.einsum("bti,bt->bi", X, h)
    # eigenvalues below 1e-10 of the largest are a collinear direction (X'X squares the columns' 1e-5)
    w, U = np.linalg.eigh(G)
    keep = w > 1e-10 * w[:, -1:]
    proj = np.einsum("bij,bi->bj", U, g)
    dq = np.sum(np.where(keep, proj ** 2 / np.where(keep, w, 1.0), 0.0), axis=1) / (alpha * (1 - alpha))
    return dq, keep.sum(axis=1)


def dq_test(r: pd.Series, var: pd.Series, alpha: float = 0.01, lags: int = 4, n_sim: int = DQ_SIMS,
            seed: int = 0) -> dict:
    """Engle & Manganelli (2004) dynamic quantile test, out-of-sample version.
    Hit_t = 1{r_t < -VaR_t} - alpha is regressed on a constant, Hit_{t-1..t-lags} and VaR_t;
    DQ = Hit'X (X'X)^-1 X'Hit / (alpha (1 - alpha)). It detects violations that are predictable from past violations
    or from the VaR level itself (dependence of higher order than Christoffersen's first-order Markov test).

    Returns a dict with keys ["DQ", "df", "p_dq", "p_dq_chi2", "n", "lags", "n_sim", "seed", "warnings"] (warnings: a
    list of dicts with keys ["level", "message", "action"]).
    p_dq (v2.12.14) is simulated under H0: the violations are drawn independent with probability alpha, with the VaR
    path kept as observed, until n_sim draws are testable (a draw whose hits after the first `lags` days are constant
    is not a test, as below, and is drawn again: the law is that of the samples for which a p is reported; review r1,
    S3-1), and p_dq = (1 + the number of draws with a DQ at least as large) / (n_sim + 1); the same seed gives the same
    p. "n_sim" in the result is the number of testable draws used (fewer than asked, with a notice, when 200 times as
    many draws did not give them; with none, p_dq is NaN). Because the law is that of testable samples, p_dq does not
    react to the number of violations when few are expected (that is kupiec_pof's test): with one violation in 250
    days of a 99.9% VaR it is 0.28, where the law of all draws gave 0.065 (review r2). p_dq_chi2 is the asymptotic chi2(df) p of earlier versions, df the rank of the
    regressors (lags + 2, or one less with a constant VaR, which is collinear with the constant; before v2.12.14 the
    df was always lags + 2).
    Size at 5% with the true conditional VaR of a GARCH (violations independent at the right rate; alpha 1% to 5%, n 100
    to 2500): the chi2 p rejected 4.9% to 17.5% (10.0% with 250 days at alpha 1%, the Basel case; 4,000 samples per cell),
    the simulated p 3.1% to 6.4% (1,000 to 2,000 samples per cell; the three highest cells measured again with 2,000 to
    8,000 samples gave 4.0% to 5.8%), counting "not testable" as no rejection; among the samples with a p, 4.7% to 5.9%
    in the nine cells measured where some samples are not testable (5.9% with n 100 at alpha 1%, where 40% are not;
    review r1 found 7.4% to 7.9% there before the null draws were restricted to the testable ones), also with a VaR that reacts strongly to its own violations (3.2% to 4.5%) and
    with a constant VaR, where it is exact (the VaR path does not depend on the violations; elsewhere it does, and the
    simulated law is an approximation). The price of the right level is power: against a 250-day historical VaR on GARCH-t
    data at alpha 1% it rejected 34% (n 500) and 62% (n 1000) where the chi2 p, at its inflated level, rejected 60% and
    80% (500 samples). Cost: 0.03 s with n 250, up to 0.28 s with n 2500 (claude/scripts/v21214 of the development
    repository, m3 and m4).
    When the hits the regression uses (after the first `lags` days) are constant (no violation, or one every day),
    DQ is a fixed number of n, not a test: p_dq and p_dq_chi2 are NaN and a notice says so."""
    from reporting import _finding
    if not 0 < alpha < 0.5:
        raise ValueError(f"alpha must be the violation probability, in (0, 0.5): 0.01 for a 99% VaR; got {alpha}")
    if isinstance(n_sim, bool) or not isinstance(n_sim, (int, np.integer)) or n_sim < 1:
        raise ValueError(f"n_sim must be an int, the number of draws, 1 or more; got {n_sim!r}")
    df = pd.concat([pd.Series(r).rename("r"), pd.Series(var).rename("v")], axis=1).dropna()
    if not np.all(np.isfinite(df.to_numpy(float))):       # review r2, S3-5: an infinite VaR was taken for a constant one
        raise ValueError("dq_test needs finite returns and VaR (NaN days are dropped; inf is refused)")
    hit01 = (df["r"] < -df["v"]).astype(float).to_numpy()
    v = df["v"].to_numpy()
    T = len(hit01)
    if T <= lags + 2:
        raise ValueError(f"dq_test needs more than lags + 2 = {lags + 2} common days of returns and VaR; got {T}")
    dq_, rank_ = _dq_design(hit01, v, alpha, lags)
    dq, k = float(dq_[0]), int(rank_[0])
    out = {"DQ": dq, "df": k, "p_dq": np.nan, "p_dq_chi2": np.nan, "n": T - lags, "lags": lags, "n_sim": int(n_sim),
           "seed": seed, "warnings": []}
    used = hit01[lags:]
    if used.min() == used.max():
        out["warnings"].append(_finding(
            "notice", f"{'no violation' if used.max() == 0 else 'a violation every day'} after the first {lags} days: "
            "the DQ statistic is then a fixed number, not a test (p_dq is NaN)",
            "do not report DQ for this model; quote the coverage test (kupiec_pof) and a longer sample"))
        return out
    out["p_dq_chi2"] = float(stats.chi2.sf(dq, k))
    rng = np.random.default_rng(seed)
    ge, done, drawn = 0, 0, 0
    step = max(1, int(2_000_000 // (T * (lags + 2))))       # about 16 MB of regressors per block
    while done < n_sim and drawn < 200 * n_sim:
        b = min(step, n_sim - done)
        sims = (rng.random((b, T)) < alpha).astype(float)
        drawn += b
        sims = sims[sims[:, lags:].min(axis=1) != sims[:, lags:].max(axis=1)]      # testable draws only
        if len(sims) == 0:
            continue
        ds, _ = _dq_design(sims, v, alpha, lags)
        ge += int(np.sum(ds >= dq - 1e-9 * max(1.0, abs(dq))))
        done += len(sims)
    out["n_sim"] = int(done)
    out["p_dq"] = float((1 + ge) / (done + 1)) if done else np.nan      # review r2, S3-2: no draw, no p (it was 1.0)
    if done < n_sim:
        out["warnings"].append(_finding(
            "notice", f"only {done} of the {drawn} null draws were testable (hits that vary after the first {lags} days), "
            f"fewer than the {n_sim} asked: " + (f"p_dq cannot be below {1 / (done + 1):.3g}" if done else "p_dq is NaN"),
            "with so few expected violations the DQ test says little; quote the coverage test and a longer sample"))
    return out


def basel_traffic_light(n_viol: int, n: int = 250, alpha: float = 0.01) -> str:
    """Basel traffic-light zone of a 99% VaR backtest from the binomial CDF of the violations: green below 95%,
    yellow below 99.99%, red otherwise; with n = 250 days that is 0-4 green, 5-9 yellow, 10 or more red (Basel
    Committee 1996).

    Returns "green", "yellow", "red", or "n/a" when alpha is not 0.01 (v2.12.8); alpha outside (0, 0.5), such as the
    confidence level 0.99, raises ValueError.

    The zones belong to the 99% VaR only: with another alpha the function returns "n/a", as backtest_var does,
    because the same binomial cut-offs at 97.5% would give yellow from 11 and red from 17 violations in 250 days,
    zones no regulator uses (FRTB's desk backtesting withdraws model approval above 12 exceptions at 99% or 30 at
    97.5% in the last 250 days; Basel MAR32, confirm the local rule). The Basel table is for 250 days; with another
    n the same binomial cut-offs are an extension (n = 500: yellow from 9, red from 15)."""
    if not 0 < alpha < 0.5:   # review r1, S3-5: 0.99 (the confidence level) returned "n/a" in silence
        conf = " (0.99 or 0.95 is the confidence level, not alpha)" if 0.5 <= alpha < 1 else ""
        raise ValueError(f"alpha must be the violation probability, in (0, 0.5): 0.01 for a 99% VaR{conf}; got {alpha}")
    if abs(alpha - 0.01) > 1e-9:
        return "n/a"
    c = stats.binom.cdf(n_viol, n, alpha)
    return "green" if c < 0.95 else ("yellow" if c < 0.9999 else "red")


def backtest_var(r: pd.Series, var_dict: dict[str, pd.Series], alpha: float = 0.01,
                 show: bool = True) -> pd.DataFrame:
    """Evaluate several VaR series on their common sample (fair comparison).

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Returns a DataFrame indexed by model, columns ["n", "violations", "expected", "rate", "p_uc", "p_ind", "p_cc", "p_dq",
    "P(viol | viol yesterday)", "avg_VaR", "traffic_light_last_250"]; p_uc, p_ind and p_cc are exact (v2.12.7);
    p_dq is dq_test's p simulated under H0 with seed 0 (v2.12.14; the chi2 p of earlier versions rejected a correct 99%
    VaR too often, see dq_test); it is NaN when the hits the DQ test uses (after its first DQ_LAGS = 4 days) are constant: no violation, one every
    day, or violations only in those first days (the DQ statistic is then a fixed number, not a test; review r3).
      attrs["warnings"]  dict {model: list of dicts with keys ["level", "message", "action"]} (v2.12.7; e.g. that
                         independence cannot be tested without violations)
    Example (t = the result): t.loc["garch", "p_cc"]; t.attrs["warnings"]["garch"]"""
    if not 0 < alpha < 0.5:       # review r2, S3-6: refused here, not only where the DQ happens to be testable
        raise ValueError(f"alpha must be the violation probability, in (0, 0.5): 0.01 for a 99% VaR; got {alpha}")
    common = pd.concat([r.rename("r"), *[v.rename(k) for k, v in var_dict.items()]], axis=1).dropna()
    short = len(common) <= DQ_LAGS + 2
    rows = {}
    for k in var_dict:
        c = christoffersen(common["r"], common[k], alpha)
        # v2.12.7 (review r2, S3-4; review r3, S3-3): when the hits the DQ regression uses (after its first DQ_LAGS days)
        # are constant, DQ is a fixed number of n (0.87 with 250 days at 1%), not a test; this covers no violation, one
        # every day, and violations only in the first DQ_LAGS days (or the only day without one there)
        hd = _hits(common["r"], common[k]).to_numpy()[DQ_LAGS:]
        c["dq_untestable"] = bool(short or len(hd) == 0 or hd.min() == hd.max())
        c["p_dq"] = (np.nan if c["dq_untestable"]
                     else dq_test(common["r"], common[k], alpha, lags=DQ_LAGS)["p_dq"])
        if c["dq_untestable"] and c["violations"] not in (0, c["n"]):
            from reporting import _finding
            c["warnings"] = list(c["warnings"]) + [_finding(
                "notice", (f"{len(common)} common days: the DQ test needs more than {DQ_LAGS + 2}, so p_dq is NaN" if short
                           else f"{'no violation' if hd.size and hd.max() == 0 else 'a violation every day'} after the "
                           f"first {DQ_LAGS} days: the DQ test uses only those days, so p_dq is NaN (not a test)"),
                "do not report DQ for this model; quote p_uc, p_ind and p_cc")]
        # review r1, S3-6: days inside a model's own sample without a VaR (var_garch gives NaN for the block of a refit
        # that did not converge) are dropped from every model, and the tests then treat the days around the gap as
        # consecutive
        vk = pd.concat([r.rename("r"), var_dict[k].rename("v")], axis=1)
        vk = vk[vk["r"].notna()]
        have = np.flatnonzero(vk["v"].notna().to_numpy())
        # review r2, S2-1: to the end of the returns, so a failed last block counts too (the days before the model's
        # first VaR are its window, not a gap)
        gap = int(vk["v"].iloc[have[0]:].isna().sum()) if len(have) else 0
        if gap:
            from reporting import _finding
            c["warnings"] = list(c["warnings"]) + [_finding(
                "notice", f"{gap} days after this model's first VaR have none (inside its sample or at its end) and are "
                "dropped from every model's sample; the independence and DQ tests treat the days around a gap inside "
                "the sample as consecutive",
                "say how many days have no VaR and why (var_garch's WARNING), next to the backtest")]
        last = _hits(common["r"].iloc[-250:], common[k].iloc[-250:]).sum()
        c["avg_VaR"] = common[k].mean()
        c["traffic_light_last_250"] = basel_traffic_light(int(last), min(250, len(common)), alpha) \
            if abs(alpha - 0.01) < 1e-9 else "n/a"
        rows[k] = c
    tab = pd.DataFrame({k_: {c_: v_ for c_, v_ in r_.items() if c_ not in ("warnings", "dq_untestable")}
                        for k_, r_ in rows.items()}).T[["n", "violations", "expected", "rate", "p_uc", "p_ind", "p_cc", "p_dq",
                                "P(viol | viol yesterday)", "avg_VaR", "traffic_light_last_250"]]
    if show:
        print(f"\nVaR backtest at {100 * (1 - alpha):.1f}% ({len(common)} common days; p_uc, p_ind and p_cc exact, "
              "v2.12.7; p_dq simulated under H0 (v2.12.14))")
        print(tab.to_string(float_format=lambda v: f"{v:.4f}"))
        for k in rows:
            msgs = []
            if rows[k]["p_uc"] < 0.05:
                msgs.append("too many" if rows[k]["rate"] > alpha else "too few (over-conservative)")
            untestable = rows[k]["violations"] in (0, rows[k]["n"])
            if untestable:
                # v2.12.7 (review r1, S2-3): with no violation p_ind is 1 by construction, not a passed test
                msgs.append("independence and DQ not testable (" + ("no violation" if rows[k]["violations"] == 0
                                                                     else "a violation every day") + ")")
            elif rows[k]["p_ind"] < 0.05:
                msgs.append("violations cluster in time")
            if not untestable and rows[k]["dq_untestable"]:
                msgs.append(f"DQ not testable ({len(common)} common days)" if short
                            else "DQ not testable (constant hits after its first " + str(DQ_LAGS) + " days)")
            elif not untestable and rows[k]["p_dq"] < 0.05:
                msgs.append("violations predictable (DQ)")
            print(f"  {k}: " + ("; ".join(msgs) if msgs else "passes coverage, independence and DQ at 5%"))
            for w_ in rows[k]["warnings"]:
                print(f"    {w_['level'].upper()}: {w_['message']}. Action: {w_['action']}")
        print("  Among models that pass, prefer the lower average VaR (less capital for the same coverage).")
    tab.attrs["warnings"] = {k_: list(r_["warnings"]) for k_, r_ in rows.items()}
    return _quiet.tell(tab, show, "risk.backtest_var", by_name=True)



# ---------------------------------------------------------------------------
# Extreme value theory: peaks over threshold (v2.2)
# ---------------------------------------------------------------------------
def _losses(r) -> np.ndarray:
    x = -np.asarray(pd.Series(r).dropna(), float)
    return x


def mean_excess(r: pd.Series, quantiles=None) -> pd.DataFrame:
    """Mean excess e(u) = E[L - u | L > u] of the losses L = -r over a grid of thresholds.

    For a GPD tail, e(u) is linear in u with slope xi / (1 - xi): choose the lowest threshold
    above which the plot is roughly linear (upward slope = heavy tail, xi > 0). Too low a
    threshold biases xi (the body of the distribution is not GPD); too high leaves few
    exceedances and a noisy estimate."""
    L = _losses(r)
    qs = np.asarray(quantiles if quantiles is not None else np.arange(0.80, 0.991, 0.01))
    rows = []
    for q in qs:
        u = np.quantile(L, q)
        ex = L[L > u] - u
        m = ex.mean() if len(ex) else np.nan
        se = ex.std(ddof=1) / np.sqrt(len(ex)) if len(ex) > 1 else np.nan
        rows.append({"quantile": q, "threshold": u, "n_exceed": len(ex), "mean_excess": m,
                     "ci_low": m - 1.96 * se, "ci_high": m + 1.96 * se})
    return pd.DataFrame(rows)


def _gpd_mle(y: np.ndarray) -> tuple[float, float]:
    """GPD MLE (location 0) for exceedances y > 0; start from probability-weighted moments."""
    m, v = y.mean(), y.var()
    xi0 = 0.5 * (1 - m ** 2 / v) if v > 0 else 0.1
    xi0 = float(np.clip(xi0, -0.4, 0.9))
    b0 = max(m * (1 - xi0), 1e-8)
    try:
        xi, _, b = stats.genpareto.fit(y, xi0, floc=0, scale=b0)
    except Exception:  # pragma: no cover - scipy fallback
        xi, b = xi0, b0
    return float(xi), float(b)


def _gpd_tail(u, xi, b, zeta, alpha):
    """VaR and ES at tail probability alpha from a GPD fitted above u (zeta = P(L > u))."""
    if abs(xi) < 1e-8:
        var = u + b * np.log(zeta / alpha)
    else:
        var = u + b / xi * ((alpha / zeta) ** (-xi) - 1)
    es = (var + b - xi * u) / (1 - xi) if xi < 1 else np.inf
    return var, es


def gpd_fit(r: pd.Series, q: float = 0.95, alpha: float = 0.01, threshold: float | None = None,
            stability_q=(0.90, 0.925, 0.95, 0.965, 0.975), show: bool = True) -> dict:
    """Peaks-over-threshold estimation of the loss tail (Balkema-de Haan-Pickands theorem).

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Losses L = -r above u (the q-quantile, or `threshold`) follow approximately a generalized
    Pareto distribution with shape xi (tail index; xi = 1/nu for a Student-t) and scale beta.
    Tail estimators (McNeil, Frey & Embrechts 2015, ch. 5), with zeta = N_u / n:
        VaR_alpha = u + beta/xi [ (alpha/zeta)^(-xi) - 1 ],   ES_alpha = (VaR + beta - xi u) / (1 - xi).
    SEs: Smith (1987) asymptotic covariance n_u Cov(xi, beta) = (1+xi)[[1+xi, -beta], [-beta, 2 beta^2]]
    (valid for xi > -1/2), propagated to VaR/ES by the delta method; zeta is treated as known.
    The delta-method CI for a far-tail VaR is symmetric while the true uncertainty is skewed
    upward: for alpha well below 1/n_u prefer a profile-likelihood or bootstrap interval.

    Returns the output contract for xi plus 'VaR', 'ES' (positive loss numbers), their CIs,
    'beta', 'threshold', 'n_exceed' and a threshold-stability table: xi and VaR should be
    stable across nearby thresholds; if they drift, the threshold is too low."""
    L = _losses(r)
    n = len(L)
    u = float(np.quantile(L, q)) if threshold is None else float(threshold)
    y = L[L > u] - u
    nu_ = len(y)
    warn = []
    if nu_ < 50:
        warn.append(f"only {nu_} exceedances: GPD estimates are imprecise (aim for 50-100 or more)")
    xi, b = _gpd_mle(y)
    zeta = nu_ / n
    if alpha >= zeta:
        warn.append(f"alpha={alpha} is not in the tail beyond the threshold (zeta={zeta:.3f}); lower alpha or raise q")
    V = (1 + xi) * np.array([[1 + xi, -b], [-b, 2 * b * b]]) / nu_
    var, es = _gpd_tail(u, xi, b, zeta, alpha)
    se_var = se_es = np.nan
    if xi > -0.5 and xi < 1:
        h = 1e-6
        def g(t):
            return np.array(_gpd_tail(u, t[0], t[1], zeta, alpha))
        J = np.column_stack([(g([xi + h, b]) - g([xi - h, b])) / (2 * h),
                             (g([xi, b + h]) - g([xi, b - h])) / (2 * h)])
        C = J @ V @ J.T
        se_var, se_es = float(np.sqrt(C[0, 0])), float(np.sqrt(C[1, 1]))
    else:
        warn.append("xi outside (-0.5, 1): asymptotic SEs not valid (ES is infinite if xi >= 1)")
    se_xi = float(np.sqrt(V[0, 0]))
    z = stats.norm.ppf(0.975)
    stab = []
    for qq in stability_q:
        uu = float(np.quantile(L, qq))
        yy = L[L > uu] - uu
        if len(yy) < 15:
            continue
        x2, b2 = _gpd_mle(yy)
        v2, e2 = _gpd_tail(uu, x2, b2, len(yy) / n, alpha) if alpha < len(yy) / n else (np.nan, np.nan)
        stab.append({"quantile": qq, "threshold": uu, "n_exceed": len(yy), "xi": x2,
                     "se_xi": np.sqrt((1 + x2) ** 2 / len(yy)) if x2 > -0.5 else np.nan,
                     "VaR": v2, "ES": e2})
    stab = pd.DataFrame(stab)
    emp_var = float(np.quantile(L, 1 - alpha))
    out = {"estimand": "GPD shape xi (loss tail index)", "estimate": xi, "se": se_xi,
           "ci_low": xi - z * se_xi, "ci_high": xi + z * se_xi,
           "p": float(2 * stats.norm.sf(abs(xi / se_xi))), "n": n,
           "method": f"POT-GPD MLE, threshold = {q:.3f} quantile" if threshold is None else "POT-GPD MLE",
           "beta": b, "threshold": u, "n_exceed": nu_, "zeta": zeta, "alpha": alpha,
           "VaR": var, "VaR_se": se_var, "VaR_ci": (var - z * se_var, var + z * se_var),
           "ES": es, "ES_se": se_es, "ES_ci": (es - z * se_es, es + z * se_es),
           "VaR_empirical": emp_var, "stability": stab, "warnings": warn}
    if show:
        print(f"\nPOT-GPD on {n} losses: u = {u:.4f} ({nu_} exceedances, zeta = {zeta:.3f})")
        print(f"  xi = {xi:.3f} (SE {se_xi:.3f})  beta = {b:.4f}   "
              + ("heavy tail (xi > 0)" if xi - z * se_xi > 0 else "tail index not distinguishable from 0 (exponential tail)"))
        print(f"  VaR {100 * (1 - alpha):.2f}% = {var:.4f} [{var - z * se_var:.4f}, {var + z * se_var:.4f}]   "
              f"empirical = {emp_var:.4f}")
        print(f"  ES  {100 * (1 - alpha):.2f}% = {es:.4f} [{es - z * se_es:.4f}, {es + z * se_es:.4f}]")
        if len(stab):
            print("  Threshold stability:")
            print(stab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        for w in warn:
            print("  WARNING:", w)
    return _quiet.tell(out, show, "risk.gpd_fit")


def var_evt(r: pd.Series, alpha: float = 0.01, window: int = 1000, q: float = 0.90,
            filter: str = "ewma", lam: float = 0.94, refit_every: int = 20) -> pd.DataFrame:
    """Rolling EVT VaR and ES, using returns up to t-1 only.

    filter='none' : unconditional POT on the raw losses of the window (slow to react to
                    volatility clusters: violations tend to cluster).
    filter='ewma' : McNeil & Frey (2000) conditional EVT. Standardize by the EWMA volatility,
                    fit the GPD to the standardized losses, and scale back:
                    VaR_t = sigma_t VaR_z, ES_t = sigma_t ES_z. Captures both volatility
                    clustering and fat tails; usually the best-backtesting simple model.
    The GPD is refitted every `refit_every` days (the tail shape changes slowly)."""
    r = pd.Series(r).dropna()
    if filter == "ewma":
        sig = ewma_volatility(r, lam)
        z = r / sig
    elif filter == "none":
        sig = pd.Series(1.0, index=r.index)
        z = r
    else:
        raise ValueError("filter must be 'ewma' or 'none'")
    zv = z.to_numpy()
    out = pd.DataFrame(index=r.index, columns=["VaR", "ES", "xi"], dtype=float)
    cur = None
    for t in range(window, len(r)):
        if cur is None or (t - window) % refit_every == 0:
            w = zv[t - window:t]
            w = w[np.isfinite(w)]
            L = -w
            u = np.quantile(L, q)
            y = L[L > u] - u
            xi, b = _gpd_mle(y)
            xi = min(xi, 0.95)
            vz, ez = _gpd_tail(u, xi, b, len(y) / len(L), alpha)
            cur = (vz, ez, xi)
        out.iloc[t] = [cur[0] * sig.iloc[t], cur[1] * sig.iloc[t], cur[2]]
    return out


# ---------------------------------------------------------------------------
# Expected Shortfall backtests (v2.2)
# ---------------------------------------------------------------------------
def _t_nu_from_ratio(ratio: float, alpha: float) -> float:
    """Degrees of freedom of a Student-t whose ES/VaR ratio at alpha equals `ratio`
    (inf = normal). Used to simulate the null distribution of Z2."""
    rn = _es_factor("normal", alpha) / _q("normal", alpha)
    if not np.isfinite(ratio) or ratio <= rn * 1.001:
        return np.inf
    f = lambda nu: _es_factor("t", alpha, nu) / _q("t", alpha, nu) - ratio
    lo, hi = 2.05, 500.0
    if f(lo) < 0:
        return lo
    if f(hi) > 0:
        return np.inf
    from scipy.optimize import brentq
    return float(brentq(f, lo, hi))


def es_backtest(r: pd.Series, var: pd.Series, es: pd.Series, alpha: float = 0.025,
                sigma: pd.Series | None = None, n_sim: int = 5000, n_boot: int = 5000,
                seed: int = 0, show: bool = True) -> dict:
    """Backtests of Expected Shortfall forecasts (positive loss numbers, same dates as r).

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    1. McNeil-Frey (2000) exceedance residuals: on violation days, e_t = (L_t - ES_t) / sigma_t
       (sigma_t optional; without it, unscaled). H0: E[e] = 0; one-sided (losses beyond VaR
       larger than the ES forecast). p-value by a bootstrap-t (studentized): exceedance
       residuals are right-skewed, which makes the plain t-test conservative (about 2% size
       at a nominal 5% in the skill's simulations); the bootstrap-t corrects that.
    2. Acerbi-Szekely (2014) Z2 = sum_t r_t I_t / (T alpha ES_t) + 1, with I_t = 1{r_t < -VaR_t}.
       E[Z2] = 0 under a correct ES; Z2 < 0 means ES is underestimated. It tests VaR frequency
       and tail magnitude jointly. p-value by simulation under H0 assuming each day's
       forecast is a scaled Student-t whose nu matches the median ES/VaR ratio (normal when
       the ratio is the normal one). At alpha = 2.5% with T = 250, Acerbi-Szekely report
       nearly distribution-free cut-offs of -0.70 (95%) and -1.8 (99.99%); those zones are
       also reported then (only for 200-300 days: with longer samples they are too lax).
    Report it together with backtest_var (coverage and independence of the VaR)."""
    df = pd.concat([pd.Series(r).rename("r"), pd.Series(var).rename("v"), pd.Series(es).rename("e")]
                   + ([pd.Series(sigma).rename("s")] if sigma is not None else []), axis=1).dropna()
    T = len(df)
    I = (df["r"] < -df["v"]).to_numpy()
    n_v = int(I.sum())
    warn = []
    # McNeil-Frey
    scale = df["s"].to_numpy() if sigma is not None else np.ones(T)
    resid = ((-df["r"].to_numpy() - df["e"].to_numpy()) / scale)[I]
    mf = {"n_violations": n_v, "mean_resid": np.nan, "t": np.nan, "p_t": np.nan, "p_boot": np.nan}
    if n_v >= 3:
        m = resid.mean()
        sd = resid.std(ddof=1)
        tt = m / (sd / np.sqrt(n_v)) if sd > 0 else np.nan
        rng = np.random.default_rng(seed)
        B = resid[rng.integers(0, n_v, (n_boot, n_v))]
        bsd = B.std(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tb = (B.mean(axis=1) - m) / (bsd / np.sqrt(n_v))   # bootstrap-t: corrects the skewness
        tb = tb[np.isfinite(tb)]
        mf.update(mean_resid=float(m), t=float(tt), p_t=float(stats.t.sf(tt, n_v - 1)),
                  p_boot=float((1 + np.sum(tb >= tt)) / (len(tb) + 1)))
    else:
        warn.append(f"{n_v} violations: too few for the McNeil-Frey test")
    # Acerbi-Szekely Z2
    rr, vv, ee = df["r"].to_numpy(), df["v"].to_numpy(), df["e"].to_numpy()
    z2 = float(np.sum(rr * I / (T * alpha * ee)) + 1)
    ratio = float(np.median(ee / vv))
    nu = _t_nu_from_ratio(ratio, alpha)
    rng = np.random.default_rng(seed + 1)
    if np.isinf(nu):
        qz = _q("normal", alpha)
        Z = rng.standard_normal((n_sim, T))
    else:
        qz = _q("t", alpha, nu)
        Z = rng.standard_t(nu, (n_sim, T)) * np.sqrt((nu - 2) / nu)
    s_t = vv / (-qz)                                   # day-t scale implied by the VaR
    X = Z * s_t
    Isim = X < -vv
    z2_sim = np.sum(X * Isim / (T * alpha * ee), axis=1) + 1
    p_z2 = float((1 + np.sum(z2_sim <= z2)) / (n_sim + 1))
    zone = "n/a"
    if abs(alpha - 0.025) < 1e-9 and 200 <= T <= 300:      # cut-offs calibrated for one year
        zone = "green" if z2 > -0.70 else ("yellow" if z2 > -1.8 else "red")
    out = {"n": T, "alpha": alpha, "violations": n_v, "expected": alpha * T,
           "mcneil_frey": mf, "Z2": z2, "p_Z2": p_z2, "null_nu": nu, "Z2_zone_AS": zone,
           "warnings": warn}
    if show:
        print(f"\nES backtest at {100 * (1 - alpha):.1f}% ({T} days, {n_v} violations, {alpha * T:.1f} expected)")
        if n_v >= 3:
            print(f"  McNeil-Frey: mean exceedance residual = {mf['mean_resid']:.4f}, "
                  f"p (t) = {mf['p_t']:.4f}, p (bootstrap) = {mf['p_boot']:.4f}")
        print(f"  Acerbi-Szekely Z2 = {z2:.3f}, simulated p = {p_z2:.4f} "
              f"(null: {'normal' if np.isinf(nu) else f'Student-t, nu = {nu:.1f}'})"
              + (f", zone: {zone}" if zone != "n/a" else ""))
        verdict = []
        if p_z2 < 0.05:
            verdict.append("ES underestimated (Z2 rejects)")
        if n_v >= 3 and mf["p_boot"] < 0.05:
            verdict.append("losses beyond VaR exceed the ES forecast")
        print("  " + ("; ".join(verdict) if verdict else "no evidence that ES is underestimated at 5%"))
        for w in warn:
            print("  WARNING:", w)
    return _quiet.tell(out, show, "risk.es_backtest")


def fz_loss(r: pd.Series, var: pd.Series, es: pd.Series, alpha: float = 0.025) -> pd.Series:
    """FZ0 loss of Patton, Ziegel & Chen (2019), the strictly consistent scoring function
    (Fissler & Ziegel 2016) for the pair (VaR, ES); VaR and ES as positive loss numbers.
    With v = -VaR and e = -ES (both negative):  L = -1/(alpha e) 1{r <= v}(v - r) + v/e + log(-e) - 1.
    Lower is better. ES alone is not elicitable, so ES models are ranked with this joint loss."""
    df = pd.concat([pd.Series(r).rename("r"), pd.Series(var).rename("v"), pd.Series(es).rename("e")],
                   axis=1).dropna()
    v, e, y = -df["v"], -df["e"], df["r"]
    hit = (y <= v).astype(float)
    return (-hit * (v - y) / (alpha * e) + v / e + np.log(-e) - 1).rename("FZ0")


def compare_es_models(r: pd.Series, models: dict, alpha: float = 0.025, show: bool = True) -> pd.DataFrame:
    """Rank (VaR, ES) forecasts by mean FZ0 loss on their common sample; models maps a name to
    a DataFrame with columns 'VaR' and 'ES' (or a (var, es) tuple). Each model is compared with
    the best by a Diebold-Mariano test on the loss differences (Newey-West variance)."""
    parts = {}
    for k, m in models.items():
        v, e = (m["VaR"], m["ES"]) if isinstance(m, pd.DataFrame) else m
        parts[k] = fz_loss(r, v, e, alpha)
    L = pd.DataFrame(parts).dropna()
    mean = L.mean().sort_values()
    best = mean.index[0]
    rows = []
    for k in mean.index:
        d = (L[k] - L[best]).to_numpy()
        if k == best:
            rows.append({"model": k, "mean_FZ0": mean[k], "diff_vs_best": 0.0, "DM_t": np.nan, "p": np.nan})
            continue
        T = len(d)
        lag = int(np.floor(4 * (T / 100) ** (2 / 9)))
        dc = d - d.mean()
        lrv = dc @ dc / T
        for j in range(1, lag + 1):
            lrv += 2 * (1 - j / (lag + 1)) * (dc[j:] @ dc[:-j]) / T
        t = d.mean() / np.sqrt(lrv / T) if lrv > 0 else np.nan
        rows.append({"model": k, "mean_FZ0": mean[k], "diff_vs_best": d.mean(), "DM_t": t,
                     "p": float(2 * stats.norm.sf(abs(t)))})
    tab = pd.DataFrame(rows).set_index("model")
    if show:
        print(f"\n(VaR, ES) comparison by FZ0 loss, alpha = {alpha} ({len(L)} common days); lower is better")
        print(tab.to_string(float_format=lambda v: f"{v:.4f}"))
        print(f"  Best: {best}. A model with p < 0.05 is significantly worse than the best.")
    return tab
