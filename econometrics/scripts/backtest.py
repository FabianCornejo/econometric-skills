"""
Backtesting utilities for signals built from econometric models.

The single most common bug in model-based trading research is timing: a signal
computed with information up to the close of day t can only earn the return of
day t+1. Everything here enforces that convention:

    position_t = f(information up to t)          (decided at the close of t)
    strategy_return_{t+1} = position_t * r_{t+1} - cost * |position_t - position_{t-1}|

Functions
---------
simple_returns / log_returns     price -> returns
run_backtest(position, returns)   strategy returns with one-bar lag and costs
performance(strategy_returns)     CAGR, vol, Sharpe (t and SE under serial dependence), Sortino, max drawdown, Calmar, hit rate, turnover
walk_forward_splits(n, ...)       expanding or rolling train/test index windows (horizon= purges look-ahead labels)
purged_kfold_splits(n, ...)       K-fold CV with purging and embargo for labels that look ahead
label_overlap(horizon, n)         how much overlapping labels shrink the information and the naive SE
tsmom_position(prices, ...)       time-series momentum (sign of past return, optional vol targeting)
forecast_position(forecast, ...)  turn a one-step-ahead forecast into a long/short/flat position
buy_and_hold(returns)             benchmark
bootstrap_sharpe_ci(returns)      Sharpe interval: stationary bootstrap (block from the data) and delta method under dependence
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import _quiet

PERIODS = {"D": 252, "W": 52, "M": 12, "Q": 4}


def simple_returns(prices: pd.Series | pd.DataFrame):
    return prices.pct_change().iloc[1:]


def log_returns(prices: pd.Series | pd.DataFrame):
    return np.log(prices).diff().iloc[1:]


def run_backtest(position: pd.Series, returns: pd.Series, cost_bps: float = 0.0,
                 lag: int = 1) -> pd.DataFrame:
    """Apply positions decided at t to the return of t+lag.

    position : target exposure (e.g. -1, 0, 1, or fractional) indexed like returns,
               where position[t] uses information up to and including t.
    returns  : simple returns of the traded asset, same index.
    cost_bps : one-way transaction cost in basis points per unit of turnover.
    """
    position = position.reindex(returns.index).astype(float)
    held = position.shift(lag).fillna(0.0)            # exposure actually held during t
    turnover = held.diff().abs().fillna(held.abs())
    cost = turnover * cost_bps / 1e4
    strat = held * returns - cost
    return pd.DataFrame({"position_held": held, "asset_return": returns,
                         "turnover": turnover, "cost": cost, "strategy_return": strat})


def _drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


SHORT_N = 100   # v2.12.6: below this many returns the correction for serial dependence is imprecise
VAR_REL = 1e-12  # v2.12.6 (review r1, S2-1): returns whose SD is below this times max|r| do not vary


def _varies(r: np.ndarray) -> bool:
    """True when the returns vary beyond rounding: SD (ddof 1) above VAR_REL times the largest |r|. A constant
    0.001 has an SD of about 2e-19 in floating point, which a test "SD > 0" lets through (review r1 of v2.12.6)."""
    r = np.asarray(r, float)
    if len(r) < 2 or not np.all(np.isfinite(r)):
        return False
    m = float(np.max(np.abs(r)))
    if not m > 0:
        return False
    sd = (r / m).std(ddof=1)             # review r2, S3-3: on r / max|r|, so no underflow or overflow at extreme scales
    return bool(np.isfinite(sd) and sd > VAR_REL)


def _pow2_scale(r) -> float:
    """v2.12.7 (review r3 of v2.12.6, S3-2): the power of two nearest above max|r| (1.0 when r is all zeros). Dividing by
    a power of two is exact in floating point, so Sharpe ratios, t and SE computed on r / scale are the same numbers,
    bit for bit, as on r, without the underflow below about 1e-160 and the overflow above about 1e154."""
    m = float(np.max(np.abs(np.asarray(r, float)))) if np.size(r) else 0.0
    if not (m > 0 and np.isfinite(m)):
        return 1.0
    e = int(np.frexp(m)[1])
    return float(np.ldexp(1.0, min(e, 1023)))    # review r1, S3-4: 2^1024 is inf; 2^1023 still keeps r / scale <= 2


def _finite_returns(x, name: str = "strategy_returns") -> np.ndarray:
    """The returns without NaN; refuses +-inf (review r2 of v2.12.6, F3): an infinite return is a data error (a price of
    0 in a ratio, a division by zero upstream), and before v2.12.6 it gave NaN in silence or a false "do not vary"."""
    a = np.asarray(x, float)
    bad = np.flatnonzero(np.isinf(a))
    if len(bad):
        idx = [v.item() if isinstance(v, np.generic) else v for v in
               (list(x.index[bad][:5]) if isinstance(x, pd.Series) else list(bad[:5]))]   # review r3, S3-6: no np.int64(...)
        raise ValueError(f"{len(bad)} infinite value(s) in {name} (first at {idx}): an infinite return is a data "
                         "error, e.g. a price of 0 in a ratio; fix or drop those rows and call again")
    return a[~np.isnan(a)]


def _periods(freq) -> float:
    """Periods per year from freq: one of PERIODS' keys or a positive number."""
    k = PERIODS.get(freq) if isinstance(freq, str) else freq
    if k is None or isinstance(k, (bool, np.bool_)) or not np.isscalar(k) or not np.isfinite(k) or not k > 0:
        raise ValueError(f"freq must be one of {sorted(PERIODS)} or a positive number of periods per year")
    return k


def _sharpe_inference(r: np.ndarray, rf_per: float = 0.0) -> dict:
    """t of the mean excess return and SE of the Sharpe ratio (per period) under serial dependence (v2.12.6).

    Both are the i.i.d. variance inflated by max(1, LRV / gamma0), LRV being the long-run variance by Andrews and
    Monahan (1992) prewhitening (estimation._lrv_prewhitened) and gamma0 the plain variance of the same series:
    - t: of the mean excess return, i.i.d. variance s^2 / n (s with ddof 1), compared with t(n - 1); this is Lo's
      (2002) test of a Sharpe ratio of 0 with the autocorrelation of the returns taken into account;
    - SE: delta method with the influence function psi_t = [(r_t - m) - (SR / 2)((r_t - m)^2 / sd - sd)] / sd of the
      Sharpe ratio SR = (m - rf) / sd (sd with ddof 0), i.i.d. variance mean(psi^2) / n (Mertens 2002, any
      distribution), so SE^2 = max(gamma0(psi), LRV(psi)) / n.
    The floor at 1 keeps the exact i.i.d. answer when the data show no positive autocorrelation: the plain HAC
    variance over-rejects in short samples without dependence (11% at 5% with n = 20, measured in v2.12.6), and with
    negative autocorrelation the floor makes the test conservative.
    Returns {"t", "se", "ratio" (of the returns), "ratio_psi", "rho" (prewhitening AR(1), capped), "rho_capped",
    "bandwidth", "lag1" (lag-1 autocorrelation, not capped), "varies", "lrv_failed", "se_failed"}; t and se are NaN
    with fewer than 10 returns, returns that do not vary (varies False) or a long-run variance of the returns that
    cannot be estimated (lrv_failed True: a trend or a deterministic pattern, for which Andrews' rule has no
    stationary AR(1)); se alone is NaN when that of the influence function psi cannot be (se_failed True, v2.12.7).
    Computed on r / 2^k (v2.12.7, exact): the same numbers at any scale."""
    from estimation import _lrv_prewhitened
    r = np.asarray(r, float)
    n = len(r)
    out = {"t": np.nan, "se": np.nan, "ratio": np.nan, "ratio_psi": np.nan, "rho": np.nan, "rho_capped": False,
           "bandwidth": np.nan, "lag1": np.nan, "varies": _varies(r), "lrv_failed": False, "se_failed": False}
    if n < 10 or not out["varies"]:
        return out
    # v2.12.7 (review r3 of v2.12.6, S3-2): t, SE and the ratios do not depend on the units of r, so they are computed
    # on r / 2^k (exact; _pow2_scale); on r itself c @ c underflowed below about 1e-160 (ZeroDivisionError) and the SD overflowed above 1e154
    sc = _pow2_scale(r)
    r, rf_per = r / sc, rf_per / sc
    c = r - r.mean()
    d0 = float(c[:-1] @ c[:-1])
    out["lag1"] = float(c[1:] @ c[:-1]) / d0 if d0 > 0 else np.nan
    lrv, info = _lrv_prewhitened(r)
    if not np.isfinite(lrv):
        out["lrv_failed"] = True
        return out
    sd0 = r.std(ddof=0)
    ratio = lrv / float(c @ c / n)
    m = r.mean() - rf_per
    s2 = r.var(ddof=1)
    sr = m / sd0
    psi = (c - sr / 2 * (c ** 2 / sd0 - sd0)) / sd0
    g0 = float(np.mean((psi - psi.mean()) ** 2))
    lrv_psi, _ = _lrv_prewhitened(psi)
    out.update(t=m / np.sqrt(s2 * max(1.0, ratio) / n), ratio=ratio, rho=info["rho"], rho_capped=info["rho_capped"],
               bandwidth=info["bandwidth"])
    if np.isfinite(lrv_psi) and g0 > 0:
        out.update(se=np.sqrt(max(g0, lrv_psi) / n), ratio_psi=lrv_psi / g0)
    else:
        # v2.12.7 (review r3 of v2.12.6, S2-1): the t is defined here (it uses only the returns' long-run variance);
        # what fails is the SE, so this is said apart, and it no longer hides the other notices
        out["se_failed"] = True
    return out


def _dependence_findings(inf: dict, n: int, kind: str) -> list:
    """Findings shared by performance (kind "test") and bootstrap_sharpe_ci (kind "interval"), v2.12.6."""
    from estimation import LEVELS_LAG1
    from reporting import _finding
    what = "t of the Sharpe ratio" if kind == "test" else "interval"
    out = []
    if n < 10:
        out.append(_finding("notice", f"only {n} returns: the {what} needs at least 10 to estimate the serial "
                            "dependence, so it is NaN", "use a longer sample"))
        return out
    if not inf["varies"]:
        out.append(_finding("warning", "the returns do not vary (a constant series up to rounding): the Sharpe ratio, "
                            f"its t and its SE are not defined", "check the series; a constant return has no risk to "
                            "measure"))
        return out
    neg = np.isfinite(inf["lag1"]) and inf["lag1"] < -1.96 / np.sqrt(n)
    if inf["lag1"] > LEVELS_LAG1:
        out.append(_finding(
            "warning", f"the returns have a lag-1 autocorrelation of {inf['lag1']:.2f}, above {LEVELS_LAG1}: they "
            f"behave like a level or a cumulated series, not like returns, and the {what} under serial dependence is "
            "not reliable", "check that the series is of returns (not prices or cumulated P&L) and not overlapping"))
    elif inf["lrv_failed"]:
        out.append(_finding(
            "notice", f"the long-run variance of the returns could not be estimated (a trend or a deterministic "
            f"pattern), so the {what} under serial dependence is NaN", "look at the series; detrend it or use "
            "non-overlapping returns"))
    elif inf.get("se_failed"):
        nan_part = ("the SE of the Sharpe ratio (Sharpe_SE_HAC) is NaN; the t uses only the returns' long-run variance "
                    "and is reported" if kind == "test" else "the delta-method interval is NaN; quote the bootstrap one")
        out.append(_finding(
            "notice", "the long-run variance of the Sharpe ratio's influence function could not be estimated (a "
            f"deterministic pattern in the squared deviations, e.g. returns constant but for one value): {nan_part}",
            "look at the series; a return series this degenerate carries little information about risk"))
    if neg and not inf["lrv_failed"] and not inf["lag1"] > LEVELS_LAG1:
        out.append(_finding(
            "notice", f"the returns have a negative lag-1 autocorrelation ({inf['lag1']:.2f}; mean reversion, or "
            f"returns built from overlapping or smoothed prices): when the dependence is that mean reversion at lag "
            f"1 (MA(1) returns of -0.5, n 250: 0.0% rejections at 5%, intervals covering about 99% to 100%, in "
            f"simulations, v2.12.6) the {what} under serial dependence is conservative, the i.i.d. variance being "
            "kept as a floor; with dependence at longer lags it is not (AR(2) returns with coefficients -0.2 and "
            "0.7: 7% to 11% rejections at 5%, intervals covering 89% to 93%, review r3 of v2.12.6); this notice "
            "also comes by chance in about 3% of i.i.d. samples", "check how the returns were built and their "
            "autocorrelations beyond lag 1; read a t that does not reject, or a wide interval, as weak evidence"))
    if not inf["lag1"] > LEVELS_LAG1 and not inf["lrv_failed"] and n < SHORT_N:
        if kind == "test":
            out.append(_finding(
                "notice", f"{n} returns, fewer than {SHORT_N}: the correction for serial dependence is imprecise, so "
                "if the returns are autocorrelated the t can still err on the optimistic side (rejections of 8% to "
                "24% at 5% with AR(1) returns of 0.5 to 0.8 and 20 to 50 returns, in simulations, v2.12.6; with "
                "i.i.d. returns it holds its level)", "treat a significant result as weak evidence; use a longer "
                "sample"))
        else:
            out.append(_finding(
                "notice", f"{n} returns, fewer than {SHORT_N}: both intervals are imprecise; in simulations with 30 "
                "to 50 returns (v2.12.6) the delta-method interval covered about 88% to 95% at 95% with i.i.d. to "
                "AR(1) 0.5 returns and 78% to 84% with 0.8, the bootstrap 78% to 93% and 59% to 69%",
                "quote the delta-method interval and say it may be too narrow; use a longer sample"))
    return out


def performance(strategy_returns: pd.Series, freq: str = "D", rf: float = 0.0,
                turnover: pd.Series | None = None) -> pd.Series:
    """Standard performance table. rf is the annual risk-free rate (decimal).

    Returns a pd.Series with this index (v2.12.6: index exact; empty without returns):
      ["observations", "total_return", "CAGR", "ann_volatility", "Sharpe", "Sharpe_t_HAC", "Sharpe_SE_HAC",
       "Sortino", "max_drawdown", "Calmar", "hit_rate_active_days", "exposure_share", "skewness",
       "excess_kurtosis"], plus "ann_turnover" only with turnover=
      attrs["used"]      dict, keys ["n", "periods_per_year", "lag1", "prewhite_rho", "variance_ratio",
                         "bandwidth", "skill_version"] (lag1: lag-1 autocorrelation; prewhite_rho: its value
                         capped at 0.97, used to prewhiten)
      attrs["warnings"]  list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r["Sharpe"]; r["Sharpe_t_HAC"]; r.attrs["warnings"]

    Sharpe is (mean - rf/k) / sd * sqrt(k), k periods per year. Sharpe_t_HAC (v2.12.6, replaces Sharpe_t_stat,
    which was Sharpe * sqrt(years), the i.i.d. t) tests a Sharpe ratio of 0 against t(n - 1) critical values
    (about 2 from n = 60), with the variance of the mean inflated by the serial dependence of the returns (Lo 2002;
    Andrews-Monahan prewhitened long-run variance, floored at the i.i.d. one): with AR(1) returns of 0.2 the i.i.d.
    t rejected 10% to 13% at 5%, this one 4% to 7% (n 20 to 2500, v2.12.6). Sharpe_SE_HAC is the standard error of the
    annualized Sharpe (delta method, any return distribution). Both are NaN with fewer than 10 returns, with returns
    that do not vary (Sharpe NaN too; a WARNING) and when the long-run variance of the returns cannot be estimated (a
    NOTICE); Sharpe_SE_HAC alone is NaN, with its own NOTICE, when that of the Sharpe ratio's influence function cannot
    be (v2.12.7); infinite returns are refused (a data error); Sharpe, its t and SE and the volatility do not depend on
    the units of the returns (the drawdown-based numbers, Sortino, skewness and kurtosis are not protected at extreme
    scales). Without finite fourth
    moments (GARCH with heavy tails) the SE is unreliable and intervals undercover (91% to 94% at 95% with an
    annual Sharpe of 1.5, v2.12.6). With negative autocorrelation (mean-reverting returns) or overlapping returns
    the test is conservative and loses power when that dependence is at lag 1: with MA(1) returns of -0.5 it rejected
    0.0% at 5% and with sums of 5 overlapping periods about 0.6% to 1.3% (n 1000 and 250), the interval covering 98.6%
    to 100%; with dependence at longer lags it is not (AR(2) returns -0.2, 0.7: 7% to 11% at 5%, review r3 of
    v2.12.6); a NOTICE says when the lag-1 autocorrelation is below -1.96/sqrt(n) (in simulations: 92% to 100% of MA(1) -0.5 samples, n 60 to
    1000; about 3% of i.i.d. ones, by chance); for overlapping returns see label_overlap. These numbers are about one strategy: a Sharpe chosen as the best of several
    variants needs a deflated Sharpe ratio (references/forecasting-backtesting.md, section 9)."""
    from reporting import SKILL_VERSION
    _finite_returns(strategy_returns)                      # refuses +-inf (review r2, F3)
    r = strategy_returns.dropna()
    k = _periods(freq)
    n = len(r)
    if n == 0:
        return pd.Series(dtype=float)
    equity = (1 + r).cumprod()
    years = n / k
    cagr = equity.iloc[-1] ** (1 / years) - 1 if equity.iloc[-1] > 0 else np.nan
    excess = r - rf / k
    sc = _pow2_scale(r)              # v2.12.7 (review r3, S3-2): the SD on r / 2^k, no overflow beyond 1e154
    vol = (r / sc).std(ddof=1) * sc * np.sqrt(k)
    sharpe = (excess / sc).mean() / (r / sc).std(ddof=1) * np.sqrt(k) if _varies(r.to_numpy(float)) else np.nan
    inf = _sharpe_inference(r.to_numpy(float), rf / k)
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean()) * np.sqrt(k)
    sortino = excess.mean() * k / downside if downside > 0 else np.nan
    dd = _drawdown(equity)
    mdd = dd.min()
    active = r[r != 0]
    out = {
        "observations": n,
        "total_return": equity.iloc[-1] - 1,
        "CAGR": cagr,
        "ann_volatility": vol,
        "Sharpe": sharpe,
        "Sharpe_t_HAC": inf["t"] if pd.notna(sharpe) else np.nan,
        "Sharpe_SE_HAC": inf["se"] * np.sqrt(k) if pd.notna(sharpe) else np.nan,
        "Sortino": sortino,
        "max_drawdown": mdd,
        "Calmar": cagr / abs(mdd) if mdd < 0 and pd.notna(cagr) else np.nan,
        "hit_rate_active_days": (active > 0).mean() if len(active) else np.nan,
        "exposure_share": (r != 0).mean(),
        "skewness": r.skew(),
        "excess_kurtosis": r.kurt(),
    }
    if turnover is not None:
        out["ann_turnover"] = turnover.reindex(r.index).sum() / years
    res = pd.Series(out)
    res.attrs["used"] = {"n": n, "periods_per_year": k, "lag1": inf["lag1"], "prewhite_rho": inf["rho"],
                         "variance_ratio": inf["ratio"], "bandwidth": inf["bandwidth"], "skill_version": SKILL_VERSION}
    res.attrs["warnings"] = _dependence_findings(inf, n, "test")
    return res


def compare(results: dict[str, pd.Series], freq: str = "D") -> pd.DataFrame:
    """Side-by-side performance of several return streams {name: returns}: one column per stream, the index of
    `performance`. attrs["warnings"] (v2.12.6) gathers each stream's findings, the stream's name in front."""
    perfs = {k: performance(v, freq) for k, v in results.items()}
    tab = pd.DataFrame(perfs)
    tab.attrs = {"warnings": [dict(w, message=f"{k}: {w['message']}") for k, p in perfs.items()
                              for w in p.attrs.get("warnings", [])]}
    return tab


def _whole(x, name: str) -> int:
    """x as an int, refusing fractions (horizon=2.9 must not become 2 silently)."""
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not np.isfinite(x) \
            or x != int(x):
        raise ValueError(f"{name} must be a whole number, got {x!r}")
    return int(x)


def walk_forward_splits(n: int, train_size: int, test_size: int, expanding: bool = False,
                        step: int | None = None, horizon: int = 1):
    """Yield (train_idx, test_idx) integer arrays. Never shuffles; test always follows train.

    Returns a generator (v2.7.2): each item is a tuple (train_idx, test_idx) of integer position arrays (use
    .iloc, not .loc); list(...) gives all the splits.

    horizon (v2.7.0): how many periods each label looks ahead. The label of row i is built from
    periods i, ..., i + horizon - 1 (a 21-day return, "did the index rise over the next month" computed
    from daily prices). The last horizon - 1 training rows then have labels that run into the test
    window, so they are dropped from the training set (purging, López de Prado 2018, §7.4.1); the
    training window still ends where it would without them, so the test windows do not move. horizon=1
    (the default) gives exactly the splits of earlier versions. An embargo changes nothing here, because
    training never follows the test window; it matters in K-fold cross-validation (purged_kfold_splits).
    The splits equal sklearn's TimeSeriesSplit(test_size=test_size, gap=horizon - 1) when step = test_size and
    n - train_size is a multiple of test_size (rolling windows: max_train_size = train_size - horizon + 1);
    TimeSeriesSplit anchors its folds at the end of the sample, this function at the start.
    Invalid arguments raise ValueError when the function is called, before any split is drawn."""
    horizon = _whole(horizon, "horizon")
    n, train_size, test_size = _whole(n, "n"), _whole(train_size, "train_size"), _whole(test_size, "test_size")
    step = test_size if step is None else _whole(step, "step")
    if min(train_size, test_size, step) < 1:
        raise ValueError("train_size, test_size and step must be at least 1")
    if horizon < 1:
        raise ValueError("horizon must be at least 1 (the label of row i uses periods i .. i + horizon - 1)")
    if train_size - (horizon - 1) < 1:
        raise ValueError(f"train_size = {train_size} leaves no training row after purging horizon - 1 = "
                         f"{horizon - 1} rows; use a longer training window")

    def _gen():
        start = 0
        while True:
            tr_start = 0 if expanding else start
            tr_end = start + train_size
            te_end = tr_end + test_size
            if te_end > n:
                break
            yield np.arange(tr_start, tr_end - (horizon - 1)), np.arange(tr_end, te_end)
            start += step
    return _gen()


def purged_kfold_splits(n: int, n_splits: int = 5, horizon: int = 1, embargo: int = 0,
                        show: bool = True) -> dict:
    """K-fold cross-validation for labels that look ahead (López de Prado 2018, §7.4: purging and embargo).

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    The rows are cut into n_splits contiguous blocks, never shuffled; each block is the test set once.
    The label of row i uses periods i, ..., i + horizon - 1. A training row is dropped when its label
    shares a period with a test label (purging) and, after each test block, the `embargo` rows that
    follow the end of the last test label are dropped as well, because features and labels of the
    periods right after the test window are correlated with it. Training rows before and after the test
    block are kept: this is cross-validation for choosing a model or its tuning, not a backtest; the
    final evaluation of a forecast stays walk-forward (walk_forward_splits with the same horizon).

    Returns a dict with `splits` (list of (train_idx, test_idx)), `table` (per fold: test rows, training
    rows kept, rows purged, rows embargoed), `used` and `warnings` (level, message, action)."""
    from reporting import SKILL_VERSION, _finding, _print_findings
    n, n_splits, horizon, embargo = (_whole(n, "n"), _whole(n_splits, "n_splits"), _whole(horizon, "horizon"),
                                     _whole(embargo, "embargo"))
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if n < n_splits:
        raise ValueError(f"n = {n} rows cannot be cut into {n_splits} blocks")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if embargo < 0:
        raise ValueError("embargo must be 0 or more rows")
    idx = np.arange(n)
    splits, rows = [], []
    for k, test in enumerate(np.array_split(idx, n_splits)):
        a, b = int(test[0]), int(test[-1])
        # train row j is purged if [j, j + horizon - 1] meets [a, b + horizon - 1], i.e. a - horizon + 1 <= j <= b + horizon - 1;
        # the embargo extends the end of the test labels by `embargo` rows
        lo, hi_purge = a - horizon + 1, b + horizon - 1
        hi = hi_purge + embargo
        keep = (idx < lo) | (idx > hi)
        purged = int(((idx >= lo) & (idx <= hi_purge) & ((idx < a) | (idx > b))).sum())
        embargoed = int(((idx > hi_purge) & (idx <= hi)).sum())
        splits.append((idx[keep], test))
        rows.append({"fold": k + 1, "test_start": a, "test_end": b, "n_test": len(test),
                     "n_train": int(keep.sum()), "purged": purged, "embargoed": embargoed})
    table = pd.DataFrame(rows).set_index("fold")
    if (table["n_train"] == 0).any():
        raise ValueError(f"purging and embargo leave no training row in fold(s) "
                         f"{list(table.index[table['n_train'] == 0])}: use fewer blocks, a shorter horizon or embargo")
    warns = []
    lost = float((1 - table["n_train"] / (n - table["n_test"])).max())     # worst fold, its own rows
    if lost > 0.5:
        warns.append(_finding("warning", f"purging and embargo remove up to {lost:.0%} of the training rows in a fold "
                              f"(horizon {horizon}, embargo {embargo}, {n} rows in {n_splits} blocks)",
                              "use fewer, larger blocks, a shorter label horizon, or a longer sample"))
    if horizon > 1 and embargo == 0:
        warns.append(_finding("notice", f"no embargo: rows right after each test block are kept for training although "
                              f"their features may still carry information from it",
                              f"set embargo to a few rows (about 1% of the sample, {max(1, n // 100)} here) unless the "
                              f"features are known not to look back into the test window"))
    used = {"n": n, "n_splits": n_splits, "horizon": horizon, "embargo": embargo, "shuffle": False,
            "skill_version": SKILL_VERSION}
    if show:
        print(f"\nPurged K-fold: {n} rows, {n_splits} contiguous blocks, label horizon {horizon}, embargo {embargo}")
        print(table.to_string())
        _print_findings(warns)
    return _quiet.tell({"splits": splits, "table": table, "used": used, "warnings": warns}, show,
                       "backtest.purged_kfold_splits")


def label_overlap(horizon: int, n: int, show: bool = True) -> dict:
    """How much n labels that each look `horizon` periods ahead overlap (López de Prado 2018, §4.2-4.4;
    Hansen and Hodrick 1980 for the moving-average error).

    Returns a dict (v2.7.2: keys exact):
      "n"              int
      "horizon"        int
      "independent_labels"  int
      "average_uniqueness"  float
      "se_ratio"       float, how many times too small the naive SE is
      "uniqueness"     array, one value per label
      "used"           dict, keys ["n", "horizon", "skill_version"]
      "warnings"       list of dicts with keys ["level", "message", "action"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    The label of row i uses periods i, ..., i + horizon - 1, so neighbouring labels share horizon - 1
    periods: monthly returns computed every day from daily prices are 21-day overlapping sums. Returns
    - `independent_labels`: ceil(n / horizon), the labels left when only non-overlapping ones are kept;
    - `average_uniqueness`: the mean over labels of the average of 1/c_t over each label's periods, c_t
      being the number of labels that use period t (1 without overlap, about 1/horizon with it);
    - `se_ratio`: by how much the naive standard error of the mean of the labels (SD / sqrt(n)) is too
      small when the labels are sums of horizon i.i.d. shocks, sqrt(sum_t c_t^2 / (n * horizon)), about
      sqrt(horizon) for long samples (against the true SD of a label; the SD computed from the same
      overlapping labels is itself too small, so a naive SE built from it is smaller still). A
      t-statistic computed as if the labels were independent is inflated by at least that factor; with real returns (not i.i.d.) the factor differs, so use HAC errors with
      horizon - 1 lags or non-overlapping labels rather than dividing by it."""
    from reporting import SKILL_VERSION, _finding, _print_findings
    horizon, n = _whole(horizon, "horizon"), _whole(n, "n")
    if horizon < 1 or n < 1:
        raise ValueError("horizon and n must be at least 1")
    span = n + horizon - 1                                    # periods 0 .. n + horizon - 2
    c = np.zeros(span)
    for j in range(horizon):                                  # c_t = number of labels i with i <= t <= i + horizon - 1
        c[j:j + n] += 1
    inv = 1.0 / c
    csum = np.concatenate([[0.0], np.cumsum(inv)])
    uniq = (csum[horizon:horizon + n] - csum[:n]) / horizon  # mean of 1/c_t over periods i .. i + horizon - 1
    se_ratio = float(np.sqrt((c ** 2).sum() / (n * horizon)))
    out = {"n": n, "horizon": horizon, "independent_labels": int(np.ceil(n / horizon)),
           "average_uniqueness": float(uniq.mean()), "se_ratio": se_ratio, "uniqueness": uniq}
    warns = []
    if horizon > 1 and n > 1:
        warns.append(_finding(
            "warning",
            f"labels overlap: each shares {horizon - 1} of its {horizon} periods with its neighbour, so {n} labels carry "
            f"about the information of {out['independent_labels']} independent ones, and a standard error that treats them "
            f"as independent is about {se_ratio:.2f} times too small (i.i.d. shocks)",
            f"split with backtest.walk_forward_splits(horizon={horizon}) or purged_kfold_splits(horizon={horizon}); "
            f"use HAC standard errors with {horizon - 1} lags, or keep one label every {horizon} periods; judge accuracy against "
            "the base rate"))
    out["used"] = {"n": n, "horizon": horizon, "skill_version": SKILL_VERSION}
    out["warnings"] = warns
    if show:
        print(f"\nLabel overlap: {n} labels, each over {horizon} periods")
        print(f"  independent labels: {out['independent_labels']}; average uniqueness {out['average_uniqueness']:.3f}; "
              f"naive SE too small by x{se_ratio:.2f}")
        _print_findings(warns)
    return _quiet.tell(out, show, "backtest.label_overlap")


def tsmom_position(prices: pd.Series, lookback: int = 252, skip: int = 0,
                   threshold: float = 0.0, vol_target: float | None = None,
                   vol_window: int = 60, freq: str = "D", max_leverage: float = 2.0,
                   long_only: bool = False) -> pd.Series:
    """Time-series momentum (Moskowitz, Ooi & Pedersen, 2012).

    Signal at t = sign of the return from t-lookback to t-skip (uses only past prices).
    vol_target (annual, e.g. 0.10) scales the position by target / ex-ante volatility,
    which is how TSMOM is defined in the literature; without it, exposure is ±1.
    """
    past = prices.shift(skip) / prices.shift(lookback) - 1
    pos = pd.Series(np.where(past > threshold, 1.0, np.where(past < -threshold, -1.0, 0.0)),
                    index=prices.index)
    pos[past.isna()] = 0.0
    if long_only:
        pos = pos.clip(lower=0)
    if vol_target is not None:
        k = PERIODS.get(freq, 252)
        sigma = prices.pct_change().rolling(vol_window).std() * np.sqrt(k)
        pos = (pos * (vol_target / sigma)).clip(-max_leverage, max_leverage).fillna(0.0)
    return pos


def forecast_position(forecast: pd.Series, threshold: float = 0.0,
                      long_only: bool = False) -> pd.Series:
    """forecast[t] must be the forecast of r_{t+1} made with data up to t.

    Pass the result straight to run_backtest (which applies the one-bar lag).
    If your forecast series is indexed by the *target* date (forecast of r_t
    stored at t), shift it by -1 first, or call run_backtest(..., lag=0).
    """
    pos = pd.Series(np.where(forecast > threshold, 1.0,
                             np.where(forecast < -threshold, -1.0, 0.0)), index=forecast.index)
    return pos.clip(lower=0) if long_only else pos


def buy_and_hold(returns: pd.Series) -> pd.Series:
    return returns.copy()


def _stationary_indices(n: int, L: float, rng) -> np.ndarray:
    """One draw of the stationary bootstrap (Politis and Romano 1994): blocks of geometric length with mean L,
    starting at uniform positions, wrapped around the end of the sample."""
    p = 1.0 / L
    lens = rng.geometric(p, size=int(np.ceil(1.5 * n * p)) + 2)
    while lens.sum() < n:
        lens = np.concatenate([lens, rng.geometric(p, size=int(np.ceil(n * p)) + 2)])
    starts = rng.integers(0, n, len(lens))
    bid = np.repeat(np.arange(len(lens)), lens)[:n]
    off = np.arange(n) - np.repeat(np.cumsum(lens) - lens, lens)[:n]
    return (starts[bid] + off) % n


BOOT_MIN_N = 20


def _politis_white_block(r: np.ndarray) -> float:
    """Expected block length of the stationary bootstrap by Politis and White (2004), with the correction of Patton,
    Politis and White (2009), written from the papers (v2.12.6; checked against R np::b.star, round = FALSE):
    K = max(5, ceil(log10 n)), m_max = ceil(sqrt n) + K, the bound c sqrt(log10(n) / n) with c = 1.96 on the sample
    autocorrelations rho(1..m_max); m = the first lag starting K consecutive insignificant ones, else the largest
    significant lag, else 1; M = min(2m, m_max); with the flat-top weights lam(s) = 1 for |s| < 1/2 and 2(1 - |s|)
    up to 1, G = sum_{|k|<=M} lam(k/M) |k| gamma(k) and sigma2 = sum_{|k|<=M} lam(k/M) gamma(k) (autocovariances
    divided by n); b = (2 G^2 / D)^(1/3) n^(1/3) with D = 2 sigma2^2, that is |G / sigma2|^(2/3) n^(1/3), at most
    ceil(min(3 sqrt n, n / 3)). As in np::b.star, sigma2 enters squared: a sigma2 at or below 0 (strong negative
    autocorrelation, e.g. MA(1) of -0.97) does not reset the block to 1 (review r1 of v2.12.6, E2).
    arch's optimal_block_length differs when no run of K insignificant lags exists (it takes M = m_max): with an
    AR(1) of 0.6 and n = 60 it returned the cap, 20, where the formula's optimum is about 6 and np::b.star 3.5."""
    n = len(r)
    c = r - r.mean()
    K = max(5, int(np.ceil(np.log10(n))))
    m_max = int(np.ceil(np.sqrt(n))) + K
    b_max = np.ceil(min(3 * np.sqrt(n), n / 3))
    gam = np.array([float(c[k:] @ c[:n - k]) / n for k in range(m_max + 1)])
    rho = gam[1:] / gam[0]
    crit = 1.96 * np.sqrt(np.log10(n) / n)
    insig = np.abs(rho) < crit
    m = None
    for j in range(m_max - K + 1):
        if insig[j:j + K].all():
            m = j + 1
            break
    if m is None:
        sig = np.flatnonzero(~insig)
        m = int(sig.max()) + 1 if len(sig) else 1
    M = min(2 * m, m_max)
    k = np.arange(1, M + 1)
    s_ = k / M
    lam = np.where(s_ < 0.5, 1.0, 2 * (1 - s_))
    G = 2 * float(np.sum(lam * k * gam[1:M + 1]))
    sig2 = gam[0] + 2 * float(np.sum(lam * gam[1:M + 1]))
    if sig2 == 0:     # np::b.star: D = 2 sigma2^2 = 0, the block goes to the cap; with G = 0 too it gives 0/0 and the
        return float(b_max) if G != 0 else 1.0   # skill uses 1 (review r2, S3-7)
    return float(min(abs(G / sig2) ** (2 / 3) * n ** (1 / 3), b_max))


def bootstrap_sharpe_ci(strategy_returns: pd.Series, freq: str = "D", n_boot: int = 2000,
                        block: int | None = None, alpha: float = 0.05, seed: int = 0, show: bool = True) -> dict:
    """Bootstrap interval for the annualized Sharpe ratio, next to a delta-method interval under serial dependence.

    Returns a dict (v2.12.6: keys exact):
      "sharpe"        float, annualized (mean / sd * sqrt(k), no risk-free rate)
      "ci_low", "ci_high"  float, percentile bootstrap interval at level 1 - alpha
      "block"         float, the mean block length used
      "block_rule"    str, "politis-white" (block=None) or "user"
      "method"        str, "stationary" (block=None) or "moving" (block given: moving blocks, as before v2.12.6)
      "n_boot"        int
      "hac_se"        float, SE of the annualized Sharpe (as performance's Sharpe_SE_HAC); NaN when the long-run
                      variance cannot be estimated (a trend), with a notice
      "hac_ci_low", "hac_ci_high"  float, sharpe -+ normal quantile * hac_se
      "used"          dict, keys ["n", "periods_per_year", "lag1", "prewhite_rho", "seed", "skill_version"]
      "warnings"      list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r["ci_low"], r["ci_high"]; r["hac_ci_low"]; r["warnings"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Quote the delta-method interval (hac_ci_low, hac_ci_high) and show the bootstrap one for comparison (v2.12.6):
    with the function as delivered, 1000 samples per cell, n 30 to 250, the delta-method interval covered more than
    the bootstrap in every cell (i.i.d. n 30: 94% against 92%; AR(1) 0.5, n 50: 93% against 84%; AR(1) 0.8, n 100:
    87% against 76%; GARCH-t n 250: 94% against 92%). block=None (default since v2.12.6) takes the block length from
    the data (Politis and White 2004, with the correction of Patton, Politis and White 2009; as R's np::b.star) and
    draws a stationary bootstrap; the fixed block of 20 used before covered 90% to 91% at 95% with one year of daily
    returns without serial dependence (the data ask for blocks of about 1). With strong dependence (lag-1
    autocorrelation 0.5 or more) both intervals undercover and a NOTICE says so. Needs at least 20 returns that vary,
    and a given block of at most n / 2; one series (a Series or a one-column DataFrame)."""
    from estimation import LEVELS_LAG1
    from reporting import SKILL_VERSION, _finding, _print_findings
    if isinstance(strategy_returns, pd.DataFrame):
        if strategy_returns.shape[1] != 1:
            raise ValueError("pass one return series (a Series or a one-column DataFrame), not "
                             f"{strategy_returns.shape[1]} columns: call the function once per strategy")
        strategy_returns = strategy_returns.iloc[:, 0]
    if np.asarray(strategy_returns).ndim != 1:
        raise ValueError("pass one return series (1-D)")
    r = _finite_returns(strategy_returns)
    k = _periods(freq)
    n = len(r)
    if n < BOOT_MIN_N:
        raise ValueError(f"{n} returns: the bootstrap interval of the Sharpe ratio needs at least {BOOT_MIN_N}; "
                         "with fewer, report the Sharpe ratio without an interval")
    if not _varies(r):
        raise ValueError("the returns do not vary (a constant series up to rounding): the Sharpe ratio is not defined")
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)) \
            or not 0 < float(alpha) < 1:
        raise ValueError("alpha must be between 0 and 1")
    alpha = float(alpha)
    r = r / _pow2_scale(r)              # v2.12.7 (review r3, S3-2): exact rescaling; every output is a Sharpe ratio
    n_boot = _whole(n_boot, "n_boot")
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")
    rng = np.random.default_rng(seed)
    stats_ = np.empty(n_boot)
    if block is not None:
        block = _whole(block, "block")
        if not 1 <= block <= n // 2:
            raise ValueError(f"block must be between 1 and n/2 = {n // 2}: with a block as long as the sample every "
                             "draw is the sample itself and the interval has no width")
        nb = int(np.ceil(n / block))
        for b in range(n_boot):
            starts = rng.integers(0, n - block + 1, nb)
            s_ = np.concatenate([r[i:i + block] for i in starts])[:n]
            sd = s_.std(ddof=1)
            stats_[b] = s_.mean() / sd * np.sqrt(k) if sd > 0 else np.nan
        L, rule, method = float(block), "user", "moving"
    else:
        L = _politis_white_block(r)
        L = float(min(max(L, 1.0), n / 2)) if np.isfinite(L) else 1.0
        for b in range(n_boot):
            s_ = r[_stationary_indices(n, L, rng)]
            sd = s_.std(ddof=1)
            stats_[b] = s_.mean() / sd * np.sqrt(k) if sd > 0 else np.nan
        rule, method = "politis-white", "stationary"
    lo, hi = np.nanpercentile(stats_, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    sharpe = r.mean() / r.std(ddof=1) * np.sqrt(k)
    inf = _sharpe_inference(r)
    se = inf["se"] * np.sqrt(k)
    from scipy import stats as _st
    zq = float(_st.norm.ppf(1 - alpha / 2))
    warns = _dependence_findings(inf, n, "interval")
    if inf["lag1"] >= 0.5 and not inf["lag1"] > LEVELS_LAG1:
        warns.append(_finding(
            "notice", f"lag-1 autocorrelation {inf['lag1']:.2f}: with dependence this strong both intervals cover "
            "less than their level (at 95%, the delta-method one 78% to 95% and the bootstrap 59% to 91% in "
            "simulations of AR(1) returns of 0.5 to 0.8 with 30 to 250 returns, v2.12.6)",
            "quote the delta-method interval, say that it is too narrow, and prefer a longer sample"))
    out = {"sharpe": float(sharpe), "ci_low": float(lo), "ci_high": float(hi), "block": L, "block_rule": rule,
           "method": method, "n_boot": n_boot, "hac_se": float(se), "hac_ci_low": float(sharpe - zq * se),
           "hac_ci_high": float(sharpe + zq * se),
           "used": {"n": n, "periods_per_year": k, "lag1": inf["lag1"], "prewhite_rho": inf["rho"], "seed": seed,
                    "skill_version": SKILL_VERSION},
           "warnings": warns}
    if show:
        print(f"\nSharpe ratio (annualized, {n} returns): {sharpe:.3f}")
        print(f"  delta-method {1 - alpha:.0%} interval under serial dependence (quote this one): "
              f"[{out['hac_ci_low']:.3f}, {out['hac_ci_high']:.3f}] (SE {se:.3f})")
        print(f"  bootstrap {1 - alpha:.0%} interval, for comparison ({method} blocks, mean length {L:.1f}, {rule}; "
              f"with positive autocorrelation it covered less in simulations): [{lo:.3f}, {hi:.3f}]")
        _print_findings(warns)
    return _quiet.tell(out, show, "backtest.bootstrap_sharpe_ci")
