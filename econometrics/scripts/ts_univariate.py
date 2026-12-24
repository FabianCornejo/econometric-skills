"""Univariate time series: identify, detrend, test for unit roots and breaks, long memory, bootstrap forecasts
and forecast combination (v2.4.6). References: time-series.md sections 2-5 and 11; workflow rule: clean the
series, then test for breaks, then for unit roots (an unmodelled break looks like a unit root).

Use as a module:
    import sys; sys.path.insert(0, "<skill folder>/scripts")
    from ts_univariate import *

Functions
    ts_identify(y)                        ACF and PACF with bands robust to a changing variance (classical ones
                                          alongside), classical and robust Ljung-Box, the orders the correlogram
                                          suggests and a BIC grid of small ARMA models
    detrend(y, method)                    polynomial trend, HP (two-sided or one-sided/real-time), Hamilton,
                                          Baxter-King, Christiano-Fitzgerald; reports what each filter loses or
                                          revises at the end of the sample
    adf_lags(y)                           ADF lag order by AIC (default), BIC, the general-to-specific
                                          t >= 1.645 rule or the modified AIC (Ng-Perron)
    adf_bootstrap(y)                      ADF with sieve-bootstrap p-value (residuals of an AR fitted to the
                                          differences under H0) next to the asymptotic MacKinnon p-value
    ar_bootstrap_forecast(y, h)           AR(p) forecasts with bootstrap intervals that include parameter
                                          uncertainty, next to the normal analytic interval
    sup_wald(y, X)                        Andrews sup-Wald (sup-F) test for one break at an unknown date with a
                                          sieve-bootstrap p-value, plus CUSUM and recursive coefficients
    long_memory(y)                        fractional d by GPH (log-periodogram) and local Whittle, with SEs
    frac_diff(y, d)                       (1 - L)^d filter
    arfima(y, order)                      d by local Whittle, then ARMA(p, q) on the fractionally differenced series
    combine_forecasts(actual, forecasts)  equal weights (default), inverse MSE, Bates-Granger minimum variance or
                                          Granger-Ramanathan weights, estimated on a training window and
                                          evaluated after it

Every number comes from the data passed in. Bootstrap functions take B and seed.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
import _console  # noqa: F401  (Windows-safe console output, see _console.py)
import _quiet

ALPHA = 0.05


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v)


def _series(y) -> pd.Series:
    s = pd.Series(y).astype(float)
    if s.isna().any():
        inner = s.loc[s.first_valid_index():s.last_valid_index()]
        if inner.isna().any():
            raise ValueError("missing values inside the series: fill or model them before time-series tools")
        s = inner
    if len(s) < 20:
        raise ValueError("too few observations for time-series tools (need at least 20)")
    return s


def _ols(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return b, e


# =============================================================================
# Identification
# =============================================================================
def _robust_acf_se(xc: np.ndarray, nlags: int) -> np.ndarray:
    """Standard error of each sample autocorrelation of the centred series xc that does not assume a constant
    variance: sqrt(sum_t e_tk²) / sum_t xc_t², e_tk = xc_t xc_{t-k} (Dalla, Giraitis and Phillips 2022; the t_k of
    volatility._robust_q is the autocorrelation over this SE). NaN for a lag whose products are all zero."""
    den = float(xc @ xc)
    se = np.full(nlags, np.nan)
    if den <= 0:
        return se
    for k in range(1, nlags + 1):
        e = xc[k:] * xc[:-k]
        d = float(e @ e)
        if d > 0:
            se[k - 1] = np.sqrt(d) / den
    return se


def _pacf_hc3_se(xc: np.ndarray, nlags: int) -> np.ndarray:
    """Heteroskedasticity-robust (HC3) standard error of the last coefficient of the OLS regression of xc_t on a
    constant and xc_{t-1}, ..., xc_{t-k}, for k = 1..nlags: the SE of the partial autocorrelation at lag k without
    the constant-variance assumption behind ±z/sqrt(n). HC3 because HC0 and HC1 were too narrow in short series
    (v2.12.3, white noise with n = 20: a lag outside the band in up to 21% of samples with HC0 and 10% with HC1,
    23% and 9% with GARCH errors, against 6% with HC3).
    NaN for a lag whose regression is singular."""
    n = len(xc)
    se = np.full(nlags, np.nan)
    for k in range(1, nlags + 1):
        X = np.column_stack([np.ones(n - k)] + [xc[k - j:n - j] for j in range(1, k + 1)])
        try:
            xtxi = np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            continue
        u = xc[k:] - X @ (xtxi @ (X.T @ xc[k:]))
        h = np.einsum("ij,jk,ik->i", X, xtxi, X)
        w = (u / np.clip(1.0 - h, 1e-8, None)) ** 2
        v = float((xtxi @ ((X * w[:, None]).T @ X) @ xtxi)[-1, -1])
        if np.isfinite(v) and v > 0:
            se[k - 1] = np.sqrt(v)
    return se


_AR1_POWER = 0.80          # power at which the detectable AR(1) coefficient is printed (v2.12.17)


def _ar1_mde(x, alpha: float, power: float = _AR1_POWER) -> dict:
    """Smallest AR(1) coefficient that the two-sided t test of that coefficient would detect with the given power
    (v2.12.17, RESP-03): (z_{1-alpha/2} + z_power) × the HC3 SE of the slope of the OLS regression of x_t on a
    constant and x_{t-1} (the same SE as the robust PACF band at lag 1, _pacf_hc3_se). It is the minimum detectable
    effect of THAT test, not the power of a Ljung-Box. Measured (v2.12.17, 2000 samples per cell, n 250 to 2500,
    iid normal, t(5) and GARCH(1,1)-t(6)): with the true coefficient equal to the median printed value, the t test
    rejected in 73% to 81% of the samples (about 80% is the usual approximation; lower with GARCH errors); with
    n 20 to 200 (review r1 of v2.12.17, 1500 samples per cell) 66% to 77%. A value of 1 or more means that no
    stationary AR(1) coefficient is detectable with that series (its SE is that large), and the printed sentence
    says so.
    Returns {"coef", "se", "mde", "power", "alpha", "test"}; se and mde are NaN when the regression is singular."""
    x = np.asarray(x, dtype=float)
    xc = x - x.mean()
    se = float(_pacf_hc3_se(xc, 1)[0]) if len(xc) > 3 else np.nan
    coef = np.nan
    if len(xc) > 3:
        X = np.column_stack([np.ones(len(xc) - 1), xc[:-1]])
        b, *_ = np.linalg.lstsq(X, xc[1:], rcond=None)
        coef = float(b[1])
    zsum = float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))
    mde = zsum * se if np.isfinite(se) else np.nan
    return {"coef": coef, "se": se, "mde": float(mde), "power": float(power), "alpha": float(alpha),
            "test": "two-sided t test of the AR(1) coefficient (OLS of x_t on a constant and x_{t-1}, HC3 SE)"}


# v2.12.19 (TS-01), measured on series without autocorrelation (1000 per cell; iid normal, t(5), GARCH(1,1)-t(6), a
# stochastic volatility, a threefold break in the scale; nlags 24, or n/2 - 1 when that is smaller): the cutoff
# rule gave an AR or MA candidate in 11.2% to 16.6% of the series with n = 200 to 2000 and in 5.0% to 13.4% with
# n = 20 to 100 (claude/scripts/v21219/m2_agregado.txt in the development repository)
_ORDER_RATE = ("a candidate, not a finding: on series with no autocorrelation this cutoff rule, at level 0.05, still "
               "gave an AR or MA candidate in 11% to 17% of simulated series with n of 200 to 2000 (5% to 13% with n "
               "of 20 to 100; constant and changing variance); the residuals of the fitted model decide")
# review r1 of v2.12.19 (F2): alpha sets both bands, so the share moves with it. Measured at 0.01 and 0.10
# (claude/scripts/v21219/tri1/t2_alpha.log, 1000 series per cell, 12 cells per level: iid normal, t(5), GARCH and a
# stochastic volatility, n = 50 to 1000): 1.5% to 4.2% at 0.01 and 22.2% to 30.9% at 0.10. Review r2 (F5): the cell
# iid, n = 200, 0.10 (26.1% there) gave 21.4% in another 1000 series and 26.7% in another 4000 (tri2/
# t10_alpha_celula.log), so the lower end printed is that of the lowest run
_ORDER_RATE_MEASURED = {0.01: "2% to 4%", 0.10: "21% to 31%"}
_ORDER_RATE_OTHER = ("a candidate, not a finding: on series with no autocorrelation this cutoff rule still gives an AR "
                     "or MA candidate, in a share of simulated series that grows with the level (2% to 4% at 0.01, "
                     "11% to 17% at 0.05, 21% to 31% at 0.10); at level {alpha} it was not measured; the "
                     "residuals of the fitted model decide")


def _order_rate(alpha: float) -> str:
    """The line printed after an AR or MA candidate: the share of series without autocorrelation in which the cutoff
    rule gives one, at the level in use when it was measured there (0.01, 0.05, 0.10), and otherwise the measured
    levels with the statement that this one was not measured."""
    if abs(alpha - 0.05) < 1e-12:
        return _ORDER_RATE
    for a, rng_txt in _ORDER_RATE_MEASURED.items():
        if abs(alpha - a) < 1e-12:
            return ("a candidate, not a finding: on series with no autocorrelation this cutoff rule, at level "
                    f"{a:g}, still gave an AR or MA candidate in {rng_txt} of simulated series with n of 50 to 1000 "
                    "(constant and changing variance); the residuals of the fitted model decide")
    # review r2 (F4): the level is printed with all its digits (0.05000001 is not 0.05, and "{:g}" printed it so)
    return _ORDER_RATE_OTHER.format(alpha=repr(float(alpha)))

# v2.12.19 (TS-03), measured on series with a known order (500 per cell: AR(1) 0.5, AR(2) 0.5 and 0.3, MA(1) 0.6,
# MA(2) 0.6 and 0.3; errors iid normal, GARCH(1,1)-t(6), a stochastic volatility, t(3), lognormal; n = 100 to 1000),
# among the samples where the two cutoffs differ on the side of the true order (m2_agregado.txt, as above). Until
# v2.12.18 the notice said that the classical order is the valid one with a constant variance and the two-band order
# with a changing one: with a constant variance and a true order of 1 the two-band order was the right one, and
# with a changing variance and an MA(2) in a short series the classical one was
# review r1 of v2.12.19 (F7): the shares are of the samples whose cutoffs differ on the side of the true order (PACF
# for an AR, ACF for an MA), in the 16 cells of 24 with 20 or more of them (the ends of the "50% to 100%" printed
# before came from the other 8); 60% of all the notices came from the other side alone (tri1/t3_recontas.log)
_BANDS_MEASURED = ("simulated series with a known order, n = 100 to 1000, among the samples whose two cutoffs "
                   "differed on the side of the true order (the PACF for an AR, the ACF for an MA): with a true "
                   "order of 1 and errors that were normal, GARCH or a stochastic volatility, the extra lags of the "
                   "classical band were false in most of them (the two-band order was the right one in 65% to 91%, "
                   "the classical one in 0% to 18%); for an MA(2) with n up to 200 the classical order was the "
                   "right one in 49% to 83%, whatever the errors; for an MA with very skewed or heavy-tailed "
                   "errors, in 44% to 92% with n up to 500. On the other side (the ACF of an AR, the PACF of an "
                   "MA) neither cutoff is an order, and 60% of these notices came from that side alone")

_SKEW_RATIO_MAX = 0.15     # the two limits of volatility.stylized_facts (v2.12.2) for the robust Ljung-Box:
_ZERO_SHARE_MAX = 0.75     # skewness² / sqrt(n) and the share of exact zeros above which it can reject too often


def ts_identify(y, nlags: int = 24, alpha: float = ALPHA, max_pq: int = 3, show: bool = True) -> dict:
    """Correlogram of a (stationary) series with the bands that make it readable.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    A lag is flagged ("acf_flag", "pacf_flag") when it is outside BOTH its classical band and a band that does
    not assume a constant variance (v2.12.3); the flags decide the cutoffs and the suggestion, and the robust
    Ljung-Box decides the reading. Why both: under volatility clustering (GARCH-like series: returns, growth
    rates, forecast errors) the classical bands are too narrow, and on skewed or sparse data with a constant
    variance the robust ones are. Measured on simulated series WITHOUT autocorrelation:
    - GARCH(1,1) and GJR, n = 500 and 2000: the classical Ljung-Box rejected in 21% to 80% of samples at each lag
      count and the classical bands alone suggested an AR or MA order in 28% to 61%; the robust Ljung-Box rejected
      4% to 7% and the flags suggested an order in 14% to 17%, as with independent data (13% to 15%).
    - independent skewed or sparse data (exponential, chi-square, lognormal, 80% to 95% zeros, one value of 15 SDs;
      n = 100 to 2000): the robust bands alone suggested an order in 18% to 80% of samples, the classical ones in
      6% to 18%, the flags in 0% to 12% (conservative: with strong skewness under 2% of the lags are flagged).
    Limits of the two-band rule, measured in the review:
    - it misses MA lags when the errors are very skewed or heavy-tailed, because the robust band is then too wide
      where there is autocorrelation: an MA(2) with lognormal or t(3) errors, n = 200 and 500, had its ACF cutoff
      at lag 2 in 26% to 87% of samples where the classical band alone (valid there: the variance is constant)
      gave 85% to 93%; with exponential or chi-square(1) errors the loss was at most 11 points, and an AR order
      was not lost. The BIC grid picked the MA(2) in 94 of 100 of the worst samples: when the function gives
      the notice "the classical bands alone give another order", both orders are candidates.
    - which order is right when the two differ (v2.12.19; AR and MA of order 1 and 2, n = 100 to 1000, 500 samples
      per cell): the two-band order is never the larger one, and the kind of variance alone does not decide. With
      a true order of 1 and normal, GARCH or stochastic-volatility errors the two-band order was the right one in
      65% to 91% of the disagreements and the classical one in 0% to 18% (cells with 20 or more disagreements; a
      disagreement is counted on the side of the true order, the PACF for an AR and the ACF for an MA; 60% of the
      notices came from the other side alone, where neither cutoff is an order). For an MA(2) with n up to 200 the
      classical order was the right one in 49% to 83% of them and the two-band one in 1% to 14%, with every kind
      of error (the wider band misses the second lag); with n = 1000, the two-band one in 64% to 71% (normal,
      GARCH, stochastic volatility). For an AR(2) with n = 100 the classical one in 36% to 56% and the two-band
      one in 24% to 47%; from n = 200 the two-band one (58% to 100% against 0% to 29%). For an MA with lognormal or
      t(3) errors the classical order was the right one in 44% to 92% with n up to 500.
    - with volatility clustering AND innovations of skewness 2 or more at the same time, both bands are too
      narrow: an order was suggested in 17% to 29% of series without autocorrelation (classical bands alone: 34%
      to 83%); with the skewness of returns (-0.5 to -1), 13% to 17%. On a series under "caution" the suggestion
      says so.
    Bands:
    - ACF: `acf_band_robust` = z · sqrt(sum_t e_tk²)/sum_t x_t² · sqrt(1 + 2 Σ_{j<k} r_j²), with x the centred
      series and e_tk = x_t x_{t-k} (the standard error of Dalla, Giraitis and Phillips 2022 times Bartlett's
      factor, so that the band still widens after the lags of an MA: without the factor the lags after an MA(1)
      of 0.6 fell outside in 7% to 12% of samples, and after an MA(1) to MA(6) in 10% to 39%). The product is a
      measured rule, not a published formula. `acf_band` is the classical Bartlett band, z·sqrt((1 + 2 Σ r_j²)/n).
    - PACF: `pacf_band_robust` = z · the HC3 standard error of the last coefficient of the OLS AR(k) regression
      (in very short series it exceeds 1 at the higher lags, which are then never flagged); `pacf_band` is the
      classical z/sqrt(n).
    - Ljung-Box at 6, 12 and 24 lags (or fewer): "ljung_box" is the classical statistic (valid only with a constant
      variance); "ljung_box_robust" is the sum of the squared robust t of each autocorrelation, chi2(lags)
      (volatility._robust_q). Each lag count is a test at level alpha: with no autocorrelation, some of the three
      rejects in about 12% of samples.
    Suggested orders: the last lag before the PACF (for an AR) or the ACF (for an MA) stays unflagged for three
    lags in a row ("pacf_cutoff", "acf_cutoff"; those of the classical bands alone are in "pacf_cutoff_classical"
    and "acf_cutoff_classical"), and the (p, q) with the lowest BIC in a grid up to max_pq. With white noise the
    rule still suggests some order in about 15% of samples (it looks at every lag at level alpha): the correlogram
    is a starting point; residual checks decide. Since v2.12.19 the suggestion prints that rate after the
    candidates (measured again, 1000 series per cell: 11% to 17% with n = 200 to 2000 and 5% to 13% with n = 20 to
    100, with a constant variance, GARCH, a stochastic volatility and a break in the variance). That is at
    alpha = 0.05; the share moves with alpha (measured with n = 50 to 1000: 1.5% to 4.2% at 0.01 and 21.4% to 30.9%
    at 0.10, the lower end being a second run of a cell that gave 26.1% and 26.7% in two others; the line printed
    at those levels has them), and at a level that was not measured the line says so. When both cutoffs are 0 the suggestion says which later lags are
    flagged, not that the series is white noise: it asks about a seasonal or higher-order term only when the
    robust Ljung-Box rejects; when it does not, it gives the count against the 2·nlags·alpha flagged by chance
    (in white noise some later lag is flagged in about half of the samples). Difference the series first if it
    has a unit root (adf_bootstrap, diagnostics.stationarity). A constant series raises ValueError.

    Limits of the robust Ljung-Box (measured in v2.12.2): on a very skewed series (skewness²/sqrt(n) > 0.15) or
    one that is mostly exact zeros (> 75%) it can reject too often (up to 73% in the independent skewed and sparse
    series above); "robust" has "skew_ratio", "zero_share" and "caution", and a rejection under caution is
    qualified in "reading", and the suggestion carries a caution line. When it does not reject, that is not evidence of no
    autocorrelation, and the skill does not compute the power of this joint test. Since v2.12.17 "reading" gives
    the number for one AR coefficient ("ar1_mde"): (z_{1-alpha/2} + z_0.80) × the HC3 SE of the AR(1) coefficient
    (table["pacf_band_robust"] / z at lag 1) is the smallest coefficient that the t test of that coefficient would
    detect with about 80% power (73% to 81% measured at the typical printed value with n 250 to 2500, 66% to 77%
    with n 20 to 200), which says nothing about the power of the Ljung-Box. When that number is 1 or more, no
    stationary AR(1) coefficient is detectable with that series, and "reading" says so instead. When the t test of
    that coefficient rejects on the sample, "reading" opens with that and points to lag 1 (review r2 of v2.12.17);
    on a series mostly of exact zeros it says that the number and that t test can both be off (review r3).

    Returns a dict:
        "table": DataFrame by lag: acf, acf_band, acf_sig, acf_band_robust, acf_sig_robust, acf_flag, pacf,
            pacf_band, pacf_sig, pacf_band_robust, pacf_sig_robust, pacf_flag (*_sig: outside the classical band
            alone; *_sig_robust: outside the robust band alone; *_flag: outside both)
        "ljung_box": DataFrame by lags: lb_stat, lb_pvalue (classical)
        "ljung_box_robust": DataFrame by lags: stat, pvalue
        "robust": {"skew_ratio", "zero_share", "caution"}
        "reading": str, what the robust Ljung-Box says
        "ar1_mde": dict or None (only when the robust Ljung-Box does not reject): coef, se, mde, power, alpha, test
        "pacf_cutoff", "acf_cutoff": int or None (both bands); "pacf_cutoff_classical", "acf_cutoff_classical"
        "bic_grid": DataFrame p, q, bic, aic; "bic_best": (p, q) or None
        "suggestion": list of str; "warnings": list of findings (level, message, action); "n": int
    Example: res["ljung_box_robust"].loc[12, "pvalue"]; res["table"]["acf_flag"]; res["reading"]

    Initial condition (v2.12.8): the BIC grid fits statsmodels ARIMA by exact likelihood, which treats the first
    value as a draw from the stationary distribution. When the sample starts far from the mean (after a crisis, a
    break, a hand-picked start), the likelihood explains that value with more persistence: with rho = 0.5,
    sigma = 1, a first value of 10 and 50 values after it, ARIMA(1, 0, 0) with a constant, as here, averaged 0.88
    in 500 samples and AutoReg with a constant 0.49 (0.90 and 0.50 without the constant). Also estimate conditional on the first values (OLS on the lags,
    statsmodels AutoReg) or drop the start, and report both if they differ."""
    from statsmodels.tsa.stattools import acf, pacf
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from volatility import _robust_q, _power_note
    from reporting import _finding, _print_findings
    s = _series(y)
    n = len(s)
    nlags = min(nlags, n // 2 - 1)
    z = stats.norm.ppf(1 - alpha / 2)
    x = s.to_numpy()
    if np.ptp(x) <= 1e-12 * max(float(np.max(np.abs(x))), 1e-300):
        # the autocorrelations of a constant are rounding residue (0.97, 0.93, ... on thirty copies of 0.3)
        raise ValueError("ts_identify: the series is constant (to floating-point precision); it has no correlogram")
    xc = x - x.mean()
    r = acf(s, nlags=nlags, fft=True)[1:]
    ph = pacf(s, nlags=nlags, method="ywm")[1:]
    bartlett = np.sqrt(1 + 2 * np.concatenate([[0], np.cumsum(r[:-1] ** 2)]))
    acf_band = z * bartlett / np.sqrt(n)
    pacf_band = np.full(nlags, z / np.sqrt(n))
    acf_band_rob = z * _robust_acf_se(xc, nlags) * bartlett
    pacf_band_rob = z * _pacf_hc3_se(xc, nlags)
    # a lag counts as significant when it is outside BOTH bands (v2.12.3, after review): the robust one is the wider
    # under volatility clustering, the classical one on skewed or sparse independent data, where the robust one is
    # too narrow. A lag whose robust band could not be computed (NaN) is not counted as significant
    acf_sig_cl, pacf_sig_cl = np.abs(r) > acf_band, np.abs(ph) > pacf_band
    acf_sig_rb, pacf_sig_rb = np.abs(r) > acf_band_rob, np.abs(ph) > pacf_band_rob
    tab = pd.DataFrame({"acf": r, "acf_band": acf_band, "acf_sig": acf_sig_cl,
                        "acf_band_robust": acf_band_rob, "acf_sig_robust": acf_sig_rb,
                        "acf_flag": acf_sig_rb & acf_sig_cl,
                        "pacf": ph, "pacf_band": pacf_band, "pacf_sig": pacf_sig_cl,
                        "pacf_band_robust": pacf_band_rob, "pacf_sig_robust": pacf_sig_rb,
                        "pacf_flag": pacf_sig_rb & pacf_sig_cl},
                       index=pd.RangeIndex(1, nlags + 1, name="lag"))

    def cutoff(sig):
        for k in range(len(sig)):
            if not sig[k:k + 3].any():
                return k                          # lags 1..k significant at most, then three quiet lags
        return None
    p_cut, q_cut = cutoff(tab["pacf_flag"].to_numpy()), cutoff(tab["acf_flag"].to_numpy())
    p_cut_cl, q_cut_cl = cutoff(tab["pacf_sig"].to_numpy()), cutoff(tab["acf_sig"].to_numpy())
    lags_lb = [k for k in (6, 12, 24) if k <= nlags] or [nlags]
    lb = acorr_ljungbox(s, lags=lags_lb, return_df=True)
    rob = [_robust_q(x, k)[:2] for k in lags_lb]
    lb_rob = pd.DataFrame({"stat": [q for q, _ in rob], "pvalue": [p_ for _, p_ in rob]},
                          index=pd.Index(lags_lb, name=lb.index.name))
    skew_ratio = float(stats.skew(x) ** 2 / np.sqrt(n))
    zero_share = float(np.mean(x == 0))
    why = (([f"a very skewed series for this n (skewness² / √n = {skew_ratio:.2f} > {_SKEW_RATIO_MAX:g})"]
            if skew_ratio > _SKEW_RATIO_MAX else [])
           + ([f"{100 * zero_share:.0f}% of the values are exactly zero"] if zero_share > _ZERO_SHARE_MAX else []))
    read_lb = [k for k in lags_lb if np.isfinite(lb_rob.loc[k, "pvalue"])]
    missing = [k for k in lags_lb if k not in read_lb]
    rej_rob = [k for k in read_lb if lb_rob.loc[k, "pvalue"] < alpha]
    rej_cl = [k for k in lags_lb if lb.loc[k, "lb_pvalue"] < alpha]
    warns = []
    not_computed = (f" (not computed at {missing} lags: a lag there has no variation in its products)"
                    if missing and read_lb else "")
    ar1_mde = None
    if not read_lb:
        reading = "robust Ljung-Box not computed (no variation in the products of the series with its lags)"
    elif rej_rob:
        reading = (f"autocorrelation detected: the robust Ljung-Box rejects at {rej_rob} lags (level {alpha:g} "
                   f"each){not_computed}")
        if why:
            reading += ("; caution: " + " and ".join(why) + ": on such series this test can reject too often, so "
                        "this rejection needs confirmation (look at the series; a single extreme value also trips "
                        "this caution, and then the rejection stands)")
    else:
        note, ar1_mde = _power_note(x, alpha, caution=zero_share > _ZERO_SHARE_MAX)
        t_rej = "rejects on this sample" in note
        reading = (("the robust Ljung-Box detects no autocorrelation, but the t test of lag 1 rejects" if t_rej
                    else "no autocorrelation detected")
                   + f": the robust Ljung-Box does not reject at {read_lb} lags (level {alpha:g} each){not_computed}. "
                   + note)
        if rej_cl:
            warns.append(_finding(
                "notice", f"the classical Ljung-Box rejects at {rej_cl} lags and the robust one does not: the "
                "classical statistic assumes a constant variance, and with a variance that changes over time "
                "(volatility clustering) it rejects without any autocorrelation (21% to 80% of simulated GARCH "
                "samples)", "read the robust rows; check the variance with volatility.stylized_facts (Ljung-Box "
                "on the squares, ARCH-LM) before adding AR or MA terms"))
    differ = [(nm, c, r_) for nm, c, r_ in (("PACF", p_cut_cl, p_cut), ("ACF", q_cut_cl, q_cut)) if c != r_]
    if differ:
        say = lambda c: "no cutoff" if c is None else f"cutoff {c}"  # noqa: E731
        which = ", ".join(f"{nm}: {say(c)} with the classical band alone, {say(r_)} with both"
                          for nm, c, r_ in differ)
        warns.append(_finding(
            "notice", f"the classical bands alone give another order ({which}): a lag is flagged only when it is "
            "outside the classical and the robust band, so the two-band order is never the larger one. The kind "
            "of variance alone does not say which is right (" + _BANDS_MEASURED + ")", "treat both orders as "
            "candidates: compare them with the BIC grid below and confirm with the residuals of the fitted model"))
    grid = []
    from statsmodels.tsa.arima.model import ARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p_ in range(max_pq + 1):
            for q_ in range(max_pq + 1):
                try:
                    m = ARIMA(s.to_numpy(), order=(p_, 0, q_), trend="c").fit()
                    grid.append({"p": p_, "q": q_, "bic": m.bic, "aic": m.aic})
                except Exception:              # non-invertible or failed fits are skipped
                    continue
    grid = pd.DataFrame(grid).sort_values("bic").reset_index(drop=True)
    best = (int(grid.loc[0, "p"]), int(grid.loc[0, "q"])) if len(grid) else None
    suggestion = []
    if p_cut is not None and p_cut > 0:
        suggestion.append(f"PACF cuts off after lag {p_cut} → AR({p_cut}) candidate")
    if q_cut is not None and q_cut > 0:
        suggestion.append(f"ACF cuts off after lag {q_cut} → MA({q_cut}) candidate")
    if suggestion:
        # v2.12.19 (TS-01): the false-alarm rate of the cutoff rule, printed with the order it suggests
        suggestion.append(_order_rate(alpha))
    if p_cut == 0 and q_cut == 0:
        # the cutoff rule only looks at the first three lags: it does not say that the series is white noise
        later = {nm: [int(k) for k in tab.index[tab[col].to_numpy()]]
                 for nm, col in (("ACF", "acf_flag"), ("PACF", "pacf_flag"))}
        n_flag = len(later["ACF"]) + len(later["PACF"])
        where = "; ".join(f"the {nm} is outside its bands at lags {v}" for nm, v in later.items() if v)
        if n_flag and rej_rob:
            suggestion.append("no AR or MA order from the first lags, but " + where + " and the robust Ljung-Box "
                              "rejects: a seasonal or higher-order term?")
        elif n_flag:
            # 2·nlags lag tests at level alpha: some are flagged by chance (about half of white-noise samples have one)
            suggestion.append(
                f"no AR or MA order from the first lags; {n_flag} of the {2 * nlags} lag tests "
                f"{'is' if n_flag == 1 else 'are'} flagged ({where})"
                + (", and the robust Ljung-Box does not reject" if read_lb else "") + ": with no autocorrelation "
                f"up to about {2 * nlags * alpha:.1f} are flagged by chance (level {alpha:g} each), so these lags "
                "alone are not a basis for a term")
        elif rej_rob and why:
            suggestion.append("no lag outside its bands; the robust Ljung-Box rejects, but under the caution of "
                              "the reading above (it rejects too often on such series): not a basis for AR or MA "
                              "terms")
        elif rej_rob:
            suggestion.append("no lag outside its bands, but the robust Ljung-Box rejects: autocorrelation spread "
                              "over several lags")
        elif read_lb:
            suggestion.append("no lag outside its bands and the robust Ljung-Box does not reject: no "
                              "autocorrelation detected (not evidence of none)"
                              + ("; but the t test of lag 1 rejects: look at lag 1" if ar1_mde is not None
                                 and "rejects on this sample" in reading else ""))
        else:
            suggestion.append("no lag outside its bands (the robust Ljung-Box was not computed)")
    if why and not any("under the caution" in t for t in suggestion):
        # skewed or sparse series: the robust statistics are the unreliable ones, and the classical ones only hold
        # with a constant variance
        suggestion.append(
            "caution: " + " and ".join(why) + ": on such series the robust band can be too narrow (the classical "
            "one then holds only if the variance is constant) and too wide where there is autocorrelation (an MA "
            "lag can go unflagged): compare with the BIC grid and confirm any order with the residuals of the "
            "fitted model")
    out = {"table": tab, "ljung_box": lb, "ljung_box_robust": lb_rob,
           "robust": {"skew_ratio": skew_ratio, "zero_share": zero_share, "caution": bool(why)}, "reading": reading,
           "ar1_mde": ar1_mde, "pacf_cutoff": p_cut, "acf_cutoff": q_cut, "pacf_cutoff_classical": p_cut_cl,
           "acf_cutoff_classical": q_cut_cl, "bic_grid": grid, "bic_best": best, "suggestion": suggestion,
           "warnings": warns, "n": n}
    if show:
        print(f"\nCorrelogram (n = {n}; robust bands: ACF robust SE × Bartlett factor, PACF HC3; classical bands "
              f"(Bartlett, ±{z:.2f}/√n) assume a constant variance; a lag is flagged when outside both)")
        cols = ["acf", "acf_band_robust", "acf_band", "acf_flag", "pacf", "pacf_band_robust", "pacf_band",
                "pacf_flag"]
        print(tab[cols].head(min(nlags, 12)).to_string(float_format=_fmt))
        both = pd.concat([lb.rename(columns={"lb_stat": "classical stat", "lb_pvalue": "classical p"}),
                          lb_rob.rename(columns={"stat": "robust stat", "pvalue": "robust p"})], axis=1)
        print("\nLjung-Box (the classical one is valid only with a constant variance; read the robust one):\n"
              + both.to_string(float_format=_fmt))
        print("→ " + reading)
        _print_findings(warns)
        for line in suggestion:
            print("•", line)
        if best:
            print(f"• BIC grid (p, q ≤ {max_pq}) picks ARMA{best}")
    return _quiet.tell(out, show, "ts_univariate.ts_identify")


# =============================================================================
# Trends and filters
# =============================================================================
def detrend(y, method: str = "hp", lamb: float | None = None, freq: str | None = None, one_sided: bool = False,
            degree: int = 1, low: float | None = None, high: float | None = None, K: int | None = None,
            h: int | None = None, show: bool = True) -> dict:
    """Split a series into trend and cycle, and say what the filter does at the end of the sample.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    method: 'poly' (polynomial in time, OLS), 'hp' (Hodrick-Prescott; lamb 1600 quarterly, 129600 monthly,
    6.25 annual by Ravn-Uhlig; one_sided=True recomputes the filter at each date with data up to that date, the
    real-time version), 'hamilton' (Hamilton 2018: cycle = residual of y_{t+h} on y_t..y_{t-3}; h = 8 quarterly,
    24 monthly, 2 annual), 'bk' (Baxter-King band pass, loses K observations at each end), 'cf' (Christiano-
    Fitzgerald asymmetric band pass). Periods for bk/cf: low and high in periods (6-32 quarters by default).

    A filter is not a forecast: the trend at the last date of a two-sided filter uses no future data that exist,
    so it is revised when new data arrive (the end-point problem); `end_revision` measures it by comparing the
    two-sided and the one-sided HP trend over the last observations. Do not extrapolate a filtered trend."""
    s = _series(y)
    n = len(s)
    warn = []
    f = freq or (pd.infer_freq(s.index) if isinstance(s.index, pd.DatetimeIndex) and len(s) >= 3 else None)
    if isinstance(s.index, pd.PeriodIndex) and f is None:
        f = s.index.freqstr
    if f is None:
        f = "Q"
        warn.append("frequency unknown: quarterly settings assumed (λ 1600, Hamilton h 8, band 6-32); pass freq")
    f = f.upper()
    f = f[1:] if f.startswith("B") and f[1:2] in ("M", "Q", "A", "Y") else f   # business month/quarter/year ends
    per_year = 12 if f.startswith("M") else (4 if f.startswith("Q") else (1 if f.startswith(("A", "Y")) else None))
    if per_year is None:
        needed = {"hp": [("lamb", lamb)], "hamilton": [("h", h)], "bk": [("low", low), ("high", high), ("K", K)],
                  "cf": [("low", low), ("high", high)]}.get(method, [])
        missing = [nm for nm, v in needed if v is None]
        if missing:
            raise ValueError(f"no default settings for frequency '{f}': pass {', '.join(missing)} (defaults exist "
                             "for monthly, quarterly and annual data)")
        per_year = 4                               # only used for the end-of-sample window below
    if lamb is None:
        lamb = {12: 129600.0, 4: 1600.0, 1: 6.25}[per_year]
    trend = pd.Series(np.nan, index=s.index)
    from statsmodels.tsa.filters.hp_filter import hpfilter
    if method == "poly":
        t = np.arange(n, dtype=float)
        X = np.vander((t - t.mean()) / t.std(), degree + 1, increasing=True)
        b, e = _ols(s.to_numpy(), X)
        trend[:] = X @ b
    elif method == "hp":
        if one_sided:
            vals = np.full(n, np.nan)
            for t_ in range(9, n):                # HP needs a few points; real-time trend at each date
                vals[t_] = hpfilter(s.iloc[:t_ + 1].to_numpy(), lamb=lamb)[1][-1]
            trend[:] = vals
            warn.append("one-sided HP: the first observations have no estimate (not enough data at that date)")
        else:
            trend[:] = hpfilter(s.to_numpy(), lamb=lamb)[1]
            warn.append("two-sided HP: the trend near the end of the sample uses no future data and will be "
                        "revised; for real-time decisions use one_sided=True or method='hamilton'")
    elif method == "hamilton":
        hh = h or {12: 24, 4: 8, 1: 2}[per_year]
        p_ = 4
        yv = s.to_numpy()
        rows = range(p_ - 1, n - hh)
        X = np.column_stack([np.ones(len(rows))] + [yv[[t_ - j for t_ in rows]] for j in range(p_)])
        target = yv[[t_ + hh for t_ in rows]]
        b, e = _ols(target, X)
        trend.iloc[[t_ + hh for t_ in rows]] = X @ b
        warn.append(f"Hamilton filter: the first {hh + p_ - 1} observations have no cycle; the cycle at t is the "
                    f"surprise relative to the forecast made {hh} periods earlier")
    elif method in ("bk", "cf"):
        lo_p = low or (6 if per_year == 4 else (18 if per_year == 12 else 2))
        hi_p = high or (32 if per_year == 4 else (96 if per_year == 12 else 8))
        from statsmodels.tsa.filters.bk_filter import bkfilter
        from statsmodels.tsa.filters.cf_filter import cffilter
        if method == "bk":
            KK = K or (12 if per_year == 4 else (36 if per_year == 12 else 3))
            cyc = bkfilter(s.to_numpy(), low=lo_p, high=hi_p, K=KK)
            trend.iloc[KK:n - KK] = s.to_numpy()[KK:n - KK] - np.asarray(cyc).ravel()
            warn.append(f"Baxter-King loses {KK} observations at each end (no estimate there)")
        else:
            cyc, _ = cffilter(s.to_numpy(), low=lo_p, high=hi_p, drift=True)
            trend[:] = s.to_numpy() - np.asarray(cyc).ravel()
            warn.append("Christiano-Fitzgerald is asymmetric: the last values use only past data and are revised "
                        "as data arrive")
    else:
        raise ValueError("method must be 'poly', 'hp', 'hamilton', 'bk' or 'cf'")
    cycle = s - trend
    out = {"trend": trend, "cycle": cycle, "method": method, "lamb": lamb if method == "hp" else None,
           "warnings": warn}
    m_end = max(4, per_year * 2)
    if method == "hp" and not one_sided:
        rt = detrend(s, "hp", lamb=lamb, one_sided=True, show=False)["trend"]
        rev = (trend - rt).iloc[-m_end:]
        # real-time (data up to t) vs final (full sample) trend: the revision the latest values will undergo
        out["end_revision"] = {"typical_revision": float((trend - rt).iloc[n // 3: 2 * n // 3].abs().mean()),
                               "revision_to_date_last_window": float(rev.abs().mean()),
                               "cycle_sd": float(cycle.std()), "window": m_end}
    if show:
        print(f"\nDetrend ({method}{', one-sided' if one_sided else ''}; n = {n})")
        print(pd.DataFrame({"y": s, "trend": trend, "cycle": cycle}).tail(6).to_string(float_format=_fmt))
        if "end_revision" in out:
            er = out["end_revision"]
            print(f"End-point revision: the real-time trend differs from the final one by {er['typical_revision']:.4f} "
                  f"on average (middle third), against a cycle SD of {er['cycle_sd']:.4f}; the last values will move "
                  f"by about that much as data arrive")
        for w in warn:
            print("Note:", w)
    return _quiet.tell(out, show, "ts_univariate.detrend")


# =============================================================================
# Unit roots
# =============================================================================
def _adf_design(y: np.ndarray, p: int, trend: str):
    dy = np.diff(y)
    T = len(dy) - p
    cols = [y[p:-1]]
    for i in range(1, p + 1):
        cols.append(dy[p - i:len(dy) - i])
    if trend in ("c", "ct"):
        cols.append(np.ones(T))
    if trend == "ct":
        cols.append(np.arange(p + 1, p + 1 + T, dtype=float))
    return dy[p:], np.column_stack(cols)


def _adf_stat(y: np.ndarray, p: int, trend: str) -> tuple[float, np.ndarray]:
    target, X = _adf_design(y, p, trend)
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ target
    e = target - X @ b
    s2 = e @ e / (len(target) - X.shape[1])
    se = np.sqrt(s2 * np.diag(XtXi))
    return float(b[0] / se[0]), b / se


def adf_lags(y, trend: str = "c", max_lags: int | None = None, rule: str = "aic") -> int:
    """ADF lag order, all candidates compared on the sample of the largest model (max_lags by Schwert:
    12·(n/100)^(1/4)).

    rule='aic' (default) or 'bic': statsmodels' choice. rule='t16' (general-to-specific, Ng-Perron 1995):
    start at max_lags and drop the last lag while its |t| < 1.645. rule='maic' (Ng-Perron 2001 modified AIC on
    OLS-detrended data, Perron-Qu 2007). With the sieve bootstrap of adf_bootstrap, simulations for v2.4.6
    (n = 150) gave: AIC size 6% (2.5% with MA(−0.5) errors) and power 100% against AR(0.5); BIC over-rejects
    with MA errors (10%); t16 and MAIC keep the size but often stop at long lags under stationarity and lose
    power (65–78% against AR(0.5)). Too few lags distort the size; too many cost power."""
    yv = _series(y).to_numpy()
    n = len(yv)
    pmax = max_lags if max_lags is not None else int(np.floor(12 * (n / 100) ** 0.25))
    if rule == "t16":
        for p in range(pmax, 0, -1):
            _, t = _adf_stat(yv[pmax - p:], p, trend)
            if abs(t[p]) >= 1.645:               # coefficient of the last lagged difference
                return p
        return 0
    if rule == "maic":
        if trend == "n":
            yd = yv - 0.0
        else:
            D = np.column_stack([np.ones(n)] + ([np.arange(n, dtype=float)] if trend == "ct" else []))
            yd = yv - D @ np.linalg.lstsq(D, yv, rcond=None)[0]
        dy = np.diff(yd)
        N = len(dy) - pmax
        ylag = yd[pmax:-1]
        best, best_k = np.inf, 0
        for k in range(pmax + 1):
            X = np.column_stack([ylag] + [dy[pmax - i:len(dy) - i] for i in range(1, k + 1)])
            b, e = _ols(dy[pmax:], X)
            s2 = e @ e / N
            tau = b[0] ** 2 * (ylag @ ylag) / s2
            crit = np.log(s2) + 2 * (tau + k) / N
            if crit < best:
                best, best_k = crit, k
        return best_k
    if rule not in ("aic", "bic"):
        raise ValueError("rule must be 'maic', 't16', 'aic' or 'bic'")
    from statsmodels.tsa.stattools import adfuller
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return int(adfuller(yv, maxlag=pmax, regression=trend, autolag=rule.upper())[2])


def adf_bootstrap(y, trend: str = "c", lags: int | None = None, lag_rule: str = "aic", B: int = 999, seed: int = 0,
                  alpha: float = ALPHA, show: bool = True) -> dict:
    """Augmented Dickey-Fuller test of H0: unit root, with a sieve-bootstrap p-value.

    Returns a dict (v2.7.3: keys exact):
      "estimand"       str, "ADF τ (H0: unit root)"
      "statistic"      float, the ADF τ
      "p_bootstrap"    float, the p-value to report
      "p_asymptotic"   float, MacKinnon's, for comparison
      "lags"           int, lags of the ADF regression
      "lag_rule"       str, the rule that chose them, or "given" when lags= was passed
      "trend"          str, "n", "c" or "ct"
      "n", "B"         int
      "bootstrap_critical_values", "asymptotic_critical_values"  dict, keys ["1%", "5%", "10%"]
      "verdict"        str, ends with " at <alpha as a whole percent>" (" at 5%")
      "warnings"       list of str (an AR on the differences that is not stationary)
      "method"         str
    Example (r = the result): r["p_bootstrap"]; r["bootstrap_critical_values"]["5%"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    The statistic is the usual t of γ in Δy_t = [c (+ δt)] + γ y_{t−1} + Σ φ_i Δy_{t−i} + e_t (lags by the
    AIC over a common sample unless given; lag_rule 't16', 'maic' or 'bic' as in adf_lags). Bootstrap under H0 (Park 2003; Chang-Park 2003): fit an AR(p) to Δy, resample
    its centred residuals, rebuild Δy* and y* = cumulated, recompute the statistic B times; p = share of
    bootstrap statistics at or below the observed one. Each replicate uses the lag order chosen on the data. Better size than the asymptotic MacKinnon p-value in
    small samples and with MA errors; it is shown alongside. Not rejecting is not evidence of a unit root:
    unit-root tests have low power against persistent stationary series (simulation.demo_unit_root_power), and
    a break makes a stationary series look I(1) (simulation.demo_break_unit_root). A break test in levels assumes
    stationarity, so run sup_wald on the differences (a break in the drift) or use Zivot-Andrews, which allows a
    break under both hypotheses."""
    from statsmodels.tsa.stattools import adfuller
    s = _series(y)
    yv = s.to_numpy()
    if trend not in ("n", "c", "ct"):
        raise ValueError("trend must be 'n', 'c' or 'ct'")
    p = adf_lags(yv, trend, rule=lag_rule) if lags is None else int(lags)
    tau, _ = _adf_stat(yv, p, trend)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        asym = adfuller(yv, maxlag=p, regression=trend, autolag=None)
    # sieve under H0: Δy_t = μ + Σ a_i Δy_{t-i} + u_t  (μ only with 'ct', where a drift is allowed under H0)
    dy = np.diff(yv)
    if p > 0:
        X = np.column_stack([dy[p - i:len(dy) - i] for i in range(1, p + 1)])
    else:
        X = np.empty((len(dy), 0))
    if trend == "ct":
        X = np.column_stack([np.ones(len(dy) - p), X]) if p > 0 else np.ones((len(dy), 1))
    target = dy[p:]
    a, u = _ols(target, X) if X.shape[1] else (np.zeros(0), target - 0.0)
    u = u - u.mean()
    mu = a[0] if trend == "ct" else 0.0
    phi = a[1:] if trend == "ct" else a
    warn = []
    if p and np.any(np.abs(np.roots(np.r_[1, -phi])) >= 1):
        warn.append("the AR fitted to the differences is not stationary (the series may be I(2)): the bootstrap "
                    "p-value is unreliable; test the differences")
    rng = np.random.default_rng(seed)
    n_dy = len(dy)
    burn = 50
    taus = np.empty(B)
    for b in range(B):
        e = rng.choice(u, size=n_dy + burn, replace=True)
        d = np.zeros(n_dy + burn)
        for t_ in range(n_dy + burn):
            ar = sum(phi[i] * d[t_ - 1 - i] for i in range(p) if t_ - 1 - i >= 0)
            d[t_] = mu + ar + e[t_]
        ystar = np.concatenate([[yv[0]], yv[0] + np.cumsum(d[burn:])])
        taus[b] = _adf_stat(ystar, p, trend)[0]
    p_boot = float((np.sum(taus <= tau) + 1) / (B + 1))
    crit = {f"{q:.0%}": float(np.quantile(taus, q)) for q in (0.01, 0.05, 0.10)}
    verdict = ("rejects the unit root: evidence that the series is stationary" + (" around a trend" if trend == "ct" else "")
               if p_boot < alpha else
               "does not reject the unit root (not evidence that there is one: low power; check KPSS, breaks and the plot)")
    out = {"estimand": "ADF τ (H0: unit root)", "statistic": tau, "p_bootstrap": p_boot, "p_asymptotic": float(asym[1]),
           "lags": p, "lag_rule": lag_rule if lags is None else "given", "trend": trend, "n": len(yv), "B": B,
           "bootstrap_critical_values": crit, "asymptotic_critical_values": asym[4], "verdict": verdict + f" at {alpha:.0%}",
           "warnings": warn, "method": "ADF with sieve bootstrap under H0"}
    if show:
        print(f"\nADF (trend '{trend}', {p} lags by {out['lag_rule']}, n = {len(yv)}): τ = {tau:.3f}")
        print(f"p bootstrap (B = {B}) = {p_boot:.4f}; p asymptotic (MacKinnon) = {asym[1]:.4f}")
        print("Bootstrap critical values: " + ", ".join(f"{k} {v:.3f}" for k, v in crit.items()))
        print("→", out["verdict"])
        for w in warn:
            print("Warning:", w)
    return _quiet.tell(out, show, "ts_univariate.adf_bootstrap")


# =============================================================================
# Forecasting with bootstrap intervals
# =============================================================================
def _fit_ar(yv: np.ndarray, p: int):
    X = np.column_stack([np.ones(len(yv) - p)] + [yv[p - i:len(yv) - i] for i in range(1, p + 1)])
    b, e = _ols(yv[p:], X)
    return b, e


def _future_index(index: pd.Index, h: int) -> pd.Index:
    """Labels for the h periods after the last one: dates or periods continue the calendar, integer labels
    (years, say) continue their step, anything else becomes 1..h after the last position."""
    if isinstance(index, pd.PeriodIndex):
        return pd.PeriodIndex([index[-1] + k for k in range(1, h + 1)])
    if isinstance(index, pd.DatetimeIndex):
        freq = index.freq or (pd.infer_freq(index) if len(index) >= 3 else None)
        if freq is not None:
            return pd.date_range(index[-1], periods=h + 1, freq=freq)[1:]
    elif pd.api.types.is_integer_dtype(index) and len(index) >= 2:
        steps = np.diff(np.asarray(index[-3:]))
        if (steps == steps[0]).all() and steps[0] > 0:
            return pd.Index(index[-1] + steps[0] * np.arange(1, h + 1))
    return pd.Index([f"T+{k}" for k in range(1, h + 1)])


def _shrink_to_stationary(coef: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Kilian (1998): subtract the bias from the AR slopes, shrinking the correction until the roots are
    stationary."""
    delta = 1.0
    while delta > 0:
        c = coef - delta * bias
        if not len(c) or np.all(np.abs(np.roots(np.r_[1, -c])) < 1):
            return c
        delta -= 0.01
    return coef


def ar_bootstrap_forecast(y, h: int = 8, p: int | None = None, max_p: int = 8, B: int = 999, alpha: float = ALPHA,
                          bias_correct: bool = True, seed: int = 0, show: bool = True) -> dict:
    """h-step forecasts of a stationary AR(p) with constant, with bootstrap prediction intervals.

    p by BIC (0 to max_p, common sample) unless given. Each bootstrap replicate rebuilds a series from the AR and
    resampled residuals (rescaled by sqrt((n − p)/(n − 2p − 1)), Stine 1987), re-estimates the coefficients on
    it (parameter uncertainty), and forecasts from the actual last p observations with those coefficients and
    future resampled shocks (Thombs-Schucany 1990). OLS slopes of an AR are biased toward zero in short samples,
    which makes bootstrap paths revert too fast and the intervals too narrow; with bias_correct=True (Kilian
    1998, bootstrap-after-bootstrap) a first bootstrap estimates that bias, the series are generated from the
    corrected slopes and each re-estimate is corrected the same way (shrunk to stay stationary). The point
    forecast is the plain OLS one. The analytic interval uses σ̂²Σψ_j² with normal errors and treats the
    coefficients as known. In short samples both intervals undercover; compare them, and check coverage by
    rolling origin (forecasting.rolling_origin). Difference an I(1) series first."""
    s = _series(y)
    yv = s.to_numpy()
    n = len(yv)
    if p is None:
        bics = {}
        for pp in range(0, max_p + 1):
            b_, e_ = _fit_ar(yv[max_p - pp:], pp)
            T = len(e_)
            bics[pp] = T * np.log(e_ @ e_ / T) + (pp + 1) * np.log(T)
        p = min(bics, key=bics.get)
    b, e = _fit_ar(yv, p)
    if p and np.any(np.abs(np.roots(np.r_[1, -b[1:]])) >= 1):
        raise ValueError("the fitted AR has a unit or explosive root: difference the series first")
    sigma = np.sqrt(e @ e / (len(e) - p - 1))
    mean_y = b[0] / (1 - b[1:].sum()) if p else b[0]

    def path(coef, last, shocks):
        hist = list(last)
        out_ = []
        for t_ in range(len(shocks)):
            v = coef[0] + sum(coef[1 + i] * hist[-1 - i] for i in range(p)) + shocks[t_]
            hist.append(v)
            out_.append(v)
        return np.array(out_)
    point = path(b, yv[-p:] if p else [], np.zeros(h))
    psi = np.zeros(h)
    psi[0] = 1.0
    for j in range(1, h):
        psi[j] = sum(b[1 + i] * psi[j - 1 - i] for i in range(min(p, j)))
    se_an = sigma * np.sqrt(np.cumsum(psi ** 2))
    z = stats.norm.ppf(1 - alpha / 2)
    rng = np.random.default_rng(seed)
    infl = np.sqrt((n - p) / max(n - 2 * p - 1, 1))
    ec = (e - e.mean()) * infl
    burn = 100

    def refit(coef):
        ystar = path(coef, yv[:p] if p else [], rng.choice(ec, size=n + burn))[-n:]
        return _fit_ar(ystar, p)[0]

    def with_mean(slopes):                        # keep the sample mean when the slopes change
        return np.r_[mean_y * (1 - slopes.sum()), slopes]
    bias = np.zeros(p)
    gen = b
    if bias_correct and p:
        draws = np.array([refit(b)[1:] for _ in range(min(B, 499))])
        bias = draws.mean(axis=0) - b[1:]
        gen = with_mean(_shrink_to_stationary(b[1:], bias))
    sims = np.empty((B, h))
    for r in range(B):
        bs = refit(gen)
        if p:
            sl = _shrink_to_stationary(bs[1:], bias) if bias_correct else bs[1:]
            if np.any(np.abs(np.roots(np.r_[1, -sl])) >= 1):
                sl = gen[1:]                       # explosive draw: keep the generating slopes
            # keep the replicate's implied mean c*/(1 − Σφ*) when its slopes are corrected
            m_star = bs[0] / (1 - bs[1:].sum()) if abs(1 - bs[1:].sum()) > 1e-8 else mean_y
            bs = np.r_[m_star * (1 - sl.sum()), sl]
        sims[r] = path(bs, yv[-p:] if p else [], rng.choice(ec, size=h))
    tab = pd.DataFrame({"forecast": point, "boot_low": np.quantile(sims, alpha / 2, axis=0),
                        "boot_high": np.quantile(sims, 1 - alpha / 2, axis=0),
                        "analytic_low": point - z * se_an, "analytic_high": point + z * se_an},
                       index=_future_index(s.index, h))
    tab.index.name = "period"
    out = {"table": tab, "p": p, "coef": b, "sigma": sigma, "n": n, "B": B, "level": 1 - alpha,
           "bias_correction": pd.Series(-bias, index=[f"ar.L{i}" for i in range(1, p + 1)], dtype=float),
           "method": "AR(p) by OLS; bootstrap intervals with re-estimation"
                     + (" and Kilian bias correction" if bias_correct and p else "")}
    if show:
        print(f"\nAR({p}) forecasts, {1 - alpha:.0%} intervals (bootstrap B = {B} vs analytic normal), n = {n}")
        print(tab.to_string(float_format=_fmt))
    return out


# =============================================================================
# Structural breaks
# =============================================================================
def _chow_F(yv, X, k, trim_lo, trim_hi):
    n = len(yv)
    b0, e0 = _ols(yv, X)
    ssr0 = e0 @ e0
    Fs = np.full(n, np.nan)
    for tb in range(trim_lo, trim_hi + 1):
        D = (np.arange(n) >= tb).astype(float)[:, None]
        Xb = np.column_stack([X, X * D])
        b1, e1 = _ols(yv, Xb)
        ssr1 = e1 @ e1
        Fs[tb] = ((ssr0 - ssr1) / k) / (ssr1 / (n - 2 * k))
    return Fs


def _break_verdict(p_sup: float, p_cusum: float, alpha: float, date) -> str:
    verdict = ((f"evidence of a break (most likely at {date})" if p_sup < alpha else
                "no evidence of a single break at an unknown date (not proof of stability)") + f" at {alpha:.0%}")
    if p_sup >= alpha and p_cusum < alpha:
        verdict += (f"; but the OLS-CUSUM rejects stability (p = {p_cusum:.4f}): the parameters may change gradually "
                    "or in several steps; look at the recursive coefficients and do not report the series as stable")
    return verdict


def sup_wald(y, X=None, trim: float = 0.15, B: int = 499, ar_max: int = 4, seed: int = 0, alpha: float = ALPHA,
             show: bool = True) -> dict:
    """Test for one break at an unknown date in y = Xβ + u (X = constant only: a break in the mean).

    Returns a dict (v2.7.3: keys exact):
      "estimand"       str, "sup-F (H0: no break)"
      "statistic"      float, the sup-F
      "p_bootstrap"    float, its p-value
      "break_date"     the index label of the maximum (meaningless without evidence of a break)
      "break_position" int, its position in F_path's index, which is y's without leading and trailing NaN (y.diff()
                       starts with one: there it is one less than the position in y)
      "F_path"         Series, the Chow F at each date, indexed like y without its leading and trailing NaN (NaN
                       outside the trimmed window)
      "cusum"          dict, keys ["statistic", "p", "scale", "statistic_iid", "p_iid"] (OLS-CUSUM with the long-run
                       SD; the _iid pair is the classical one)
      "recursive_coefficients"  DataFrame indexed by date, one column per coefficient: "const", then X's names
                       (only X's names when X already contains a constant)
      "sieve_ar_order" int
      "trim"           float, as passed
      "n", "B"         int
      "bootstrap_critical_values"  dict, keys ["10%", "5%", "1%"]
      "verdict"        str
      "warnings"       list of str (unit root, date at the edge of the window, X already has a constant)
      "method"         str
    Example (r = the result): r["p_bootstrap"]; r["break_date"]; r["cusum"]["p"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Andrews (1993) sup-F: the Chow F for a change in all coefficients at each date in the middle 1 − 2·trim of
    the sample; its maximum has a non-standard distribution, so the p-value comes from a sieve bootstrap under
    H0 (no break): fit an AR(p) by BIC to the residuals of the full-sample regression, rebuild errors from
    resampled AR residuals, add them to the fitted values and recompute sup-F B times. Also the OLS-CUSUM test
    (Ploberger-Krämer) scaled by the long-run SD from the same AR, and the recursive coefficients, for gradual
    change. When the sup-F does not reject but the CUSUM does, the verdict says so. The date of the maximum is the
    break-date estimate; with no evidence of a break, it means nothing."""
    from statsmodels.stats.diagnostic import breaks_cusumolsresid
    s = _series(y)
    yv = s.to_numpy()
    n = len(yv)
    if X is None:
        Xv = np.ones((n, 1))
        names = ["const"]
    else:
        Xd = pd.DataFrame(X)
        y0 = pd.Series(y)
        if Xd.index.equals(y0.index) or s.index.isin(Xd.index).all() and not isinstance(X, np.ndarray):
            Xd = Xd.loc[s.index]
        elif len(Xd) == len(y0):                  # no shared labels: align by position with y as given
            Xd = Xd.set_axis(y0.index).loc[s.index]
        else:
            raise ValueError("X must have y's index or the same number of rows as y")
        Xd = Xd.astype(float)
        if Xd.isna().any().any():
            raise ValueError("missing values in X")
        Xv = np.column_stack([np.ones(n), Xd.to_numpy()])
        names = ["const"] + list(Xd.columns)
    pre_warn = []
    # ranks on column-normalised matrices: a regressor in large raw units (nominal GDP, 1e13) would otherwise make
    # the constant look numerically redundant
    norms = np.linalg.norm(Xv, axis=0)
    Zv = Xv / np.where(norms > 0, norms, 1.0)
    rank = np.linalg.matrix_rank(Zv)
    if rank < Xv.shape[1]:
        # A full set of dummies (12 months, say) already spans the constant: the design would be rank deficient
        # and the Chow F would use the wrong number of restrictions (v2.4.6.2, found in the IPCA validation).
        if np.linalg.matrix_rank(Zv[:, 1:]) == rank == Xv.shape[1] - 1:
            Xv, names = Xv[:, 1:], names[1:]
            pre_warn.append("X already contains a constant (for example a full set of dummies): no extra constant "
                            "was added")
        else:
            raise ValueError("the columns of X are collinear (with each other or with the constant): drop the "
                             "redundant ones")
    k = Xv.shape[1]
    lo, hi = int(np.floor(trim * n)), int(np.ceil((1 - trim) * n)) - 1
    if hi - lo < 5 or lo < k + 1:
        raise ValueError("sample too short for this trimming")
    Fs = _chow_F(yv, Xv, k, lo, hi)
    supF = float(np.nanmax(Fs))
    tb = int(np.nanargmax(Fs))
    b0, u = _ols(yv, Xv)
    # Sieve fitted to the residuals under H0 (no break). Residuals of the model with the break at the argmax date
    # absorb low-frequency variation and understate persistence: tried in v2.4.6.1 and rejected, the size under
    # AR(0.8) errors rose to 12% at n = 150 and 24% at n = 60. The price of the H0 sieve is some power when a
    # real break is present (the break looks like persistence).
    # sieve order by BIC, every candidate on the common sample u[ar_max:] (otherwise the comparison depends on
    # the units of y), then re-fitted on all the residuals it can use
    T_c = len(u) - ar_max
    bics = []
    for pp in range(0, ar_max + 1):
        Z = (np.column_stack([u[ar_max - i:len(u) - i] for i in range(1, pp + 1)]) if pp
             else np.empty((T_c, 0)))
        r_ = u[ar_max:] - (Z @ _ols(u[ar_max:], Z)[0] if pp else 0.0)
        bics.append(T_c * np.log(r_ @ r_ / T_c) + pp * np.log(T_c))
    pp = int(np.argmin(bics))
    if pp:
        a, r = _ols(u[pp:], np.column_stack([u[pp - i:len(u) - i] for i in range(1, pp + 1)]))
    else:
        a, r = np.zeros(0), u.copy()
    r = r - r.mean()
    warn = list(pre_warn)
    # Is y possibly I(1)? A break test in levels assumes stationarity. Without regressors: Zivot-Andrews (unit root
    # against stationarity with one break), so that a real break does not trigger the warning; with regressors:
    # the persistence of the residuals of the model with the break.
    root = float(np.max(np.abs(np.roots(np.r_[1, -a])))) if pp else 0.0
    unit_root_like, why = False, ""
    if X is None:
        try:
            from arch.unitroot import ZivotAndrews
            za_p = float(ZivotAndrews(yv, trend="c").pvalue)
            unit_root_like, why = za_p > 0.10, f"Zivot-Andrews does not reject a unit root, p = {za_p:.2f}"
        except Exception:                       # arch missing or ZA failing: fall back on the residual root
            unit_root_like, why = root > 0.9, f"largest AR root of the residuals {root:.2f}"
    else:
        unit_root_like, why = root > 0.9, f"largest AR root of the residuals {root:.2f}"
    if unit_root_like:
        warn.append(f"y may have a unit root ({why}): a break test in levels assumes a stationary series, and a "
                    "random walk looks like a series with breaks; test the differences or use a unit-root test that "
                    "allows a break (Zivot-Andrews)")
    rng = np.random.default_rng(seed)
    fitted = Xv @ b0
    sups = np.empty(B)
    burn = 50
    for bb in range(B):
        eps = rng.choice(r, size=n + burn)
        ustar = np.zeros(n + burn)
        for t_ in range(n + burn):
            ustar[t_] = eps[t_] + sum(a[i] * ustar[t_ - 1 - i] for i in range(pp) if t_ - 1 - i >= 0)
        sups[bb] = np.nanmax(_chow_F(fitted + ustar[burn:], Xv, k, lo, hi))
    p_boot = float((np.sum(sups >= supF) + 1) / (B + 1))
    # OLS-CUSUM scaled by the long-run SD of the errors (from the same sieve), not the iid SD: with AR errors the
    # iid version rejects stability most of the time (AR(0.6), n = 320: 62% at 5%). Same limiting distribution
    # (sup of a Brownian bridge, Kolmogorov).
    lr_sd = float(np.sqrt(r @ r / max(len(r) - pp, 1)) / abs(1 - a.sum())) if pp else float(np.sqrt(u @ u / (n - k)))
    cus_stat = float(np.max(np.abs(np.cumsum(u))) / (lr_sd * np.sqrt(n)))
    cus_p = float(stats.kstwobign.sf(cus_stat))
    cus_iid, cus_iid_p, _ = breaks_cusumolsresid(u, ddof=k)
    rec = []
    for t_ in range(max(k + 5, lo // 2), n + 1):
        b_t, _ = _ols(yv[:t_], Xv[:t_])
        rec.append(b_t)
    rec = pd.DataFrame(rec, columns=names, index=s.index[max(k + 5, lo // 2) - 1:n])
    date = s.index[tb]
    verdict = _break_verdict(p_boot, cus_p, alpha, date)
    edge = max(2, int(round(0.02 * n)))
    if p_boot < alpha and (tb - lo < edge or hi - tb < edge):
        side = "end" if hi - tb < edge else "start"
        warn.append(f"the estimated date is at the {side} of the searched window ({trim:.0%} trimming): the {side} of "
                    f"the sample differs from the rest, but the date is imprecise and the {'last' if side == 'end' else 'first'} "
                    "regime is short; "
                    + ("for a break near the end use an end-of-sample test (Andrews 2003) or wait for more data"
                       if side == "end" else "check the first observations for data problems"))
    out = {"estimand": "sup-F (H0: no break)", "statistic": supF, "p_bootstrap": p_boot, "break_date": date,
           "break_position": tb, "F_path": pd.Series(Fs, index=s.index), "cusum": {"statistic": cus_stat,
           "p": cus_p, "scale": "long-run SD (sieve)", "statistic_iid": float(cus_iid), "p_iid": float(cus_iid_p)}, "recursive_coefficients": rec, "sieve_ar_order": pp, "trim": trim, "n": n, "B": B,
           "bootstrap_critical_values": {f"{q:.0%}": float(np.quantile(sups, 1 - q)) for q in (0.10, 0.05, 0.01)},
           "verdict": verdict,
           "warnings": warn, "method": "Andrews sup-F with sieve bootstrap; OLS-CUSUM with long-run variance"}
    if show:
        print(f"\nsup-F test for one break (trim {trim:.0%}, k = {k}, n = {n}): sup-F = {supF:.3f} at {date}")
        print(f"p bootstrap (B = {B}, sieve AR({pp})) = {p_boot:.4f}; OLS-CUSUM (long-run SD) = {cus_stat:.3f}, "
              f"p = {cus_p:.4f}")
        print("→", out["verdict"])
        for w in warn:
            print("Warning:", w)
    return _quiet.tell(out, show, "ts_univariate.sup_wald")


# =============================================================================
# Long memory
# =============================================================================
def _periodogram(x: np.ndarray, m: int):
    n = len(x)
    xc = x - x.mean()
    j = np.arange(1, m + 1)
    lam = 2 * np.pi * j / n
    f = np.fft.fft(xc)
    I = (np.abs(f[1:m + 1]) ** 2) / (2 * np.pi * n)
    return lam, I


def _d_gph(x: np.ndarray, m: int) -> float:
    lam, I = _periodogram(x, m)
    reg = -2 * np.log(2 * np.sin(lam / 2))
    b, _ = _ols(np.log(I), np.column_stack([np.ones(m), reg]))
    return float(b[1])


def _d_lw(x: np.ndarray, m: int) -> float:
    lam, I = _periodogram(x, m)
    loglam = np.mean(np.log(lam))

    def R(d):
        return np.log(np.mean(lam ** (2 * d) * I)) - 2 * d * loglam
    return float(optimize.minimize_scalar(R, bounds=(-0.49, 1.49), method="bounded").x)


def long_memory(y, power_gph: float = 0.5, power_lw: float = 0.65, alpha: float = ALPHA,
                short_memory_check: bool = True, B: int = 199, max_ar: int = 8, seed: int = 0,
                show: bool = True) -> dict:
    """Fractional integration order d of a series (y ~ (1 − L)^{−d}·short-memory).

    GPH (Geweke-Porter-Hudak 1983): regress log I(λ_j) on −2·log(2 sin(λ_j/2)) for the first m = n^0.5
    Fourier frequencies; SE = π/sqrt(24 m). Local Whittle (Robinson 1995): minimise
    log(mean(λ_j^{2d} I_j)) − 2d·mean(log λ_j) over m = n^0.65 frequencies; SE = 1/(2 sqrt(m)), more efficient.
    d ≈ 0: short memory; 0 < d < 0.5: stationary long memory (hyperbolic ACF decay; ARFIMA); 0.5 ≤ d < 1:
    non-stationary but mean-reverting; d ≈ 1: unit root. The bandwidth trades bias (short-run dynamics leak in
    as m grows) against variance; compare both estimators and a few bandwidths.

    Short-run persistence biases both estimators upward: an AR(1) with φ = 0.6 and n = 320 gives a local
    Whittle d near 0.2 on average. With short_memory_check=True (v2.4.6.1) an AR(p) with short memory is fitted
    (p by BIC up to max_ar), B series are simulated from it with resampled residuals, and the p-value is the
    share of simulated d at or above the observed one. A positive d is read as long memory only when short
    memory is rejected; otherwise the reading says that d is what short-run persistence alone produces. The
    check runs only when 0 < d < 0.5 and the fitted AR is not near a unit root (a non-stationary reading is never
    overridden). It is conservative (simulated for v2.4.6.1: about 1 in 100 AR(1) series with φ = 0.6, n = 320,
    read as long memory) and has modest power: ARFIMA d = 0.35 was detected in about 25% of samples of 320 and
    40–50% of 1,000, d = 0.3 in about 70% of 2,000. "No evidence beyond short memory" is not proof of short memory."""
    s = _series(y)
    x = s.to_numpy()
    n = len(x)
    z = stats.norm.ppf(1 - alpha / 2)
    m1 = int(np.floor(n ** power_gph))
    d_gph, se_gph = _d_gph(x, m1), float(np.pi / np.sqrt(24 * m1))
    m2 = int(np.floor(n ** power_lw))
    d_lw, se_lw = _d_lw(x, m2), float(1 / (2 * np.sqrt(m2)))
    tab = pd.DataFrame({"d": [d_gph, d_lw], "se": [se_gph, se_lw], "bandwidth_m": [m1, m2]},
                       index=["GPH", "local Whittle"])
    tab["ci_low"], tab["ci_high"] = tab["d"] - z * tab["se"], tab["d"] + z * tab["se"]

    def read(d, se):
        if d <= -0.489:
            return ("d at the lower edge of the search range (−0.49): strongly anti-persistent, typically an "
                    "over-differenced series; the estimate itself is not reliable")
        if d >= 1.489:
            return "d at the upper edge of the search range (1.49): difference the series and estimate again"
        if d + z * se < 0:
            return "anti-persistent (d < 0): often a sign of over-differencing"
        if d - z * se > 0 and d + z * se < 0.5:
            return "stationary long memory (0 < d < 0.5)"
        if d + z * se < 0.5 and d - z * se <= 0:
            return "no evidence of long memory (d compatible with 0)"
        if d - z * se >= 0.5:
            return "non-stationary (d ≥ 0.5): difference or model as I(d)"
        return "d not pinned down between short memory, long memory and non-stationarity"
    reading = read(d_lw, se_lw)
    sm = None
    if short_memory_check and 0 < d_lw < 0.5:
        xc = x - x.mean()
        pmax = min(max_ar, n // 10)
        bics = {}
        for pp in range(0, pmax + 1):
            _, e_ = _fit_ar(xc[pmax - pp:], pp)
            T = len(e_)
            bics[pp] = T * np.log(e_ @ e_ / T) + (pp + 1) * np.log(T)
        p_ar = min(bics, key=bics.get)
        coef, e = _fit_ar(xc, p_ar)
        phi = coef[1:]
        if p_ar and np.any(np.abs(np.roots(np.r_[1, -phi])) >= 0.95):
            sm = {"note": "the AR fitted to the series is near a unit root (largest root ≥ 0.95): short-memory check "
                          "skipped; test for a unit root first"}
        else:
            rng = np.random.default_rng(seed)
            ec = e - e.mean()
            burn = 200
            d_sim_lw, d_sim_gph = np.empty(B), np.empty(B)
            for b in range(B):
                u = rng.choice(ec, size=n + burn)
                z_ = np.zeros(n + burn)
                for t_ in range(n + burn):
                    z_[t_] = u[t_] + sum(phi[i] * z_[t_ - 1 - i] for i in range(p_ar) if t_ - 1 - i >= 0)
                xs = z_[burn:]
                d_sim_lw[b], d_sim_gph[b] = _d_lw(xs, m2), _d_gph(xs, m1)
            p_lw = float((np.sum(d_sim_lw >= d_lw) + 1) / (B + 1))
            p_g = float((np.sum(d_sim_gph >= d_gph) + 1) / (B + 1))
            sm = {"ar_order": p_ar, "ar_coef": phi, "B": B, "mean_d_lw_under_short_memory": float(d_sim_lw.mean()),
                  "mean_d_gph_under_short_memory": float(d_sim_gph.mean()), "p_local_whittle": p_lw, "p_gph": p_g}
            if p_lw >= alpha and reading.startswith(("stationary long memory", "d not pinned")):
                reading = (f"d = {d_lw:.3f} is what short-run persistence alone produces: an AR({p_ar}) with short memory "
                           f"gives d ≥ observed in {p_lw:.0%} of simulations (mean {d_sim_lw.mean():.3f}); "
                           "no evidence of long memory beyond it")
            elif reading.startswith("stationary long memory"):
                reading += f", beyond what an AR({p_ar}) produces (p = {p_lw:.3f})"
    out = {"table": tab, "d_gph": d_gph, "d_local_whittle": d_lw, "reading": reading, "short_memory_check": sm,
           "n": n, "method": "GPH log-periodogram and local Whittle"
                             + ("; AR(p) parametric bootstrap under short memory" if sm and "B" in sm else "")}
    if show:
        print(f"\nFractional d (n = {n})")
        print(tab.to_string(float_format=_fmt))
        if sm and "B" in sm:
            print(f"Short-memory check: AR({sm['ar_order']}) fitted, {B} simulated series; mean d under short memory "
                  f"LW {sm['mean_d_lw_under_short_memory']:.3f}, GPH {sm['mean_d_gph_under_short_memory']:.3f}; "
                  f"P(d ≥ observed): LW {sm['p_local_whittle']:.3f}, GPH {sm['p_gph']:.3f}")
        elif sm:
            print("Short-memory check:", sm["note"])
        print("→ local Whittle:", out["reading"])
    return out


def frac_diff(y, d: float) -> pd.Series:
    """(1 − L)^d y with weights w_0 = 1, w_j = w_{j−1}(j − 1 − d)/j, truncated at the start of the sample
    (expanding window). Negative d integrates."""
    s = _series(y)
    x = s.to_numpy()
    n = len(x)
    w = np.ones(n)
    for j in range(1, n):
        w[j] = w[j - 1] * (j - 1 - d) / j
    out = np.array([w[:t + 1][::-1] @ x[:t + 1] for t in range(n)])
    return pd.Series(out, index=s.index, name=f"fracdiff_{d:.3f}")


def arfima(y, order=(1, 0), d: float | None = None, show: bool = True) -> dict:
    """Two-step ARFIMA(p, d, q): d by local Whittle (unless given), then ARMA(p, q) with a constant on the
    fractionally differenced series (the first 10% of observations, where the truncated filter is poor, are
    dropped). The SEs of the ARMA part treat d as known.
    Initial condition (v2.12.8): the ARMA step is statsmodels' exact likelihood, which treats its first value as a
    draw from the stationary distribution. Dropping the first 10% moves that first value, not the assumption:
    when the first value kept is far from the mean (after a crisis, a break, a hand-picked start), the estimate can be
    pulled toward more persistence; also fit it conditional on the first values (OLS on the lags) or from a later
    start, and report both if they differ."""
    from statsmodels.tsa.arima.model import ARIMA
    s = _series(y)
    lm = long_memory(s, short_memory_check=False, show=False) if d is None else None
    dd = lm["d_local_whittle"] if d is None else float(d)
    fd = frac_diff(s - s.mean(), dd)
    cut = int(0.1 * len(fd))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(fd.iloc[cut:].to_numpy(), order=(order[0], 0, order[1]), trend="c").fit()
    out = {"d": dd, "d_source": "local Whittle" if d is None else "given", "arma": fit, "params": fit.params,
           "bse": fit.bse, "long_memory": lm, "n_used": len(fd) - cut}
    if show:
        print(f"\nARFIMA({order[0]}, d, {order[1]}): d = {dd:.4f} ({out['d_source']}); ARMA on (1 − L)^d y, "
              f"n = {out['n_used']}")
        print(pd.DataFrame({"coef": fit.params, "se": fit.bse}, index=fit.param_names).to_string(float_format=_fmt))
    return out


# =============================================================================
# Forecast combination
# =============================================================================
def combine_forecasts(actual, forecasts: pd.DataFrame, method: str = "equal", train_end=None, show: bool = True) -> dict:
    """Combine competing forecasts of the same target and evaluate the combination out of sample.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    forecasts: one column per model, aligned with actual (target-dated). Weights are estimated on the rows up
    to train_end (default: first half) and the RMSE/MAE of every model and of the combination are reported on
    the rows after it. method: 'equal' (default; the "forecast combination puzzle": hard to beat because
    estimated weights are noisy), 'inverse_mse', 'min_variance' (Bates-Granger with the matrix of mean squared
    errors, so a biased forecast is penalised; can give negative weights), 'granger_ramanathan' (regression of y on the forecasts with weights summing to 1)."""
    a = pd.Series(actual).astype(float)
    F = pd.DataFrame(forecasts).astype(float)
    df = pd.concat([a.rename("_y"), F], axis=1).dropna()
    if len(df) < 10:
        raise ValueError("too few rows with the target and every forecast")
    if train_end is None:
        cut = len(df) // 2
    else:
        cut = int((df.index <= train_end).sum())
    tr, te = df.iloc[:cut], df.iloc[cut:]
    if len(tr) < 5 or len(te) < 5:
        raise ValueError("the training and evaluation windows need at least 5 rows each")
    E = tr[F.columns].to_numpy() - tr[["_y"]].to_numpy()
    k = F.shape[1]
    if method == "equal":
        w = np.full(k, 1 / k)
    elif method == "inverse_mse":
        inv = 1 / np.mean(E ** 2, axis=0)
        w = inv / inv.sum()
    elif method == "min_variance":
        # Bates-Granger with the matrix of mean squared errors, E'E/T (not the centred covariance, which would
        # reward a biased but steady forecast)
        S = E.T @ E / len(E)
        w = np.linalg.solve(S, np.ones(k)) if k > 1 else np.ones(1)
        w = w / w.sum()
    elif method == "granger_ramanathan":
        Xf = tr[F.columns].to_numpy()
        yv = tr["_y"].to_numpy()
        # constrained LS: y − f_k = Σ_{j<k} w_j (f_j − f_k), w_k = 1 − Σ w_j
        Z = Xf[:, :-1] - Xf[:, [-1]]
        wj, _ = _ols(yv - Xf[:, -1], Z)
        w = np.r_[wj, 1 - wj.sum()]
    else:
        raise ValueError("method must be 'equal', 'inverse_mse', 'min_variance' or 'granger_ramanathan'")
    weights = pd.Series(w, index=F.columns, name="weight")
    comb_te = te[F.columns].to_numpy() @ w
    rows = {}
    for c in F.columns:
        e = te[c] - te["_y"]
        rows[c] = {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e)))}
    e = comb_te - te["_y"].to_numpy()
    rows[f"combination ({method})"] = {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e)))}
    tab = pd.DataFrame(rows).T
    best = tab.drop(index=f"combination ({method})")["rmse"].idxmin()
    warn = []
    if method in ("min_variance", "granger_ramanathan") and (w < 0).any():
        warn.append("negative weights: estimated weights are noisy; compare with method='equal'")
    out = {"weights": weights, "evaluation": tab, "best_single": best, "n_train": len(tr), "n_test": len(te),
           "combined_forecast": pd.Series(df[F.columns].to_numpy() @ w, index=df.index, name="combination"),
           "warnings": warn}
    if show:
        print(f"\nForecast combination ({method}); weights from {len(tr)} rows, evaluated on the next {len(te)}")
        print(weights.to_string(float_format=_fmt))
        print(tab.to_string(float_format=_fmt))
        for wn in warn:
            print("Warning:", wn)
    return _quiet.tell(out, show, "ts_univariate.combine_forecasts")
