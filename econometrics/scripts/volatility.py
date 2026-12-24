"""Volatility: stylized facts of returns, GARCH / GJR / EGARCH with diagnostics, regressors (dummies) in the
variance, and the Engle-Ng sign-bias test (v2.4.7). Reference: volatility.md.

Use as a module:
    import sys; sys.path.insert(0, "<skill folder>/scripts")
    from volatility import *

Functions
    stylized_facts(r)                    mean, SD, skewness, excess kurtosis and Jarque-Bera; Ljung-Box on returns
                                         (classical, and robust to volatility clustering) and on squared returns;
                                         ARCH-LM; leverage correlations corr(r_t, r²_{t+j})
    sign_bias_test(z)                    Engle-Ng (1993) sign and size bias tests on the standardized residuals of
                                         a fitted model (not on returns)
    garch_fit(r, vol)                    GARCH, GJR (threshold) or EGARCH by arch, with persistence, half-life,
                                         unconditional variance, Ljung-Box on z and z², sign bias, AIC/BIC; with
                                         variance_dummies, a GARCH/GJR whose variance equation has regressors
                                         (day of week, holidays, an event), by its own maximum likelihood with
                                         robust (Bollerslev-Wooldridge) SEs
    news_impact(fit)                     from a garch_fit result: the next period's variance after a fall and after
                                         a rise of the same size, their ratio with a confidence interval (v2.12.2)

Names matter: GJR-GARCH (Glosten-Jagannathan-Runkle) is the threshold GARCH in the variance (TGARCH in
Zakoian's form models the SD); EGARCH (Nelson) models the log-variance and is neither. Returns in % help the
optimiser. Every number comes from the data passed in.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
import _console  # noqa: F401  (Windows-safe console output, see _console.py)
import _quiet

ALPHA = 0.05


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v)


def _fmt_sig(v):
    """v2.12.4: four significant figures, for the tables of garch_fit and news_impact (with returns in decimals ω
    and the variances are ~1e-5 and printed as 0.0000 with _fmt)"""
    return f"{v:.4g}" if isinstance(v, (float, np.floating)) and np.isfinite(v) else str(v)


def _returns(r) -> pd.Series:
    s = pd.Series(r).astype(float).dropna()
    if len(s) < 100:
        raise ValueError("too few returns for volatility models (need at least 100; ideally > 500 daily)")
    return s


# =============================================================================
# Stylized facts
# =============================================================================
def stylized_facts(r, lags: int = 10, leverage_lags: int = 5, alpha: float = ALPHA, show: bool = True) -> dict:
    """The facts to check before modelling the variance of returns.

    Fat tails (excess kurtosis > 0, Jarque-Bera); little autocorrelation in returns (the robust Ljung-Box on r)
    but a lot in squared returns (Ljung-Box on r², ARCH-LM): volatility clustering; negative corr(r_t, r²_{t+j}):
    falls come before higher volatility (leverage, or skewed returns: see below). If r² shows no autocorrelation
    and ARCH-LM does not reject, a constant variance is enough.

    Autocorrelation of the returns (v2.12.2): the table has two rows. "Ljung-Box on r" is the classical statistic,
    kept because other software prints it; it gives each autocorrelation the variance 1/n of independent data and
    its reading only says whether it rejects. "robust Ljung-Box on r" decides the reading: Q = sum over the lags
    of t_k², t_k = sum_t e_tk / sqrt(sum_t e_tk²), e_tk = (r_t - mean)(r_{t-k} - mean), chi2(lags) ("ljung_box_robust":
    statistic, p, lags, t, method; Dalla, Giraitis and Phillips 2022 without cross-lag terms, the t_k of R testcorr
    to 1e-12). Measured (1000 samples per cell, n = 100 to 5000, 5, 10 and 20 lags) without autocorrelation: the
    robust test rejected 3.3% to 7.8% at 5% in eleven designs (iid normal, t(5), t(3); GARCH(1,1) with t(6) or
    skewed innovations, with a mean, near-integrated; GJR; two stochastic volatilities; a break in the variance),
    where the classical one rejected 10% to 97% in those with volatility clustering or the break, more as n grew.
    Power against an AR(1) of 0.10 with GARCH errors: 16% to 23% (n = 500), 44% to 69% (2000), 84% to 96% (5000);
    with iid errors it is the classical test's. What it flags rightly but slightly: a GARCH-in-mean (λ = 0.10)
    has a small true autocorrelation and was rejected 5% to 9%. Not rejecting does not show unpredictable returns.
    Limit (reviews of v2.12.2): with a very skewed series, or one that is mostly exact zeros (a thinly traded
    asset, rare one-sided events, a series that is not a return), the test rejects too often without any
    autocorrelation: up to 100% of independent samples with 90% to 98% of zeros, where the classical test
    rejected 4% to 15%. "ljung_box_robust" has "skew_ratio" (skewness²/√n), "zero_share" and "caution" (True when
    skew_ratio > 0.15 or zero_share > 0.75). "power_note" (v2.12.3) is the sentence printed when the robust test does
    not reject: not evidence of no autocorrelation, and the detectable AR coefficient from a fitted AR's SE is not
    the power of this joint test ("" when it rejects). Since v2.12.17 the sentence gives that number and
    "ar1_mde" holds it (coef, se, mde, power, alpha, test; None when the test rejects): (z_{1-alpha/2} + z_0.80) ×
    the HC3 SE of the AR(1) coefficient, the smallest coefficient its t test would detect with about 80% power
    (73% to 81% measured at the typical printed value, iid and GARCH, n 250 to 2500; 66% to 77% with n 20 to
    200). The note also says when the t test of that coefficient rejects on the sample (the two tests disagree:
    look at lag 1; the row of the robust test then says so too) and, on a series mostly of exact zeros, that the
    number and that t test can both be off (reviews r2 and r3 of v2.12.17). Measured in 220 cells without autocorrelation (iid and GARCH: sparse,
    skewed, with one extreme fall; 1000 samples each, n = 250 to 5000, 5, 10 and 20 lags): the test rejected with
    "caution" False in 0% to 8.0% of the samples of a cell. The caution only qualifies a rejection: the robust
    row's reading then says that the rejection needs confirmation. It never sends to the classical row, because
    one extreme return trips the caution and hides the clustering from the tests on r² (GARCH-t(5) with one fall
    of 10 to 20 SDs, n = 500 to 2500: the classical test rejected 7% to 46% and the robust one 3% to 6%). A robust
    test that does not reject stands, caution or not. The caution was True in 0% to 4% of iid normal, t(5), GARCH
    and stochastic-volatility samples and in 14% to 25% of samples with t(3) tails, where the test holds its level.

    Leverage reading (v2.12.1): "leverage" has corr(r_t, r²_{t+j}), r² being the square of r minus
    its mean, each with a heteroskedasticity-robust SE (the HC3 t of the slope of r²_{t+j} on r_t, which is the
    correlation's t), because with volatility clustering its variance is far above 1/n. "leverage_effect" is a
    one-sided test (left tail, level alpha) that the sum of the leverage_lags correlations is negative: the HC3 t
    of the slope of r²_{t+1} + ... + r²_{t+L} on r_t ("leverage_test": statistic, p, lags, method);
    "leverage_reading" is the sentence printed. Measured (v2.12.1, 1000 samples per cell, n from 100 to 5000):
    with no such correlation it rejected 3.2% to 6.6% at 5% (iid normal and t(5), GARCH(1,1)-t, stochastic
    volatility; 1, 5 and 20 lags; 2.0% to 4.3%, conservative, in a stochastic volatility with skewed shocks),
    where the v2.12.0 rule (some lag below -1.96/sqrt(n)) said "leverage", with 5 lags, in 10% to 13% of iid
    samples and 19% to 62% of the others, more as n grew (79% with 20 lags); a stochastic volatility with
    leverage (corr -0.6) was found in 26% of samples with n = 100, 57% with 500 and 98% with 5000.
    What it does not tell apart: a negative correlation is what a leverage effect produces, and so do skewed
    returns with GARCH dynamics whose response to falls and rises is symmetric (a GARCH(1,1) with innovations of
    skewness -1: "yes" in 9% of samples with n = 100, 26% with 500, 92% with 5000), so confirm an asymmetric
    response with garch_fit's asymmetry_lr (sign_bias_test only on the residuals of a fitted model). Autocorrelated
    returns break its level (6% to 11% with an AR(1) of 0.2, 5% again on the residuals of an AR(1)); when the
    robust Ljung-Box on r rejects (v2.12.2; the classical one before), the reading says that the level does not
    hold and to run the test on the residuals of a model of the mean. leverage_lags: 1 to n/4."""
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    s = _returns(r)
    x = s.to_numpy()
    n = len(x)
    jb = stats.jarque_bera(x)
    lb_r = acorr_ljungbox(x, lags=[lags], return_df=True).iloc[0]
    q_rob, p_rob, t_rob = _robust_q(x, lags)
    # reviews r1 and r2 of v2.12.2: with a very skewed series or one that is mostly exact zeros, the products
    # e_tk are far from normal sums and the robust test can reject too often. The caution qualifies a REJECTION
    # of the robust test and nothing else: it never sends the reader to the classical row (one extreme return
    # trips the skewness trigger and hides the clustering from the tests on r², where the classical row is the
    # wrong one), and a robust test that does not reject stands
    skew_ratio = float(stats.skew(x) ** 2 / np.sqrt(n))
    zero_share = float(np.mean(x == 0))
    why = (([f"a very skewed series for this n (skewness² / √n = {skew_ratio:.2f} > {_SKEW_RATIO_MAX:g})"]
            if skew_ratio > _SKEW_RATIO_MAX else [])
           + ([f"{100 * zero_share:.0f}% of the values are exactly zero"] if zero_share > _ZERO_SHARE_MAX else []))
    skew_caution = bool(why)
    caution = ("; caution: " + " and ".join(why) + ": on such series this test can reject too often, so this "
               "rejection needs confirmation (look at the series; a single extreme return also trips this caution, "
               "and then the rejection stands)" if skew_caution and np.isfinite(p_rob) and p_rob < alpha else "")
    lb_r2 = acorr_ljungbox((x - x.mean()) ** 2, lags=[lags], return_df=True).iloc[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lm, lm_p, _, _ = het_arch(x - x.mean(), nlags=lags)
    if isinstance(leverage_lags, (bool, np.bool_)) or int(leverage_lags) != leverage_lags \
            or not 1 <= leverage_lags <= n // 4:
        raise ValueError(f"leverage_lags must be an integer from 1 to n/4 = {n // 4}")
    leverage_lags = int(leverage_lags)
    # v2.12.1: corr(r_t, r²_{t+j}) is the slope of r²_{t+j} on r_t times sd(r_t)/sd(r²_{t+j}), so its t is the
    # slope's. The SE is heteroskedasticity-robust (HC3): with volatility clustering the variance of these
    # correlations is far above 1/n, and the old ±1.96/sqrt(n) band read "leverage", with 5 lags, in 19% to 62% of
    # GARCH and stochastic volatility samples without it. The squares are of r minus its mean (review r1: with a mean and autocorrelated
    # returns, cov(r_t, r²_{t+j}) has the term 2 mean gamma_j, which is not leverage). The verdict is a one-sided
    # test of the sum of the leverage_lags correlations, not "some lag outside its band".
    s2 = (x - x.mean()) ** 2
    lev, se_l, t_l = {}, {}, {}
    for j in range(1, leverage_lags + 1):
        lev[j] = float(np.corrcoef(x[:-j], s2[j:])[0, 1])
        t_l[j] = _hc3_slope_t(x[:-j], s2[j:])
        se_l[j] = abs(lev[j] / t_l[j]) if t_l[j] != 0 else float("nan")
    L = leverage_lags
    future = sum(s2[j:n - L + j] for j in range(1, L + 1))
    t_sum = _hc3_slope_t(x[:n - L], future)
    p_sum = float(stats.norm.cdf(t_sum))
    facts = pd.DataFrame([
        {"fact": "mean (per period)", "value": float(x.mean()), "p": float(2 * stats.t.sf(abs(x.mean() / (x.std(ddof=1) / np.sqrt(n))), n - 1)),
         "reading": "mean return different from zero" if 2 * stats.t.sf(abs(x.mean() / (x.std(ddof=1) / np.sqrt(n))), n - 1) < alpha else "mean not different from zero"},
        {"fact": "SD (per period)", "value": float(x.std(ddof=1)), "p": np.nan, "reading": ""},
        {"fact": "skewness", "value": float(stats.skew(x)), "p": np.nan, "reading": ""},
        {"fact": "excess kurtosis (normal = 0)", "value": float(stats.kurtosis(x)), "p": float(jb.pvalue),
         "reading": "fat tails (Jarque-Bera rejects normality)" if jb.pvalue < alpha else "tails compatible with the normal"},
        # v2.12.2: the classical statistic assumes a constant variance (each autocorrelation with variance 1/n) and
        # rejects far too often under volatility clustering; the reading of the returns comes from the robust row
        {"fact": f"Ljung-Box on r ({lags} lags)", "value": float(lb_r["lb_stat"]), "p": float(lb_r["lb_pvalue"]),
         "reading": ("rejects" if lb_r["lb_pvalue"] < alpha else "does not reject")
         + "; valid only with a constant variance (under volatility clustering read the robust row)"},
        {"fact": f"robust Ljung-Box on r ({lags} lags)", "value": q_rob, "p": p_rob,
         "reading": ("not computed (no variation in the products of returns)" if not np.isfinite(p_rob)
                     else ("autocorrelation in returns (model the mean: AR terms)" if p_rob < alpha
                           else "no autocorrelation in returns detected") + caution)},
        {"fact": f"Ljung-Box on r² ({lags} lags)", "value": float(lb_r2["lb_stat"]), "p": float(lb_r2["lb_pvalue"]),
         "reading": "volatility clustering" if lb_r2["lb_pvalue"] < alpha else "no clustering"},
        {"fact": f"ARCH-LM ({lags} lags)", "value": float(lm), "p": float(lm_p),
         "reading": "ARCH effects: model the variance" if lm_p < alpha else "no ARCH effects: a constant variance is enough"},
    ])
    z95 = float(stats.norm.isf(0.025))
    lev_tab = pd.DataFrame({"corr(r_t, r²_t+j)": lev, "se (robust)": se_l, "t (robust)": t_l,
                            "approx 95% band": {j: z95 * se_l[j] for j in lev}})
    lev_tab.index.name = "j"
    leverage = bool(p_sum < alpha)
    lone = [j for j in lev if t_l[j] < -z95]
    confirm = ("this is what a leverage effect produces, and so do skewed returns with GARCH dynamics, without any "
               "asymmetric response: confirm with the GJR's asymmetry_lr (garch_fit, with dist='skewt' when the "
               "returns are skewed); sign_bias_test only on the residuals of a fitted model")
    if leverage:
        reading = (f"returns are negatively correlated with later squared returns (one-sided robust test of the sum of "
                   f"the {L} lags, t = {t_sum:.2f}, p = {p_sum:.3g}): falls tend to come before higher volatility; "
                   + confirm)
    elif lone:
        reading = (f"no clear negative correlation between returns and later squared returns: lag(s) {lone} fall "
                   f"below their band, but the joint test of the {L} lags does not reject (t = {t_sum:.2f}, p = "
                   f"{p_sum:.3g}); with no correlation at all, some lag falls below its band in about "
                   f"{100 * (1 - 0.975 ** L):.0f}% of samples")
    else:
        reading = (f"no clear negative correlation between returns and later squared returns (one-sided robust test "
                   f"of the sum of the {L} lags: p = {p_sum:.3g})")
    if p_rob < alpha:
        reading += ("; the robust Ljung-Box on r rejects: with autocorrelated returns the level of this test does "
                    "not hold; model the mean and run it on the residuals")
    out = {"facts": facts, "leverage": lev_tab, "leverage_effect": leverage,
           "leverage_test": {"statistic": float(t_sum), "p": p_sum, "lags": L,
                             "method": f"one-sided HC3 t of the slope of r²_(t+1) + ... + r²_(t+{L}) on r_t, r² of r minus its mean"},
           "leverage_reading": reading, "n": n,
           "ljung_box_robust": {"statistic": q_rob, "p": p_rob, "lags": int(lags), "t": [float(v) for v in t_rob],
                                "skew_ratio": skew_ratio, "zero_share": zero_share, "caution": skew_caution,
                                "method": "sum over the lags of the squared self-normalized t of each autocorrelation "
                                          "(Dalla, Giraitis and Phillips 2022, without cross-lag terms), chi2(lags)"},
           "clustering": bool(lb_r2["lb_pvalue"] < alpha or lm_p < alpha)}
    # v2.12.3 (validation of v2.12.2: an answer gave the detectable AR(1) coefficient as what "the test" could
    # detect): what a robust Ljung-Box that does not reject leaves open, said by the function
    power_note, ar1_mde = "", None
    if np.isfinite(p_rob) and p_rob >= alpha:
        note, ar1_mde = _power_note(x, alpha, caution=zero_share > _ZERO_SHARE_MAX)
        power_note = "the robust Ljung-Box does not reject. " + note
        if "rejects on this sample" in note:
            # review r3: the row does not say "no autocorrelation" when the t test of lag 1 rejects
            i_rob = facts.index[facts["fact"].str.startswith("robust Ljung-Box on r ")][0]
            facts.loc[i_rob, "reading"] = ("the robust Ljung-Box detects no autocorrelation in returns, but the t "
                                           "test of lag 1 rejects (see the note)")
    out["ljung_box_robust"]["power_note"] = power_note
    out["ljung_box_robust"]["ar1_mde"] = ar1_mde
    if show:
        print(f"\nStylized facts (n = {n})")
        print(facts.to_string(index=False, float_format=_fmt))
        if power_note:
            print("Note: " + power_note)
        print("\nReturns and later squared returns (negative = falls come before higher volatility; SE robust to "
              "volatility clustering):")
        print(lev_tab.to_string(float_format=_fmt))
        print("→ " + reading)
    return out


_SKEW_RATIO_MAX = 0.15     # skewness² / sqrt(n) above which the robust test's level was measured to fail (v2.12.2)
_ZERO_SHARE_MAX = 0.75     # share of exact zeros above which it was measured to fail whatever the skewness


# What a robust Ljung-Box that does not reject leaves open (v2.12.3; printed by stylized_facts and ts_identify).
# Since v2.12.17 the functions print the number themselves (RESP-03: two validations read the detectable AR(1)
# coefficient, or an interval, as the power of another test when the agent had to compute it).
_POWER_NOTE = ("This is not evidence of no autocorrelation, and the skill does not compute the power of this joint "
               "test")


def _power_note(x, alpha: float, caution: bool = False) -> tuple:
    """The power note with the number (v2.12.17): returns (text, ar1_mde dict of ts_univariate._ar1_mde).
    When the t test of the AR(1) coefficient itself rejects on the sample, the note says so (review r2).
    caution: the series is mostly exact zeros (zero share above _ZERO_SHARE_MAX). On such independent series the
    HC3 SE of the AR(1) coefficient was too small (the t test rejected 13% to 36% at level 5%; review r3 of
    v2.12.17), so the note says that the detectable coefficient and that t test can both be off; on continuous
    skewed series and on one extreme value the HC3 SE was right (size 3% to 9%) and nothing is added."""
    from ts_univariate import _ar1_mde
    m = _ar1_mde(x, alpha)
    pw = f"{100 * m['power']:.0f}%"
    head = (f". For the AR(1) coefficient (OLS of x_t on a constant and x_(t-1), robust (HC) SE (HC3) "
            f"{m['se']:.3g}; estimate {m['coef']:.3g}), ")
    if np.isfinite(m["mde"]) and m["mde"] < 1:
        # measured power at the typical printed value (v2.12.17): M1 for n 250 to 2500, review r1 for n 20 to 200
        tail = (head + f"the smallest coefficient that the t test of that coefficient would detect with about {pw} "
                f"power at level {alpha:g} is (z_(1-alpha/2) + z_0.80) × SE = {m['mde']:.3g} (with the true coefficient "
                "at the typical printed value the test rejected in 73% to 81% of simulated samples with n 250 to 2500 "
                "and 66% to 77% with n 20 to 200, iid and GARCH); this is the minimum detectable effect of the t test "
                "of one coefficient; it says nothing about the power of the Ljung-Box")
    elif np.isfinite(m["mde"]):
        # (z + z_0.80) × SE of 1 or more: no stationary AR(1) coefficient is detectable at this n (review r1, S3-1)
        tail = (head + f"(z_(1-alpha/2) + z_0.80) × SE = {m['mde']:.3g} at level {alpha:g}: no stationary AR(1) "
                f"coefficient (below 1 in absolute value) would be detected with about {pw} power by the t test of "
                "that coefficient with this series (its HC3 SE is that large); it says nothing about the power of "
                "the Ljung-Box")
    else:
        tail = (". The robust (HC) SE of the AR(1) coefficient could not be computed (singular regression), so no "
                "detectable coefficient is given; it says nothing about the power of the Ljung-Box")
    if np.isfinite(m["mde"]) and np.isfinite(m["se"]) and m["se"] > 0:
        tstat = m["coef"] / m["se"]
        if abs(tstat) > stats.norm.ppf(1 - alpha / 2):
            # review r2 of v2.12.17: the Ljung-Box over all lags and the t test of lag 1 can disagree
            tail += (f". The t test of that coefficient rejects on this sample (t = {tstat:.3g}, two-sided at "
                     f"level {alpha:g}): the Ljung-Box and that t test disagree, so look at lag 1 (estimate "
                     f"{m['coef']:.3g}) before saying there is no autocorrelation")
    if caution and np.isfinite(m["mde"]):
        # review r3 of v2.12.17: measured on independent series with 85% and 95% exact zeros
        tail += (". Most values are exactly zero: on such series the HC3 SE of the AR(1) coefficient was measured "
                 "too small (on independent series the t test of that coefficient rejected 13% to 36% at level "
                 "5%), so the detectable coefficient above and that t test can both be off; confirm by looking "
                 "at the series")
    return _POWER_NOTE + tail, m


def _robust_q(x, lags: int, pairwise: bool = False):
    """Test of no autocorrelation in x at lags 1..lags that stays valid under volatility clustering (v2.12.2).
    For each lag k, t_k = sum_t e_tk / sqrt(sum_t e_tk²) with e_tk = (x_t - mean)(x_{t-k} - mean): the sample
    autocovariance divided by a standard error computed from the products themselves, not the 1/sqrt(n) of
    independent data (Dalla, Giraitis and Phillips 2022; the heteroskedasticity-robust standard error of Diebold
    1986 and Lobato, Nankervis and Savin 2001). Q = sum of t_k², chi2(lags): their statistic with the cross-lag
    correlations set to zero (the R testcorr one when its threshold keeps none). Returns (Q, p, t).
    pairwise (v2.12.19, for a series with gaps: the innovations of a filter where y is missing): a value that is
    not finite is a missing one; the mean is that of the observed values and each lag uses only the products of
    two observed values k positions apart, so a gap never joins values that are not k periods apart. Without a
    missing value the result is the same number. With pairwise=False a missing value gives (nan, nan, t), as
    before."""
    if isinstance(lags, (bool, np.bool_)) or int(lags) != lags or not 1 <= lags < len(x) - 1:
        raise ValueError(f"lags must be an integer from 1 to n - 2 = {len(x) - 2}")
    lags = int(lags)
    xa = np.asarray(x, float)
    t = np.full(lags, np.nan)
    seen = np.isfinite(xa)
    if seen.all():
        xc = xa - np.mean(xa)
    elif pairwise and seen.any():
        # a product with a missing value is exactly zero: it adds nothing to either sum
        xc = np.where(seen, xa - np.mean(xa[seen]), 0.0)
        xa = xa[seen]
    else:
        return float("nan"), float("nan"), t
    n = len(xc)
    if np.ptp(xa) <= 1e-12 * max(float(np.max(np.abs(xa))), np.finfo(float).tiny):
        return float("nan"), float("nan"), t          # a constant series (0.3 repeated is not exact in floating point)
    for k in range(1, lags + 1):
        e = xc[k:] * xc[:n - k]
        d = float(e @ e)
        if d > 0:
            t[k - 1] = float(e.sum()) / np.sqrt(d)
    if not np.all(np.isfinite(t)):
        return float("nan"), float("nan"), t
    q = float(t @ t)
    return q, float(stats.chi2.sf(q, lags)), t


_WITHOUT_LARGEST_K = 3
_AT_BOUND = 1e-6      # v2.12.16: alpha or beta of the QML at or below this (omega: this times the variance) is at its bound


def _lr_without_largest(s: pd.Series, std_resid: pd.Series, mean: str, dist: str, k: int = 1):
    """LR of the GJR against the GARCH(1,1) on s with the k observations of the largest |standardized residual| set
    to the sample mean (v2.12.3; k since v2.12.16): {"label", "value", "z", "lr", "p", "gamma", "k", "labels",
    "values", "zs"} ("label", "value" and "z" are those of the largest one; the lists have the k of them, largest
    first), or None when it cannot be computed (no standardized residual, fewer than k finite ones, or a fit that
    fails or does not converge). The observations are found and replaced by position, so a repeated index label does
    not matter. The GJR is searched from arch's start and from the GARCH estimates with γ = 0; the GARCH is arch's
    default start alone, without the other starts of garch_fit, so this LR is not the one garch_fit would give on the
    same reduced series (review r1 of v2.12.16, F3: the two differed by more than 0.1 in 38 of 120 checks of the
    reviewer's, by 1.44 at most, and the verdict at 5% in 2; backlog)."""
    from arch import arch_model
    zr = np.asarray(std_resid, float)
    k = int(k)
    if len(zr) != len(s) or k < 1 or int(np.isfinite(zr).sum()) < k:
        return None
    order = np.argsort(-np.where(np.isfinite(zr), np.abs(zr), -np.inf), kind="stable")[:k]
    pos = int(order[0])
    s2 = s.copy()
    s2.iloc[order] = float(s.mean())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r0 = arch_model(s2, mean=mean, dist=dist, vol="GARCH", p=1, o=0, q=1).fit(disp="off", show_warning=False)
            am1 = arch_model(s2, mean=mean, dist=dist, vol="GARCH", p=1, o=1, q=1)
            r1 = am1.fit(disp="off", show_warning=False)
            try:
                start = [float(r0.params[nm]) if nm in r0.params.index else 0.0 for nm in r1.params.index]
                r1b = am1.fit(disp="off", show_warning=False, starting_values=np.array(start))
                if r1b.convergence_flag == 0 and (r1.convergence_flag != 0
                                                  or float(r1b.loglikelihood) > float(r1.loglikelihood)):
                    r1 = r1b
            except Exception:  # noqa: BLE001 — the first search stands
                pass
        if r0.convergence_flag != 0 or r1.convergence_flag != 0 \
                or float(r1.loglikelihood) < float(r0.loglikelihood) - 1e-4:
            return None
        lr = max(0.0, 2 * (float(r1.loglikelihood) - float(r0.loglikelihood)))
        return {"label": s.index[pos], "value": float(s.iloc[pos]), "z": float(zr[pos]), "lr": lr,
                "p": float(stats.chi2.sf(lr, 1)), "gamma": float(r1.params["gamma[1]"]), "k": k,
                "labels": [s.index[i] for i in order], "values": [float(s.iloc[i]) for i in order],
                "zs": [float(zr[i]) for i in order]}
    except Exception:  # noqa: BLE001 — this check must never break the main fit
        return None


def _hc3_slope_t(x, y):
    """t of the slope of y on [1, x] with the HC3 standard error (residuals divided by 1 - leverage): the
    statsmodels OLS cov_type="HC3" one."""
    xc = x - x.mean()
    sxx = float(xc @ xc)
    b = float(xc @ (y - y.mean())) / sxx
    e = ((y - y.mean()) - b * xc) / (1.0 - (1.0 / len(x) + xc ** 2 / sxx))
    se = np.sqrt(float((xc ** 2) @ (e ** 2))) / sxx
    return b / se if se > 0 else float("nan")


# =============================================================================
# Engle-Ng sign bias
# =============================================================================
def sign_bias_test(z, show: bool = True, alpha: float = ALPHA, lags: int = 10) -> dict:
    """Engle and Ng (1993): regress z_t² on a constant, S⁻_{t-1} (1 if z_{t-1} < 0), S⁻_{t-1}·z_{t-1} and
    S⁺_{t-1}·z_{t-1} (standardized residuals in the size terms too; Engle-Ng write them with ε_{t-1}, and both
    forms are used), where z are the standardized residuals of a FITTED volatility model (garch_fit's std_resid).
    Joint test: n·R² ~ χ²(3), right tail; the verdict comes from it alone, at level alpha. The three t-ratios
    (sign bias, negative and positive size bias) describe where an asymmetry is and are not adjusted for being
    three.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Measured (v2.12.2, symmetric GARCH(1,1) with normal, t(6) and skewed innovations, n = 500 to 5000, 1000
    samples per cell, residuals of the fitted GARCH-t): the joint test rejected 3.1% to 4.7% at 5%, and the verdict
    of v2.12.1 (the joint test or any of the three terms) 9.0% to 13.4%. Its power is low: against a GJR with
    γ = 0.10 it rejected 5% (n = 500) and 14% (n = 2000) where garch_fit's asymmetry_lr rejected 43% and 94%, so
    not rejecting here does not show symmetry. Do not run it on returns that were only demeaned and divided by
    their SD: there z² is predictable from |z_{t-1}| (volatility clustering), the size terms pick that up and the
    joint test rejected 53% to 100% of those symmetric samples (no robust standard error changes that: 30% to
    100% with HC3). When Ljung-Box on z² (lags) rejects, z does not look standardized: a warning says so and the
    verdict is not read ("warnings": dicts with level, message, action). Measured: the warning came in 85% to
    100% of those demeaned-returns samples (verdict "asymmetry" left in 0% to 2%) and in 3% to 8% of the samples
    of residuals of the fitted model (300 per cell). When the regression cannot be estimated (z of a single sign, as
    from a failed fit, or too few or collinear regressors) every statistic is NaN, the verdict says "not computed"
    and a warning says why (v2.12.4; it raised a ValueError)."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from reporting import _finding, _print_findings
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    zz = pd.Series(z).astype(float).dropna().to_numpy()
    y = zz[1:] ** 2
    zl = zz[:-1]
    neg = (zl < 0).astype(float)
    # v2.12.4: has_constant="add". With "skip" (the default) a z of a single sign made the dummy constant, no
    # intercept was added and the table raised a ValueError (seen with returns in decimals, where arch's fit put
    # every standardized residual below 0)
    names = ["sign bias", "negative size bias", "positive size bias"]
    warns = []
    X = (sm.add_constant(np.column_stack([neg, neg * zl, (1 - neg) * zl]), has_constant="add") if len(zl)
         else np.empty((0, 4)))           # v2.12.4: with 0 or 1 value add_constant raised before this guard
    if len(y) <= X.shape[1] or np.linalg.matrix_rank(X) < X.shape[1]:
        warns.append(_finding(
            "warning", "the sign-bias regression cannot be estimated: "
            + (f"the lagged z have a single sign ({int(neg.sum())} of {len(zl)} below 0), so these are not the "
               "standardized residuals of a fit that worked" if len(zl) and neg.min() == neg.max()
               else "its regressors are collinear or too few"),
            "check the volatility fit (its mean and convergence) before any test on its residuals"))
        tab = pd.DataFrame({"coef": np.nan, "t": np.nan, "p": np.nan}, index=names)
        out = {"table": tab, "joint_stat": float("nan"), "joint_p": float("nan"),
               "verdict": "not computed: the regression cannot be estimated", "alpha": float(alpha),
               "ljung_box_z2_p": float("nan"), "warnings": warns}
        if show:
            print("\nEngle-Ng sign-bias tests on standardized residuals: not computed")
            _print_findings(warns)
        return _quiet.tell(out, show, "volatility.sign_bias_test")
    fit = sm.OLS(y, X).fit()
    tab = pd.DataFrame({"coef": fit.params[1:], "t": fit.tvalues[1:], "p": fit.pvalues[1:]}, index=names)
    joint = float(len(y) * fit.rsquared)
    p_joint = float(stats.chi2.sf(joint, 3))
    lb_p = float("nan")
    if len(zz) > lags + 2:
        lb_p = float(acorr_ljungbox(zz ** 2, lags=[lags], return_df=True)["lb_pvalue"].iloc[0])
    if lb_p < alpha:
        warns.append(_finding(
            "warning", f"z² is autocorrelated (Ljung-Box with {lags} lags: p = {lb_p:.3g}): z does not look like the "
            "standardized residuals of a volatility model that fits. On such a series this test rejects for the "
            "volatility clustering, not for an asymmetry",
            "fit a volatility model (garch_fit) and test its std_resid; for a symmetric GARCH, read asymmetry_lr"))
        verdict = "not read: z² is autocorrelated, so a rejection here may be volatility clustering"
    elif p_joint < alpha:
        verdict = "asymmetry left in the residuals: try GJR or EGARCH"
    else:
        verdict = "the joint test does not reject symmetry (it has little power: see garch_fit's asymmetry_lr)"
    out = {"table": tab, "joint_stat": joint, "joint_p": p_joint, "verdict": verdict, "alpha": float(alpha),
           "ljung_box_z2_p": lb_p, "warnings": warns}
    if show:
        print("\nEngle-Ng sign-bias tests on standardized residuals")
        print(tab.to_string(float_format=_fmt))
        print(f"Joint n·R² = {joint:.3f}, p = {p_joint:.4f} → {out['verdict']}")
        _print_findings(warns)
    return _quiet.tell(out, show, "volatility.sign_bias_test")


# =============================================================================
# GARCH with regressors in the variance (own likelihood)
# =============================================================================
def _backcast(e: np.ndarray) -> float:
    tau = min(75, len(e))
    w = 0.94 ** np.arange(tau)
    return float(np.sum(e[:tau] ** 2 * w / w.sum()))


def _sigma2(theta, e, D, gjr, bc):
    k = D.shape[1]
    omega, alpha, gamma, beta = theta[1], theta[2], (theta[3] if gjr else 0.0), theta[3 + gjr]
    delta = theta[4 + gjr:4 + gjr + k]
    n = len(e)
    s2 = np.empty(n)
    exo = D @ delta if k else np.zeros(n)
    prev_e2, prev_neg, prev_s2 = bc, 0.5 * bc, bc
    for t in range(n):
        s2[t] = omega + exo[t] + alpha * prev_e2 + gamma * prev_neg + beta * prev_s2
        prev_e2 = e[t] ** 2
        prev_neg = prev_e2 * (e[t] < 0)
        prev_s2 = s2[t]
    return s2


def _ll_obs(theta, r, D, gjr, dist):
    mu = theta[0]
    e = r - mu
    s2 = _sigma2(theta, e, D, gjr, _backcast(e))
    if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
        return np.full(len(r), -1e6)
    if dist == "t":
        nu = theta[-1]
        return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
                - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log(1 + e ** 2 / (s2 * (nu - 2))))
    return -0.5 * (np.log(2 * np.pi) + np.log(s2) + e ** 2 / s2)


def _garch_mle(r: np.ndarray, D: np.ndarray, gjr: bool, dist: str, return_cov: bool = False):
    from statsmodels.tools.numdiff import approx_fprime, approx_hess
    k = D.shape[1]
    v = r.var()
    names = ["mu", "omega", "alpha[1]"] + (["gamma[1]"] if gjr else []) + ["beta[1]"]
    theta0 = [r.mean(), 0.05 * v, 0.05] + ([0.05] if gjr else []) + [0.88] + [0.0] * k + ([8.0] if dist == "t" else [])
    bounds = ([(None, None), (1e-8 * v, 10 * v), (0, 1)] + ([(-1, 1)] if gjr else []) + [(0, 1)]
              + [(None, None)] * k + ([(2.05, 200)] if dist == "t" else []))

    lo = np.array([b[0] if b[0] is not None else -np.inf for b in bounds])
    hi = np.array([b[1] if b[1] is not None else np.inf for b in bounds])

    def nll(th):
        if np.any(th < lo) or np.any(th > hi):          # Nelder-Mead ignores bounds
            return 1e10
        pers = th[2] + (th[3] / 2 if gjr else 0) + th[3 + gjr]
        if pers >= 0.9999 or (gjr and th[2] + th[3] < 0):
            return 1e10
        val = -np.sum(_ll_obs(th, r, D, gjr, dist))
        return val if np.isfinite(val) else 1e10
    starts_ = [theta0, [r.mean(), 0.1 * v, 0.1] + ([0.0] if gjr else []) + [0.8] + [0.0] * k + ([6.0] if dist == "t" else [])]
    best = None
    for start in starts_:
        fit = optimize.minimize(nll, np.array(start, float), method="L-BFGS-B", bounds=bounds)
        fit2 = optimize.minimize(nll, fit.x, method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-10})
        cand = fit2 if fit2.fun < fit.fun else fit
        if best is None or cand.fun < best.fun:
            best = cand
    th = best.x
    H = approx_hess(th, lambda t: np.sum(_ll_obs(t, r, D, gjr, dist)))
    S = approx_fprime(th, lambda t: _ll_obs(t, r, D, gjr, dist))
    try:
        Hi = np.linalg.inv(-H)
        cov = Hi @ (S.T @ S) @ Hi
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        cov = np.full((len(th), len(th)), np.nan)
        se = np.full(len(th), np.nan)
    e = r - th[0]
    s2 = _sigma2(th, e, D, gjr, _backcast(e))
    out = (th, se, -best.fun, s2, names, bool(best.success) or best.nit > 0)
    return out + (cov,) if return_cov else out


_SKEWT = ("skewt", "skewstudent")
# v2.12.14: arch's names for its four error distributions (arch_model's known_dist, the same in arch 7.2, 8.0 and 9.0),
# each mapped to the one name the skill's code compares with
_DIST_NAMES = {"normal": "normal", "gaussian": "normal", "t": "t", "studentst": "t", "skewt": "skewt",
               "skewstudent": "skewt", "ged": "ged", "generalized error": "ged"}


def _dist_name(dist) -> str:
    """v2.12.14: the skill's name of an arch error distribution, whatever the case or alias ("StudentsT" -> "t",
    "SkewStudent" -> "skewt", "gaussian" -> "normal"). Before, garch_fit only lower-cased the name, so "studentst" was not
    treated as "t" (with variance_dummies it was refused), and risk.var_garch used the normal quantile for every name but
    the exact "t"."""
    d = str(dist).strip().lower()
    if d not in _DIST_NAMES:
        raise ValueError(f"dist must be one of {sorted(_DIST_NAMES)} (arch's error distributions); got {dist!r}")
    return _DIST_NAMES[d]


# v2.12.4: a persistence near or above 1 is not evidence of a break. Measured (GARCH(1,1)-t(6) with no break, in
# percent, 300 samples per cell, n = 600 and 1500): the warning "persistence > 0.99" came in 11% to 34% of samples
# with true persistence 0.98 or 0.99, and "persistence >= 1" in 0% to 3%
_BREAK_NOTE = ("Strong volatility clustering with no break gives this too (measured with a GARCH-t of persistence 0.98 "
               "or 0.99 and no break: above 0.99 in 11% to 34% of samples, 1 or more in up to 3%), and a break in "
               "the variance also inflates it. The skill has no tested test for a break in the variance: do not say "
               "there is a break from this number; estimates on subsamples can be reported, but a difference between them is not a "
               "test of a break either")


def _unit_scale(x) -> float:
    """v2.12.4: the power of ten c that puts the SD of c·x in [1, 10) (1.0 when the SD is already there, or is not
    positive and finite). arch's optimiser works with returns near unit scale and fails far from it. Measured with
    the same series in several units (non-round factors), a fit counted wrong when its log-likelihood is more than
    0.05 below the best over the units: GJR-t(6) data with persistence 0.82 (n = 500 and 1000, three models, t,
    normal and skewed t errors): wrong in up to 13% of series at SD 0.08 and up to 3% at 0.12 to 0.15; up to 18% at SD 0.3 (GJR-t, persistence
    0.999, n = 2000, 60 series); persistence 0.98 to 0.999 (6600 series, n = 1000 to 5000): up to 10% at SD 0.5, and
    from SD 0.8 to 30 at most 2% in a cell (0.05% to 0.12% of all fits), with no scale better than another there (failures of the
    optimiser that the scale does not remove). With returns in decimals (SD ~0.01) the fit matched the one in
    percent in 2% to 42% of series, often with converged=True. Limit: a data error (one huge return) inflates the
    SD; in the case measured (a pair ±ln 10 in a series in decimals) the fit was wrong in most series whatever the
    scale chosen by the three rules tried."""
    sd = float(np.nanstd(np.asarray(x, float), ddof=1)) if np.size(x) > 1 else float("nan")
    if not np.isfinite(sd) or sd <= 0 or 1 <= sd < 10:
        return 1.0
    c = 10.0 ** (-int(np.floor(np.log10(sd))))
    while c * sd >= 10:          # log10 at an exact power of ten can land one ulp off
        c /= 10
    while c * sd < 1:
        c *= 10
    return c


def _from_scaled(params: pd.Series, cov, vol: str, c: float):
    """v2.12.4: parameters and covariance of a fit to c·r, in the units of r. The mean intercept ('mu' or 'Const')
    divides by c; ω and the variance regressors 'delta[...]' by c² (GARCH, GJR); the EGARCH ω becomes
    ω - 2·ln(c)·(1 - β), because the log-variance shifts by -2·ln c. The rest (α, γ, β, AR terms, ν, η, λ) does not
    change. The covariance goes through the Jacobian J of that map (J Σ J'), so the EGARCH ω picks up β's
    variance."""
    names = list(params.index)
    th = params.astype(float).to_numpy().copy()
    J = np.eye(len(th))
    lc = np.log(c)
    for i, nm in enumerate(names):
        if nm in ("mu", "Const"):
            th[i] /= c
            J[i, i] = 1 / c
        elif nm == "omega" and vol == "egarch":
            j = names.index("beta[1]")
            th[i] = params.iloc[i] - 2 * lc * (1 - params.iloc[j])
            J[i, j] = 2 * lc
        elif nm == "omega" or nm.startswith("delta["):
            th[i] /= c ** 2
            J[i, i] = 1 / c ** 2
    cov = np.asarray(cov, float)
    return pd.Series(th, index=params.index), J @ cov @ J.T


def _neg_weight(dist: str, params: pd.Series) -> float:
    """κ = E[z²·1(z < 0)] of the standardized error distribution: the share of the GJR term γ·ε²·1(ε < 0) that
    enters the persistence α + κγ + β. κ = 1/2 for any symmetric distribution (normal, t, GED); for the skewed t
    of Hansen (arch 'skewt') it depends on η and λ (v2.4.7.2: before, 1/2 was used for every distribution)."""
    if dist not in _SKEWT:
        return 0.5
    try:
        from arch.univariate.distribution import SkewStudent
        k = float(SkewStudent().partial_moment(2, 0.0, [float(params["eta"]), float(params["lambda"])]))
    except Exception:  # noqa: BLE001 — reported by garch_fit, which then falls back to 1/2
        return np.nan
    return k if 0 < k < 1 else np.nan


def _persistence(vol: str, dist: str, params: pd.Series, strict: bool = False) -> float:
    """strict=True (used for the delta-method gradient) raises instead of falling back to κ = 1/2, so a step
    outside the distribution's support is detected rather than mixed with the symmetric formula."""
    a = params.get("alpha[1]", np.nan)
    b = params.get("beta[1]", np.nan)
    if vol == "egarch":
        return float(b)
    if vol == "gjr":
        k = _neg_weight(dist, params)
        if not np.isfinite(k):
            if strict:
                raise ValueError("κ not computable at these parameters")
            k = 0.5
        return float(a + b + k * params.get("gamma[1]", 0.0))
    return float(a + b)


def _persistence_delta(vol: str, dist: str, params: pd.Series, cov, level: float):
    """SE and CI of the persistence by the delta method: numerical gradient of _persistence with respect to every
    parameter (with 'skewt' the persistence also moves with η and λ), sandwiched with the parameter covariance."""
    cov = np.asarray(cov, float)
    if cov.shape != (len(params), len(params)) or not np.all(np.isfinite(cov)):
        return np.nan, (np.nan, np.nan)
    base = params.astype(float)
    grad = np.zeros(len(base))
    for i, name in enumerate(base.index):
        if vol == "egarch" and name != "beta[1]":
            continue
        if name not in ("alpha[1]", "beta[1]", "gamma[1]", "eta", "lambda"):
            continue
        h = 1e-5 * max(1.0, abs(base.iloc[i]))
        up, dn = base.copy(), base.copy()
        up.iloc[i] += h
        dn.iloc[i] -= h
        vals = {}
        for key, par in (("up", up), ("dn", dn), ("c", base)):
            try:
                vals[key] = _persistence(vol, dist, par, strict=True)
            except Exception:  # noqa: BLE001 — a step outside the support (e.g. λ near ±1): handled below
                vals[key] = np.nan
        if np.isfinite(vals["up"]) and np.isfinite(vals["dn"]):
            grad[i] = (vals["up"] - vals["dn"]) / (2 * h)
        elif np.isfinite(vals["c"]) and np.isfinite(vals["dn"]):     # one-sided, towards the interior
            grad[i] = (vals["c"] - vals["dn"]) / h
        elif np.isfinite(vals["c"]) and np.isfinite(vals["up"]):
            grad[i] = (vals["up"] - vals["c"]) / h
        else:
            return np.nan, (np.nan, np.nan)
    var = float(grad @ cov @ grad)
    if not np.isfinite(var) or var < 0:
        return np.nan, (np.nan, np.nan)
    se = float(np.sqrt(var))
    p = _persistence(vol, dist, base)
    zq = float(stats.norm.ppf(0.5 + level / 2))
    return se, (p - zq * se, p + zq * se)


def _half_life(p) -> float:
    """Half-life of a variance shock, ln 0.5 / ln(p), for a persistence p. Increasing in p on (0, 1), so the limits of a
    persistence CI map to the limits of the half-life CI in the same order (v2.5.0). p >= 1: infinite (integrated);
    p <= 0: 0 (the shock is gone after one period; a negative EGARCH β oscillates); NaN stays NaN."""
    p = float(p)
    if not np.isfinite(p):
        return np.inf if p == np.inf else np.nan
    if p >= 1:
        return np.inf
    if p <= 0:
        return 0.0
    return float(np.log(0.5) / np.log(p))


EGARCH_MIN_N = 750
# v2.12.7: starts besides arch's default, (alpha, beta); omega from the sample variance, gamma 0, the mean and the
# distribution's parameters taken from the default fit. Measured (claude/scripts/v2127/mede_partidas.py, 150 series per
# cell, t(6) errors): GARCH n 200 and GJR n 300, the default plus beta 0.5 and 0.9 lost nothing against 8 starts (the
# default alone 3.3%); EGARCH n 200, the default plus 3 still lost 22.7% against 8. With one start, garch_fit stopped below
# the best of 8 starts with converged=True in 1% to 6% of GARCH and GJR series (n 200 and 500) and in 4.7% to 26% of
# EGARCH series (n 200 to 500; 0% at n 1000)
_STARTS = {"garch": ((0.05, 0.5), (0.05, 0.9)), "gjr": ((0.05, 0.5), (0.05, 0.9)),
           "egarch": tuple((a, b) for b in (0.5, 0.8, 0.9, 0.97) for a in (0.05, 0.25))}
_START_GAP = 0.05
# v2.12.9 (review r1, S2-3): a fit below the nested constant-variance model by more than this is reported with a WARNING;
# a difference of log-likelihoods has no unit (n·ln c enters both). Two stops at the nested model itself (alpha = 0) can
# differ by more than this, through nu or eta (0.003 to 0.005 in 2 of 4,800 series, review r2, S3-3), and then the
# WARNING is conservative
_NESTED_TOL = 1e-3
# v2.12.16: starts in the tail shape (nu of the t, eta of the skewed t), tried from the fit kept with the other
# parameters as fitted, plus one with the shape (and lambda) of the constant-variance fit. Measured on 225 GARCH and GJR
# series and 500 EGARCH series (claude/scripts/v21216/m1_forma.py of the development repository): fits more than 0.05
# below the best point known went from 56 to 4 (GARCH, GJR) and from 44 to 11 (EGARCH, with the nested start); none
# ended below the fit of v2.12.15. A bounded one-dimensional search in the shape left 12 and 17
_SHAPE_STARTS = {"nu": (10.0, 30.0, 100.0, 499.0), "eta": (10.0, 30.0, 100.0, 299.0)}


def _multi_start_fit(am, vol: str, x, nested=None, nested_alt=None, extra=(), refine: bool = False):
    """Fit `am` from arch's default start and from _STARTS[vol]; return (the fit kept, info). The default fit is kept
    unless another start converged to a log-likelihood more than _START_GAP higher (then the highest such), or the
    default did not converge and a start converged at least as high as the point where it stopped (then the highest).
    info: {"tried", "llf_default", "llf_best" (of the fit kept; -inf if it did not converge), "gap" (log-likelihood of
    the fit kept before the starts in the shape, less llf_default, when another start replaced a converged default,
    else 0; the gain of a start in the shape is not in it), "default_below" (that replacement happened),
    "default_failed" (the default did not converge and a converged start at least as high replaced it; review r1,
    S3-6), "default_failed_higher" (the default did not converge and stopped above every start that converged, so it
    is kept, not converged; review r2, K1), "n_converged" (how many of the other starts converged; review r3), "chosen"
    (-1 for the default, else the position in the list of starts tried: those of _STARTS[vol], then the nested
    start, then nested_alt's when there is one, then `extra`, then, with refine, the starts of _STARTS[vol] built
    again on the nested fit; so the same number can name different starts in two fits)}.
    nested (v2.12.9, 'garch' and 'gjr'): the converged constant-variance fit of the same mean and distribution. One more
    start is then tried at its optimum (its mean and distribution parameters, omega = 0.98 sigma2, alpha = beta = 0.01,
    gamma = 0), under the same rule as the others: with a flat likelihood in nu (nearly normal data) the other starts
    stopped below that nested model in 2% to 8% of series without ARCH (claude/scripts/v2129/mede_v2.py).
    nested_alt (v2.12.13): v2.12.12's constant-variance fit, when _const_fit returns another one (None otherwise); one
    more start at its optimum, built the same way (chosen len(_STARTS[vol]) + 1). From the refined point alone the fit
    stopped more than 1e-3 below the v2.12.12 fit in 25 of 620 series without ARCH (claude/scripts/v21213/m3b.py of the
    development repository), and from the best unrefined fit (with the start from the sample moments) in 4 of 7,280
    (m3e.py); the check against the nested model still uses `nested`.
    extra (v2.12.14, used by risk.var_garch): more starting vectors (in the order of the model's parameters), tried
    after the others under the same rule (chosen counts on from the last start above).
    refine (v2.12.16; garch_fit passes True, risk.var_garch does not, so its numbers are those of v2.12.15):
    (1) the nested start and the switch below the nested model also for the EGARCH (omega = 0.99 ln sigma2); (2) when
    the default fit did not converge or stopped below `nested`, the starts of _STARTS[vol] are tried again with the
    mean and the distribution's parameters of `nested` (counted in "tried"); (3) after all of them, for t and skewed-t errors (not the GED, whose shape arch
    also calls nu: not measured), starts in the tail shape alone (_SHAPE_STARTS, and the shape and lambda of `nested`)
    from the fit kept, which replace it only when
    more than _START_GAP higher. info["shape"]: {"tried", "gap", "switch", "param" ('nu', 'eta' or None), "from",
    "to"}; "tried" above does not count them."""
    def fit(sv):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:   # arch's own filter would override "ignore"
                return am.fit(disp="off", show_warning=False, starting_values=sv)
            except Exception:  # noqa: BLE001 (a start that fails is skipped; the default fit is never skipped)
                if sv is None:
                    raise
                return None
    res0 = fit(None)
    p0 = res0.params
    v = float(np.var(np.asarray(x, float)))
    llf0 = res0.loglikelihood if int(res0.convergence_flag) == 0 else -np.inf
    raw0 = float(res0.loglikelihood) if np.isfinite(res0.loglikelihood) else -np.inf
    # another start replaces the default only when it is higher by more than _START_GAP: a gain within the optimiser's
    # tolerance would change every fit's last digits for nothing. A default that did not converge is replaced only by
    # a converged start at least as high as the point where it stopped (review r2 of v2.12.7, K1): a converged fit below
    # a known higher point is not the maximum either
    best, best_llf, chosen = res0, (llf0 + _START_GAP if np.isfinite(llf0) else raw0), -1
    any_conv, n_conv = False, 0
    cands = []
    for a, b in _STARTS[vol]:
        sv = p0.copy()
        if "omega" in sv.index:
            sv["omega"] = (1 - b) * np.log(v) if vol == "egarch" else v * max(1 - a - b, 0.01)
        sv["alpha[1]"], sv["beta[1]"] = a, b
        if "gamma[1]" in sv.index:
            sv["gamma[1]"] = 0.0
        cands.append(sv)
    for nf in ((nested, nested_alt) if nested is not None and (refine or vol in ("garch", "gjr")) else ()):
        if nf is None:
            continue
        sv = p0.copy()
        for k, val in nf.params.items():
            if k == "sigma2":
                # EGARCH: ln sigma2_t = omega + ... + beta ln sigma2_{t-1}, so omega = (1 - beta) ln sigma2
                sv["omega"] = 0.99 * np.log(float(val)) if vol == "egarch" else 0.98 * float(val)
            elif k in sv.index:
                sv[k] = float(val)
        sv["alpha[1]"], sv["beta[1]"] = 0.01, 0.01
        if "gamma[1]" in sv.index:
            sv["gamma[1]"] = 0.0
        cands.append(sv)
    for sv in extra:
        sv = np.asarray(sv, float)
        if sv.shape == (len(p0),) and np.all(np.isfinite(sv)):
            cands.append(pd.Series(sv, index=p0.index))
    # v2.12.16: a default fit that did not converge, or that stopped below the nested model, is no base for the other
    # starts (they take the mean and the distribution's parameters from it: in an EGARCH-t series the default stopped
    # at nu = 2.05 and alpha = -700, and none of the starts built on it converged). The same starts are then also
    # tried with the mean and the distribution's parameters of the nested fit
    if refine and nested is not None and not (np.isfinite(llf0) and llf0 >= float(nested.loglikelihood) - _NESTED_TOL):
        s2n = float(nested.params["sigma2"]) if "sigma2" in nested.params.index else v
        for a, b in _STARTS[vol]:
            sv = p0.copy()
            for k, val in nested.params.items():
                if k != "sigma2" and k in sv.index:
                    sv[k] = float(val)
            if "omega" in sv.index:
                sv["omega"] = (1 - b) * np.log(s2n) if vol == "egarch" else s2n * max(1 - a - b, 0.01)
            sv["alpha[1]"], sv["beta[1]"] = a, b
            if "gamma[1]" in sv.index:
                sv["gamma[1]"] = 0.0
            cands.append(sv)
    conv_fits = [(-1, res0)] if np.isfinite(llf0) else []
    for i, sv in enumerate(cands):
        f = fit(sv.to_numpy(float))
        conv_f = f is not None and int(f.convergence_flag) == 0 and np.isfinite(f.loglikelihood)
        any_conv, n_conv = any_conv or conv_f, n_conv + int(conv_f)
        if conv_f:
            conv_fits.append((i, f))
        if conv_f and (f.loglikelihood > best_llf or (chosen == -1 and not np.isfinite(llf0)
                                                       and f.loglikelihood >= best_llf)):
            best, best_llf, chosen = f, f.loglikelihood, i
    # v2.12.9 (review r1, S2-3): a fit below the nested constant-variance model is not a maximum, so the 0.05 rule that
    # keeps the default's numbers does not apply there: the highest converged start is kept (before, a nested start that
    # converged above the nested model but less than 0.05 above the default was dropped, and the LR came out negative)
    below_nested = False
    if nested is not None and (refine or vol in ("garch", "gjr")) and conv_fits:
        # only for a converged fit: a default that did not converge and stopped above every converged start stays, as
        # decided in v2.12.7 (K1)
        kept = float(best.loglikelihood) if int(best.convergence_flag) == 0 else np.nan
        if np.isfinite(kept) and kept < float(nested.loglikelihood) - _NESTED_TOL:
            i_hi, f_hi = max(conv_fits, key=lambda t: t[1].loglikelihood)
            if f_hi.loglikelihood > kept:
                best, best_llf, chosen, below_nested = f_hi, f_hi.loglikelihood, i_hi, True
    # v2.12.16: starts in the tail shape alone (nu or eta), from the fit kept. The likelihood is nearly flat in it when
    # the tails are light, arch barely moves it, and the starts above only change alpha and beta. Same rule as the
    # other starts: the fit is replaced only by one more than _START_GAP higher
    # review r1 of v2.12.16 (F6): arch calls the shape of the GED "nu" too; the starts were measured for the t and the
    # skewed t only, so a GED fit gets no start in the shape, as in v2.12.15
    ged = type(getattr(am, "distribution", None)).__name__ == "GeneralizedError"
    key = None if ged else next((k for k in ("nu", "eta") if k in p0.index), None)
    pre_shape = best
    shape = {"tried": 0, "gap": 0.0, "switch": False, "param": key, "from": np.nan, "to": np.nan}
    if refine and key is not None and int(best.convergence_flag) == 0:
        base, base_llf = best.params.copy(), float(best.loglikelihood)
        svs = []
        for v0 in _SHAPE_STARTS[key]:
            sv = base.copy()
            sv[key] = v0
            svs.append(sv)
        if nested is not None and key in nested.params.index:
            sv = base.copy()
            sv[key] = float(nested.params[key])
            if "lambda" in sv.index and "lambda" in nested.params.index:
                sv["lambda"] = float(nested.params["lambda"])
            svs.append(sv)
        top, top_llf = None, base_llf
        for sv in svs:
            f = fit(sv.to_numpy(float))
            shape["tried"] += 1
            if f is not None and int(f.convergence_flag) == 0 and np.isfinite(f.loglikelihood) \
                    and float(f.loglikelihood) > top_llf:
                top, top_llf = f, float(f.loglikelihood)
        if top is not None and top_llf > base_llf + _START_GAP:
            shape.update(gap=top_llf - base_llf, switch=True, to=float(top.params[key]))
            shape["from"] = float(base[key])
            best, best_llf = top, top_llf
    llf_best = float(best.loglikelihood) if int(best.convergence_flag) == 0 else -np.inf
    # review r1 of v2.12.16 (F4): "gap" is the gain of the starts tried before those in the shape; the gain of a start in the
    # shape is in shape["gap"], and the two add up to llf_best - llf_default
    gap = float(pre_shape.loglikelihood - llf0) if chosen != -1 and np.isfinite(llf0) else 0.0
    return best, {"tried": 1 + len(cands), "shape": shape,
                  "llf_default": float(res0.loglikelihood), "llf_best": llf_best,
                  "gap": gap, "default_below": bool(chosen != -1 and np.isfinite(llf0)),
                  "default_failed": bool(chosen != -1 and not np.isfinite(llf0)),
                  "default_failed_higher": bool(chosen == -1 and not np.isfinite(llf0) and any_conv),
                  "n_converged": n_conv,
                  "below_nested_switch": below_nested,
                  "chosen": chosen}


_CONST_STARTS = {"nu": (499.0, 30.0, 100.0, 200.0), "eta": (299.0, 30.0, 100.0)}
# v2.12.13 (review r1, S2-1; counted again on the code after reviews r2 and r3): with the constant skewed t at |lambda|
# of 0.97 or more, garch_fit prints a NOTICE; there the refined fit still stayed more than 1e-3 below the best of several
# routes (review r2's own maximisation included, so a lower bound of the gap) in 37 of 110 series with |lambda| 0.97 to
# 0.999, n 1000 and 3000 (more than 0.05 in 17, up to 0.66), and the NOTICE came in all 37 (the worst deficit without
# it: 7.8e-6). It came in none of 175 series with |lambda| of 0.9 to 0.95 (n 1000 and 3000) and none of 320 with
# normal, t(5) or lambda 0.6 data (n 250 to 2000), but with |lambda| of 0.9 to 0.94 and n 250 or 500 in up to 12 of 20
# series (and with n 1000 and |lambda| 0.94 in 2 of 60 of review r3's). Its absence is not a guarantee: against an
# independent maximum one series with n 500 stayed 0.093 below without it (fitted |lambda| 0.967), and with n 100 up to
# 0.26 below even with lambda -0.6, in every version (review r4) (claude/scripts/v21213/mede_110_r3.py,
# mede_notice_r3.py, notice_n_r3.py, r3/scan_r3.py, rev4/ of the development repository)
_LAMBDA_EDGE = 0.97
# v2.12.13 (review r3, S2-1): the starts and the second search for a strong skew (_refine_shape) when any converged
# constant fit has |lambda| of this or more (0.9 on the best fit alone missed an optimum at lambda = 1, up to 1.30
# higher, where the best fit was interior with lambda about 0.88, n 250)
_STRONG_LAMBDA = 0.8


def _const_fit(x, mean: str, dist: str):
    """The constant-variance model with the given mean and errors, fitted by arch from its default start and, for t and
    skewed t errors (any of arch's names for them), from nu = 499, 30, 100 and 200 (eta 299, 30 and 100 for 'skewt') and
    from the sample moments (shape 10, lambda 0); returns the highest converged fit, refined (below), or None.
    v2.12.9: with nearly normal data the likelihood is flat in nu and arch's default start stopped more than 0.01 below
    the maximum within the bound in 57% of iid normal series (n 1000; up to 0.475; nu near 123 at the median, review r1),
    at points that differ between platforms (-1588.191 here, -1588.528 in the CI on one series); with the start at the
    bound, in 0.5% (up to 0.012) (claude/scripts/v2129/mede_const.py of the development repository). A flat maximum
    inside the range (data t(80) or t(150), n 5000) left those two starts up to 0.149 below it (review r2); with the
    starts at 30, 100 and 200 too, none of 660 series was more than 0.05 below a profile in nu (up to 0.023, n up to
    5000). arch barely moves nu from 499, 200 or 100, so these starts act as a grid: with n 10000 to 50000 the gap
    reached 0.037 (4 of 50 series above 0.023, none above 0.05; review r3).
    v2.12.13: the starts alone were more than 0.05 below the maximum in 2 of 301 other series (0.111, data t(60), and
    0.095, skewed t on normal data, both n 20000; more than 1e-3 below in 56), and with a strong skew arch's skewed t
    fit stopped at its bound |lambda| = 1, up to 210 below the maximum (47 of 190 series with |lambda| of 0.9 to 0.97,
    eta 5 to 300, n 1000 and 3000; none of 20 with lambda 0.6).
    The best start is now refined by the profile likelihood in nu or eta (_refine_shape): the inner search starts from
    arch's point (lambda within |0.95|), from lambda = 0.99 with its sign when arch's |lambda| is 0.9 or more and from the
    solution at the nearest shape evaluated (review r1 of v2.12.13). Against an independent profile (scipy's t and
    Hansen's density written by hand, review r3 of v2.12.9; R with sgt on four series, the same to 1e-6) the fit was
    within 6.6e-5 of the maximum in 412 series (n 250 to 50000, nu 3 to normal data, lambda -0.8 to 0.5, means
    'Constant' and 'Zero') and within 2.7e-5 in 210 with |lambda| of 0.6 to 0.97 (n 1000 and 3000). Near |lambda| = 1 it
    is not reliable:
    with |lambda| of 0.97 to 0.999 (110 series, n 1000 and 3000) it stayed more than 1e-3 below the best of several
    routes in 37, up to 0.66 (a lower bound: the true maximum may be higher), all of them with the fitted |lambda| at
    0.97 or more, where garch_fit prints a NOTICE (_LAMBDA_EDGE) (claude/scripts/v21213 of the development repository).
    Review r2 of v2.12.13: with a strong skew and n of a few hundred every start ran off to mu about 1e12 (13,245 below
    the maximum) until the start from the sample moments; with |lambda| of 0.9 or more the single-start search of
    review r1 runs next to the one with more starts, and arch's .fix() picks the higher. Review r3: with n 250 the start
    from the sample moments found an interior optimum (lambda about 0.88) while the maximum was at lambda = 1, up to
    1.30 higher, without a NOTICE; the starts and the second search for a strong skew now come when any converged fit
    has |lambda| of 0.8 or more (_STRONG_LAMBDA), and v2.12.12's fit is refined too when it is not the best (the higher
    result is kept): in review r3's 945 strongly skewed series (n 250 to 1000) the fit was then never more than 1e-3
    below a6ceba7's, f974aeb's or 938be61's.
    When the fit returned is not v2.12.12's (the refinement moved nu or eta, or the start from the sample moments was
    higher), it keeps v2.12.12's fit (the best of arch's default start and the starts above, before the sample moments)
    as .unrefined, the second nested start of garch_fit: from the best unrefined fit instead, the GARCH stopped below
    v2.12.12's fit in 4 of 7,280 series (up to 1.55; claude/scripts/v21213/m3e.py, m3e_diag.py, review r2 triage).
    v2.12.16: garch_fit calls it for the EGARCH too. Measured on v2.12.15 (claude/scripts/v21216/p0_const.py of the
    development repository): it returned None (no converged constant fit; garch_fit then prints a NOTICE) in 3 of
    1,440 hard series (tails of nu 2.2 to 3, n 60 to 1000, a skew up to 0.97, one absurd return, three data formats);
    the hint of a strong skew alone switched the longer search on in 4 of 160 series (1.13 times the time in that
    cell, no gain or loss of log-likelihood); and with n 100 and 250 the result was more than 0.05 below an
    independent maximum in none of 300 series (0.0055 at most)."""
    from arch import arch_model
    best = n12 = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_model(x, mean=mean, dist=dist, vol="Constant")
            fits = [am.fit(disp="off", show_warning=False)]
            p0 = fits[0].params.copy()
            # review r2 of v2.12.13 (S2-3): arch's other names for the same errors, which garch_fit accepts
            key = {"t": "nu", "studentst": "nu", "skewt": "eta", "skewstudent": "eta"}.get(str(dist).lower())
            if key in p0.index:
                # v2.12.9 (review r2, S2-1): the bound, and inside the range, where a flat interior maximum (data t(80),
                # t(150), n 5000) left the bound start up to 0.149 below; one fit each, cheap for a constant variance
                for v0 in _CONST_STARTS[key]:
                    p0[key] = v0
                    fits.append(am.fit(disp="off", show_warning=False, starting_values=p0.to_numpy(float)))
                # review r2 of v2.12.13 (S2-2): with a strong skew and n of a few hundred every start above ran off to
                # mu about 1e12 and "converged" there, 13,245 below the maximum; one more start from the sample moments
                # (mean, variance, shape 10, lambda 0) reaches it
                n12 = len(fits)   # the fits of v2.12.12 (default start and _CONST_STARTS)
    except Exception:  # noqa: BLE001 (no nested model then; the caller says so)
        return None
    if n12 is not None:
        # review r3 (S3-1, S3-2): every mean parameter 0 but the constant ('mu', or 'Const' of 'AR', 'HAR', 'ARX'), at
        # the sample mean; sigma2 the variance around it (mean(x**2) without a constant); its own try, so that a failure
        # here keeps v2.12.12's fits
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pm = fits[0].params.copy()
                k_mean = int(am.num_params)
                pm.iloc[:k_mean] = 0.0
                const = [c for c in ("mu", "Const") if c in pm.index[:k_mean]]
                for c in const:
                    pm[c] = float(np.mean(x))
                pm["sigma2"] = float(np.var(x)) if const else float(np.mean(np.asarray(x, float) ** 2))
                pm[key] = 10.0
                if "lambda" in pm.index:
                    pm["lambda"] = 0.0
                fits.append(am.fit(disp="off", show_warning=False, starting_values=pm.to_numpy(float)))
        except Exception:  # noqa: BLE001 (v2.12.12's fits stand)
            pass

    def top(fs):
        b = None
        for f in fs:
            if int(f.convergence_flag) == 0 and np.isfinite(f.loglikelihood) and (b is None
                                                                                  or f.loglikelihood > b.loglikelihood):
                b = f
        return b
    best = top(fits)
    if best is not None and key in best.params.index:
        best12 = top(fits[:n12]) if n12 is not None else best   # v2.12.12's fit (None when none of those converged)
        # review r3 (S2-1): the starts and the second search for a strong skew when any converged fit has |lambda| of
        # _STRONG_LAMBDA or more, not only the best one; and the refinement from v2.12.12's fit too when it is not the
        # best (the start from the sample moments found an interior optimum, lambda about 0.88, while the maximum was
        # at lambda = 1, up to 1.30 higher, with n 250)
        lam_max = max([abs(float(f.params["lambda"])) for f in fits if "lambda" in f.params.index
                       and int(f.convergence_flag) == 0 and np.isfinite(f.loglikelihood)] or [0.0])
        out = _refine_shape(am, best, key, lam_max)
        if best12 is not None and best12 is not best:
            out12 = _refine_shape(am, best12, key, lam_max)
            if float(out12.loglikelihood) > float(out.loglikelihood):
                out = out12
        if best12 is not None and out is not best12:
            out.unrefined = best12   # v2.12.13: the nested start from it too (_multi_start_fit, nested_alt)
        return out
    return best


# v2.12.13: the refined constant fit is arch's fit from the refined point when that fit reaches the refined
# log-likelihood within this; otherwise arch's .fix() at the refined point (claude/scripts/v21213 of the development
# repository counts how often each happens)
_REFIT_TOL = 1e-6
# v2.12.13 (review r1, S2-1): the inner search's tolerances (scipy's defaults stopped up to 0.2 below with |lambda| near 1)
_INNER_OPTS = {"ftol": 1e-12, "gtol": 1e-8}


class _RefinedConst:
    """arch's fixed result at the refined point of _refine_shape: params, loglikelihood and nobs as arch computes them
    there, and convergence_flag 0 (the point is a maximum of the profile, not where an optimiser stopped)."""

    def __init__(self, fixed):
        self._fixed = fixed
        self.convergence_flag = 0
        self.unrefined = None

    def __getattr__(self, k):
        return getattr(self._fixed, k)


def _refine_shape(am, best, key, lam_hint=0.0):
    """v2.12.13: refine nu ('t') or eta ('skewt') of the converged constant-variance fit `best` by its profile
    likelihood: a bounded Brent search in log(shape) over arch's bounds for it, and at each shape the maximum over the
    other parameters (the mean's, log sigma2 and, for 'skewt', atanh lambda) by L-BFGS-B from arch's best fit, with
    arch's own density (am.distribution.loglikelihood on am.resids). arch barely moves nu or eta when the
    likelihood is flat in it, so its starts act as a grid (review r3 of v2.12.9). The refined point replaces `best` only
    when its log-likelihood is higher; arch is then fitted again from it and that fit is returned when it reaches the
    refined log-likelihood within _REFIT_TOL, else _RefinedConst at the refined point. Any failure returns `best`."""
    from scipy import optimize
    try:
        names = list(best.params.index)
        p = best.params.to_numpy(float).copy()
        k_mean, i_key = int(am.num_params), names.index(key)
        i_s2 = k_mean
        free = [i for i in range(len(p)) if i != i_key]
        r0 = np.asarray(am.resids(p[:k_mean]), float)
        lo, hi = am.distribution.bounds(r0)[0]

        def to_free(q):
            # lambda starts within |0.95|: arch's skewed t constant fit stopped at its bound |lambda| = 1 up to 150 below
            # the maximum with |lambda| of 0.9 or more (claude/scripts/v21213/mede_lambda1.py), and from atanh(0.999999)
            # = 7.25, where tanh is flat, L-BFGS-B does not move
            return np.array([np.log(q[i]) if i == i_s2 else (np.arctanh(np.clip(q[i], -0.95, 0.95))
                                                              if names[i] == "lambda" else q[i]) for i in free])

        def from_free(th, shape):
            q = p.copy()
            q[i_key] = shape
            for j, i in enumerate(free):
                q[i] = np.exp(th[j]) if i == i_s2 else (np.tanh(th[j]) if names[i] == "lambda" else th[j])
            return q

        def nll(th, shape):
            q = from_free(th, shape)
            r = np.asarray(am.resids(q[:k_mean]), float)
            v = -float(am.distribution.loglikelihood(q[i_s2 + 1:], r, np.full(r.shape[0], q[i_s2])))
            return v if np.isfinite(v) else np.inf

        th0 = to_free(p)
        starts = [th0]
        strong = "lambda" in names and max(abs(float(p[names.index("lambda")])), lam_hint) >= _STRONG_LAMBDA
        # review r1 of v2.12.13 (S2-1): with |lambda| of 0.97 or more, the inner search from th0 alone stopped up to 0.2
        # below the conditional maximum at some values of the shape, and Brent settled on a false peak. Also from
        # lambda = 0.99 (with its sign) when arch's lambda is 0.9 or more in size, from the solution at the nearest
        # shape already evaluated, and with tighter tolerances; the best of them is kept
        if strong:
            th_hi = th0.copy()
            th_hi[free.index(names.index("lambda"))] = np.arctanh(0.99 * np.sign(p[names.index("lambda")]))
            starts.append(th_hi)
        def search(starts_, nearest, opts):
            """A bounded Brent search over log(shape) of the profile; returns the best point evaluated or None."""
            sol = {}

            def prof(u):
                cands = list(starts_)
                if nearest and sol:
                    cands.append(sol[min(sol, key=lambda v: abs(v - u))][1])
                best_o = None
                for t0 in cands:
                    o = optimize.minimize(nll, t0, args=(float(np.exp(u)),), method="L-BFGS-B", options=opts)
                    if np.isfinite(o.fun) and (best_o is None or o.fun < best_o.fun):
                        best_o = o
                if best_o is None:
                    return np.inf
                sol[u] = (float(best_o.fun), best_o.x.copy())
                return float(best_o.fun)

            optimize.minimize_scalar(prof, bounds=(np.log(lo), np.log(hi)), method="bounded", options={"xatol": 1e-4})
            if not sol:
                return None
            u_b = min(sol, key=lambda u: sol[u][0])
            return from_free(sol[u_b][1], float(np.exp(u_b)))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            qs = [search(starts, True, _INNER_OPTS)]
            # review r2 of v2.12.13 (S3-2): with a strong skew the profile is jagged and any change of path leads Brent to
            # another peak; the single-start search of review r1 is run too, and arch's .fix() decides between them
            if strong:
                qs.append(search([th0], False, {}))
            qs = [q_ for q_ in qs if q_ is not None]
            if not qs:
                return best
            fx = [am.fix(q_) for q_ in qs]
            k_b = int(np.nanargmax([float(f.loglikelihood) if np.isfinite(f.loglikelihood) else -np.inf for f in fx]))
            q, fixed = qs[k_b], fx[k_b]
            llf_q = float(fixed.loglikelihood)
            if not (np.isfinite(llf_q) and llf_q > float(best.loglikelihood)):
                return best
            # arch refitted from the refined point (a refit also from the second best shape evaluated, tried after review
            # r1, changed nothing in 110 series with |lambda| 0.97 to 0.999: claude/scripts/v21213/mede_pecas_r1.py)
            refit = am.fit(disp="off", show_warning=False, starting_values=q)
        if (int(refit.convergence_flag) == 0 and np.isfinite(refit.loglikelihood)
                and float(refit.loglikelihood) >= llf_q - _REFIT_TOL):
            return refit
        return _RefinedConst(fixed)
    except Exception:  # noqa: BLE001 (the refinement is a polish; arch's best fit stands)
        return best


def garch_fit(r, vol: str = "garch", dist: str = "t", mean: str = "Constant", variance_dummies=None,
              lags: int = 10, alpha: float = ALPHA, show: bool = True) -> dict:
    """GARCH(1,1), GJR-GARCH(1,1) or EGARCH(1,1,1) with the diagnostics that decide whether it is usable.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    vol: 'garch', 'gjr' (threshold: γ adds to α after negative shocks) or 'egarch' (log-variance; γ < 0 is
    the leverage effect). Persistence: α + β (GARCH), α + κγ + β (GJR, κ = E[z²·1(z<0)]: 1/2 for symmetric errors,
    from the fitted η and λ for 'skewt'), β (EGARCH), with a delta-method SE and a (1 - alpha) CI
    (persistence_se, persistence_ci; v2.4.7.2);
    half-life of a variance shock ln 0.5 / ln(persistence), with half_life_ci from the limits of persistence_ci (same
    order: a higher persistence gives a longer half-life; infinite upper limit when the persistence CI reaches 1;
    v2.5.0); for EGARCH it is the half-life of a shock to the log-variance, not comparable with a GARCH or GJR one;
    unconditional variance ω/(1 - persistence) for GARCH/GJR. Diagnostics on the standardized residuals z: Ljung-Box on z (mean) and z² (variance), the
    Engle-Ng sign-bias tests. For vol='garch' the asymmetry is tested by the LR of the GJR against the
    symmetric GARCH (γ = 0, χ²(1)): the sign-bias tests are a complement with little power under fat tails, and
    a sign-bias p-value above 0.05 does not show symmetry. Measured (v2.12.2, symmetric GARCH(1,1), 1000 samples
    per cell, n = 500, 2000, 5000): the LR rejected 7.3%, 5.5% and 4.0% at 5% with t(6) innovations and 7.2%,
    4.2% and 3.4% with normal ones (500 samples; 8.1%, 6.0% and 5.1% in v2.12.1, over the 83% to 93% of samples
    where its LR was available); with innovations of skewness -1 and symmetric errors 6.2%, 7.8% and 13.6% (γ
    absorbs the skewness), and 6.8%, 4.8% and 5.0% with dist='skewt' (500 samples) at the same power (45% and
    96% against γ = 0.10, n = 500 and 2000). "std_resid_skew" has the self-normalized t of z³ and its p; when it rejects under symmetric errors a
    warning says to refit with dist='skewt' (it came in 0.2% to 3.4% of symmetric samples, normal to t(4.2), and
    in 84% to 100% of samples with skewness -0.5 or -1). The GJR of the LR is searched from two starts (arch's
    and the GARCH estimates with γ = 0). One extreme return (v2.12.3): a single fall of 10 to 20 SDs in a symmetric
    GARCH-t(5) made the LR reject in 19% to 64% of samples (n = 1000 and 2000); a single rise does the same, with
    γ̂ > 0. When the LR rejects it is computed again with the return of the largest |z| set to the sample mean
    (asymmetry_lr["without_largest"]: label, value, z, lr, p, gamma; None when it cannot be computed, and then a
    warning says so); when that LR does not reject, a warning says that the rejection rests on one observation
    (a rejection without it: 1.8% to 4.4% of those samples). Limits, measured in the review: until v2.12.15 the check
    was of ONE observation (with two or three extreme returns the LR rejected without the warning in 25% to 48% of
    symmetric samples, and in 14% with the fall at the second observation; since v2.12.16 it goes on to the two
    and the three largest |z|, see the last paragraph); with a real asymmetry and no extreme return
    planted the warning came in 1% to 5% of the rejections (γ = 0.10, n = 1000 and 2000), in 18% with n = 500
    and in 32% with γ = 0.25 and n = 150 (small samples: the warning does not rule out asymmetry); and an extreme
    return can also hide a real asymmetry (the LR fell from 88% to 35% to 48% of rejections, n = 1000), which
    this check does not see. Also returned for news_impact: "vol", "dist", "converged", "param_cov", "scale"; and
    "starts" (dict, None with variance_dummies), "nested_llf" (float, only with variance_dummies; v2.12.7) and
    "const_llf" (float, the constant-variance model's log-likelihood in the units of r; without variance_dummies,
    for 'garch' and 'gjr' since v2.12.9 and for 'egarch' since v2.12.16; None with variance_dummies or when arch's
    fit of it did not converge).
    Units (v2.12.4): when the SD of r is outside [1, 10) the fit runs on c·r ("scale" = c, a power of ten that
    puts the SD in [1, 10)) and every number is reported in the units of r: μ ÷ c, ω, the variances and the
    variance regressors ÷ c², the EGARCH ω - 2·ln(c)·(1 - β), the log-likelihood + n·ln c, the covariance through
    the Jacobian of that map; a warning says so. arch's optimiser with t errors fails far from unit scale: with
    returns in decimals the fit matched the one in percent in 2% to 42% of series (GJR-t(6), n = 1000), often
    with converged=True, and raised in 5% to 38% of cells. Persistence warnings: a persistence above 0.99 or at
    or above 1 is also what strong clustering with no break gives (above 0.99 in 11% to 34% of samples of a
    GARCH-t of persistence 0.98 or 0.99), and the skill has no tested test for a break in the variance.
    With variance_dummies (a DataFrame of regressors aligned with r, e.g. a Monday or
    post-holiday dummy), the GARCH/GJR is estimated by its own likelihood with the regressors in the variance
    equation and Bollerslev-Wooldridge (QML sandwich) SEs; arch has no regressors in the variance.
    Several starts (v2.12.7): arch's default start alone stopped below a higher optimum, with converged=True, in 1% to 6%
    of GARCH and GJR series and 4.7% to 26% of EGARCH series with n 200 to 500 (t(6) errors). The fit is now run also
    from beta 0.5 and 0.9 (GARCH, GJR) or from 8 starts (EGARCH), and another start replaces the default one only when its
    log-likelihood is more than 0.05 higher, or when the default did not converge and another start converged at least
    as high as where it stopped (a NOTICE says either; when every converged start is lower, the default is kept, not
    converged, with a NOTICE; "starts" in the result has the details). With n 500 the
    EGARCH still stopped below a 36-start grid in 1% to 4% of series without a warning (v2.12.7 to v2.12.15, when
    the WARNING came only below 500 returns). With fewer than 750 returns (EGARCH_MIN_N; 500 until v2.12.15) the
    EGARCH gets a WARNING: no number of starts settles its maximum there (a 36-start grid beat the 9 starts in 23% to
    32% of series with n 200 and 300); use vol='gjr'. With variance_dummies the fit's log-likelihood is compared with
    that of the same model without the regressors, fitted by arch ("nested_llf"), which it must reach: with persistence
    near 1 the QML stopped below it in 10% to 22.5% of series (true persistence 0.999), always with converged=True, and
    a WARNING now says so (it came in every such series and in none of 113 others, v2.12.7).
    Nested start (v2.12.9): the constant-variance model with the same mean and errors is nested in the GARCH and the GJR
    (alpha = beta = 0, and gamma = 0), and the starts above stopped more than 0.05 below its maximum in 2% to 24.5% of
    series without ARCH with t errors and 0% to 18% with skewed t (n 200 to 5000; none with normal errors), with
    converged=True: then the persistence and an LR against constant variance come from a point that is not the maximum.
    That model is fitted from arch's default start and from nu = 499, 30, 100 and 200 (eta 299, 30 and 100)
    ("_const_fit"), its optimum is one more start
    (4 for 'garch' and 'gjr'), and "const_llf" is its log-likelihood. When the fit kept is more than 0.001 below it, the
    highest converged start is kept even with a gain under 0.05 (review r1 of v2.12.9; a NOTICE says so), and a WARNING
    says when the fit is still below it. Measured (claude/scripts/v2129 of the development repository, m2b and m2c, 200
    series per cell, m2d): more than 0.05 below the maximum in 1 of 4,800 series without ARCH, with the WARNING (5
    WARNINGs in all). In v2.12.9 to v2.12.12 "const_llf" itself could stay below the maximum (up to 0.023 in 660 series
    with t and skewed t errors, n up to 5000, review r2; up to 0.037 with n 10000 to 50000, review r3; 0.111 with
    n 20000 in v2.12.13's measurement; up to 210 with a strong skew in the skewed t, where arch stopped at |lambda| = 1). The fit changes in 1.5% to 60.5% of series without ARCH; with ARCH it changed in 3 of 2,000 series with
    n 500 and none of 2,000 with n 2500 (and 8 more by less than 1e-3 in the log-likelihood; review r3, the code as
    delivered). With n 500 and ARCH the higher optimum had beta = 0 in all three (persistence 0.09 to 0.17 where the default stopped at 0.66 to 0.91; true 0.98 and 0.99): the
    likelihood of a short sample can have two modes far apart. One more fit and five constant fits: 13% to 87% more
    time in series without ARCH.
    Refined nested model (v2.12.13): "const_llf" is the profile-refined maximum of the constant-variance model (see
    _const_fit: within 6.6e-5 of an independent maximum in 412 series and 2.7e-5 in 210 with |lambda| of 0.6 to 0.97,
    n 1000 and 3000;
    with the constant skewed t at |lambda| of 0.97 or more a NOTICE says it can stay up to 0.66 below, a lower
    bound), and the nested start is tried from that fit and from v2.12.12's (5 starts for 'garch' and 'gjr' when they
    differ): from the refined one alone the fit stopped more than 1e-3 below the v2.12.12 fit in 25 of 620 series
    without ARCH. Against v2.12.12 (claude/scripts/v21213/m3g.py, 7,280 series in 38 cells): no fit
    more than 1e-3 lower, 197 higher; the numbers change in 0.5% to 77.5% of series without ARCH with t or skewed t
    errors (the most with n 20000), in 0% to 0.5% with ARCH and in none with normal errors; the WARNING came in 2
    series (4 in v2.12.12), one of them new and true: with n 20000 the fit was 0.0015 below the refined nested model,
    where v2.12.12's was 0.0030 below and its low "const_llf" hid it. 29% to 50% more time with t or skewed t errors
    (tempo_r3.py, 30 series per cell), none with normal errors.
    Starts in the tail shape (v2.12.16; every number of this version is from the code as delivered,
    claude/scripts/v21216/c2 of the development repository): the likelihood is nearly flat in nu or eta when the tails
    are light, arch barely moves it, and the starts above only change alpha and beta. With normal innovations and
    the default dist='t' the fit of v2.12.15 stopped more than 0.05 below another optimum in 6 of 20 series (n 1000),
    8 of 20 (n 2500) and 14 of 20 of a GJR (up to 0.35), with converged=True and no warning: the log-likelihood, AIC,
    BIC and nu were those of the lower point (the persistence differed by 0.0005 at most). After the starts above,
    the fit kept is tried again from nu (or eta) = 10, 30, 100 and arch's bound with the other parameters as fitted,
    and from the shape (and lambda) of the constant-variance fit; one of them replaces the fit only when more than
    0.05 higher, and a NOTICE then gives nu before and after ("starts"["shape"]: tried, gap, switch, param, from, to;
    "tried" of "starts" still counts only the starts in alpha and beta). On 225 GARCH and GJR series with t and
    skewed t errors (13 cells), 56 fits of v2.12.15 were more than 0.05 below the best point known and 4 are now (2
    of 25 series without ARCH, up to 0.40, and 2 of 12 with lambda -0.95); 52 fits changed, none ended below
    v2.12.15's, and none changed in 40 series with ARCH and t(6) or eta 8 innovations. Against an independent profile
    over nu (scipy's density; tests/test_volatility.py) two of those fits went from 0.22 and 0.20 below to the maximum.
    When the start that wins is the one at arch's bound, nu ends at 499 (eta at 299): read it as tails close to
    normal, not as an estimate. Normal and GED errors get no such start (the GED's shape, which arch also calls nu,
    was not measured). "gap" of "starts" is the gain of the starts tried before those in the shape.
    1.33 times the time of v2.12.15 with t or skewed t errors (1.25 to 1.42 by cell; normal errors have no shape),
    and 1.5 to 1.7 times in two cells of 12 series where vol='garch' meets a real asymmetry (gamma 0.10, n 1500), the
    LR rejects and the checks of two and three observations run.
    EGARCH (v2.12.16): the constant-variance model is nested in it too (alpha = gamma = beta = 0), so it has
    "const_llf", the nested start and the WARNING when the fit stays below that model. In one series of 750 returns
    v2.12.15 reported alpha -700, gamma 993 and nu 2.05 as converged, 3,516 below a 36-start grid, and none of its 8
    starts, which take the mean and nu from the default fit, converged (2 such fits in 500 series, the other with n
    500). When the default fit does not converge or stops below the nested model, the starts are tried again with the
    mean and the shape of the nested fit. That series then ends 3.07 below the grid, still not at a maximum, with
    converged=True, no WARNING (n is 750) and standard errors that are not usable (0.0016 for gamma, z = -45, where
    the median of the cell is 0.03): the fit is no longer absurd, it is not a fit to report either. In those 500 EGARCH-t series (true
    persistence 0.90 and 0.97) the fit was more than 0.05 below the grid in 44 with v2.12.15 and in 11 now, none
    below v2.12.15's: 3.3% of the series with n 500 (10 of 300), 1% with n 750 (1 of 100) and none with n 1000 (0 of
    100), so the WARNING of a short sample comes below 750 returns. 2.4 times the time of v2.12.15 (2.2 to 2.5 by
    cell: the constant fit and its refinement, the nested start and the starts in nu). With skewed standardized
    residuals and symmetric errors the EGARCH now gets a warning too, with the measured rejection rates of gamma = 0
    (with n 1000 the refit with dist='skewt' that it asks for did not reject less: 6.4% against 6.0% in one cell and
    8.6% against 5.8% in another, with innovations of skewness -1.4, 500 series each; the gain was measured with n 2500).
    Several extreme returns (v2.12.16): when the asymmetry LR rejects and still rejects without the largest |z|, it is
    computed again without the 2 and then the 3 largest (asymmetry_lr["without_largest_k"]: the checks run, k = 1
    first, each with k, labels, values, zs, lr, p and gamma, or None; it stops at the first that no longer rejects,
    and a warning says on how many observations the rejection rests). With falls of 12 SDs planted in a symmetric
    GARCH-t(5), the warning came in 36 of 39 rejections with 2 falls and n 500 (16 with the check of one alone), 23
    of 26 with n 2000 (13), and with 3 falls in 34 of 38 (6) and 46 of 46 (22); the LR rejected without a warning in
    0% to 6.7% of those series (22% to 53% with the check of one). The price: with a real asymmetry and no extreme
    return planted the warning came in 14 of 51 rejections with gamma 0.10 and n 500 (7 with the check of one), 7 of
    34 with gamma 0.05 and n 1000 (5), 3 of 34 with gamma 0.25 and n 1000 (2; a design with persistence 1.055, where
    in 8 more of the 34 the check could not be run) and 1 of 80 with gamma 0.10 and n 2000 (0): in a short sample the
    warning does not rule out asymmetry. The LR of the check fits its GARCH from arch's default start alone, so it
    is not the LR garch_fit would give on the reduced series (_lr_without_largest).
    Bounds of the QML (v2.12.16): with variance_dummies a NOTICE says when alpha or beta (at or under 1e-6) or omega
    (1e-6 of the variance) is at its bound, where the standard errors do not have their usual reading (26 of 90 fits
    of the measurement, 11 of them in a design without ARCH; there they differed by up to 4.1% from a sandwich of
    analytic scores, against 0.04% in the 64 interior fits, the reference of the test). The NOTICE covers those
    three lower bounds only: a GJR that ends on alpha + gamma = 0, or a persistence at its upper bound, gets none."""
    from statsmodels.stats.diagnostic import acorr_ljungbox
    s = _returns(r)
    dist = _dist_name(dist)       # arch takes "SkewT" or "StudentsT"; the checks below compare the skill's names
    if vol not in ("garch", "gjr", "egarch"):
        raise ValueError("vol must be 'garch', 'gjr' or 'egarch'")
    if dist not in ("normal", "t") and variance_dummies is not None:
        raise ValueError("with variance_dummies, dist must be 'normal' or 't'")
    warn = []
    # v2.12.4: the fit runs on c·r with c a power of ten that puts the SD in [1, 10) (see _unit_scale), and every
    # number is returned in the units of r. Before, returns in decimals only got a warning, and arch's fit with
    # t errors failed in most series (an exception, or a wrong fit reported as converged)
    c = _unit_scale(s)
    sc = s * c
    lnc_n = 0.0          # n·ln c, set below: the density of r is c times that of c·r, so llf(r) = llf(c·r) + n·ln c
    if c != 1.0:
        warn.append(f"the returns were multiplied by {c:g} for the optimiser, which fails far from unit scale (e.g. "
                    "returns in decimals); every number reported here is in the units of r")
    if variance_dummies is None:
        from arch import arch_model
        spec = {"garch": dict(vol="GARCH", p=1, o=0, q=1), "gjr": dict(vol="GARCH", p=1, o=1, q=1),
                "egarch": dict(vol="EGARCH", p=1, o=1, q=1)}[vol]
        am = arch_model(sc, mean=mean, dist=dist, **spec)
        # v2.12.9: the constant-variance model of the same mean and distribution is nested in the GARCH and the GJR
        # (alpha = beta = 0, and gamma = 0), so the fit must reach its log-likelihood; its optimum is also one more
        # start (claude/scripts/v2129/mede_v2.py: without it, GARCH-t fits stopped below it in 2% to 8% of series
        # without ARCH, always with converged=True). v2.12.16: in the EGARCH too (alpha = gamma = beta = 0)
        const_fit = _const_fit(sc, mean, dist)
        res, starts = _multi_start_fit(am, vol, sc, nested=const_fit,
                                       nested_alt=getattr(const_fit, "unrefined", None), refine=True)
        const_llf = None if const_fit is None else float(const_fit.loglikelihood) + float(res.nobs) * np.log(c)
        lam_c = (float(const_fit.params["lambda"]) if const_fit is not None and "lambda" in const_fit.params.index
                 else np.nan)
        if np.isfinite(lam_c) and abs(lam_c) >= _LAMBDA_EDGE:
            # v2.12.13 (review r1, S2-1): near |lambda| = 1 the constant skewed t's maximum is not reliably found
            warn.append(f"NOTICE: the constant-variance model with skewed t errors has lambda = {lam_c:.3f}, at or "
                        f"above {_LAMBDA_EDGE} in size: near |lambda| = 1 its maximum is not reliably found (const_llf "
                        "was up to 0.66 below it with |lambda| of 0.97 to 0.999, n 1000 and 3000, in the measurement "
                        "of v2.12.13; that is not a bound), so neither the absence of the WARNING against it nor an "
                        "LR against constant variance from const_llf is settled; with n of a few hundred and a "
                        "strong skew it comes often, and its absence was measured only up to |lambda| 0.99 and n "
                        "250 to 3000")
        if const_fit is None:
            warn.append("NOTICE: the check against the constant-variance model (nested in this one) could not be "
                        "run: arch's fit of it did not converge")
        elif int(res.convergence_flag) == 0 and float(res.loglikelihood) < float(const_fit.loglikelihood) - _NESTED_TOL:
            warn.append(f"WARNING: this fit's log-likelihood is "
                        f"{float(const_fit.loglikelihood) - float(res.loglikelihood):.3g} below that of the "
                        "constant-variance model with the same mean and errors, which is nested in it: the optimiser "
                        "stopped short of the maximum. Do not report this fit, its persistence or an LR against "
                        "constant variance computed from it")
        if starts["default_below"]:
            warn.append(f"NOTICE: the optimiser's default start stopped at a log-likelihood {starts['gap']:.3g} below "
                        f"the best of the {starts['tried']} starts tried; the fit reported is the best one (with one "
                        "start, as before v2.12.7, the numbers would have been those of the lower optimum)"
                        + ("; the default was below the constant-variance model nested in this one, so the higher "
                           "start is kept even with a gain under 0.05" if starts.get("below_nested_switch") else ""))
        if starts["shape"]["switch"]:
            sh = starts["shape"]
            warn.append(f"NOTICE: a start in the tail shape alone raised the log-likelihood by {sh['gap']:.3g}: "
                        f"{sh['param']} went from {sh['from']:.4g} to {sh['to']:.4g} (the likelihood is nearly flat in "
                        f"{sh['param']} when the tails are light, and the other starts do not move it; before v2.12.16 "
                        "the lower fit was reported). The log-likelihood, AIC and BIC are those of the higher fit")
        if starts["default_failed"]:
            warn.append(f"NOTICE: the optimiser's default start did not converge; the fit reported converged from another "
                        f"of the {starts['tried']} starts tried, at least as high as where the default stopped (with one "
                        "start, as before v2.12.7, the fit would have been reported as not converged)")
        if starts["default_failed_higher"]:
            warn.append(f"NOTICE: the optimiser's default start did not converge, and the {starts['n_converged']} of "
                        f"the other {starts['tried'] - 1} starts that converged all stopped below the point where it "
                        "stopped: the maximum was not found, so the fit is the default one, reported as not converged")
        if vol == "egarch" and len(sc) < EGARCH_MIN_N:
            warn.append(f"WARNING: EGARCH with {len(sc)} returns, fewer than {EGARCH_MIN_N}: its likelihood has several "
                        "optima at this size and no number of starts settles which is the maximum (EGARCH-t "
                        "simulations: a grid of 36 starts found a higher one than the starts used here in 23% to "
                        "32% of series with n 200 and 300 in v2.12.7, and, with the starts of v2.12.16, in 3.3% with "
                        "n 500, 1% with 750 and none with 1000). Do not report this fit nor any of its "
                        "coefficients (the asymmetry gamma included); use vol='gjr', which "
                        "models the same asymmetry, or a longer sample")
        params_s = res.params
        try:
            cov_s = np.asarray(res.param_cov, float)
        except np.linalg.LinAlgError:
            # v2.12.4: arch inverts the Hessian for the covariance and raised when it was singular
            cov_s = np.full((len(params_s), len(params_s)), np.nan)
            warn.append("the parameter covariance could not be computed (singular Hessian): standard errors, the "
                        "persistence CI and every test that uses them are not available; do not report this fit")
        params, param_cov = _from_scaled(params_s, cov_s, vol, c)
        se = pd.Series(np.sqrt(np.clip(np.diag(param_cov), 0, None)), index=params.index)
        se[~np.isfinite(np.diag(param_cov))] = np.nan
        z = res.std_resid.dropna().to_numpy()
        lnc_n = float(res.nobs) * np.log(c)
        llf_s = float(res.loglikelihood)
        llf, k_par = llf_s + lnc_n, len(params)
        conv = int(res.convergence_flag) == 0
        pers = _persistence(vol, dist, params)
        omega = params.get("omega", np.nan)
        cond_var = res.conditional_volatility ** 2 / c ** 2
        dummies = None
    else:
        if vol == "egarch":
            raise ValueError("variance_dummies are supported for 'garch' and 'gjr'")
        Dd = pd.DataFrame(variance_dummies).astype(float).reindex(s.index)
        if Dd.isna().any().any():
            raise ValueError("variance_dummies must cover every date of r")
        if mean != "Constant":
            raise ValueError("with variance_dummies the mean is a constant (mean='Constant')")
        th, se_, llf_s, s2, names, conv_flag, cov_s = _garch_mle(sc.to_numpy(), Dd.to_numpy(), vol == "gjr", dist,
                                                                 return_cov=True)
        starts = None
        const_llf = None
        # v2.12.7: the same model without the regressors, fitted by arch, is nested in this one, so the QML must reach
        # at least its log-likelihood. With persistence near 1 the QML stopped below it (10% to 22.5% of series with a
        # true persistence of 0.999, n 1000 and 2500, always with converged=True; neither a start from arch's fit nor a
        # bound of 1 instead of 0.9999 changed that: claude/scripts/v2127/mede_vdummies.py, diag_vdummies.py)
        nested_llf = np.nan
        try:
            from arch import arch_model
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fn = arch_model(sc, mean="Constant", vol="GARCH", p=1, o=1 if vol == "gjr" else 0, q=1,
                                dist=dist).fit(disp="off", show_warning=False)
            if int(fn.convergence_flag) == 0:
                nested_llf = float(fn.loglikelihood)
        except Exception:  # noqa: BLE001 (no check then; said below)
            pass
        if not np.isfinite(nested_llf):
            warn.append("NOTICE: the check against the model without the regressors could not be run (arch's fit of "
                        "it did not converge)")
        elif llf_s < nested_llf - _START_GAP:
            warn.append(f"WARNING: this fit's log-likelihood is {nested_llf - llf_s:.3g} below that of the same model "
                        "without the regressors (arch), which is nested in it: the optimiser stopped short of the "
                        "maximum (it happens with a persistence near 1). Do not report this fit or its regressor "
                        "tests; the model without the regressors is garch_fit without variance_dummies")
        # v2.12.16: a variance parameter at its bound. The sandwich standard errors assume an interior optimum
        v_sc = float(np.var(sc.to_numpy()))
        at_bound = [nm for nm, val in zip(names, th) if (nm in ("alpha[1]", "beta[1]") and val <= _AT_BOUND)
                    or (nm == "omega" and val <= _AT_BOUND * v_sc)]
        if at_bound:
            warn.append(f"NOTICE: {', '.join(at_bound)} {'is' if len(at_bound) == 1 else 'are'} at the lower bound of "
                        "the parameter space: the standard errors, tests and intervals of this fit (the regressor "
                        "tests included) assume an optimum inside it and do not have their usual reading here (in "
                        "the measurement of v2.12.16 they also differed by up to 4% from standard errors computed "
                        "from analytic scores in such fits, against 0.04% in the others)")
        dn = [f"delta[{col}]" for col in Dd.columns]
        names = names + dn + (["nu"] if dist == "t" else [])
        params, param_cov = _from_scaled(pd.Series(th, index=names), cov_s, vol, c)
        se = pd.Series(np.sqrt(np.clip(np.diag(param_cov), 0, None)), index=names)
        se[~np.isfinite(np.diag(param_cov))] = np.nan
        z = (sc.to_numpy() - th[0]) / np.sqrt(s2)
        lnc_n = len(s) * np.log(c)
        llf = llf_s + lnc_n
        k_par, conv = len(th), bool(conv_flag)
        pers = _persistence(vol, dist, params)   # normal or t here: κ = 1/2
        omega = params["omega"] + float(Dd.mean().to_numpy() @ params[dn].to_numpy())
        cond_var = pd.Series(s2 / c ** 2, index=s.index)
        dummies = pd.DataFrame({"coef": params[dn], "se": se[dn]})
        dummies["z"] = dummies["coef"] / dummies["se"]
        dummies["p"] = 2 * stats.norm.sf(np.abs(dummies["z"]))
    n = len(s)
    kappa = _neg_weight(dist, params) if vol == "gjr" else np.nan
    pers_se, pers_ci = _persistence_delta(vol, dist, params, param_cov, 1 - alpha)
    half_life = _half_life(pers)
    half_life_ci = (_half_life(pers_ci[0]), _half_life(pers_ci[1]))
    uncond = float(omega / (1 - pers)) if vol != "egarch" and pers < 1 else np.nan
    lb_z = acorr_ljungbox(z, lags=[lags], return_df=True).iloc[0]
    lb_z2 = acorr_ljungbox(z ** 2, lags=[lags], return_df=True).iloc[0]
    sb = sign_bias_test(z, show=False, alpha=alpha, lags=lags)
    asym = None
    if vol == "garch" and variance_dummies is None:
        # the asymmetry test that has power: LR of the GJR against this GARCH (γ = 0). The sign-bias tests lose
        # power with fat tails (v2.4.7.1: Ibovespa 2010-2026, sign bias p = 0.77, LR p = 2e-8)
        from arch import arch_model
        try:
            am_g = arch_model(sc, mean=mean, dist=dist, vol="GARCH", p=1, o=1, q=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rg = am_g.fit(disp="off", show_warning=False)
                # v2.12.2: a second search from the GARCH estimates with γ = 0, a point of the GJR whose likelihood
                # is that of the GARCH. With near-normal data (ν large, a flat likelihood) the default start
                # stopped below the GARCH's likelihood and the LR was reported as not available (7% to 17% of
                # GARCH samples with normal innovations, n = 500 to 5000)
                try:
                    start = [float(params_s[nm]) if nm in params_s.index else 0.0 for nm in rg.params.index]
                    rg2 = am_g.fit(disp="off", show_warning=False, starting_values=np.array(start))
                    if rg2.convergence_flag == 0 and (rg.convergence_flag != 0
                                                      or float(rg2.loglikelihood) > float(rg.loglikelihood)):
                        rg = rg2
                except Exception:  # noqa: BLE001 — the first search stands
                    pass
            ok_fit = rg.convergence_flag == 0 and float(rg.loglikelihood) >= llf_s - 1e-4
        except Exception:  # noqa: BLE001 — the asymmetry check must never break the main fit
            rg, ok_fit = None, False
        if ok_fit:
            lr = max(0.0, 2 * (float(rg.loglikelihood) - llf_s))
            p_lr = float(stats.chi2.sf(lr, 1))
            try:
                g_se = float(rg.std_err["gamma[1]"])
            except np.linalg.LinAlgError:      # v2.12.4: a singular covariance of the GJR went through garch_fit
                g_se = float("nan")
            asym = {"lr": lr, "p": p_lr, "gamma": float(rg.params["gamma[1]"]),
                    "gamma_se": g_se, "gjr_bic": float(rg.bic) - 2 * lnc_n}
        else:
            asym = {"lr": np.nan, "p": np.nan, "gamma": np.nan, "gamma_se": np.nan, "gjr_bic": np.nan}
            warn.append("asymmetry LR not available: the GJR fit did not converge or did not reach the likelihood "
                        "of this GARCH (look at the extreme returns and the convergence of the fit); fit 'gjr' directly and read its γ")
        if ok_fit and p_lr < alpha:
            # v2.12.3: one extreme return can make the LR reject in a symmetric GARCH (see the docstring). The LR is
            # computed again with the observation of the largest |z| set to the sample mean; when it no longer
            # rejects, a warning qualifies the rejection (it does not replace the LR). v2.12.16: the same with the
            # two and the three largest |z| (with two or three extreme returns the check of one did not protect),
            # stopping at the first that no longer rejects
            checks = []
            for k_wl in range(1, _WITHOUT_LARGEST_K + 1):
                w_k = _lr_without_largest(sc, res.std_resid, mean, dist, k=k_wl)
                if w_k is not None:
                    w_k["value"] = w_k["value"] / c    # the fit ran on c·r; the returns are reported in r's units
                    w_k["values"] = [v_ / c for v_ in w_k["values"]]
                checks.append(w_k)
                if w_k is not None and np.isfinite(w_k["p"]) and w_k["p"] >= alpha:
                    break
            asym["without_largest"] = checks[0]
            asym["without_largest_k"] = checks
            wl = checks[-1]
            stopped = wl is not None and np.isfinite(wl["p"]) and wl["p"] >= alpha
            if stopped and wl["k"] == 1:
                warn.append(f"the asymmetry LR rests on one observation: with the return of the largest |z| "
                            f"({wl['label']}: {wl['value']:.4g}, z = {wl['z']:.1f}) set to the sample mean, LR = "
                            f"{wl['lr']:.2f}, p = {wl['p']:.2g} (it was {lr:.2f}, p = {p_lr:.2g}). A single extreme "
                            "return, up or down, can produce this rejection without any asymmetric response; look "
                            "at that date and do not read the LR or γ as evidence of asymmetry on this sample alone")
            elif stopped:
                obs = "; ".join(f"{lb}: {vv:.4g}, z = {zz:.1f}" for lb, vv, zz in zip(wl["labels"], wl["values"], wl["zs"]))
                warn.append(f"the asymmetry LR rests on {wl['k']} observations: with the returns of the {wl['k']} "
                            f"largest |z| ({obs}) set to the sample mean, LR = {wl['lr']:.2f}, p = {wl['p']:.2g} (it "
                            f"was {lr:.2f}, p = {p_lr:.2g}). A few extreme returns can produce this rejection without "
                            "any asymmetric response; look at those dates and do not read the LR or γ as evidence of "
                            "asymmetry on this sample alone. With a real asymmetry this warning also comes (see the "
                            "docstring for how often)")
            elif any(w_k is None for w_k in checks):
                warn.append("the check of whether the asymmetry LR rests on one observation could not be run (a fit "
                            "without the return of the largest |z| failed): look at the extreme returns before "
                            "reading the LR" if checks[0] is None and all(w_k is None for w_k in checks) else
                            "the check of whether the asymmetry LR rests on a few observations could not be run for "
                            f"k = {', '.join(str(i + 1) for i, w_k in enumerate(checks) if w_k is None)} of the largest "
                            "|z| (a fit without them failed): look at the extreme returns before reading the LR")
            warn.append(f"asymmetry omitted: the GJR improves on this symmetric GARCH (LR = {lr:.2f}, p = {p_lr:.2g}, "
                        f"γ = {asym['gamma']:.4f}); use 'gjr' or 'egarch'"
                        + (f" — the sign-bias tests miss it here (joint p = {sb['joint_p']:.3f}): they have little "
                           "power with fat tails" if sb["joint_p"] >= alpha else ""))
    # v2.12.2: skewed standardized residuals under a symmetric error distribution. The self-normalized t of z³
    # (mean / (SD / sqrt(n))) stays near its level under fat tails, where the classical skewness test does not
    z3 = z ** 3
    sd3 = float(np.std(z3, ddof=1)) if len(z3) > 2 else 0.0
    skew_t = float(np.mean(z3) / (sd3 / np.sqrt(len(z3)))) if sd3 > 0 else float("nan")
    skew_p = float(2 * stats.norm.sf(abs(skew_t))) if np.isfinite(skew_t) else float("nan")
    if vol in ("garch", "gjr") and dist not in _SKEWT and variance_dummies is None and skew_p < alpha:
        warn.append(f"the standardized residuals are skewed (self-normalized t of z³ = {skew_t:.2f}, p = {skew_p:.2g}) "
                    f"and '{dist}' errors are symmetric: γ can absorb part of the skewness and the asymmetry LR "
                    "may reject too often in long samples (measured with innovations of skewness -1: 6%, 8% and 14% "
                    "at 5% with n = 500, 2000 and 5000; 7%, 5% and 5% with dist='skewt'); refit with dist='skewt' "
                    "before reading asymmetry_lr or γ")
    if vol == "egarch" and dist not in _SKEWT and skew_p < alpha:
        # v2.12.16: the same reading for the EGARCH's γ, measured (claude/scripts/v21216/p0_vol14.py, M3)
        warn.append(f"the standardized residuals are skewed (self-normalized t of z³ = {skew_t:.2f}, p = {skew_p:.2g}) "
                    f"and '{dist}' errors are symmetric: in long samples γ can absorb part of the skewness (measured "
                    "with a symmetric response, γ = 0, and innovations of skewness -1: the test of γ = 0 rejected at "
                    "5% in 6.0% of 500 series with n = 1000, as often as with symmetric innovations, 6.6%, and in "
                    "8.3% of 300 with n = 2500, against 4.0% with dist='skewt'); refit with dist='skewt' before "
                    "reading γ in a long sample")
    if vol == "gjr" and dist in _SKEWT and not np.isfinite(kappa):
        warn.append("E[z²·1(z<0)] of the fitted skewed t could not be computed: the persistence uses γ/2, which is "
                    "exact only for symmetric errors")
    if pers < 1 and np.isfinite(pers_ci[1]) and pers_ci[1] >= 1:
        warn.append(f"the {100 * (1 - alpha):g}% CI of the persistence reaches 1 ({pers_ci[0]:.4f} to {pers_ci[1]:.4f}): an "
                    "integrated variance (IGARCH) is not ruled out, and the half-life is imprecise")
    if pers >= 1:
        warn.append(f"persistence {pers:.4f} ≥ 1: integrated (IGARCH-like); unconditional variance undefined. "
                    + _BREAK_NOTE)
    elif pers > 0.99:
        warn.append(f"persistence {pers:.4f}: shocks last for months (half-life {half_life:.0f} periods). "
                    + _BREAK_NOTE)
    if lb_z2["lb_pvalue"] < alpha:
        warn.append("Ljung-Box rejects on z²: volatility dynamics not captured")
    if lb_z["lb_pvalue"] < alpha:
        warn.append("Ljung-Box rejects on z: autocorrelation left in the mean (add AR terms)")
    if (sb["joint_p"] < alpha and not sb["warnings"] and vol == "garch"
            and (asym is None or not asym["p"] < alpha)):
        warn.append("sign-bias tests reject: the symmetric GARCH misses an asymmetry; try 'gjr' or 'egarch'")
    if not conv:
        warn.append("the optimiser did not report convergence")
    tab = pd.DataFrame({"coef": params, "se": se})
    tab["z"] = tab["coef"] / tab["se"]
    tab["p"] = 2 * stats.norm.sf(np.abs(tab["z"]))
    out = {"params": tab, "persistence": float(pers), "persistence_se": pers_se,
           "persistence_ci": (float(pers_ci[0]), float(pers_ci[1])), "neg_weight": kappa, "half_life": half_life, "half_life_ci": half_life_ci,
           "unconditional_variance": uncond,
           "llf": llf, "aic": -2 * llf + 2 * k_par, "bic": -2 * llf + k_par * np.log(n), "n": n,
           "ljung_box_z": {"stat": float(lb_z["lb_stat"]), "p": float(lb_z["lb_pvalue"])},
           "ljung_box_z2": {"stat": float(lb_z2["lb_stat"]), "p": float(lb_z2["lb_pvalue"])},
           "sign_bias": sb, "std_resid": pd.Series(z, index=s.index[-len(z):]), "conditional_variance": cond_var,
           "variance_dummies": dummies, "asymmetry_lr": asym, "warnings": warn,
           "vol": vol, "dist": dist, "converged": bool(conv), "std_resid_skew": {"t": skew_t, "p": skew_p},
           "scale": float(c), "starts": starts,
           "nested_llf": (nested_llf + lnc_n) if variance_dummies is not None else None,
           "const_llf": const_llf,
           "param_cov": pd.DataFrame(np.asarray(param_cov, float), index=params.index, columns=params.index),
           "method": {"garch": "GARCH(1,1)", "gjr": "GJR-GARCH(1,1) (threshold in the variance)",
                      "egarch": "EGARCH(1,1) (log-variance; not a threshold GARCH)"}[vol]
           + f", {dist} errors" + (", regressors in the variance by own QML (Bollerslev-Wooldridge SEs)"
                                   if variance_dummies is not None else ", arch")}
    if show:
        print(f"\n{out['method']} (n = {n})")
        print(tab.to_string(float_format=_fmt_sig))
        print(f"Persistence {pers:.4f} (SE {pers_se:.4f}; {100 * (1 - alpha):g}% CI {pers_ci[0]:.4f} to {pers_ci[1]:.4f})"
              + (f" [κ = E[z²·1(z<0)] = {kappa:.4f}]" if vol == "gjr" and dist in _SKEWT else "")
              + f"; half-life {half_life:.1f} periods ({100 * (1 - alpha):g}% CI {half_life_ci[0]:.1f} to "
              + f"{half_life_ci[1]:.1f})"
              + (" [log-variance: not comparable with a GARCH/GJR half-life]" if vol == "egarch" else "")
              + (f"; unconditional variance {uncond:.4g}" if np.isfinite(uncond) else ""))
        print(f"Ljung-Box({lags}) z: p = {lb_z['lb_pvalue']:.4f}; z²: p = {lb_z2['lb_pvalue']:.4f}; sign bias joint "
              f"p = {sb['joint_p']:.4f}; AIC {out['aic']:.2f}, BIC {out['bic']:.2f}")
        if asym is not None:
            print(f"Asymmetry (LR, GJR vs this GARCH): LR = {asym['lr']:.2f}, p = {asym['p']:.4g}; γ = {asym['gamma']:.4f} "
                  f"(SE {asym['gamma_se']:.4f})")
        if dummies is not None:
            print("Regressors in the variance:\n" + dummies.to_string(float_format=_fmt_sig))
        for w in warn:
            print("Warning:", w)
    return _quiet.tell(out, show, "volatility.garch_fit")


# =============================================================================
# News impact: next-period variance after a fall and after a rise of the same size
# =============================================================================
def _nic_var(vol: str, p: dict, a: float, k: float, sign: int) -> float:
    """Next-period variance after a shock of sign·k SDs when today's variance is a (Engle and Ng 1993)."""
    if vol == "egarch":       # arch: ln s²_{t+1} = ω + α(|z_t| - sqrt(2/π)) + γ z_t + β ln s²_t
        return float(np.exp(p["omega"] + p["alpha[1]"] * (k - np.sqrt(2 / np.pi)) + p.get("gamma[1]", 0.0) * sign * k
                            + p["beta[1]"] * np.log(a)))
    g = p.get("gamma[1]", 0.0) if sign < 0 else 0.0
    return float(p["omega"] + (p["alpha[1]"] + g) * k ** 2 * a + p["beta[1]"] * a)


def _abs_moment(dist: str, p: pd.Series) -> float:
    """E|z| of the standardized error distribution at the fitted shape parameters (numerical integral of arch's
    own density). arch's EGARCH centres |z| at sqrt(2/π), which is E|z| of the normal only."""
    from arch.univariate import GeneralizedError, Normal, SkewStudent, StudentsT
    from scipy import integrate
    dist = str(dist).lower()
    known = {"normal": Normal, "gaussian": Normal, "t": StudentsT, "studentst": StudentsT, "ged": GeneralizedError,
             "generalized error": GeneralizedError}
    if dist not in _SKEWT and dist not in known:
        raise ValueError(f"E|z| is not available for the error distribution {dist!r}: use at='last' or a number")
    d = SkewStudent() if dist in _SKEWT else known[dist]()
    th = np.array([float(p[nm]) for nm in d.parameter_names()])
    one = np.ones(1)
    f = lambda z: abs(z) * float(np.exp(d.loglikelihood(th, np.array([z]), one, individual=True)[0]))  # noqa: E731
    return float(integrate.quad(f, -np.inf, 0, limit=200)[0] + integrate.quad(f, 0, np.inf, limit=200)[0])


def _nic_start(vol: str, dist: str, p: pd.Series, at, last: float) -> float:
    if at == "last":
        return float(last)
    if at == "unconditional":
        if vol == "egarch":
            # E[ln s²] = (ω + α(E|z| - sqrt(2/π))) / (1 - β); its exponential is the variance at the mean
            # log-variance, below the unconditional variance (review r1 of v2.12.2, S2-2)
            return float(np.exp((p["omega"] + p["alpha[1]"] * (_abs_moment(dist, p) - np.sqrt(2 / np.pi)))
                                / (1 - p["beta[1]"])))
        return float(p["omega"] / (1 - _persistence(vol, dist, p, strict=True)))
    return float(at)


def news_impact(fit: dict, shocks=(1.0, 2.0, 3.0), at="unconditional", alpha: float = ALPHA, show: bool = True) -> dict:
    """News impact of a garch_fit result: the variance of the next period after a fall and after a rise of the
    same size, their ratio with a confidence interval, and the test that the ratio is 1 (Engle and Ng 1993).

    Returns a dict (v2.12.2: keys exact):
      "table"           DataFrame indexed by the shock size in SDs ("shock_sd"), columns ["var_fall", "var_rise",
                        "estimate", "se_log", "ci_low", "ci_high", "z", "p"]: "estimate" is var_fall / var_rise
      "estimand"        "next-period variance after a fall / after a rise of the same size"
      "start_variance"  float, today's variance the two shocks start from
      "method"          str, e.g. "news impact of GJR-GARCH(1,1) (threshold in the variance), t errors, from the
                        unconditional variance"
      "n"               int
      "used"            dict, keys ["vol", "dist", "at", "start_variance", "shocks", "level", "n",
                        "skill_version"]
      "warnings"        list of dicts with keys ["level", "message", "action"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    fit: the dict returned by garch_fit (vol 'garch', 'gjr' or 'egarch'; not with variance_dummies). A shock of k
    SDs is r - mean = ∓k·sqrt(start variance). at: "unconditional" (GARCH/GJR: ω/(1 - persistence); EGARCH: the
    variance at the mean log-variance, exp((ω + α(E|z| - sqrt(2/π)))/(1 - β)) with E|z| of the fitted errors,
    which is below the unconditional variance and is named so in "method"), "last" (the last fitted conditional
    variance) or a positive number. The interval is exp(log ratio ± z·SE), SE by the delta method on the log ratio from the
    fit's parameter covariance (numerical gradient; with 'skewt' and at="unconditional" η and λ enter too); p is
    two-sided for ratio = 1. For a symmetric GARCH the ratio is 1 by construction (SE 0, p NaN): fit 'gjr' or
    'egarch' to estimate it. For EGARCH the ratio is exp(-2γk), whatever the starting variance. The rows are not
    separate tests: every row tests γ = 0. In an EGARCH all rows have the same p (the Wald test of γ = 0); in a
    GJR the Wald p changes with the shock size (measured with γ = 0.12: the rows fell on opposite sides of 0.05
    in 6% to 16% of samples of 300 to 1000), so decide on asymmetry by the asymmetry_lr of a 'garch' fit of the
    same returns; the rows say how large the effect is. With t or skewed-t errors the unconditional variance of
    an EGARCH may not be finite; the EGARCH start does not use it. A ratio without its interval is not evidence
    of asymmetry. The computation runs in the unit garch_fit fitted in (its "scale"); the variances are reported
    in the units of r (v2.12.4: on a fit in decimals the SE was NaN)."""
    from reporting import SKILL_VERSION, _finding, _print_findings
    need = ("params", "vol", "dist", "param_cov", "conditional_variance", "n")
    if not isinstance(fit, dict) or any(k_ not in fit for k_ in need):
        raise ValueError("fit must be the dict returned by garch_fit (v2.12.2 or later)")
    if fit.get("variance_dummies") is not None:
        raise ValueError("news_impact does not take a fit with variance_dummies: the next period's variance "
                         "depends on that period's regressors")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    ks = np.atleast_1d(np.asarray(shocks, float))
    if ks.size == 0 or not np.all(np.isfinite(ks)) or np.any(ks <= 0) or len(set(ks.tolist())) != ks.size:
        raise ValueError("shocks must be distinct positive numbers (sizes in standard deviations)")
    vol, dist = fit["vol"], fit["dist"]
    par = fit["params"]["coef"].astype(float)
    cov = fit["param_cov"].to_numpy(float)
    last = float(pd.Series(fit["conditional_variance"]).dropna().iloc[-1])
    if isinstance(at, str):
        if at not in ("unconditional", "last"):
            raise ValueError("at must be 'unconditional', 'last' or a positive number")
    elif isinstance(at, (bool, np.bool_)) or not np.isfinite(float(at)) or float(at) <= 0:
        raise ValueError("at must be 'unconditional', 'last' or a positive number")
    warns = []
    if at == "unconditional":
        pers = float(fit["persistence"])
        if not pers < 1:
            raise ValueError(f"persistence {pers:.4f} >= 1: there is no unconditional variance to start from; "
                             "use at='last' or a number")
    # v2.12.4: the computation runs in the unit garch_fit fitted in (c·r, fit["scale"]); the derivative steps of the
    # SE are relative to max(1, |θ|), so with ω ~ 1e-5 (returns in decimals) a step left the parameter space and the
    # SE came out NaN. The ratio does not depend on the unit; the variances are reported in the units of r
    c = float(fit.get("scale", 1.0))
    if c != 1.0:
        par, cov = _from_scaled(par, cov, vol, 1.0 / c)
        par = par.astype(float)
        last = last * c ** 2
    at_c = at if isinstance(at, str) else float(at) * c ** 2
    a0 = _nic_start(vol, dist, par, at_c, last)
    if not np.isfinite(a0) or a0 <= 0:
        raise ValueError("the starting variance is not a positive number at these estimates; use at='last' or a number")

    def log_ratio(pv: pd.Series, k: float) -> float:
        a = _nic_start(vol, dist, pv, at_c, last)
        if not np.isfinite(a) or a <= 0:
            return np.nan
        d = pv.to_dict()
        lo_, hi_ = _nic_var(vol, d, a, k, -1), _nic_var(vol, d, a, k, +1)
        return float(np.log(lo_ / hi_)) if lo_ > 0 and hi_ > 0 else np.nan

    zq = float(stats.norm.ppf(1 - alpha / 2))
    cov_ok = cov.shape == (len(par), len(par)) and bool(np.all(np.isfinite(cov)))
    rows = []
    for k in ks:
        d = par.to_dict()
        vf, vr = _nic_var(vol, d, a0, k, -1) / c ** 2, _nic_var(vol, d, a0, k, +1) / c ** 2
        lr = log_ratio(par, k)
        grad = np.zeros(len(par))
        ok = cov_ok and np.isfinite(lr)
        if ok and vol != "garch":
            for i in range(len(par)):
                h = 1e-5 * max(1.0, abs(par.iloc[i]))
                up, dn = par.copy(), par.copy()
                up.iloc[i] += h
                dn.iloc[i] -= h
                try:
                    fu, fd = log_ratio(up, k), log_ratio(dn, k)
                except Exception:  # noqa: BLE001 — a step outside the support of the skewed t
                    fu = fd = np.nan
                if not (np.isfinite(fu) and np.isfinite(fd)):
                    ok = False
                    break
                grad[i] = (fu - fd) / (2 * h)
        var = float(grad @ cov @ grad) if ok else np.nan
        se = float(np.sqrt(var)) if np.isfinite(var) and var >= 0 else np.nan
        z = lr / se if np.isfinite(se) and se > 0 else np.nan
        rows.append({"shock_sd": float(k), "var_fall": vf, "var_rise": vr, "estimate": float(np.exp(lr)), "se_log": se,
                     "ci_low": float(np.exp(lr - zq * se)) if np.isfinite(se) else np.nan,
                     "ci_high": float(np.exp(lr + zq * se)) if np.isfinite(se) else np.nan,
                     "z": z, "p": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan})
    tab = pd.DataFrame(rows).set_index("shock_sd")
    a0 = a0 / c ** 2                     # the starting variance in the units of r
    if vol == "garch":
        warns.append(_finding("notice", "a symmetric GARCH gives the same variance after a fall and after a rise: "
                              "the ratio is 1 by construction, not an estimate",
                              "fit vol='gjr' or 'egarch' and pass that fit; garch_fit's asymmetry_lr tests the "
                              "symmetric model against the GJR"))
    elif not ((tab["var_fall"] > 0) & (tab["var_rise"] > 0)).all():
        warns.append(_finding("warning", "the variance equation gives a variance that is not positive at these "
                              "estimates and shock sizes",
                              "do not report these rows: check the fit (a negative α + γ) or use smaller shocks"))
    elif tab["se_log"].isna().any() or (tab["se_log"] == 0).any():
        warns.append(_finding("warning", "the standard error of the ratio could not be computed (the fit's "
                              "parameter covariance is not finite or is zero, or a step left the parameter space)",
                              "report the ratio as a point estimate without evidence of asymmetry, or refit "
                              "(check its convergence and the extreme returns)"))
    if not fit.get("converged", True):
        warns.append(_finding("warning", "the fit did not report convergence",
                              "do not report these numbers: refit (another distribution; check the extreme returns)"))
    if at == "last" and vol != "egarch":
        warns.append(_finding("notice", f"the shocks start from the last fitted variance ({a0:.4g}), so the ratio "
                              "describes that day, not the model in general",
                              "use at='unconditional' for a description of the model"))
    name = fit.get("method", vol).split(", arch")[0]
    where = {"unconditional": ("the variance at the mean log-variance (below the unconditional variance)"
                               if vol == "egarch" else "the unconditional variance"),
             "last": "the last fitted variance"}.get(
        at if isinstance(at, str) else "", f"a variance of {a0:.6g}")
    out = {"table": tab, "estimand": "next-period variance after a fall / after a rise of the same size",
           "start_variance": a0, "method": f"news impact of {name}, from {where}", "n": int(fit["n"]),
           "used": {"vol": vol, "dist": dist, "at": at if isinstance(at, str) else float(at), "start_variance": a0,
                    "shocks": [float(k) for k in ks], "level": 1 - alpha, "n": int(fit["n"]),
                    "skill_version": SKILL_VERSION},
           "warnings": warns}
    if show:
        print(f"\n{out['method']} (n = {out['n']}; start variance {a0:.4g})")
        print(tab.to_string(float_format=_fmt_sig))
        print(f"estimate = variance after a fall / after a rise; {100 * (1 - alpha):g}% CI; p two-sided for ratio = 1")
        if vol == "gjr":
            print("the rows test the same hypothesis (γ = 0) at different sizes, and their p-values differ: to "
                  "decide on asymmetry fit vol='garch' and read its asymmetry_lr, not one row")
        elif vol == "egarch":
            print("every row has the same p: it is the Wald test of γ = 0")
        _print_findings(warns)
    return _quiet.tell(out, show, "volatility.news_impact")
