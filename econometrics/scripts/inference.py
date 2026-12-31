"""
Statistical inference building blocks: describe a variable, test means, variances and proportions,
check a distribution, test association in tables, rank tests, correlations, power and multiple tests.
The foundation under the regression modules, and the code behind Teacher mode's Module 0
(references/statistics-foundations.md).

Describe
    describe_dist(x)                          n, mean, SD, quantiles, skewness, kurtosis (and Excel's excess
                                              kurtosis), Tukey outliers, Jarque-Bera
Means
    one_sample(x, mu0, sigma=None)            t test (z if sigma is known), CI, Cohen's d / Hedges' g
    two_sample(x, y, paired=False)            Welch t by default, pooled t on request, paired t;
                                              difference, CI, effect size, Brown-Forsythe check of variances
Variances
    variance_test(x, y=None, sigma2=None)     chi-square CI and test for one variance; F test and CI for a
                                              ratio of two, with the robust Brown-Forsythe and Bartlett tests
Proportions
    proportion_ci(count, nobs)                Wilson (default), Clopper-Pearson, Agresti-Coull, Wald, conservative
    proportion_test(count, nobs, value)       one proportion (exact binomial and score test) or two
                                              (pooled z, Newcombe CI for the difference, Fisher for small counts)
    n_for_proportion(margin, p=None)          sample size for a margin of error (with finite-population correction)
Distributions
    chisq_fit(...)                            chi-square goodness of fit with df = k - a - 1 and pooling of small cells
    normality(x)                              Shapiro-Wilk, Lilliefors, Jarque-Bera, D'Agostino, QQ-plot data
Tables
    contingency(table | data, row, col, strata=None)
                                              chi-square independence, Cramer's V, adjusted residuals, Fisher (2x2),
                                              odds ratio; with strata: CMH, Breslow-Day and Simpson's-paradox check
Ranks and correlation
    nonparametric(x, y=None, paired=False)    Wilcoxon signed-rank / Mann-Whitney with Hodges-Lehmann estimate,
                                              its CI and the rank-biserial correlation
    correlation_test(x, y, method)            Pearson, Spearman or Kendall with a Fisher-z CI
Planning and many tests
    power_curve(effect, n)                    power and beta of z/t tests (one-sample, paired, two-sample)
    n_for_power(effect, sd, power=0.8)        smallest n reaching the target power for a given true difference
    detectable_effect(estimate, se, df=None)  after a test that does not reject: the interval and the smallest effect
                                              that test would detect with 80% power, from the estimate and its SE
    adjust_pvalues(p, method)                 Bonferroni, Holm, Benjamini-Hochberg, Benjamini-Yekutieli

Conventions (SKILL.md section 5): a test returns a dict with estimand, estimate, se, ci_low, ci_high, p, n,
method, warnings and a plain-language verdict. A test that does not reject never says that H0 is true:
the verdict says the data are compatible with it and points to the interval (and to power_curve).
Every function prints a short summary unless show=False. With show=False a returned warning is still printed
(v2.12.28, _quiet.py).
"""
from __future__ import annotations

import decimal
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

import _console  # noqa: F401  (Windows-safe console output, see _console.py)
import _quiet
import _ties

ALPHA = 0.05
_ALTS = ("two-sided", "less", "greater")


# =============================================================================
# Helpers
# =============================================================================
def _clean(x, name="x"):
    s = pd.Series(np.asarray(x, dtype=float).ravel())
    n_missing = int(s.isna().sum())
    a = s.dropna().to_numpy()
    if a.size == 0:
        raise ValueError(f"{name} has no non-missing values")
    return a, n_missing


def _check_alt(alternative):
    if alternative not in _ALTS:
        raise ValueError(f"alternative must be one of {_ALTS}")


def _real(v):
    """v as a finite float when it is a real number (Python, numpy, Fraction, Decimal; a 0-d array is unwrapped), not
    a bool, a string or a container; else None."""
    if isinstance(v, np.ndarray) and v.ndim == 0:
        v = v.item()
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (numbers.Real, np.integer, np.floating, decimal.Decimal)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _check_alpha(alpha):
    """alpha strictly between 0 and 1, and large enough that 1 - alpha/2 is below 1 in double precision (v2.11.2:
    outside it the critical values are NaN or infinite). Returns it as a float."""
    a = _real(alpha)
    if a is None or not 0 < a < 1 or not 1 - a / 2 < 1:
        raise ValueError(f"alpha must be strictly between 0 and 1 (and above about 1e-16), got {alpha!r}")
    return a


def _whole(v, name):
    """v as a Python int when it is a whole number (int and numpy integers exactly, at any size; a float, Fraction or
    Decimal with no fractional part; a 0-d array unwrapped), else a ValueError with the skill's message."""
    if isinstance(v, np.ndarray) and v.ndim == 0:
        v = v.item()
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{name} must be a whole number, got {v!r}")
    if isinstance(v, (numbers.Integral, np.integer)):
        return int(v)
    if _real(v) is not None and v == int(v):
        return int(v)
    raise ValueError(f"{name} must be a whole number, got {v!r}")


def _check_counts(x, n):
    """A count x of n trials: whole numbers with 0 <= x <= n and n >= 1 (v2.11.2: int() used to truncate 4.7 to 4,
    and x < 0 or x > n gave an estimate below 0 or above 1 with p = NaN). Returns (x, n) as Python ints."""
    xi, ni = _whole(x, "count"), _whole(n, "nobs")
    if ni > 2 ** 63 - 1:   # review r2 of v2.11.2, S3-1: scipy's Clopper-Pearson refuses integers above int64
        raise ValueError(f"nobs is too large (above 2**63 - 1), got {n!r}")
    if not (ni >= 1 and 0 <= xi <= ni):
        raise ValueError(f"need 0 <= count <= nobs and nobs >= 1, got count = {x!r}, nobs = {n!r}")
    return xi, ni


def _p_value(stat, dist, alternative):
    """p-value of `stat` under a scipy distribution, for the given alternative."""
    if alternative == "two-sided":
        if getattr(dist, "dist", None) is not None and dist.dist.name in ("chi2", "f"):
            return float(np.minimum(1.0, 2 * np.minimum(dist.cdf(stat), dist.sf(stat))))
        return float(np.minimum(1.0, 2 * dist.sf(abs(stat))))
    return float(dist.sf(stat) if alternative == "greater" else dist.cdf(stat))


def _ci_symmetric(est, se, crit_two, crit_one, alternative):
    if alternative == "two-sided":
        return est - crit_two * se, est + crit_two * se
    if alternative == "greater":
        return est - crit_one * se, np.inf
    return -np.inf, est + crit_one * se


def _verdict(p, alpha, h0):
    if not np.isfinite(p):
        return "no test computed"
    if p < alpha:
        return f"rejects H0 ({h0}) at the {alpha:.0%} level (p = {p:.3g})"
    return (f"does not reject H0 ({h0}) at the {alpha:.0%} level (p = {p:.3g}): the data are compatible "
            "with H0, which is not evidence that H0 is true; report the interval and the power")


def _skill_version():
    from reporting import SKILL_VERSION
    return SKILL_VERSION


def _fmt(v, d=4):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "inf" if (isinstance(v, float) and np.isinf(v) and v > 0) else (
            "-inf" if (isinstance(v, float) and np.isinf(v)) else "nan")
    return _ties.general(v, d)      # v2.12.33: a number that would end in a rounded 5 gets the digits that show its side


def _print(res, extra=()):
    lines = [f"\n{res['method']}"]
    if res.get("estimand") is not None and np.isfinite(res.get("estimate", np.nan)):
        ci = ""
        if np.isfinite(res.get("ci_low", np.nan)) or np.isfinite(res.get("ci_high", np.nan)):
            ci = f", {1 - res.get('alpha', ALPHA):.0%} CI [{_fmt(res['ci_low'])}, {_fmt(res['ci_high'])}]"
        lines.append(f"  {res['estimand']}: {_fmt(res['estimate'])}{ci}  (n = {res['n']})")
    lines.extend(f"  {e}" for e in extra)
    if res.get("verdict"):
        lines.append(f"  Verdict: {res['verdict']}")
    for w in res.get("warnings", []):
        lines.append(f"  WARNING: {w}")
    print("\n".join(lines))


def _result(estimand, estimate, se, ci, p, n, method, alpha, h0=None, **extra):
    res = {"estimand": estimand, "estimate": float(estimate), "se": float(se),
           "ci_low": float(ci[0]), "ci_high": float(ci[1]), "p": float(p), "n": n,
           "method": method, "alpha": alpha, "warnings": []}
    if h0 is not None:
        res["h0"] = h0
        res["verdict"] = _verdict(p, alpha, h0)
    res.update(extra)
    return res


# =============================================================================
# Describe
# =============================================================================
def describe_dist(x, name: str = "x", alpha: float = ALPHA, show: bool = True) -> dict:
    """Summary of one variable before any model: location, spread, shape and outliers.

    Returns a dict (v2.7.2: keys exact):
      "estimand", "estimate", "se", "ci_low", "ci_high", "p", "n", "method", "alpha"   the mean, its SE and t
                       interval (estimand "mean"; p is NaN: no test)
      "warnings"       list of str
      "summary"        Series, index ["n", "missing", "mean", "sd", "se_mean", "cv", "min", "q1", "median", "q3", "max",
                       "iqr", "skewness", "kurtosis", "excess_kurtosis", "jb_stat", "jb_p", "outliers", "extreme_outliers"]
      "outlier_values" array of the values outside the fences
      "fences"         tuple (low, high)

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    kurtosis is the moment ratio b2 = m4 / m2^2 (3 for a normal). excess_kurtosis is the bias-adjusted
    G2 (0 for a normal), which is what Excel's KURT and pandas' .kurt() return: a value near 2 there is
    already heavy tails, not "lighter than normal". skewness is the adjusted G1 (Excel's SKEW).
    Outliers use Tukey's fences, Q1 - 1.5 IQR and Q3 + 1.5 IQR (3 IQR for extreme)."""
    a, n_missing = _clean(x, name)
    n = a.size
    if n < 2:
        raise ValueError("describe_dist needs at least 2 values")
    mean, sd = a.mean(), a.std(ddof=1)
    q1, med, q3 = np.quantile(a, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out_mask = (a < lo) | (a > hi)
    extreme = (a < q1 - 3 * iqr) | (a > q3 + 3 * iqr)
    skew = float(stats.skew(a, bias=False)) if n > 2 else np.nan
    b2 = float(stats.kurtosis(a, fisher=False, bias=True)) if n > 3 else np.nan
    g2 = float(stats.kurtosis(a, fisher=True, bias=False)) if n > 3 else np.nan
    jb = stats.jarque_bera(a)
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(1 - alpha / 2, n - 1)
    summary = pd.Series({"n": n, "missing": n_missing, "mean": mean, "sd": sd, "se_mean": se,
                         "cv": sd / mean if mean != 0 else np.nan, "min": a.min(), "q1": q1, "median": med,
                         "q3": q3, "max": a.max(), "iqr": iqr, "skewness": skew, "kurtosis": b2,
                         "excess_kurtosis": g2, "jb_stat": float(jb.statistic), "jb_p": float(jb.pvalue),
                         "outliers": int(out_mask.sum()), "extreme_outliers": int(extreme.sum())}, name=name)
    res = _result("mean", mean, se, (mean - tcrit * se, mean + tcrit * se), np.nan, n,
                  f"Description of {name}", alpha, summary=summary, outlier_values=a[out_mask],
                  fences=(lo, hi))
    w = res["warnings"]
    if n_missing:
        w.append(f"{n_missing} missing value(s) dropped; check whether they are missing at random "
                 "(data_prep.missing_report).")
    if out_mask.any():
        w.append(f"{int(out_mask.sum())} value(s) outside Tukey's fences [{lo:.4g}, {hi:.4g}] "
                 f"({int(extreme.sum())} beyond 3 IQR): check them before modelling; never drop them silently.")
    if np.isfinite(skew) and abs(skew) > 1:
        w.append(f"skewness {skew:.2f}: the mean and t intervals are sensitive to the tail; report the median "
                 "too and consider a log scale or a rank test.")
    if np.isfinite(g2) and g2 > 3:
        w.append(f"excess kurtosis {g2:.2f} (normal = 0): heavy tails; variance tests and normal-based "
                 "intervals for single values (VaR, prediction intervals) are unreliable.")
    if show:
        print(f"\nDescription of {name} (n = {n}, missing = {n_missing})")
        print(summary.drop(["n", "missing"]).to_string(float_format=lambda v: f"{v:.4g}"))
        print("  kurtosis: moment ratio, normal = 3; excess_kurtosis: normal = 0 (Excel KURT, pandas .kurt())")
        for e in w:
            print(f"  WARNING: {e}")
    return _quiet.tell(res, show, "inference.describe_dist")


# =============================================================================
# Means
# =============================================================================
def _cohen_d_ci(d, n_eff, alpha):
    se = np.sqrt(1 / n_eff + d ** 2 / (2 * n_eff))
    z = stats.norm.ppf(1 - alpha / 2)
    return se, (d - z * se, d + z * se)


def one_sample(x, mu0: float = 0.0, sigma: float | None = None, alternative: str = "two-sided",
               alpha: float = ALPHA, show: bool = True) -> dict:
    """Test H0: mean = mu0 and give a CI for the mean.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    t test with the sample SD (df = n - 1); z test only when the population sigma is truly known.
    The CI matches the alternative: two-sided, or a one-sided bound for 'greater'/'less'.
    Effect size: Cohen's d = (mean - mu0) / s and Hedges' g (small-sample corrected), with an approximate
    two-sided CI (whatever the alternative)."""
    _check_alt(alternative)
    a, n_missing = _clean(x)
    n = a.size
    if n < 2:
        raise ValueError("one_sample needs at least 2 values")
    m, s = a.mean(), a.std(ddof=1)
    if s == 0 and sigma is None:
        raise ValueError("all values are equal: no variation, so no t test or interval")
    if sigma is not None:
        se = sigma / np.sqrt(n)
        dist = stats.norm()
        crit2, crit1 = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(1 - alpha)
        method, df = "One-sample z test (sigma known)", np.inf
    else:
        se = s / np.sqrt(n)
        df = n - 1
        dist = stats.t(df)
        crit2, crit1 = stats.t.ppf(1 - alpha / 2, df), stats.t.ppf(1 - alpha, df)
        method = "One-sample t test"
    stat = (m - mu0) / se
    p = _p_value(stat, dist, alternative)
    ci = _ci_symmetric(m, se, crit2, crit1, alternative)
    d = (m - mu0) / s
    g = d * (1 - 3 / (4 * (n - 1) - 1))
    _, d_ci = _cohen_d_ci(d, n, alpha)
    sym = {"two-sided": "=", "greater": "<=", "less": ">="}[alternative]
    res = _result("mean", m, se, ci, p, n, method, alpha, h0=f"mean {sym} {mu0:g}",
                  statistic=float(stat), df=float(df), mu0=mu0, sd=float(s), cohen_d=float(d),
                  hedges_g=float(g), cohen_d_ci=d_ci, alternative=alternative)
    w = res["warnings"]
    if n_missing:
        w.append(f"{n_missing} missing value(s) dropped.")
    sk = stats.skew(a, bias=False) if n > 2 else 0.0
    if n < 30 and abs(sk) > 1:
        w.append(f"small sample (n = {n}) with skewness {sk:.2f}: the t interval can miss; compare with "
                 "nonparametric() or a bootstrap (estimation.bootstrap).")
    if sigma is not None:
        w.append("the z test assumes the population sigma is known; with sigma estimated from the data use the "
                 "t test (sigma=None).")
    if show:
        _print(res, [f"H0: mean {sym} {mu0:g}; statistic = {stat:.4g}" + (f", df = {df:g}" if np.isfinite(df) else "")
                     + f"; Cohen's d = {d:.3g} (Hedges' g = {g:.3g})"])
    return _quiet.tell(res, show, "inference.one_sample")


def two_sample(x, y, paired: bool = False, equal_var: bool = False, alternative: str = "two-sided",
               alpha: float = ALPHA, labels: tuple = ("x", "y"), show: bool = True) -> dict:
    """Difference of two means: mean(x) - mean(y).

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Independent samples: Welch's t by default (no equal-variance assumption, Satterthwaite df); the pooled
    t only with equal_var=True, and then a Brown-Forsythe test warns when the variances differ. The other
    version's p-value is returned too ('pooled_t' or 'welch_t') because textbooks and Excel show both.
    Paired samples (paired=True): t test on the differences, which removes the between-unit variation.
    Effect size: Cohen's d with the pooled SD (d_z, the mean difference over the SD of differences, when
    paired) and Hedges' g."""
    _check_alt(alternative)
    sym = {"two-sided": "=", "greater": "<=", "less": ">="}[alternative]
    h0 = f"mean({labels[0]}) - mean({labels[1]}) {sym} 0"
    if paired:
        xs, ys = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        if xs.size != ys.size:
            raise ValueError("paired samples must have the same length")
        keep = ~(np.isnan(xs) | np.isnan(ys))
        dlt = xs[keep] - ys[keep]
        n = dlt.size
        if n < 2:
            raise ValueError("need at least 2 complete pairs")
        m, s = dlt.mean(), dlt.std(ddof=1)
        if s == 0:
            raise ValueError("all paired differences are equal: no variation, so no t test or interval")
        se, df = s / np.sqrt(n), n - 1
        stat = m / se
        p = _p_value(stat, stats.t(df), alternative)
        ci = _ci_symmetric(m, se, stats.t.ppf(1 - alpha / 2, df), stats.t.ppf(1 - alpha, df), alternative)
        dz = m / s
        r = float(np.corrcoef(xs[keep], ys[keep])[0, 1]) if n > 2 else np.nan
        res = _result(f"mean difference ({labels[0]} - {labels[1]}, paired)", m, se, ci, p, n, "Paired t test",
                      alpha, h0=h0, statistic=float(stat), df=float(df), cohen_dz=float(dz),
                      hedges_g=float(dz * (1 - 3 / (4 * (n - 1) - 1))), pair_correlation=r,
                      alternative=alternative)
        if (~keep).any():
            res["warnings"].append(f"{int((~keep).sum())} incomplete pair(s) dropped.")
        if show:
            _print(res, [f"t = {stat:.4g}, df = {df}; d_z = {dz:.3g}; correlation within pairs = {r:.3g} "
                         "(the higher it is, the more pairing gains over two independent samples)"])
        return _quiet.tell(res, show, "inference.two_sample")

    a, ma = _clean(x, labels[0])
    b, mb = _clean(y, labels[1])
    n1, n2 = a.size, b.size
    if n1 < 2 or n2 < 2:
        raise ValueError("each sample needs at least 2 values")
    m1, m2 = a.mean(), b.mean()
    v1, v2 = a.var(ddof=1), b.var(ddof=1)
    diff = m1 - m2
    if v1 == 0 or v2 == 0:
        raise ValueError("a sample has no variation: the t tests are not defined; describe the groups instead")
    se_w = np.sqrt(v1 / n1 + v2 / n2)
    df_w = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
    se_p, df_p = np.sqrt(sp2 * (1 / n1 + 1 / n2)), n1 + n2 - 2
    t_w, t_p = diff / se_w, diff / se_p
    p_w, p_p = _p_value(t_w, stats.t(df_w), alternative), _p_value(t_p, stats.t(df_p), alternative)
    if equal_var:
        se, df, stat, p, method = se_p, df_p, t_p, p_p, "Two-sample t test (pooled variance)"
        other = {"welch_t": {"t": float(t_w), "df": float(df_w), "p": p_w}}
    else:
        se, df, stat, p, method = se_w, df_w, t_w, p_w, "Two-sample Welch t test (unequal variances)"
        other = {"pooled_t": {"t": float(t_p), "df": float(df_p), "p": p_p}}
    ci = _ci_symmetric(diff, se, stats.t.ppf(1 - alpha / 2, df), stats.t.ppf(1 - alpha, df), alternative)
    d = diff / np.sqrt(sp2)
    g = d * (1 - 3 / (4 * (n1 + n2) - 9))
    bf = stats.levene(a, b, center="median")
    res = _result(f"mean difference ({labels[0]} - {labels[1]})", diff, se, ci, p, n1 + n2, method, alpha,
                  h0=h0, statistic=float(stat), df=float(df), n1=n1, n2=n2, means=(float(m1), float(m2)),
                  sds=(float(np.sqrt(v1)), float(np.sqrt(v2))), cohen_d=float(d), hedges_g=float(g),
                  brown_forsythe_p=float(bf.pvalue), alternative=alternative, **other)
    w = res["warnings"]
    if ma or mb:
        w.append(f"{ma + mb} missing value(s) dropped.")
    if equal_var and bf.pvalue < alpha:
        w.append(f"the variances differ (Brown-Forsythe p = {bf.pvalue:.3g})"
                 + (" and the group sizes differ" if n1 != n2 else "")
                 + ": the pooled t test is not valid; use Welch (equal_var=False, the default).")
    if show:
        _print(res, [f"means {m1:.4g} vs {m2:.4g}; SDs {np.sqrt(v1):.4g} vs {np.sqrt(v2):.4g}; n {n1} vs {n2}",
                     f"t = {stat:.4g}, df = {df:.4g}; Cohen's d = {d:.3g} (Hedges' g = {g:.3g}); "
                     f"Brown-Forsythe test of equal variances p = {bf.pvalue:.3g}"])
    return _quiet.tell(res, show, "inference.two_sample")


# =============================================================================
# Variances
# =============================================================================
def variance_test(x, y=None, sigma2: float | None = None, groups: list | None = None,
                  alternative: str = "two-sided", alpha: float = ALPHA, show: bool = True) -> dict:
    """Inference on variances.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    One sample: CI for sigma^2 (and sigma) from (n-1) s^2 / sigma^2 ~ chi2(n-1); with sigma2, tests H0: sigma^2 = sigma2.
    Two samples: F = s_x^2 / s_y^2 ~ F(n_x-1, n_y-1), with a CI for the ratio, plus the Brown-Forsythe
    (Levene, median-centred) and Bartlett tests. groups=[a, b, c, ...]: k-sample Brown-Forsythe and Bartlett.
    The chi-square and F procedures (and Bartlett) assume normal data and fail badly with heavy tails;
    Brown-Forsythe does not, so it is the default check before choosing a pooled t."""
    _check_alt(alternative)
    if groups is not None:
        gs = [_clean(g, f"group {i}")[0] for i, g in enumerate(groups)]
        bf, bt = stats.levene(*gs, center="median"), stats.bartlett(*gs)
        res = _result("variances equal across groups", np.nan, np.nan, (np.nan, np.nan), float(bf.pvalue),
                      sum(g.size for g in gs), f"Equality of {len(gs)} variances (Brown-Forsythe)", alpha,
                      h0="all group variances are equal", brown_forsythe=float(bf.statistic),
                      brown_forsythe_p=float(bf.pvalue), bartlett=float(bt.statistic), bartlett_p=float(bt.pvalue),
                      variances=[float(g.var(ddof=1)) for g in gs])
        if show:
            _print(res, [f"Brown-Forsythe W = {bf.statistic:.4g} (p = {bf.pvalue:.3g}); Bartlett = {bt.statistic:.4g} "
                         f"(p = {bt.pvalue:.3g}, assumes normality)"])
        return _quiet.tell(res, show, "inference.variance_test")

    a, _ = _clean(x)
    n1 = a.size
    v1 = a.var(ddof=1)
    if v1 == 0:
        raise ValueError("x has no variation")
    if y is None:
        df = n1 - 1
        lo = df * v1 / stats.chi2.ppf(1 - alpha / 2, df)
        hi = df * v1 / stats.chi2.ppf(alpha / 2, df)
        if alternative == "greater":
            lo, hi = df * v1 / stats.chi2.ppf(1 - alpha, df), np.inf
        elif alternative == "less":
            lo, hi = 0.0, df * v1 / stats.chi2.ppf(alpha, df)
        if sigma2 is not None:
            stat = df * v1 / sigma2
            p = _p_value(stat, stats.chi2(df), alternative)
            sym = {"two-sided": "=", "greater": "<=", "less": ">="}[alternative]
            h0 = f"variance {sym} {sigma2:g}"
        else:
            stat, p, h0 = np.nan, np.nan, None
        res = _result("variance", v1, v1 * np.sqrt(2 / df), (lo, hi), p, n1,
                      "Chi-square inference on one variance", alpha, h0=h0, statistic=float(stat), df=df,
                      sd=float(np.sqrt(v1)), sd_ci=(float(np.sqrt(lo)), float(np.sqrt(hi))))
        extra = [f"SD = {np.sqrt(v1):.4g}, CI [{np.sqrt(lo):.4g}, {np.sqrt(hi):.4g}]"]
        if sigma2 is not None:
            extra.append(f"chi2 = {stat:.4g}, df = {df}")
    else:
        b, _ = _clean(y)
        n2 = b.size
        v2 = b.var(ddof=1)
        if v2 == 0:
            raise ValueError("y has no variation")
        d1, d2 = n1 - 1, n2 - 1
        f = v1 / v2
        p = _p_value(f, stats.f(d1, d2), alternative)
        lo, hi = f / stats.f.ppf(1 - alpha / 2, d1, d2), f / stats.f.ppf(alpha / 2, d1, d2)
        if alternative == "greater":
            lo, hi = f / stats.f.ppf(1 - alpha, d1, d2), np.inf
        elif alternative == "less":
            lo, hi = 0.0, f / stats.f.ppf(alpha, d1, d2)
        bf, bt = stats.levene(a, b, center="median"), stats.bartlett(a, b)
        sym = {"two-sided": "=", "greater": "<=", "less": ">="}[alternative]
        res = _result("variance ratio var(x)/var(y)", f, np.nan, (lo, hi), p, n1 + n2,
                      "F test of two variances", alpha, h0=f"var(x) / var(y) {sym} 1", statistic=float(f),
                      df=(d1, d2), brown_forsythe_p=float(bf.pvalue), bartlett_p=float(bt.pvalue),
                      variances=(float(v1), float(v2)))
        extra = [f"F = {f:.4g} with ({d1}, {d2}) df; robust Brown-Forsythe p = {bf.pvalue:.3g}; "
                 f"Bartlett p = {bt.pvalue:.3g}"]
        a = np.concatenate([a - a.mean(), b - b.mean()])
    g2 = stats.kurtosis(a, fisher=True, bias=False) if a.size > 3 else 0.0
    if abs(g2) > 1:
        res["warnings"].append(f"excess kurtosis {g2:.2f}: chi-square and F inference on variances assume normal "
                               "data and their true level can be far from the nominal one; rely on Brown-Forsythe "
                               "(two or more samples) or a bootstrap CI.")
    if show:
        _print(res, extra)
    return _quiet.tell(res, show, "inference.variance_test")


# =============================================================================
# Proportions
# =============================================================================
def _wilson_low(x: float, n: float, z: float) -> float:
    """Lower Wilson limit in a form without cancellation: (centre - half) multiplied by (centre + half) over itself
    gives x^2 / (n (x + z^2/2 + z sqrt(x (n - x) / n + z^2/4))), exactly 0 at x = 0 and accurate near 0 (v2.11.1)."""
    if x <= 0:
        return 0.0
    return x * x / (n * (x + z * z / 2 + z * np.sqrt(x * (n - x) / n + z * z / 4)))


def _wilson(x, n, z):
    """Wilson score interval for x successes in n trials (z = the normal quantile). v2.11.1: 0 exactly at x = 0 and
    1 exactly at x = n, never outside [0, 1]; the upper limit is the direct sum (only positive terms) while x <= n/2
    and the mirror 1 - lower(n - x) above, so both limits keep their relative precision (the old centre +/- half
    gave 0.9999999999999999 at x = n, 5.6e-17 or a negative number at x = 0, and values above 1). With z < 0 (a
    one-sided bound at a level below 50%) the roots of the score equation swap roles, as in the old form."""
    x, n, z = float(x), float(n), float(z)
    if z < 0:   # the one-sided z of proportion_test with alpha > 0.5: the two roots swap roles (review r1-A, A1)
        lo, hi = _wilson(x, n, -z)
        return hi, lo
    lo = _wilson_low(x, n, z)
    if 2 * x <= n:
        hi = min(1.0, (x + z * z / 2 + z * np.sqrt(x * (n - x) / n + z * z / 4)) / (n + z * z))
    else:
        hi = 1.0 - _wilson_low(n - x, n, z)
    return lo, hi


def _prop_intervals(x, n, alpha):
    z = stats.norm.ppf(1 - alpha / 2)
    p = x / n
    rows = {}
    h = z * np.sqrt(p * (1 - p) / n)
    rows["wald"] = (max(0.0, p - h), min(1.0, p + h))
    rows["wilson"] = _wilson(x, n, z)
    nt = n + z ** 2
    pt = (x + z ** 2 / 2) / nt
    h = z * np.sqrt(pt * (1 - pt) / nt)
    rows["agresti_coull"] = (max(0.0, pt - h), min(1.0, pt + h))
    lo = 0.0 if x == 0 else stats.beta.ppf(alpha / 2, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(1 - alpha / 2, x + 1, n - x)
    rows["clopper_pearson"] = (float(lo), float(hi))
    h = z / (2 * np.sqrt(n))
    rows["conservative"] = (max(0.0, p - h), min(1.0, p + h))
    tab = pd.DataFrame(rows, index=["ci_low", "ci_high"]).T
    tab["width"] = tab["ci_high"] - tab["ci_low"]
    return tab


def proportion_ci(count: int, nobs: int, method: str = "wilson", alpha: float = ALPHA, show: bool = True) -> dict:
    """Confidence interval for a proportion, with every common method side by side.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    wilson (default): inverts the score test, good coverage even for small n or p near 0 or 1; its limits are 0 and 1
    exactly at count = 0 and count = nobs (v2.11.1).
    clopper_pearson: exact, conservative (coverage at least 1 - alpha). agresti_coull: 'add z^2/2 successes
    and failures'. wald: p +/- z sqrt(p(1-p)/n), taught everywhere but with poor coverage when n p or
    n (1 - p) is small (Brown, Cai and DasGupta 2001). conservative: p +/- z / (2 sqrt(n)), the worst case p = 1/2."""
    count, nobs = _check_counts(count, nobs)
    alpha = _check_alpha(alpha)
    tab = _prop_intervals(count, nobs, alpha)
    if method not in tab.index:
        raise ValueError(f"method must be one of {list(tab.index)}")
    p = count / nobs
    res = _result("proportion", p, np.sqrt(p * (1 - p) / nobs), tuple(tab.loc[method, ["ci_low", "ci_high"]]),
                  np.nan, nobs, f"Confidence interval for a proportion ({method})", alpha, count=count, table=tab)
    if min(count, nobs - count) < 10:
        res["warnings"].append(f"n p or n (1 - p) is below 10 ({min(count, nobs - count)}): the Wald interval is "
                               "unreliable here; use Wilson or Clopper-Pearson.")
    if show:
        _print(res, ["all methods:\n" + tab.to_string(float_format=lambda v: _ties.fixed(v, 4))])
    return _quiet.tell(res, show, "inference.proportion_ci")


def proportion_test(count, nobs, value: float | None = None, alternative: str = "two-sided",
                    alpha: float = ALPHA, labels: tuple = ("group 1", "group 2"), show: bool = True) -> dict:
    """One proportion (count, nobs scalars; H0: p = value) or the difference of two (count, nobs of length 2;
    H0: p1 = p2).

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    One sample: score z test (SE under H0) and the exact binomial p-value; Wilson CI. Two samples: pooled z
    test, Newcombe's hybrid score CI for p1 - p2 and Fisher's exact p-value (use it when counts are small)."""
    _check_alt(alternative)
    alpha = _check_alpha(alpha)
    sym = {"two-sided": "=", "greater": "<=", "less": ">="}[alternative]
    zc2, zc1 = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(1 - alpha)
    def scalar(v):   # a number (or a 0-d array, a string, None: refused below with the skill's message), not a sequence
        return (v is None or isinstance(v, (numbers.Number, np.generic, decimal.Decimal, str, bytes))
                or (isinstance(v, np.ndarray) and v.ndim == 0))

    if scalar(count):
        if not scalar(nobs):
            raise ValueError("for one proportion pass count and nobs as numbers; for two, both as lists of length 2")
        x, n = _check_counts(count, nobs)
        if value is None or not 0 < value < 1:
            raise ValueError("give value, the proportion under H0, strictly between 0 and 1")
        p = x / n
        se0 = np.sqrt(value * (1 - value) / n)
        z = (p - value) / se0
        p_score = _p_value(z, stats.norm(), alternative)
        p_exact = float(stats.binomtest(x, n, value, alternative=alternative).pvalue)
        lo, hi = _wilson(x, n, zc2 if alternative == "two-sided" else zc1)
        ci = (lo, hi) if alternative == "two-sided" else ((lo, 1.0) if alternative == "greater" else (0.0, hi))
        res = _result("proportion", p, np.sqrt(p * (1 - p) / n), ci, p_exact, n,
                      "One-proportion test (exact binomial; score z alongside)", alpha, h0=f"p {sym} {value:g}",
                      statistic=float(z), p_score=p_score, p_exact=p_exact)
        if show:
            _print(res, [f"x = {x} of {n}; score z = {z:.4g} (p = {p_score:.3g}); exact binomial p = {p_exact:.3g}"])
        return _quiet.tell(res, show, "inference.proportion_test")

    if not all(isinstance(v, (list, tuple, np.ndarray, pd.Series)) for v in (count, nobs)):
        cs, ns_ = [], []          # a set, a generator or a dict has no order (review r2 of v2.11.2)
    else:
        cs, ns_ = list(count), list(nobs)
    if len(cs) != 2 or len(ns_) != 2:
        raise ValueError("for two proportions pass count=[x1, x2] and nobs=[n1, n2]")
    pairs = [_check_counts(xi, ni) for xi, ni in zip(cs, ns_)]
    x = np.array([p[0] for p in pairs])
    n = np.array([p[1] for p in pairs])
    p1, p2 = x / n
    diff = p1 - p2
    pp = x.sum() / n.sum()
    se0 = np.sqrt(pp * (1 - pp) * (1 / n[0] + 1 / n[1]))
    z = diff / se0 if se0 > 0 else np.nan
    pz = _p_value(z, stats.norm(), alternative)
    zc = zc2 if alternative == "two-sided" else zc1
    l1, u1 = _wilson(x[0], n[0], zc)
    l2, u2 = _wilson(x[1], n[1], zc)
    lo = diff - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = diff + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    if alternative == "greater":
        hi = 1.0
    elif alternative == "less":
        lo = -1.0
    table = np.array([[x[0], n[0] - x[0]], [x[1], n[1] - x[1]]])
    alt_f = {"two-sided": "two-sided", "greater": "greater", "less": "less"}[alternative]
    p_fisher = float(stats.fisher_exact(table, alternative=alt_f).pvalue)
    se = np.sqrt(p1 * (1 - p1) / n[0] + p2 * (1 - p2) / n[1])
    res = _result(f"difference in proportions ({labels[0]} - {labels[1]})", diff, se, (lo, hi), pz, int(n.sum()),
                  "Two-proportion z test (pooled), Newcombe CI", alpha, h0=f"p1 - p2 {sym} 0", statistic=float(z),
                  proportions=(float(p1), float(p2)), p_fisher=p_fisher)
    if (np.outer(table.sum(1), table.sum(0)) / table.sum() < 5).any():
        res["warnings"].append(f"an expected count is below 5: use Fisher's exact p = {p_fisher:.3g} instead of the z test.")
    if show:
        _print(res, [f"proportions {p1:.4g} vs {p2:.4g}; z = {z:.4g}; Fisher exact p = {p_fisher:.3g}"])
    return _quiet.tell(res, show, "inference.proportion_test")


def n_for_proportion(margin: float, p: float | None = None, alpha: float = ALPHA,
                     population: int | None = None) -> dict:
    """Sample size so that the half-width of a (Wald) CI for a proportion is at most `margin`:
    n0 = z^2 p (1 - p) / margin^2, with p = 0.5 (the worst case) when no prior guess is given, and the
    finite-population correction n = n0 / (1 + (n0 - 1) / N) when the population size N is known."""
    alpha = _check_alpha(alpha)
    m = _real(margin)
    if m is None or not 0 < m < 1:
        raise ValueError(f"margin must be strictly between 0 and 1 (a proportion, 0.05 for 5 points), got {margin!r}")
    margin = m
    if p is not None:
        pr = _real(p)
        if pr is None or not 0 <= pr <= 1:
            raise ValueError(f"p, the guessed proportion, must be between 0 and 1, got {p!r}")
        p = pr
    if population is not None and not (isinstance(population, (float, np.floating)) and population == np.inf):
        population = _whole(population, "population")   # inf means an infinite population, as before
        if not 1 <= population <= 2 ** 63 - 1:
            raise ValueError(f"population must be between 1 and 2**63 - 1 (or inf), got {population!r}")
    z = stats.norm.ppf(1 - alpha / 2)
    pp = 0.5 if p is None else p
    n0 = z ** 2 * pp * (1 - pp) / margin ** 2
    n = n0 / (1 + (n0 - 1) / population) if population else n0
    return {"n": int(np.ceil(n - 1e-9)), "n0": float(n0), "p_assumed": pp, "margin": margin, "alpha": alpha,
            "population": population,
            "note": "worst case p = 0.5" if p is None else "uses the guessed p; if the true p is nearer 0.5 the margin is wider"}


# =============================================================================
# Distributions
# =============================================================================
def _pool(obs, exp, labels, min_expected):
    obs, exp, labels = list(obs), list(exp), list(labels)
    pooled = False
    while len(exp) > 1 and min(exp) < min_expected:
        i = int(np.argmin(exp))
        j = i + 1 if i == 0 else (i - 1 if i == len(exp) - 1 else (i - 1 if exp[i - 1] <= exp[i + 1] else i + 1))
        a, b = sorted((i, j))
        obs[a:b + 1] = [obs[a] + obs[b]]
        exp[a:b + 1] = [exp[a] + exp[b]]
        labels[a:b + 1] = [f"{str(labels[a]).split('..')[0]}..{str(labels[b]).split('..')[-1]}"]
        pooled = True
    return np.array(obs, float), np.array(exp, float), labels, pooled


def chisq_fit(data=None, dist: str | None = None, observed=None, expected_probs=None, n_params: int | None = None,
              n_trials: int | None = None, bins: int | None = None, min_expected: float = 5.0,
              alpha: float = ALPHA, show: bool = True) -> dict:
    """Chi-square goodness of fit: does a probability model describe the data?

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Either observed counts with expected_probs (categories; n_params = parameters estimated from the data,
    default 0), or raw data with dist in {'poisson', 'binomial' (needs n_trials), 'normal', 'exponential'},
    whose parameters are estimated by maximum likelihood. Cells with expected count below min_expected are
    pooled with a neighbour. Degrees of freedom: k - a - 1 (k cells after pooling, a estimated parameters).
    For continuous data the cells are equal-probability bins of the fitted distribution; the verdict depends
    on the bins, so also look at normality()/QQ plots."""
    if observed is not None:
        obs = np.asarray(observed, float)
        probs = np.asarray(expected_probs, float)
        if probs.shape != obs.shape or abs(probs.sum() - 1) > 1e-6:
            raise ValueError("expected_probs must match observed and sum to 1")
        exp = obs.sum() * probs
        labels = [str(i) for i in range(obs.size)]
        a, name = int(n_params or 0), "given probabilities"
    else:
        x, _ = _clean(data)
        n = x.size
        if dist in ("poisson", "binomial"):
            if np.any(x < 0) or np.any(x != np.round(x)):
                raise ValueError(f"{dist} needs non-negative integer data")
            k_max = int(x.max())
            if dist == "poisson":
                lam = x.mean()
                fitted = stats.poisson(lam)
                name, a, params = f"Poisson(lambda = {lam:.4g})", 1, {"lambda": lam}
                top = k_max
            else:
                if n_trials is None:
                    raise ValueError("binomial needs n_trials")
                if k_max > n_trials:
                    raise ValueError(f"a value ({k_max}) exceeds n_trials ({n_trials})")
                pr = x.mean() / n_trials
                fitted = stats.binom(n_trials, pr)
                name, a, params = f"Binomial(n = {n_trials}, p = {pr:.4g})", 1, {"p": pr}
                top = n_trials
            cells = np.arange(0, top + 1)
            obs = np.array([(x == c).sum() for c in cells], float)
            probs = fitted.pmf(cells)
            if dist == "poisson":
                obs[-1] = (x >= top).sum()
                probs[-1] = fitted.sf(top - 1)
            exp = n * probs
            labels = [str(c) for c in cells]
            if dist == "poisson":
                labels[-1] = f"{top}+"
        elif dist in ("normal", "exponential"):
            if dist == "normal":
                mu, sg = x.mean(), x.std(ddof=0)
                fitted, a, name, params = stats.norm(mu, sg), 2, f"Normal(mu = {mu:.4g}, sigma = {sg:.4g})", {"mu": mu, "sigma": sg}
            else:
                if np.any(x < 0):
                    raise ValueError("exponential needs non-negative data")
                sc = x.mean()
                fitted, a, name, params = stats.expon(scale=sc), 1, f"Exponential(mean = {sc:.4g})", {"mean": sc}
            k = bins or int(np.clip(np.ceil(2 * n ** 0.4), 4, max(4, n // max(min_expected, 1))))
            edges = fitted.ppf(np.linspace(0, 1, k + 1))
            idx = np.clip(np.searchsorted(edges[1:-1], x, side="right"), 0, k - 1)
            obs = np.bincount(idx, minlength=k).astype(float)
            exp = np.full(k, n / k)
            labels = [f"[{edges[i]:.3g}, {edges[i + 1]:.3g})" for i in range(k)]
        else:
            raise ValueError("dist must be 'poisson', 'binomial', 'normal' or 'exponential', or pass observed counts")
        if n_params is not None:
            a = n_params
    obs, exp, labels, pooled = _pool(obs, exp, labels, min_expected)
    k = obs.size
    df = k - a - 1
    if df < 1:
        raise ValueError(f"no degrees of freedom left (k = {k} cells after pooling, {a} estimated parameters)")
    contrib = (obs - exp) ** 2 / exp
    stat = float(contrib.sum())
    p = float(stats.chi2.sf(stat, df))
    table = pd.DataFrame({"observed": obs, "expected": exp, "contribution": contrib}, index=labels)
    res = _result("chi-square statistic", stat, np.nan, (np.nan, np.nan), p, int(obs.sum()),
                  f"Chi-square goodness of fit to {name}", alpha, h0=f"the data follow {name}",
                  statistic=stat, df=df, k_cells=k, n_estimated=a, table=table)
    w = res["warnings"]
    w.append(f"df = k - a - 1 = {k} - {a} - 1 = {df}: each parameter estimated from the data costs one degree of freedom.")
    if pooled:
        w.append(f"cells with expected count below {min_expected:g} were pooled with a neighbour.")
    if observed is None and a > 0:
        w.append("the parameters were estimated from the raw data, not from the cell counts: the statistic then lies "
                 f"between chi2({df}) and chi2({k - 1}) (Chernoff-Lehmann), so the p-value can be somewhat too small"
                 + ("; for continuous data prefer normality() and a QQ plot." if dist in ("normal", "exponential") else "."))
    if (exp < 1).any() or (exp < 5).mean() > 0.2:
        w.append("after pooling, more than 20% of cells still expect fewer than 5: the chi-square approximation is rough.")
    if show:
        _print(res, [table.to_string(float_format=lambda v: f"{v:.3f}"), f"chi2 = {stat:.4g}, df = {df}"])
    return _quiet.tell(res, show, "inference.chisq_fit")


def normality(x, alpha: float = ALPHA, show: bool = True) -> dict:
    """Is a variable (or a residual) normal? Shapiro-Wilk (n <= 5000), Lilliefors (KS with estimated mean and
    SD), Jarque-Bera (skewness and kurtosis, asymptotic) and D'Agostino-Pearson (n >= 20), plus QQ-plot data.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Read the tests with the sample size: with thousands of observations trivial departures reject; with a
    few dozen, large ones do not. Look at the QQ plot and the size of skewness and kurtosis. Normality
    matters for small-sample exact inference (t, chi-square and F on variances), prediction intervals for
    single values and tail risk; OLS coefficients and their robust SEs do not need it in large samples."""
    from statsmodels.stats.diagnostic import lilliefors

    a, n_missing = _clean(x)
    n = a.size
    if n < 8:
        raise ValueError("normality needs at least 8 values")
    rows = {}
    if n <= 5000:
        s = stats.shapiro(a)
        rows["Shapiro-Wilk"] = (float(s.statistic), float(s.pvalue))
    ks, pk = lilliefors(a, dist="norm")
    rows["Lilliefors (KS)"] = (float(ks), float(pk))
    jb = stats.jarque_bera(a)
    rows["Jarque-Bera"] = (float(jb.statistic), float(jb.pvalue))
    if n >= 20:
        dp = stats.normaltest(a)
        rows["D'Agostino-Pearson"] = (float(dp.statistic), float(dp.pvalue))
    tests = pd.DataFrame(rows, index=["statistic", "p"]).T
    (osm, osr), (slope, intercept, r) = stats.probplot(a, dist="norm")
    qq = pd.DataFrame({"theoretical": osm, "sample": osr})
    p_main = tests.iloc[0]["p"]
    res = _result(f"{tests.index[0]} statistic", float(tests.iloc[0]["statistic"]), np.nan, (np.nan, np.nan), p_main, n,
                  "Normality tests", alpha, h0="the data come from a normal distribution", tests=tests, qq=qq,
                  qq_line=(float(intercept), float(slope)), qq_r=float(r),
                  skewness=float(stats.skew(a, bias=False)), excess_kurtosis=float(stats.kurtosis(a, bias=False)))
    w = res["warnings"]
    if n > 5000:
        w.append("Shapiro-Wilk is not computed above n = 5000.")
    if n >= 1000:
        w.append(f"n = {n}: tiny departures reject; judge by the QQ plot and by skewness {res['skewness']:.2f} and "
                 f"excess kurtosis {res['excess_kurtosis']:.2f}.")
    if n < 30:
        w.append(f"n = {n}: these tests have little power; not rejecting does not show normality.")
    if show:
        _print(res, [tests.to_string(float_format=lambda v: f"{v:.4g}"),
                     f"skewness {res['skewness']:.3g}, excess kurtosis {res['excess_kurtosis']:.3g}; "
                     f"QQ correlation {r:.4f} (data in res['qq'] for the plot)"])
    return _quiet.tell(res, show, "inference.normality")


# =============================================================================
# Tables
# =============================================================================
def _odds_ratio_ci(t, alpha):
    a, b, c, d = t.ravel().astype(float)
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    lor = np.log(a * d / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z = stats.norm.ppf(1 - alpha / 2)
    return float(np.exp(lor)), (float(np.exp(lor - z * se)), float(np.exp(lor + z * se)))


def contingency(table=None, data: pd.DataFrame | None = None, row: str | None = None, col: str | None = None,
                strata: str | None = None, correction: bool = False, alpha: float = ALPHA, show: bool = True) -> dict:
    """Association between two categorical variables.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Pass a table of counts (array or DataFrame) or data with row and col. Chi-square test of independence,
    Cramer's V (0 = none, 1 = perfect), expected counts and adjusted standardized residuals (beyond +/-2 marks
    the cells that drive the association). For a 2x2 table: Fisher's exact test, the odds ratio with a
    Woolf CI and the difference in the share of the first column between rows.
    strata (with data, 2x2 within each stratum): the comparison inside each stratum, Cochran-Mantel-Haenszel
    test and pooled odds ratio, Breslow-Day test of a common odds ratio, and a flag when the crude
    association reverses inside every stratum (Simpson's paradox)."""
    if table is None:
        if data is None or row is None or col is None:
            raise ValueError("pass a table of counts, or data with row and col")
        tab = pd.crosstab(data[row], data[col])
    else:
        tab = table if isinstance(table, pd.DataFrame) else pd.DataFrame(np.asarray(table))
    t = tab.to_numpy(dtype=float)
    if t.ndim != 2 or min(t.shape) < 2:
        raise ValueError("need at least a 2x2 table")
    n = t.sum()
    chi2, p, dof, exp = stats.chi2_contingency(t, correction=correction)
    rp, cp = t.sum(1) / n, t.sum(0) / n
    adj = (t - exp) / np.sqrt(exp * np.outer(1 - rp, 1 - cp))
    v = float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))
    res = _result("Cramer's V", v, np.nan, (np.nan, np.nan), float(p), int(n),
                  "Chi-square test of independence" + (" (Yates)" if correction else ""), alpha,
                  h0="rows and columns are independent", statistic=float(chi2), df=int(dof), cramers_v=v,
                  observed=tab, expected=pd.DataFrame(exp, index=tab.index, columns=tab.columns),
                  adjusted_residuals=pd.DataFrame(adj, index=tab.index, columns=tab.columns))
    w = res["warnings"]
    extra = [f"chi2 = {chi2:.4g}, df = {dof}; Cramer's V = {v:.3f}"]
    small = (exp < 5).mean()
    if t.shape == (2, 2):
        fe = stats.fisher_exact(t)
        orr, or_ci = _odds_ratio_ci(t, alpha)
        sh = t[:, 0] / t.sum(1)
        res.update({"p_fisher": float(fe.pvalue), "odds_ratio": orr, "odds_ratio_ci": or_ci,
                    "share_first_col": (float(sh[0]), float(sh[1])), "share_difference": float(sh[0] - sh[1])})
        extra.append(f"Fisher exact p = {fe.pvalue:.3g}; odds ratio = {orr:.3g} CI [{or_ci[0]:.3g}, {or_ci[1]:.3g}]; "
                     f"share of '{tab.columns[0]}' by row: {sh[0]:.3f} vs {sh[1]:.3f}")
        if (exp < 5).any():
            w.append(f"an expected count is below 5: use Fisher's exact p = {fe.pvalue:.3g}.")
    elif small > 0.2 or (exp < 1).any():
        w.append(f"{small:.0%} of cells expect fewer than 5: the chi-square approximation is unreliable; pool "
                 "categories (or use an exact test).")
    if strata is not None:
        if data is None:
            raise ValueError("strata needs data with row, col and the strata column")
        from statsmodels.stats.contingency_tables import StratifiedTable
        rows_, tabs = [], []
        r_levels, c_levels = list(tab.index), list(tab.columns)
        if len(r_levels) != 2 or len(c_levels) != 2:
            raise ValueError("the stratified analysis needs a binary row and a binary col")
        for s, g in data.groupby(strata):
            ts = pd.crosstab(g[row], g[col]).reindex(index=r_levels, columns=c_levels, fill_value=0).to_numpy(float)
            sh = ts[:, 0] / ts.sum(1)
            rows_.append({"stratum": s, "n": int(ts.sum()), "share_row1": sh[0], "share_row2": sh[1],
                          "difference": sh[0] - sh[1]})
            tabs.append(ts)
        st = pd.DataFrame(rows_).set_index("stratum")
        crude = res["share_difference"]
        strat = StratifiedTable([x for x in tabs])
        cmh = strat.test_null_odds()
        bd = strat.test_equal_odds()
        res.update({"strata_table": st, "cmh_stat": float(cmh.statistic), "cmh_p": float(cmh.pvalue),
                    "mh_odds_ratio": float(strat.oddsratio_pooled), "breslow_day_p": float(bd.pvalue)})
        signs = np.sign(st["difference"].to_numpy())
        if np.all(signs == signs[0]) and signs[0] != 0 and np.sign(crude) == -signs[0]:
            res["simpson"] = True
            w.append(f"Simpson's paradox: the crude difference ({crude:+.3f}) has the opposite sign to the "
                     f"difference inside every level of '{strata}'; the crude comparison is confounded by it. "
                     "Report the stratified comparison (Mantel-Haenszel).")
        else:
            res["simpson"] = False
        extra.append("by stratum:\n" + st.to_string(float_format=lambda v: f"{v:.3f}"))
        extra.append(f"Cochran-Mantel-Haenszel p = {cmh.pvalue:.3g}; Mantel-Haenszel odds ratio = "
                     f"{strat.oddsratio_pooled:.3g}; Breslow-Day (common odds ratio) p = {bd.pvalue:.3g}")
    if show:
        _print(res, extra)
    return _quiet.tell(res, show, "inference.contingency")


# =============================================================================
# Ranks and correlation
# =============================================================================
def nonparametric(x, y=None, paired: bool = False, mu0: float = 0.0, alternative: str = "two-sided",
                  alpha: float = ALPHA, show: bool = True) -> dict:
    """Rank tests that do not assume normality.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    One sample (y=None) or paired: Wilcoxon signed-rank on x - mu0 (or x - y), with the Hodges-Lehmann
    pseudo-median (median of Walsh averages) and its distribution-free CI. Two independent samples:
    Mann-Whitney U with the Hodges-Lehmann shift (median of all differences x_i - y_j) and its CI, the
    probability of superiority P(X > Y) and the rank-biserial correlation.
    Mann-Whitney tests whether one distribution tends to give larger values; it is a test of medians or means
    only if the two shapes are the same. CIs use the normal approximation for the order statistics."""
    _check_alt(alternative)
    z = stats.norm.ppf(1 - alpha / 2) if alternative == "two-sided" else stats.norm.ppf(1 - alpha)

    def _bounds(sorted_vals, k, m):
        lo, hi = float(sorted_vals[k - 1]), float(sorted_vals[m - k])
        return (lo, hi) if alternative == "two-sided" else ((lo, np.inf) if alternative == "greater" else (-np.inf, hi))

    small = False
    if y is None or paired:
        if y is None:
            d, _ = _clean(np.asarray(x, float) - mu0)
            what, h0 = f"pseudo-median of x - {mu0:g}", f"distribution of x symmetric about {mu0:g}"
        else:
            xs, ys = np.asarray(x, float), np.asarray(y, float)
            keep = ~(np.isnan(xs) | np.isnan(ys))
            d = xs[keep] - ys[keep]
            what, h0 = "pseudo-median of x - y (paired)", "differences symmetric about 0"
        dn = d[d != 0]
        n = dn.size
        if n < 2:
            raise ValueError("need at least 2 non-zero differences")
        wres = stats.wilcoxon(dn, alternative=alternative)
        ranks = stats.rankdata(np.abs(dn))
        tp, tm = ranks[dn > 0].sum(), ranks[dn < 0].sum()
        rbc = (tp - tm) / (tp + tm)
        walsh = ((dn[:, None] + dn[None, :]) / 2)[np.triu_indices(n)]
        walsh.sort()
        m = walsh.size
        k = int(np.floor(m / 2 - z * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
        small = k < 1
        k = max(k, 1)
        ci = _bounds(walsh, k, m)
        est = float(np.median(walsh)) + (mu0 if y is None else 0.0)
        if y is None:
            ci = (ci[0] + mu0, ci[1] + mu0)
            what = "pseudo-median (Hodges-Lehmann)"
        res = _result(what, est, np.nan, ci, float(wres.pvalue), int(d.size), "Wilcoxon signed-rank test", alpha,
                      h0=h0, statistic=float(wres.statistic), rank_biserial=float(rbc), zeros_dropped=int(d.size - n))
        if d.size - n:
            res["warnings"].append(f"{d.size - n} zero difference(s) dropped (Wilcoxon's convention).")
        extra = [f"W = {wres.statistic:.4g}; rank-biserial correlation = {rbc:.3f}"]
    else:
        a, _ = _clean(x)
        b, _ = _clean(y)
        n1, n2 = a.size, b.size
        mw = stats.mannwhitneyu(a, b, alternative=alternative)
        u1 = float(mw.statistic)
        ps = u1 / (n1 * n2)
        rbc = 2 * ps - 1
        if n1 * n2 <= 4_000_000:
            diffs = np.subtract.outer(a, b).ravel()
        else:
            rng = np.random.default_rng(0)
            diffs = rng.choice(a, 4_000_000) - rng.choice(b, 4_000_000)
        diffs.sort()
        m = diffs.size
        k = int(np.floor(n1 * n2 / 2 - z * np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)))
        small = k < 1
        k = max(k, 1)
        ci = _bounds(diffs, k, m) if n1 * n2 <= 4_000_000 else (np.nan, np.nan)
        res = _result("location shift x - y (Hodges-Lehmann)", float(np.median(diffs)), np.nan, ci, float(mw.pvalue),
                      n1 + n2, "Mann-Whitney U test (Wilcoxon rank-sum)", alpha,
                      h0="P(X > Y) = P(Y > X)", statistic=u1,
                      prob_superiority=float(ps), rank_biserial=float(rbc), n1=n1, n2=n2)
        res["warnings"].append("the test compares whole distributions; read the shift as a difference of medians "
                               "only if the two shapes are similar.")
        extra = [f"U = {u1:.4g}; P(X > Y) + P(X = Y)/2 = {ps:.3f}; rank-biserial correlation = {rbc:.3f}"]
    if small:
        res["warnings"].append(f"the sample is too small for a distribution-free {1 - alpha:.0%} interval: the bounds "
                               "shown are the most extreme possible and cover less than the stated level.")
    if alternative != "two-sided":
        res["warnings"].append("one-sided test: the interval is a one-sided bound matching the alternative.")
    if show:
        _print(res, extra)
    return _quiet.tell(res, show, "inference.nonparametric")


SERIAL_PRODUCT_MIN = 0.1   # v2.12.6, correlation_test: product of lag-1 autocorrelations from which it warns


def correlation_test(x, y, method: str = "pearson", alpha: float = ALPHA, show: bool = True) -> dict:
    """Correlation with a test of H0: rho = 0 and a CI by Fisher's z transform.

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    pearson: linear association (SE of z: 1/sqrt(n-3)); spearman: monotone association on ranks
    (Bonett-Wright SE sqrt((1 + r^2/2)/(n-3))); kendall: concordance (Fieller SE sqrt(0.437/(n-4))).
    With Pearson, Spearman is computed too: a large gap signals outliers or curvature (look at the scatter).
    The test assumes independent pairs. Since v2.12.6, when both series have a significant lag-1 autocorrelation
    (of the values for pearson, of the ranks otherwise) whose product is at least 0.1, a warning says the p-value
    is too optimistic if the rows are in time order; "lag1" holds the two coefficients."""
    xs, ys = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    keep = ~(np.isnan(xs) | np.isnan(ys))
    xs, ys = xs[keep], ys[keep]
    n = xs.size
    if n < 5:
        raise ValueError("correlation_test needs at least 5 complete pairs")
    if method == "pearson":
        r, p = stats.pearsonr(xs, ys)
        se_z = 1 / np.sqrt(n - 3)
    elif method == "spearman":
        r, p = stats.spearmanr(xs, ys)
        se_z = np.sqrt((1 + r ** 2 / 2) / (n - 3))
    elif method == "kendall":
        r, p = stats.kendalltau(xs, ys)
        se_z = np.sqrt(0.437 / (n - 4))
    else:
        raise ValueError("method must be 'pearson', 'spearman' or 'kendall'")
    r, p = float(r), float(p)
    zc = stats.norm.ppf(1 - alpha / 2)
    zr = np.arctanh(np.clip(r, -0.999999, 0.999999))
    ci = (float(np.tanh(zr - zc * se_z)), float(np.tanh(zr + zc * se_z)))
    res = _result(f"{method} correlation", r, np.nan, ci, p, n, f"Correlation test ({method})", alpha,
                  h0="rho = 0")
    if (~keep).any():
        res["warnings"].append(f"{int((~keep).sum())} incomplete pair(s) dropped.")
    if method == "pearson":
        rs = float(stats.spearmanr(xs, ys)[0])
        res["spearman"] = rs
        if abs(rs - r) > 0.2:
            res["warnings"].append(f"Pearson {r:.2f} and Spearman {rs:.2f} differ: outliers or a non-linear "
                                   "relation; look at the scatter plot before reading Pearson.")
    # v2.12.6: rows read as time; two autocorrelated series make the i.i.d. p too small (product of lag-1
    # autocorrelations >= 0.1: the variance of r is about (1 + ab) / (1 - ab) >= 1.22 times the i.i.d. one)
    ux, uy = (xs, ys) if method == "pearson" else (stats.rankdata(xs), stats.rankdata(ys))
    l1 = []
    for v in (ux, uy):
        c = v - v.mean()
        d = float(c[:-1] @ c[:-1])
        l1.append(float(c[1:] @ c[:-1]) / d if d > 0 else 0.0)
    if min(abs(l1[0]), abs(l1[1])) > 1.96 / np.sqrt(n) and l1[0] * l1[1] >= SERIAL_PRODUCT_MIN:
        res["warnings"].append(
            f"if the rows are in time order: both series are autocorrelated (lag-1 {l1[0]:.2f} and {l1[1]:.2f}), and "
            "the p-value and interval assume independent pairs, so they are too optimistic; use "
            "dependence.rank_correlations (kendall_p_hac, p under serial dependence), or correlate changes.")
    res["lag1"] = (l1[0], l1[1])
    res["warnings"].append("a correlation is not an effect: confounders and reverse causation are not addressed.")
    if show:
        _print(res)
    return _quiet.tell(res, show, "inference.correlation_test")


# =============================================================================
# Power and many tests
# =============================================================================
_N_LIMIT = 2 ** 53          # above it a float no longer counts whole numbers (n_for_power with max_n = inf stops here)
_ONE_OBS = 1 - 1e-9         # a group has an observation from here on: 49 * (1 / 49) is 0.9999999999999999


def _check_power_args(fn, sd, alpha, ratio, design):
    """What power_curve and n_for_power refuse (v2.12.40, INF-05): sd that is not a positive finite number (0 gave a
    ZeroDivisionError or a power of 1, a negative one the power of the effect with its sign changed), alpha outside (0, 1)
    (1.5 gave a power of 1), and for two_sample a ratio that is not a positive finite number (0 gave the power of alpha, NaN
    gave NaN); a masked value and a time difference are not numbers here (_one_number).
    Returns (sd, alpha, ratio) as floats; the ratio is None when the design has no second group."""
    s = _one_number(sd)
    if s is None or s <= 0:
        raise ValueError(f"{fn}: sd must be a positive finite number, got {sd!r}")
    try:
        a = _check_alpha(alpha if _one_number(alpha) is not None else None)
    except ValueError as err:
        raise ValueError(f"{fn}: {err}".replace("got None", f"got {alpha!r}")) from None
    r = None
    if design == "two_sample":
        r = _one_number(ratio)
        if r is None or r <= 0:
            raise ValueError(f"{fn}: ratio (the size of the second group over the first) must be a positive finite number, "
                             f"got {ratio!r}")
    return s, a, r


def power_curve(effect, n, sd: float = 1.0, test: str = "t", design: str = "two_sample",
                alternative: str = "two-sided", alpha: float = ALPHA, ratio: float = 1.0, show: bool = True) -> pd.DataFrame:
    """Power (and beta = 1 - power) of a z or t test for every combination of true effects and sample sizes.

    effect: true difference in means (scalar or list), in the units of sd. n: sample size (per group for
    two_sample; pairs for paired), scalar or list. design: 'one_sample', 'paired' (sd = SD of the differences)
    or 'two_sample' (n2 = ratio * n). The t power is that of the noncentral t distribution, exact under normality,
    computed by one integral against the normal density (v2.12.38: scipy's own noncentral t returns no number for some
    of these cells, a power of 1 among them; with it n_for_power stopped at an n that was too small). It is NaN when n
    leaves no degrees of freedom, or when a group would have fewer than 1 observation: n itself, or the ratio * n of the
    second group (v2.12.40; it was the power of a group of 0.02 observation). It refuses an sd that is not positive, an alpha outside
    (0, 1) and, in two_sample, a ratio that is not positive (v2.12.40: they gave a power of 1, of alpha or an error of
    arithmetic); a masked effect is a NaN, as a masked n was already.
    Use it to say how large an effect a non-significant test could have missed, next to simulation.power_mde."""
    _check_alt(alternative)
    if design not in ("one_sample", "paired", "two_sample"):
        raise ValueError("design must be 'one_sample', 'paired' or 'two_sample'")
    if test not in ("t", "z"):
        raise ValueError("test must be 't' or 'z'")
    sd, alpha, ratio = _check_power_args("power_curve", sd, alpha, ratio, design)
    if np.ma.isMaskedArray(effect):
        effect = np.ma.filled(effect.astype(float), np.nan)
    rows = []
    for nn in np.atleast_1d(n):
        for ef in np.atleast_1d(effect):
            d = ef / sd
            n2 = ratio * nn if design == "two_sample" else nn
            if nn < _ONE_OBS or n2 < _ONE_OBS:    # a group of 0.02 observation is no design: NaN, as with no degrees of freedom
                rows.append({"n": nn, "effect": ef, "d": d, "power": float("nan"), "beta": float("nan")})
                continue
            if design == "two_sample":
                df, nc = nn + n2 - 2, d / np.sqrt(1 / nn + 1 / n2)
            else:
                df, nc = nn - 1, d * np.sqrt(nn)
            if test == "z":
                if alternative == "two-sided":
                    c = stats.norm.ppf(1 - alpha / 2)
                    pw = stats.norm.sf(c - nc) + stats.norm.cdf(-c - nc)
                elif alternative == "greater":
                    pw = stats.norm.sf(stats.norm.ppf(1 - alpha) - nc)
                else:
                    pw = stats.norm.cdf(-stats.norm.ppf(1 - alpha) - nc)
            else:
                if alternative == "two-sided":
                    pw = _t_power(nc, df, stats.t.ppf(1 - alpha / 2, df), two_sided=True)
                elif alternative == "greater":
                    pw = _t_power(nc, df, stats.t.ppf(1 - alpha, df))
                else:                             # P(T < -c) with nc is P(T > c) with -nc
                    pw = _t_power(-nc, df, stats.t.ppf(1 - alpha, df))
            rows.append({"n": nn, "effect": ef, "d": d, "power": float(pw), "beta": float(1 - pw)})
    out = pd.DataFrame(rows)
    if show:
        print(f"\nPower of a {design.replace('_', '-')} {test} test ({alternative}, alpha = {alpha:g}, sd = {sd:g})")
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return out


def n_for_power(effect: float, sd: float = 1.0, power: float = 0.8, design: str = "two_sample",
                alternative: str = "two-sided", alpha: float = ALPHA, ratio: float = 1.0, test: str = "t",
                max_n: int = 1_000_000, show: bool = True) -> dict:
    """Smallest sample size (per group for two_sample, pairs for paired) whose power for a true difference
    `effect` reaches `power`, from the same exact noncentral-t calculation as power_curve.

    Use it for "how many would we need to detect a difference this size?": compute the n for that effect,
    never read it off a power table built for other effect sizes. The effect is a guess about the truth;
    plugging in the observed difference answers "if the truth were what we saw", not "what is the truth".
    The search goes up to max_n, included (v2.12.38: it used to stop at the last power of 2 below it), and a
    fraction in max_n is dropped (v2.12.39: in v2.12.38 the search could not end with one); a ValueError says so
    when no n up to max_n reaches the power, or when max_n is below 2. The printed line gives the target power with up
    to 4 significant digits (99.9%, not 100%), and with more when 4 would round it to 100% (99.996%).
    It refuses (v2.12.40, INF-05) an effect that is not a finite number, a power that is not strictly between 0 and 1
    (NaN gave n = 3, 1 gave a power of 1, 0 gave n = 2), an sd that is not positive, an alpha outside (0, 1) and, in
    two_sample, a ratio that is not positive; with a ratio below 1 the search starts at the first n whose second group has
    an observation, which is above 2 when the ratio is below 1/2. max_n = inf stops at 2**53, where a float no longer
    counts whole numbers, and says so in a ValueError, as a max_n that is reached does (a one-sided test in the direction
    opposite to the effect, which never reaches the power, ended in an OverflowError).
    In two_sample with a ratio other than 1, "n" is the size of the first group and "n_total" that of the two; the
    printed line gives n, n_total - n and n_total (v2.12.41: it said "n = 51 per group" with a second group of 204).
    The second group is ratio * n rounded up in floating point, which can be one more than the exact product
    (1.1 * 100 gives 111), and the power printed is that of ratio * n before rounding: both as in v2.12.40."""
    e = _one_number(effect)                       # None for NaN, infinity, a masked value, a string
    if e is None:
        raise ValueError(f"n_for_power: effect must be a finite number, got {effect!r}")
    if e == 0:
        raise ValueError("effect must be non-zero")
    pw = _one_number(power)
    if pw is None or not 0 < pw < 1:
        raise ValueError(f"n_for_power: power must be strictly between 0 and 1, got {power!r}")
    _check_alt(alternative)
    sd, alpha, ratio = _check_power_args("n_for_power", sd, alpha, ratio, design)
    if not max_n >= 2:                            # a NaN too
        raise ValueError(f"max_n must be 2 or more (the search starts at n = 2), not {max_n}")
    max_n = max_n if max_n == np.inf else int(max_n)              # 85.9 is up to 85: the bisection needs integers
    limit = min(max_n, _N_LIMIT)
    where = f"max_n = {max_n}" if limit == max_n else f"{limit}, where the search stops (max_n = {max_n})"
    start = 2
    if ratio is not None and ratio * start < _ONE_OBS:            # the first n that power_curve takes: the same rule
        first = np.ceil(_ONE_OBS / ratio)                          # Python floats: infinite, with no warning, for 1e-320
        start = int(first) if first <= limit else limit + 1
        while start <= limit and ratio * start < _ONE_OBS:
            start += 1
        if start > limit:
            raise ValueError(f"no n up to {where} gives the second group an observation with ratio = {ratio:g}")
    f = lambda nn: power_curve(e, nn, sd=sd, test=test, design=design, alternative=alternative,  # noqa: E731
                               alpha=alpha, ratio=ratio if ratio is not None else 1.0, show=False)["power"].iloc[0]
    lo, hi = start, start
    while True:
        at_hi = f(hi)
        if np.isnan(at_hi):                       # `NaN < power` is False: without this the search would end at its start
            raise ValueError(f"n_for_power: the power at n = {hi} is not a number (effect {effect!r}, sd {sd!r}, alpha {alpha!r})")
        if at_hi >= power:
            break
        if hi >= limit:
            raise ValueError(f"power {power} not reached with n up to {where}")
        lo, hi = hi, min(hi * 2, limit)
    while hi - lo > 1:                            # power increases with n: bisect on integers
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if f(mid) < power else (lo, mid)
    n = hi if f(hi) >= power else hi + 1
    # the target as given: 80%, and with as many digits as it takes not to round it to 100% (0.99996 is 99.996%)
    target = next((t for t in (f"{100 * pw:.{d}g}" for d in range(4, 16)) if float(t) < 100), "100")
    out = {"n": int(n), "n_total": int(n + (np.ceil(ratio * n) if design == "two_sample" else 0)),
           "effect": effect, "d": e / sd, "power": float(f(n)), "target_power": power, "alpha": alpha,
           "design": design, "alternative": alternative,
           "method": f"exact {test} power ({design}, {alternative}), smallest n with power >= {float(target) / 100:.15g}"}
    if show:
        unit = "per group" if design == "two_sample" else ("pairs" if design == "paired" else "observations")
        size = f"{out['n']} {unit}"
        if design == "two_sample" and out["n_total"] != 2 * out["n"]:     # v2.12.41 (INF-11): the groups differ in size
            size = (f"{out['n']} in the first group and {out['n_total'] - out['n']} in the second (ratio {ratio:g}), "
                    f"{out['n_total']} in all")
        print(f"\nTo detect a difference of {e:g} (d = {e / sd:.3g}) with power {float(target):.15g}% at alpha "
              f"{alpha:g}: n = {size} (power {out['power']:.4g})")
    return out


_DET_X, _DET_W = np.polynomial.legendre.leggauss(8)
_DET_HALF, _DET_WIDTH = 9.5, 0.125      # the normal is integrated over +-9.5 SD (outside: 1e-21), in panels 0.125 wide


def _two_sided_power(nc, df, c, upper_only=False):
    """P(|T| > c) for T = (Z + nc) / sqrt(V / df), Z standard normal and V chi-square with df degrees of freedom,
    independent: the power of the two-sided t test with critical value c > 0 when the true effect is nc standard errors.
    Given Z, |T| > c when V < df (Z + nc)^2 / c^2, so the power is the mean over Z of the chi-square CDF at that point,
    one integral against the normal density (Gauss-Legendre in panels, refined towards Z = -nc, where the CDF has a
    corner, and where it steps from 0 to 1 when df is large, around |Z + nc| = c). df = inf is the z test.
    upper_only: P(T > c), the same integral over Z + nc > 0 alone (Z = -nc is an edge of the panels). NaN in, NaN out."""
    if np.isnan(nc) or np.isnan(df) or np.isnan(c):
        return float("nan")
    if not np.isfinite(df):
        return float(special.ndtr(nc - c) + (0.0 if upper_only else special.ndtr(-c - nc)))
    edges = [np.arange(-_DET_HALF, _DET_HALF + _DET_WIDTH / 2, _DET_WIDTH)]
    step = c / np.sqrt(2.0 * df)
    for x0 in (-nc, c - nc, -c - nc):
        if -_DET_HALF < x0 < _DET_HALF:
            edges.append([x0])
    if -_DET_HALF < -nc < _DET_HALF:        # at Z = -nc the CDF behaves as |Z + nc|^df: panels that halve towards it
        near = _DET_WIDTH * 0.5 ** np.arange(1, 41)
        edges.append(np.clip(np.concatenate([-nc - near, -nc + near]), -_DET_HALF, _DET_HALF))
    if step < _DET_WIDTH:
        for x0 in (c - nc, -c - nc):
            if -_DET_HALF - 12 * step < x0 < _DET_HALF + 12 * step:
                edges.append(np.clip(x0 + np.arange(-12.0, 12.25, 0.5) * step, -_DET_HALF, _DET_HALF))
    e = np.unique(np.concatenate(edges))
    a, b = e[:-1, None], e[1:, None]
    x = (a + b) / 2 + (b - a) / 2 * _DET_X
    t = nc + x
    cdf = special.gammainc(df / 2.0, df * t * t / (2.0 * c * c))
    if upper_only:
        cdf = np.where(t > 0, cdf, 0.0)
    return float(min(1.0, np.sum((b - a) / 2 * _DET_W * np.exp(-x * x / 2) * cdf) / np.sqrt(2 * np.pi)))   # 1 + 2e-16 is 1


def _t_power(nc, df, c, two_sided=False):
    """The power of a t test with critical value c and df degrees of freedom when the true effect is nc standard errors:
    P(|T| > c) with two_sided, else P(T > c). Any c: the integral takes c > 0, and P(T > c) with c < 0 is
    1 - P(-T > -c), -T having the effect -nc. NaN without degrees of freedom or with a NaN in nc or c."""
    if not df > 0 or np.isnan(nc) or np.isnan(c):
        return float("nan")
    if np.isposinf(c):
        return 0.0
    if two_sided:
        return 1.0 if c <= 0 else _two_sided_power(nc, df, c)
    if c > 0:
        return _two_sided_power(nc, df, c, upper_only=True)
    return float(special.ndtr(nc)) if c == 0 else (1.0 if np.isneginf(c) else 1.0 - _two_sided_power(-nc, df, -c, upper_only=True))


def _pct(share):
    """A share as a percentage with up to 4 significant digits and nothing added: 0.05 is '5%', 0.001 '0.1%', 0.999
    '99.9%' (as a whole percentage 0.001 is '0%', and 1 - 0.001 '100%')."""
    return f"{float(f'{100 * share:.4g}'):g}%"


def _plain(x):
    """A number the caller gave, as text: up to 12 significant digits, and 0 for -0.0."""
    return f"{x + 0.0:.12g}"


def _by_se(v, se):
    """v printed down to the third significant digit of its standard error (4 decimals with se = 0.0666, 1 with
    se = 50, none with se = 4321), whatever the size of v; a last 5 that rounding put there gets the digits that show
    its side (_ties). In decimals up to 8 of them and below 1e15; else in significant digits."""
    place = 2 - int(np.floor(np.log10(se)))
    if place <= 8 and abs(v) < 1e15:
        text = _ties.fixed(v, max(place, 0))
        return text.lstrip("-") if float(text) == 0 else text
    if v == 0:
        return "0"
    return _ties.general(v, min(max(int(np.floor(np.log10(abs(v)))) + place + 1, 1), 15))


def _limit(v, se, null):
    """A limit of the interval, as _by_se, with one decimal more at a time while it would read as the null: with
    se = 0.1, a limit of 0.0003 is '0.0003' and one of -0.0003 '-0.0003', not '0.000' both, because the side of the
    null the limit is on is the result of the test."""
    s, text = se, _by_se(v, se)
    for _ in range(8):
        if v == null or text != _by_se(null, s):
            break
        s /= 10
        text = _by_se(v, s)
    return text


def _one_number(v):
    """_real(v), and None for what it lets through or stops at: a masked value, which it reads as 0 or as the value
    under the mask, and a numpy time difference, at which float() raises a TypeError."""
    if np.ma.is_masked(v):
        return None
    try:
        return _real(v)
    except TypeError:
        return None


def _in_range(x, lo, hi):
    """x, or the bound when x is the bound written in single precision (np.float32(0.2) is 0.2000000030)."""
    if x is None:
        return None
    return lo if lo * (1 - 1e-6) <= x < lo else hi if hi < x <= hi * (1 + 1e-6) else x


def detectable_effect(estimate, se, df=None, label: str = "effect", null: float = 0.0, alpha: float = ALPHA,
                      power: float = 0.8, show: bool = True) -> dict:
    """For one coefficient already estimated: the two-sided test of H0: coefficient = null, its interval, and the
    smallest difference from null that this test, with this standard error, would detect with the given power. It is
    what an answer needs for a test that does not reject: the interval and the effect the test could have detected.

    Returns a dict (v2.12.38: keys exact):
      "estimand"          str, the label
      "estimate", "se"    floats, as given
      "ci_low", "ci_high" floats, estimate -+ critical value * se, at level 1 - alpha
      "p"                 float, two-sided p-value of (estimate - null) / se
      "n"                 None (the function sees no data)
      "statistic"         float, (estimate - null) / se
      "df"                float or None: the degrees of freedom of the t reference; None is the normal
      "null", "alpha", "power"  floats, as given
      "rejects"           bool, p < alpha
      "detectable"        float, > 0: the smallest |true coefficient - null| at which this test rejects in a share
                          `power` of samples, taking se for the standard deviation of the estimate
      "h0", "verdict", "method"  str
      "used"              dict, keys ["reference", "alpha", "power", "null", "skill_version"]
    It returns no "warnings" entry: the function has no finding to give, and show=False prints nothing.

    estimate and se come from the fit (res.params["x"], res.bse["x"] in statsmodels; res.std_errors["x"] in
    linearmodels), in the units of the coefficient. df: with a standard error clustered in G groups, G - 1; clustered in
    two ways, the smaller of the two numbers of groups, minus 1 (60 stores and 24 months: 23); with a classical one, the
    residual degrees of freedom; None (or inf) when the fit's own interval uses the normal. Use the reference of the
    interval you report, so that the two agree. An interval from bootstrap percentiles has no df: report that interval,
    and take from here only the detectable effect.
    The detectable effect is exact for a t statistic under normal errors (the noncentral t, computed here by one
    integral); (z_{1-alpha/2} + z_power) * se, the usual formula, is 1.2e-6 above it with the normal at 5% and 80%,
    and below it with few degrees of freedom (1.6% with 59, 9.9% with 10). It rests on the same approximation as the
    interval: with few clusters, a weak instrument or a standard error that is itself imprecise, say so.
    It is not a plan: before the data exist use simulation.power_mde or n_for_power. And it is not "observed power":
    it does not use the estimate, only its standard error. Nor is it a bound on the coefficient: the interval says
    which values the data are compatible with, the detectable effect only how large an effect this test would seldom
    miss.
    Printed: the level and the power with up to 4 significant digits (0.1%, 99.9%); the estimate, the limits and the
    detectable effect down to the third significant digit of se (to the unit when se is 1000 or more), with the further
    digits, 1 to 4, that show the side of a last 5 that rounding put there; a limit that would read as the null gets
    the decimals that show which side of it the limit is on (0.0003, not 0.000).
    Refused: se not positive or below the smallest normal float, df below 1 or above 1e12 (there, df=None), alpha
    outside [0.001, 0.2], power outside [0.5, 0.999] (not measured there; power_curve gives the power of a test for any
    effect), a label that is not one line of text, and values so large that the statistic or the interval overflows.
    An alpha or a power within 1e-6 of a bound, relative, is taken as the bound (0.2 written in single precision)."""
    est, s, h0v = _one_number(estimate), _one_number(se), _one_number(null)
    if est is None or s is None or h0v is None:
        raise ValueError("detectable_effect: estimate, se and null must be finite numbers (one coefficient and its "
                         "standard error; call it once for each coefficient)")
    if s <= 0:
        raise ValueError("detectable_effect: se must be positive (a standard error of 0 or below is not an estimate "
                         "of sampling error)")
    if s < np.finfo(float).tiny:
        raise ValueError("detectable_effect: se is below the smallest normal float; rescale the variable (another "
                         "unit) and call again")
    if not isinstance(label, str) or not label.strip() or label.splitlines() != [label]:
        raise ValueError("detectable_effect: label must be one line of text that names the coefficient")
    if df is None or (isinstance(df, (float, np.floating)) and np.isposinf(df)):
        dfv = np.inf
    else:
        dfv = _one_number(df)
        if dfv is None or not 1 <= dfv <= 1e12:
            raise ValueError("detectable_effect: df must be a number from 1 to 1e12 (clusters - 1 for a clustered "
                             "standard error), or None for the normal")
    a, pw = _in_range(_one_number(alpha), 0.001, 0.2), _in_range(_one_number(power), 0.5, 0.999)
    if a is None or not 0.001 <= a <= 0.2:
        raise ValueError("detectable_effect: alpha must be between 0.001 and 0.2")
    if pw is None or not 0.5 <= pw <= 0.999:
        raise ValueError("detectable_effect: power must be between 0.5 and 0.999 (inference.power_curve gives the "
                         "power of a test for any effect)")
    dist = stats.norm() if np.isinf(dfv) else stats.t(dfv)
    crit = float(dist.ppf(1 - a / 2))
    stat = (est - h0v) / s
    p = float(min(1.0, 2 * dist.sf(abs(stat))))
    hi = max(1.0, crit + stats.norm.ppf(pw))
    while _two_sided_power(hi, dfv, crit) < pw:
        hi *= 2
    nc = optimize.brentq(lambda v: _two_sided_power(v, dfv, crit) - pw, 0.0, hi, xtol=1e-14, rtol=1e-15)
    det = float(nc * s)
    lo_ci, hi_ci = est - crit * s, est + crit * s
    if not (np.isfinite(det) and np.isfinite(lo_ci) and np.isfinite(hi_ci) and np.isfinite(stat)):
        raise ValueError("detectable_effect: the statistic, the interval or the detectable effect overflows with "
                         "these values; rescale the variable (another unit) and call again")
    ref = "normal" if np.isinf(dfv) else f"t({_plain(dfv)})"
    h0 = f"{label} = {_plain(h0v)}"
    rejects = bool(p < a)
    what = "an effect" if h0v == 0 else f"a difference from {_plain(h0v)}"
    if rejects:
        verdict = f"rejects H0 ({h0}) at the {_pct(a)} level (p = {_fmt(p)})"
    else:
        verdict = (f"does not reject H0 ({h0}) at the {_pct(a)} level (p = {_fmt(p)}), which is not evidence that H0 "
                   f"is true: with {_pct(pw)} power this test would detect {what} of {_by_se(det, s)} or more in "
                   "absolute value. Report the interval and that number with the result")
    res = {"estimand": label, "estimate": est, "se": s, "ci_low": float(lo_ci), "ci_high": float(hi_ci), "p": p,
           "n": None, "statistic": float(stat), "df": None if np.isinf(dfv) else float(dfv), "null": h0v, "alpha": a,
           "power": pw, "rejects": rejects, "detectable": det, "h0": h0, "verdict": verdict,
           "method": f"Two-sided {'z' if np.isinf(dfv) else 't'} test of one coefficient ({ref})",
           "used": {"reference": ref, "alpha": a, "power": pw, "null": h0v, "skill_version": _skill_version()}}
    if show:
        print(f"\n{res['method']}\n  {label}: {_by_se(est, s)}, {_pct(1 - a)} CI [{_limit(res['ci_low'], s, h0v)}, "
              f"{_limit(res['ci_high'], s, h0v)}]  (SE {_fmt(s)})\n  Verdict: {verdict}")
    return res


def adjust_pvalues(pvalues, method: str = "holm", alpha: float = ALPHA) -> pd.DataFrame:
    """Adjust p-values for multiple tests. bonferroni and holm control the family-wise error rate (the chance
    of any false rejection; Holm is uniformly more powerful than Bonferroni); bh (Benjamini-Hochberg) controls
    the false discovery rate under independence or positive dependence; by (Benjamini-Yekutieli) under any
    dependence. Returns the adjusted p-values and the rejections at alpha, in the input order; missing p-values
    stay missing and do not count in m.

    Returns a DataFrame (v2.7.2) in the input order, columns ["p", "p_adjusted", "reject"]; pass a Series to keep
    its names as the index (a dict is not accepted: pd.Series(d) first)."""
    p_all = np.asarray(pvalues, float)
    ok = ~np.isnan(p_all)
    p = p_all[ok]
    m = p.size
    order = np.argsort(p)
    ps = p[order]
    if method == "bonferroni":
        adj_s = np.minimum(ps * m, 1)
    elif method == "holm":
        adj_s = np.minimum(np.maximum.accumulate((m - np.arange(m)) * ps), 1)
    elif method in ("bh", "by"):
        cm = np.sum(1 / np.arange(1, m + 1)) if method == "by" else 1.0
        raw = ps * m * cm / np.arange(1, m + 1)
        adj_s = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1)
    else:
        raise ValueError("method must be 'bonferroni', 'holm', 'bh' or 'by'")
    adj_ok = np.empty(m)
    adj_ok[order] = adj_s
    adj = np.full(p_all.size, np.nan)
    adj[ok] = adj_ok
    idx = pvalues.index if isinstance(pvalues, pd.Series) else range(p_all.size)
    return pd.DataFrame({"p": p_all, "p_adjusted": adj, "reject": np.where(ok, adj < alpha, False)}, index=idx)
