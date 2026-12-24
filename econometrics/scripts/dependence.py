"""
Dependence beyond Pearson correlation: rank correlations, tail dependence,
bivariate copulas (Gaussian, Student-t, Clayton, Gumbel, Frank and survival
rotations) fitted by maximum likelihood, mutual information and distance
correlation.

Why it matters: two assets can have the same Pearson correlation and very
different joint crash risk. Copulas separate the marginals from the dependence
structure; the tail-dependence coefficient says how likely an extreme loss in one
is given an extreme loss in the other.

Functions
---------
pseudo_obs(x, y)                    ranks / (n+1)  (margins-free uniforms)
rank_correlations(df)               Pearson, Spearman, Kendall side by side (Kendall p under serial dependence)
empirical_tail_dependence(x, y, q)  P(V<q | U<q) and P(V>1-q | U>1-q)
fit_copula(u, v, family)            MLE for one family -> params, loglik, AIC, BIC, tau, tails
fit_copulas(x, y)                   all families ranked by AIC (with plain-language reading)
simulate_copula(family, params, n)  draws for scenario analysis / portfolio VaR
mutual_information_matrix(df)       kNN MI (nats), Linfoot-normalized to a 0-1 scale
dependence_table(df)                |Pearson| vs normalized MI vs distance correlation, per pair
distance_correlation(x, y)          Szekely-Rizzo (0 iff independent)
mi_permutation_test(x, y)           MI test of independence (circular shifts keep each series' dependence)
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
import _quiet

EPS = 1e-10
_trapz = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------------------
# Basics
# ---------------------------------------------------------------------------
def pseudo_obs(x, y=None):
    if y is None:
        x = pd.DataFrame(x)
        return x.rank() / (len(x) + 1)
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    return stats.rankdata(x) / (n + 1), stats.rankdata(y) / (n + 1)


SHORT_N = 100   # v2.12.6: below this many rows the correction for serial dependence is imprecise


def _lag1(v: np.ndarray) -> float:
    """Lag-1 autocorrelation of v (NaN when v does not vary)."""
    c = np.asarray(v, float) - np.mean(v)
    d = float(c[:-1] @ c[:-1])
    return float(c[1:] @ c[:-1]) / d if d > 0 else float("nan")


def _kendall_hac(x: np.ndarray, y: np.ndarray) -> dict:
    """Kendall's tau-b and its p-value under serial dependence (v2.12.6).

    Under independence the Hoeffding projection of tau is a_t = (2U_t - 1)(2V_t - 1), U and V the ranks / (n + 1),
    and the variance of tau is 4 LRV(a) / n (Dehling, Vogel, Wendler and Wied 2017); with independent rows LRV(a)
    is gamma0(a) and the variance the classical 4 / (9n). The p-value is scipy's (exact below n = 50 without ties,
    as R's cor.test, whose rule is exact <- (n < 50); scipy's "auto" stops at 33) with its z divided by
    sqrt(max(1, LRV(a) / gamma0(a))), LRV by Andrews and Monahan (1992) prewhitening: the same p as scipy's when the
    ranks show no positive dependence, larger when they do. The plain HAC p over-rejected in short samples (16.5% at
    5% with n = 20 and independent rows, measured in v2.12.6); with negative dependence the floor is conservative.
    "levels" is True when the ranks of both series have a lag-1 autocorrelation above estimation.LEVELS_LAG1 (0.93):
    both behave like levels or trends (pairs of random walks: flagged in 91% at n 250 and all at n 1000, 33% at
    n 100; AR(1) 0.9: never; the rank product's own autocorrelation is lower, 0.90 to 0.97 for random walks of 400
    steps, so it does not separate them). "sorted" names "x" or "y" when only that series' ranks are above it: the
    rows look sorted by it (a cross-section saved in that order) or it is a level next to a series that is not.
    "monotone" names "x" or "y" (x first) when that column never decreases or never increases down the rows: the rows
    are a cross-section saved in that order (alone or then by another column), or the column is a monotone level (a
    price index, a cumulative count, a time column); the order does not tell which (v2.12.7: the rules that tried,
    review r2 of v2.12.6 and review r3, were wrong in common designs: a level read as a cross-section, whose i.i.d. p
    rejected in 84% to 100% of independent pairs, or a cross-section sorted by two keys read as two levels).
    Returns {"tau", "p_iid", "p", "ratio", "rho", "rho_capped", "levels", "sorted", "monotone", "lrv_failed"}; p is NaN
    with
    fewer than 10 pairs, a column that does not vary, or a long-run variance that cannot be estimated (lrv_failed)."""
    from estimation import LEVELS_LAG1, _lrv_prewhitened
    n = len(x)
    exact = n < 50 and len(np.unique(x)) == n and len(np.unique(y)) == n
    tau, p0 = stats.kendalltau(x, y, method="exact" if exact else "asymptotic")
    out = {"tau": float(tau), "p_iid": float(p0), "p": np.nan, "ratio": np.nan, "rho": np.nan,
           "rho_capped": False, "levels": False, "sorted": None, "monotone": None, "lrv_failed": False}
    if n < 10 or not np.isfinite(tau):
        return out
    rx, ry = 2 * stats.rankdata(x) / (n + 1) - 1, 2 * stats.rankdata(y) / (n + 1) - 1
    a = rx * ry
    def _mono(v):
        d = np.diff(v)
        return bool(np.all(d >= 0) or np.all(d <= 0))
    mx, my = _mono(x), _mono(y)
    hx, hy = _lag1(rx) > LEVELS_LAG1, _lag1(ry) > LEVELS_LAG1
    out["levels"] = bool(hx and hy)
    out["sorted"] = "x" if hx and not hy else ("y" if hy and not hx else None)
    # v2.12.7 (review r1 of v2.12.7, decision J1): a column that never goes back down the rows is a cross-section saved
    # in that order or a monotone level (a price index, a cumulative count, a time column); the order of the rows does
    # not tell which (two reviews in a row found the rule that tried to, F1 and the residual of G1, wrong in common
    # designs), so the function names the column and the reader decides
    out["monotone"] = "x" if mx else ("y" if my else None)
    lrv, info = _lrv_prewhitened(a)
    g0 = float(np.mean((a - a.mean()) ** 2))
    if not np.isfinite(lrv) or not g0 > 0:
        out["lrv_failed"] = True
        return out
    ratio = lrv / g0
    z = stats.norm.isf(p0 / 2)
    p = float(2 * stats.norm.sf(z / np.sqrt(max(1.0, ratio)))) if ratio > 1 else float(p0)
    out.update(p=p, ratio=ratio, rho=info["rho"], rho_capped=info["rho_capped"])
    return out


def rank_correlations(df: pd.DataFrame, show: bool = True) -> pd.DataFrame:
    """Pearson, Spearman and Kendall correlations for every pair of columns, rows taken in their order as time.

    Returns a DataFrame indexed by "x ~ y" (v2.12.6: columns exact),
      columns ["pearson", "spearman", "kendall_tau", "kendall_p_hac", "kendall_p_iid", "n"]
      attrs["used"]      dict, keys ["pairs", "rows_as_time", "skill_version"]
      attrs["warnings"]  list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r.loc["a ~ b", "kendall_p_hac"]; r.attrs["warnings"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    kendall_p_hac (v2.12.6, replaces kendall_p) is the p-value of Kendall's tau under serial dependence: equal to the
    i.i.d. p when the rows show no positive dependence, larger when both series are persistent. With two independent
    AR(1) series of 0.5 the i.i.d. p rejected 10% to 15% at 5%, with 0.8 23% to 35%; this one about 5% to 7% from
    n = 250 (2000 to 4000 samples per cell, v2.12.6). NaN with fewer than 10 rows. kendall_p_iid is the p of
    scipy.stats.kendalltau (exact below n = 50 without ties), which assumes independent rows: read it for a
    cross-section, whose row order carries no time (sorted by x, the correction reads the dependence as serial and
    loses power: 88% against 93% with n 60 and y = 0.5x + noise, 58% against 61% with n 250 and 0.15x, 1000 samples
    each, v2.12.6). A notice says when a column looks sorted; in pairs of ordinary time series (i.i.d., AR(1) 0.5 and
    0.8, GARCH-t, n 250) it never came, and a level next to i.i.d. returns gets it (44% of pairs with an AR(1) of
    0.95, 95% with a random walk, n 250). A column that never goes back down the rows (monotone)
    gets a warning with the three readings (v2.12.7): a cross-section saved in that order, alone or then by another
    column (read kendall_p_iid); a time index, where the pair tests a trend in the other column (kendall_p_hac if that
    column is stationary, which held 4% to 10% at 5%; the mean of its changes if it is a level); or a monotone level
    such as a price index or a cumulative count (correlate changes and quote neither p); the order of the rows does not
    tell which, and the reader says which applies."""
    from estimation import LEVELS_LAG1
    from reporting import SKILL_VERSION, _finding, _print_findings
    out, warns = [], []
    for a, b in itertools.combinations(df.columns, 2):
        d = df[[a, b]].dropna()
        n = len(d)
        k = _kendall_hac(d[a].to_numpy(float), d[b].to_numpy(float))
        out.append({"pair": f"{a} ~ {b}", "pearson": d[a].corr(d[b]),
                    "spearman": d[a].corr(d[b], method="spearman"), "kendall_tau": k["tau"],
                    "kendall_p_hac": k["p"], "kendall_p_iid": k["p_iid"], "n": n})
        if n < 10:
            warns.append(_finding("notice", f"{a} ~ {b}: only {n} complete rows, fewer than 10: no p-value",
                                  "collect more data"))
        elif not np.isfinite(k["tau"]):
            warns.append(_finding("notice", f"{a} ~ {b}: a column does not vary, so there is no rank correlation",
                                  "drop the constant column"))
        else:
            if k["monotone"] is not None:
                col = a if k["monotone"] == "x" else b
                # v2.12.7 (review r3, L2): a decreasing column never goes back up
                way = "up" if np.all(np.diff(d[col].to_numpy(float)) <= 0) else "down"
                warns.append(_finding(
                    "warning", f"{a} ~ {b}: {col} never goes back {way} the rows. Either the rows are a cross-section "
                    f"saved in the order of {col} (alone or then by another column), and then the order carries no "
                    f"time and kendall_p_hac reads it as time (it loses power); or {col} is a time index, and then the "
                    "pair is a test of trend in the other column (Mann-Kendall); or "
                    f"{col} is a level or a cumulative count, and then two trending series show a rank correlation, "
                    "with small p-values, even when unrelated. The order of the rows does not tell which",
                    "say which applies: for a cross-section read kendall_p_iid; for a time index read kendall_p_hac if "
                    "the other column is stationary (it held 4% to 10% at 5%) and test the mean of its changes if it is "
                    "a level; for a level or a count correlate changes or returns, and quote neither p of this pair"))
            elif k["levels"]:
                warns.append(_finding(
                    "warning", f"{a} ~ {b}: both series have a lag-1 autocorrelation of their ranks above "
                    f"{LEVELS_LAG1}: they look like levels or trends, and two trending series show a rank correlation, "
                    "with small p-values, even when unrelated", "correlate changes or returns, not levels"))
            elif k["sorted"] is not None:
                col = a if k["sorted"] == "x" else b
                warns.append(_finding(
                    "notice", f"{a} ~ {b}: the rows look sorted by {col} (lag-1 autocorrelation of its ranks above "
                    f"{LEVELS_LAG1}), or {col} is a level next to a series that is not (a level next to i.i.d. "
                    "returns got this notice in 44% of pairs with an AR(1) of 0.95 and 95% with a random walk, n 250): "
                    "if this is a cross-section, the order carries no time and kendall_p_hac loses power",
                    "for a cross-section read kendall_p_iid; for time series correlate changes, not a level"))
            elif k["lrv_failed"]:
                # review r3 of v2.12.6 (S3-3): reached, e.g. x = y = 0, 1, 0, 1, ...
                warns.append(_finding(
                    "notice", f"{a} ~ {b}: the long-run variance of the rank product could not be estimated (a "
                    "deterministic pattern), so kendall_p_hac is NaN", "look at the two series; read kendall_p_iid "
                    "only if the rows are independent"))
            if n < SHORT_N and not k["levels"] and not k["lrv_failed"] and k["monotone"] is None:
                warns.append(_finding(
                    "notice", f"{a} ~ {b}: {n} rows, fewer than {SHORT_N}: the correction for serial dependence is "
                    "imprecise, so if both series are autocorrelated the p-value can still be too small (8% to 12% "
                    "rejections at 5% with two independent AR(1) series of 0.8 and 20 to 50 rows, in simulations, "
                    "v2.12.6; with independent rows it holds its level)",
                    "treat a significant result as weak evidence; use a longer sample or correlate changes"))
    tab = pd.DataFrame(out, columns=["pair", "pearson", "spearman", "kendall_tau", "kendall_p_hac", "kendall_p_iid",
                                     "n"]).set_index("pair")
    tab.attrs["used"] = {"pairs": len(tab), "rows_as_time": True, "skill_version": SKILL_VERSION}
    tab.attrs["warnings"] = warns
    if show:
        print("\nRank correlations (kendall_p_hac: p-value under serial dependence, rows read as time; kendall_p_iid: "
              "rows independent)")
        print(tab.to_string(float_format=lambda v: f"{v:.3f}"))
        _print_findings(warns)
    return _quiet.tell(tab, show, "dependence.rank_correlations")


def empirical_tail_dependence(x, y, q: float = 0.05) -> dict:
    """Empirical tail dependence at level q: lambda_L = P(U <= q, V <= q)/q and lambda_U = P(U > 1 - q, V > 1 - q)/q,
    with U and V the ranks over n + 1 (pseudo_obs); about q under independence. For comonotone data they are
    floor(q(n + 1))/(nq) and (n - floor((1 - q)(n + 1)))/(nq): near 1 when nq is large (0.96 and 0.96 with n = 250
    and q = 0.05), far from 1 with few points in a tail (1.05 and 0 with n = 19 and q = 0.05; v2.12.10).

    Pairs where x or y is NaN are dropped first, as fit_copulas does (v2.12.10, review r1 S1-1: one NaN made every
    rank NaN and both coefficients 0, without a word); +-inf are kept and rank first or last, so a pair (-inf, -inf)
    counts in the lower tail and (+inf, +inf) in the upper one. x and y are flattened (a one-column array works)."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    keep = ~(np.isnan(x) | np.isnan(y))
    u, v = pseudo_obs(x[keep], y[keep])
    lower = np.mean((u <= q) & (v <= q)) / q
    upper = np.mean((u > 1 - q) & (v > 1 - q)) / q
    return {"q": q, "lambda_L_emp": lower, "lambda_U_emp": upper,
            "independence_benchmark": q}


# ---------------------------------------------------------------------------
# Copula log-densities (u, v in (0,1))
# ---------------------------------------------------------------------------
def _ll_gaussian(p, u, v):
    rho = p[0]
    x, y = stats.norm.ppf(u), stats.norm.ppf(v)
    r2 = 1 - rho ** 2
    return np.sum(-0.5 * np.log(r2) - (rho ** 2 * (x ** 2 + y ** 2) - 2 * rho * x * y) / (2 * r2))


def _ll_t(p, u, v):
    rho, nu = p
    x, y = stats.t.ppf(u, nu), stats.t.ppf(v, nu)
    r2 = 1 - rho ** 2
    log_c2 = (special.gammaln((nu + 2) / 2) - special.gammaln(nu / 2) - np.log(nu * np.pi)
              - 0.5 * np.log(r2) - (nu + 2) / 2 * np.log1p((x ** 2 - 2 * rho * x * y + y ** 2) / (nu * r2)))
    return np.sum(log_c2 - stats.t.logpdf(x, nu) - stats.t.logpdf(y, nu))


def _ll_clayton(p, u, v):
    th = p[0]
    return np.sum(np.log1p(th) + (-1 - th) * (np.log(u) + np.log(v))
                  + (-2 - 1 / th) * np.log(u ** -th + v ** -th - 1))


def _ll_gumbel(p, u, v):
    th = p[0]
    lu, lv = -np.log(u), -np.log(v)
    A = lu ** th + lv ** th
    Ath = A ** (1 / th)
    return np.sum(-Ath - np.log(u) - np.log(v) + (th - 1) * (np.log(lu) + np.log(lv))
                  + (2 / th - 2) * np.log(A) + np.log1p((th - 1) * A ** (-1 / th)))


def _ll_frank(p, u, v):
    th = p[0]
    if abs(th) < 1e-6:
        return 0.0
    num = np.log(abs(th)) + np.log(abs(1 - np.exp(-th))) - th * (u + v)
    den = 2 * np.log(np.abs((1 - np.exp(-th)) - (1 - np.exp(-th * u)) * (1 - np.exp(-th * v))))
    return np.sum(num - den)


FAMILIES = {
    # name: (loglik, x0 from tau, bounds, survival-rotated?)
    "gaussian": (_ll_gaussian, lambda t: [np.sin(np.pi * t / 2)], [(-0.999, 0.999)], False),
    "student_t": (_ll_t, lambda t: [np.sin(np.pi * t / 2), 8.0], [(-0.999, 0.999), (2.05, 100)], False),
    "clayton": (_ll_clayton, lambda t: [max(2 * t / (1 - t), 0.05)], [(1e-3, 50)], False),
    "gumbel": (_ll_gumbel, lambda t: [max(1 / (1 - t), 1.01)], [(1.0001, 50)], False),
    "frank": (_ll_frank, lambda t: [np.sign(t) * max(abs(5 * t), 0.1)], [(-35, 35)], False),
    "survival_clayton": (_ll_clayton, lambda t: [max(2 * t / (1 - t), 0.05)], [(1e-3, 50)], True),
    "survival_gumbel": (_ll_gumbel, lambda t: [max(1 / (1 - t), 1.01)], [(1.0001, 50)], True),
}


def _tails(family, p):
    if family == "student_t":
        rho, nu = p
        lam = 2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)
        return lam, lam
    if family == "clayton":
        return 2 ** (-1 / p[0]), 0.0
    if family == "survival_clayton":
        return 0.0, 2 ** (-1 / p[0])
    if family == "gumbel":
        return 0.0, 2 - 2 ** (1 / p[0])
    if family == "survival_gumbel":
        return 2 - 2 ** (1 / p[0]), 0.0
    return 0.0, 0.0                       # gaussian (rho<1), frank


def _tau(family, p):
    if family in ("gaussian", "student_t"):
        return 2 / np.pi * np.arcsin(p[0])
    if "clayton" in family:
        return p[0] / (p[0] + 2)
    if "gumbel" in family:
        return 1 - 1 / p[0]
    if family == "frank":
        th = p[0]
        if abs(th) < 1e-6:
            return 0.0
        k = np.linspace(1e-8, abs(th), 2000)
        debye = _trapz(k / np.expm1(k), k) / abs(th)
        return np.sign(th) * (1 - 4 / abs(th) * (1 - debye))
    return np.nan


def fit_copula(u, v, family: str = "student_t") -> dict:
    u = np.clip(np.asarray(u, float), EPS, 1 - EPS)
    v = np.clip(np.asarray(v, float), EPS, 1 - EPS)
    ll, x0f, bounds, rot = FAMILIES[family]
    if rot:
        u, v = 1 - u, 1 - v
    tau_emp = stats.kendalltau(u, v)[0]
    if family in ("clayton", "gumbel", "survival_clayton", "survival_gumbel") and tau_emp <= 0:
        return {"family": family, "params": None, "loglik": np.nan, "AIC": np.nan, "BIC": np.nan,
                "note": "needs positive dependence (rotate the data 90° for negative dependence)"}
    x0 = np.clip(x0f(tau_emp), [b[0] for b in bounds], [b[1] for b in bounds])

    def nll(p):
        val = -ll(np.atleast_1d(p), u, v)
        return val if np.isfinite(val) else 1e12          # penalty instead of inf/NaN

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        if len(bounds) == 1:                               # 1-parameter families: bounded scalar search
            lo, hi = bounds[0]
            if family == "frank":                          # search on the side of the empirical tau
                lo, hi = (1e-4, hi) if tau_emp >= 0 else (lo, -1e-4)
            r1 = optimize.minimize_scalar(nll, bounds=(lo, hi), method="bounded",
                                          options={"xatol": 1e-6})
            res = optimize.OptimizeResult(x=np.array([r1.x]), fun=r1.fun, success=r1.success)
        else:
            res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    p = res.x
    k, n = len(p), len(u)
    if res.fun >= 1e12:
        return {"family": family, "params": None, "loglik": np.nan, "AIC": np.nan, "BIC": np.nan,
                "note": "likelihood not finite"}
    lam_l, lam_u = _tails(family, p)
    return {"family": family, "params": np.round(p, 6).tolist(), "loglik": -res.fun,
            "AIC": 2 * k + 2 * res.fun, "BIC": k * np.log(n) + 2 * res.fun,
            "implied_tau": _tau(family, p), "lambda_L": lam_l, "lambda_U": lam_u,
            "converged": bool(res.success)}


def _opposite_corner_t(rho: float, nu: float) -> float:
    """Tail coefficient of a Student t copula in the opposite corners (one variable low while the other is high):
    the same-corner formula with -rho, 2 t_{nu+1}(-sqrt((nu+1)(1+rho)/(1-rho)))."""
    return float(2 * stats.t.cdf(-np.sqrt((nu + 1) * (1 + rho) / (1 - rho)), nu + 1))


def _has_tail_dependence(lam) -> bool:
    """A tail coefficient counts as tail dependence in fit_copulas' sentence when it is at least 0.005 (it prints as
    0.01 or more); Frank and the Gaussian have 0, and a Student t with large nu has almost 0."""
    return pd.notna(lam) and float(lam) >= 0.005


def fit_copulas(x, y, families: list[str] | None = None, show: bool = True) -> pd.DataFrame:
    """Fit all families on pseudo-observations of (x, y), rank by AIC."""
    d = pd.concat([pd.Series(np.asarray(x, float)), pd.Series(np.asarray(y, float))], axis=1).dropna()
    u, v = pseudo_obs(d.iloc[:, 0], d.iloc[:, 1])
    fams = families or list(FAMILIES)
    tab = pd.DataFrame([fit_copula(u, v, f) for f in fams]).set_index("family").sort_values("AIC")
    if show:
        tau = stats.kendalltau(u, v)[0]
        emp = empirical_tail_dependence(d.iloc[:, 0], d.iloc[:, 1], 0.05)
        print(f"\nCopula fit on {len(u)} pseudo-observations | Kendall tau = {tau:.3f} | "
              f"empirical tail co-exceedance at 5%: lower {emp['lambda_L_emp']:.2f}, "
              f"upper {emp['lambda_U_emp']:.2f} (0.05 under independence)")
        cols = ["params", "loglik", "AIC", "BIC", "implied_tau", "lambda_L", "lambda_U"]
        print(tab[[c for c in cols if c in tab]].to_string(float_format=lambda v: f"{v:.4f}"))
        best = tab.index[0]
        g = tab.loc["gaussian", "AIC"] if "gaussian" in tab.index else np.nan
        tail = ""
        if best != "gaussian" and pd.notna(g) and pd.notna(tau) and tau < 0:
            # lambda_L and lambda_U in the table are same-corner coefficients (both low, both high); with negative
            # dependence the extremes go to the opposite corners (one low while the other is high)
            same = (f"its lambda_L = {float(tab.loc[best, 'lambda_L']):.2f} and lambda_U = "
                    f"{float(tab.loc[best, 'lambda_U']):.2f} are same-corner coefficients (both variables low, or both "
                    "high)") if {"lambda_L", "lambda_U"} <= set(tab.columns) else "its tail coefficients are same-corner"
            opp = ""
            if best == "student_t":
                rho, nu = np.ravel(tab.loc[best, "params"])[:2]
                opp = (f"; the opposite-corner coefficient (one low while the other is high) is "
                       f"{_opposite_corner_t(float(rho), float(nu)):.2f}")
            elif best == "frank":
                same, opp = "frank has no tail dependence in any corner", ""
            tail = (f"AIC gain over Gaussian = {g - tab.loc[best, 'AIC']:.1f}; with negative dependence (Kendall tau = "
                    f"{tau:.3f}), {same}{opp}. The gain is not evidence that the Gaussian copula understates the risk "
                    "of joint losses.")
        elif best != "gaussian" and pd.notna(g):
            # a tail claim only for a best family that has tail dependence (lambda >= 0.005, i.e. not 0.00 printed);
            # Frank, like the Gaussian, has none, and a t with large nu has almost none
            lam = [(s, float(tab.loc[best, c])) for s, c in (("lower", "lambda_L"), ("upper", "lambda_U"))
                   if c in tab and _has_tail_dependence(tab.loc[best, c])]
            gain = f"AIC gain over Gaussian = {g - tab.loc[best, 'AIC']:.1f}"
            if lam:
                which = " and ".join(s for s, _ in lam)
                vals = ", ".join(f"lambda_{s[0].upper()} = {v:.2f}" for s, v in lam)
                tail = (f"{gain}; {best} has {which}-tail dependence ({vals}) and the Gaussian copula has none "
                        "(>10 is strong evidence that the Gaussian copula understates joint tail risk).")
            else:
                tail = (f"{gain}; {best}, like the Gaussian copula, has no tail dependence: the gain comes from the "
                        "body of the distribution and says nothing about joint tail risk.")
        print(f"Best by AIC: {best}. " + tail)
    return tab


def simulate_copula(family: str, params, n: int = 10000, seed: int = 0) -> np.ndarray:
    """Draw (u, v) from a fitted copula. Map back with the empirical or fitted marginal
    quantile functions (e.g. np.quantile(returns, u)) to simulate joint returns."""
    rng = np.random.default_rng(seed)
    if family == "gaussian":
        rho = params[0]
        z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
        return stats.norm.cdf(z)
    if family == "student_t":
        rho, nu = params
        z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
        w = np.sqrt(nu / rng.chisquare(nu, n))[:, None]
        return stats.t.cdf(z * w, nu)
    if "clayton" in family:
        th = params[0]
        g = rng.gamma(1 / th, 1, n)[:, None]
        e = rng.exponential(1, (n, 2))
        uv = (1 + e / g) ** (-1 / th)
        return 1 - uv if family.startswith("survival") else uv
    if family == "frank":
        th = params[0]
        u, w = rng.uniform(size=n), rng.uniform(size=n)
        v = -np.log1p(w * np.expm1(-th) / (w + (1 - w) * np.exp(-th * u))) / th
        return np.column_stack([u, v])
    if "gumbel" in family:
        # Marshall-Olkin with a positive stable frailty (Chambers-Mallows-Stuck)
        th = params[0]
        a = 1 / th
        U = rng.uniform(0, np.pi, n)
        W = rng.exponential(1, n)
        S = (np.sin(a * U) / np.sin(U) ** (1 / a)) * (np.sin((1 - a) * U) / W) ** ((1 - a) / a)
        e = rng.exponential(1, (n, 2))
        uv = np.exp(-(e / S[:, None]) ** a)
        return 1 - uv if family.startswith("survival") else uv
    raise ValueError(family)


# ---------------------------------------------------------------------------
# Information-theoretic and distance-based dependence
# ---------------------------------------------------------------------------
def _mi(x, y, k=3, seed=0):
    from sklearn.feature_selection import mutual_info_regression
    return float(mutual_info_regression(np.asarray(x).reshape(-1, 1), np.asarray(y),
                                        n_neighbors=k, random_state=seed)[0])


def linfoot(mi: float) -> float:
    """Information coefficient of correlation sqrt(1 - exp(-2 MI)): equals |rho| for a
    bivariate normal, so it is directly comparable with |Pearson|."""
    return float(np.sqrt(1 - np.exp(-2 * max(mi, 0.0))))


def mutual_information_matrix(df: pd.DataFrame, k: int = 3, normalized: bool = True) -> pd.DataFrame:
    """Symmetric kNN (Kraskov) MI matrix. Diagonal is left NaN: MI(X,X) is infinite for
    continuous data, so setting it to 1 (a common mistake) mixes scales.

    normalized=True gives Linfoot's coefficient sqrt(1 - exp(-2 MI)), which equals |rho| for a bivariate normal. The
    estimated MI is cut at 0, so with independent variables the coefficient is 0 in about half the samples and
    positive in the others: in 2000 samples of independent normals it averaged about 0.10 with n = 500 and 0.07 with
    n = 2000, and 5% of samples were above about 0.32 and 0.23 (v2.12.10). A small value is not evidence of
    dependence; for a test, use mi_permutation_test. Rows with a NaN in any column are dropped first."""
    cols = list(df.columns)
    M = pd.DataFrame(np.nan, index=cols, columns=cols)
    d = df.dropna()
    for a, b in itertools.combinations(cols, 2):
        mi = 0.5 * (_mi(d[a], d[b], k) + _mi(d[b], d[a], k))
        val = linfoot(mi) if normalized else mi
        M.loc[a, b] = M.loc[b, a] = val
    return M


def distance_correlation(x, y) -> float:
    """Distance correlation of Szekely, Rizzo and Bakirov (2007), V-statistic (the biased version: the population value is 0
    only under independence, the sample value is positive even then). It does not change with the units of x or y.
    Above 5000 observations it uses a random subsample of 5000 pairs drawn with a fixed seed (0), so the value
    depends on those pairs (v2.12.10: written here). No p-value: for a test, permute one of the variables."""
    x = np.asarray(x, float)[:, None]
    y = np.asarray(y, float)[:, None]
    if len(x) > 5000:
        idx = np.random.default_rng(0).choice(len(x), 5000, replace=False)
        x, y = x[idx], y[idx]
    a = np.abs(x - x.T)
    b = np.abs(y - y.T)
    A = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    B = b - b.mean(0) - b.mean(1)[:, None] + b.mean()
    dcov = (A * B).mean()
    return float(np.sqrt(max(dcov, 0) / np.sqrt((A * A).mean() * (B * B).mean())))


MI_SCHEMES = ("circular", "iid")


def mi_permutation_test(x, y, n_perm: int = 200, k: int = 3, seed: int = 0, scheme: str = "circular",
                        show: bool = True) -> dict:
    """H0: x and y independent. Test of the kNN mutual information against draws that break the link.

    Returns a dict (v2.12.6: keys exact):
      "MI"        float, kNN mutual information (nats)
      "p"         float, (1 + #draws with MI >= observed) / (1 + draws)
      "scheme"    str, "circular" or "iid"
      "n_perm"    int, the draws used (all n - 1 shifts when n - 1 <= n_perm with "circular")
      "used"      dict, keys ["n", "k", "seed", "lag1_x", "lag1_y", "skill_version"]
      "warnings"  list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r["p"]; r["scheme"]; r["warnings"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    scheme="circular" (default since v2.12.6) shifts y circularly by a random lag (all n - 1 lags when there are
    no more than n_perm): each series keeps its own serial dependence, so the test holds for autocorrelated
    stationary series: with 49 shifts (exact level 4% at 5%) it rejected 4.6% with independent i.i.d. series (n 250,
    3000 samples), 4.3% with two independent AR(1) series of 0.8 (n 250), 2.8% with 0.5 and 4.0% with GARCH-t series
    (n 756; 1000 samples each, v2.12.6). scheme="iid" shuffles y, as before v2.12.6: valid only when one of the
    series is i.i.d.; with two independent AR(1) series of 0.8 it rejected 16% (n 250) and 10% (n 756). Rows are
    taken in time order."""
    from reporting import SKILL_VERSION, _finding, _print_findings
    if scheme not in MI_SCHEMES:
        raise ValueError(f"scheme must be one of {MI_SCHEMES}")
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be 1-D and of the same length")
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    n = len(x)
    if n < 10:
        raise ValueError(f"{n} complete pairs: the test needs at least 10")
    if isinstance(n_perm, (bool, np.bool_)) or not isinstance(n_perm, (int, np.integer, float, np.floating)) \
            or not float(n_perm).is_integer():
        raise ValueError("n_perm must be a whole number")
    n_perm = int(n_perm)
    if n_perm < 19:
        raise ValueError("n_perm must be at least 19 (the smallest p-value is 1 / (1 + n_perm))")
    rng = np.random.default_rng(seed)
    obs = _mi(x, y, k)
    if scheme == "circular":
        shifts = np.arange(1, n) if n - 1 <= n_perm else rng.integers(1, n, n_perm)
        null = np.array([_mi(x, np.roll(y, int(s_)), k) for s_ in shifts])
    else:
        null = np.array([_mi(x, rng.permutation(y), k) for _ in range(n_perm)])
    l1x, l1y = _lag1(x), _lag1(y)
    warns = []
    if scheme == "iid" and min(abs(l1x), abs(l1y)) > 1.96 / np.sqrt(n):
        warns.append(_finding(
            "warning", f"both series are autocorrelated (lag-1 {l1x:.2f} and {l1y:.2f}): shuffling y destroys its "
            "serial dependence, and the i.i.d. permutation p-value can be too small (rejections at 5% of 16% with "
            "two independent AR(1) series of 0.8 and n 250, 10% with n 756, 5% with 0.5; v2.12.6)",
            "use scheme='circular' (the default)"))
    out = {"MI": float(obs), "p": float((1 + np.sum(null >= obs)) / (len(null) + 1)), "scheme": scheme,
           "n_perm": int(len(null)),
           "used": {"n": n, "k": k, "seed": seed, "lag1_x": l1x, "lag1_y": l1y, "skill_version": SKILL_VERSION},
           "warnings": warns}
    if show:
        print(f"\nMutual information {out['MI']:.4f} nats, p = {out['p']:.3f} ({scheme}, {out['n_perm']} draws, n = {n})")
        _print_findings(warns)
    return _quiet.tell(out, show, "dependence.mi_permutation_test")


def dependence_table(df: pd.DataFrame, k: int = 3, show: bool = True) -> pd.DataFrame:
    """Per pair: |Pearson|, Spearman, Linfoot-normalized MI and distance correlation.
    'nonlinear_gap' = normalized MI - |Pearson|: large positive values flag dependence
    that a correlation matrix misses (nonlinearity, tail or volatility co-movement)."""
    d = df.dropna()
    rows = []
    for a, b in itertools.combinations(d.columns, 2):
        mi = 0.5 * (_mi(d[a], d[b], k) + _mi(d[b], d[a], k))
        r = d[a].corr(d[b])
        rows.append({"pair": f"{a} ~ {b}", "pearson": r, "spearman": d[a].corr(d[b], method="spearman"),
                     "MI_nats": mi, "MI_linfoot": linfoot(mi), "distance_corr": distance_correlation(d[a], d[b]),
                     "nonlinear_gap": linfoot(mi) - abs(r)})
    tab = pd.DataFrame(rows).set_index("pair").sort_values("nonlinear_gap", ascending=False)
    if show:
        print("\nDependence measures (MI_linfoot is on the |correlation| scale)")
        print(tab.to_string(float_format=lambda v: f"{v:.3f}"))
        print("kNN MI has a small-sample bias of order ±0.02 nats; treat gaps below ~0.05 as noise.")
    return tab
