"""
General-purpose estimation engine: write a likelihood or a regression function, get estimates,
standard errors and tests with the same care as the packaged estimators.

Maximum likelihood
    mle(loglik, theta0, args, ...)            per-observation log-likelihood -> estimates, SEs
                                              (Hessian, OPG, sandwich or clustered sandwich),
                                              Newton-Raphson with step halving or BFGS, AIC/BIC
    trinity_test(loglik, theta0, R, r, ...)   LR, Wald and LM tests of linear restrictions R theta = r

Least squares and functions of parameters
    nls(f, theta0, y, args, ...)              nonlinear least squares with classical or HC1 SEs
    delta_method(g, theta, cov, ...)          SE and CI of any (vector) function of the parameters

Resampling
    bootstrap(stat_fn, df, B, cluster, ...)   pairs or cluster (block) bootstrap: SE, percentile and normal CIs
    wild_cluster_bootstrap(df, formula, coef, cluster, ...)
                                              restricted wild cluster bootstrap-t (Cameron, Gelbach &
                                              Miller 2008; Roodman et al. 2019) for few clusters, with a
                                              test-inversion confidence interval

Moments and simulation
    gmm(moments, theta0, ...)                 generalized method of moments from user-written moment conditions
    lr_test(unrestricted, restricted)         likelihood ratio between two nested mle fits
    emm(simulate, shocks, y, aux_loglik, rho0, ...)
                                              efficient method of moments (Gallant & Tauchen 1996): a model that
                                              can be simulated but has no likelihood, through the score of an
                                              auxiliary model
    indirect_inference(simulate, shocks, y, statistic, rho0, ...)
                                              the same through statistics or moments of the data (Gourieroux,
                                              Monfort & Renault 1993; simulated method of moments)

Output contract (shared with the other modules): a single estimand is a dict with
estimand, estimate, se, ci_low, ci_high, p, n (+ method, warnings); several parameters are a
dict whose "table" is a DataFrame with columns estimate, se, z (or t), p, ci_low, ci_high.

Numerical derivatives use central differences with a step chosen for each parameter by stability
(_stable_steps), so the results do not depend on the units of the parameters. Pass an analytic
per-observation score (`score=`) when one is available: it is faster and more accurate.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
import _quiet

ALPHA = 0.05


# =============================================================================
# Numerical derivatives
# =============================================================================
_EPS3 = np.finfo(float).eps ** (1 / 3)
STEP_SE_DONE = 1e-4    # Newton stops when its next step would move no parameter by more than this many standard errors
STEP_SE_WARN = 1e-3    # and the solution is flagged when a Newton step from it still moves one by more than this


def _steps(theta):
    """eps^(1/3) max(|theta|, 1): the step every derivative here used until v2.11.2. Its floor is absolute, so a
    parameter of 1e-4 got a step of 6% of itself (60% in the Hessian) and the standard errors were wrong without
    any error: 22% too small for a rate of 1e-4, 0 for 5e-5 with converged = True. Kept as the default of
    _obs_scores, _hessian and _jacobian when no steps are passed (gmm passes its own where it needs them); mle,
    nls, delta_method and trinity_test take their steps from _stable_steps and _curvature_steps (v2.11.3)."""
    return _EPS3 * np.maximum(np.abs(theta), 1.0)


def _moved(theta, at, h):
    """Has a parameter left the scale its step was chosen for? Then the steps are chosen again. Either it shrank
    to less than half the size it had there (a rate that started at 0.01 with a step of scale 1 and ended at 2e-4
    had not "moved" by the scale of the step, and its Hessian was 10% off: v2.11.3, measurement M3), or it grew
    past twice the larger of that size and the scale of the step, h / eps^(1/3). Growth inside the scale of the
    step does not count: a parameter that starts at 0 with a step of scale 1 was "moving" at every 50% of growth,
    and BFGS chose its steps 7 to 18 times in one fit (review r1-A, S2-3)."""
    a, t, s = np.abs(at), np.abs(theta), np.abs(h) / _EPS3
    return bool(np.any(((t < 0.5 * a) & (a > 1e-3 * s)) | (t > 2 * np.maximum(a, s))))


def _obs_scores(loglik, theta, args, h=None):
    """n x k matrix of per-observation scores by central differences. h: steps (default _steps(theta))."""
    theta = np.asarray(theta, float)
    h = _steps(theta) if h is None else np.asarray(h, float)
    cols = []
    for j in range(len(theta)):
        e = np.zeros_like(theta)
        e[j] = h[j]
        cols.append((np.asarray(loglik(theta + e, *args)) - np.asarray(loglik(theta - e, *args))) / (2 * h[j]))
    return np.column_stack(cols)


def _hessian(total_grad, theta, h=None):
    """Hessian of the total log-likelihood from central differences of its gradient (symmetrized).
    h: steps (default 10 _steps(theta))."""
    theta = np.asarray(theta, float)
    # default: the gradient is itself a difference, and a larger outer step limits noise
    h = _steps(theta) * 10 if h is None else np.asarray(h, float)
    k = len(theta)
    H = np.zeros((k, k))
    for j in range(k):
        e = np.zeros(k)
        e[j] = h[j]
        H[:, j] = (total_grad(theta + e) - total_grad(theta - e)) / (2 * h[j])
    return (H + H.T) / 2


def _curvature_steps(lobs, theta, scales, se=None):
    """Steps for the second differences of a log-likelihood, chosen per parameter by stability (v2.11.3, review
    r1-A, S1-2). The step that suits a first derivative does not suit a second one: rounding grows as 1/h in the
    first and as 1/h^2 in the second, so 10 times a step that was right for the scores gave a Hessian that was
    noise when the step was small for the curvature (a slope estimated at about 0 with its own size as the scale:
    standard errors up to 60% off, or 0, with converged = True).

    lobs(theta) returns the n contributions. Candidates for parameter j: 10 eps^(1/3) s for each scale s in
    `scales` (a list of k-vectors; zeros and non-finite values are skipped), and 0.1 and 1 standard error when
    `se` is given. For each, the second difference of the total with H and with H/2 (differenced observation by
    observation before summing). The error of a candidate is the larger of two numbers: the relative disagreement
    of those two values (truncation), and the rounding the sum can carry, 2 eps sqrt(sum l_i^2), relative to the
    size of the sum being divided (noise). Agreement alone is not enough: a step far too small gave two second
    differences that were exactly equal, by the structure of the rounding, and a standard error 42% off in 1 of
    150 samples (found on one CI machine and then reproduced). The step kept is the largest among those whose
    error is about that of the best (3x, or 1e-9). Returns (H, q): the steps and the error at each (NaN where no
    candidate gave finite values; the step there is 10 eps^(1/3) max(|theta_j|, 1)). The cross terms of the
    Hessian use these steps and their own error is not measured (review r2: up to 6e-4 in a mixture of normals with
    a constant of 1e4 added to each contribution, where the diagonal was 2e-5 off)."""
    theta = np.asarray(theta, float)
    k = len(theta)
    H = 10 * _EPS3 * np.maximum(np.abs(theta), 1.0)
    q = np.full(k, np.nan)
    with np.errstate(all="ignore"):
        l0 = np.asarray(lobs(theta), float)
        if not np.all(np.isfinite(l0)):
            return H, q
        noise = 2 * np.finfo(float).eps * float(np.sqrt(np.sum(l0 ** 2)))

        def second(j, step):
            """(second difference, the sum it divides) at this step; NaN outside the domain."""
            e = np.zeros(k)
            e[j] = step
            lp, lm = np.asarray(lobs(theta + e), float), np.asarray(lobs(theta - e), float)
            if not (np.all(np.isfinite(lp)) and np.all(np.isfinite(lm))):
                return np.nan, np.nan
            tot = float(np.sum(lp + lm - 2 * l0))
            return tot / step ** 2, abs(tot)

        for j in range(k):
            cands = [10 * _EPS3 * abs(float(s[j])) for s in scales]
            if se is not None and np.isfinite(se[j]) and se[j] > 0:
                cands += [0.1 * float(se[j]), float(se[j])]
            qs = []
            for step in sorted(set(c for c in cands if np.isfinite(c) and c > 0)):
                (d1, s1), (d2, s2) = second(j, step), second(j, step / 2)
                den = max(abs(d1), abs(d2))
                if not np.isfinite(den) or den == 0 or not min(s1, s2) > 0:
                    continue
                qs.append((max(abs(d1 - d2) / den, noise / min(s1, s2)), step))
            if qs:
                qmin = min(v for v, _ in qs)
                H[j] = max(step for v, step in qs if v <= max(3 * qmin, 1e-9))
                q[j] = next(v for v, step in qs if step == H[j])
    return H, q


def _hessian_values(lobs, theta, H):
    """Hessian of the total log-likelihood from second differences of the contributions with steps H (differenced
    observation by observation before summing, which keeps the rounding of large terms that do not depend on theta
    out of the sum). 2k^2 + 1 evaluations. NaN where a point is outside the domain."""
    theta = np.asarray(theta, float)
    k = len(theta)
    out = np.full((k, k), np.nan)
    with np.errstate(all="ignore"):
        l0 = np.asarray(lobs(theta), float)

        def at(*moves):
            t = theta.copy()
            for j, s in moves:
                t[j] += s * H[j]
            return np.asarray(lobs(t), float)

        for j in range(k):
            out[j, j] = np.sum(at((j, 1)) + at((j, -1)) - 2 * l0) / H[j] ** 2
            for m in range(j):
                v = np.sum(at((j, 1), (m, 1)) - at((j, 1), (m, -1)) - at((j, -1), (m, 1)) + at((j, -1), (m, -1)))
                out[j, m] = out[m, j] = v / (4 * H[j] * H[m])
    return out


def _jacobian(fun, theta, h=None):
    """Jacobian of a vector function (m outputs) w.r.t. theta (k): m x k. h: steps (default _steps(theta))."""
    theta = np.asarray(theta, float)
    h = _steps(theta) if h is None else np.asarray(h, float)
    f0 = np.atleast_1d(np.asarray(fun(theta), float))
    J = np.zeros((len(f0), len(theta)))
    for j in range(len(theta)):
        e = np.zeros_like(theta)
        e[j] = h[j]
        J[:, j] = (np.atleast_1d(fun(theta + e)) - np.atleast_1d(fun(theta - e))) / (2 * h[j])
    return J


# v2.12.15: cuts measured before they were fixed (claude/scripts/v21215/mede_cortes.py in the development repository)
DELTA_CANCEL = 1e-9      # delta_method: Var(g) at or below this share of sum |J||V||J'| is what a cancellation leaves
NLS_EXACT_EPS = 2.0      # nls: sqrt(SSR / sum y^2) at or below this many machine epsilons is an exact fit
# v2.12.18: mle with cov_type="cluster". For parameter j, the clustered sum of squares of its scores (sum over clusters
# of the squared within-cluster sum) over the plain one (sum over observations of the squared score). Measured on both
# sides (development repository, claude/scripts/v21218/m3c_razao.log): cluster fixed effects in converged fits 1.8e-10
# at most. For an effect left c standard errors from the maximum the ratio is about c^2 times the inflation of its
# variance by the other parameters (1.2 to 9 in the designs measured by review r2, 86 to 8,400 with a regressor that
# varies mostly between clusters), so the cut is reached at a step between 1e-5 and 1e-3, while searches from ordinary
# starts ended at a step of about 2e-9 or less (180 fits; a fit placed by hand 5e-5 from the maximum, inside the convergence
# limit of 1e-4, kept numbers for 3 of 8 effects); parameters common to the clusters 2.5e-3 at least, that with
# errors correlated -0.99 within the cluster, the strongest tried (0.07 at least without within-cluster correlation).
# A common parameter whose scores cancel almost exactly inside every cluster by design (antithetic pairs with noise of
# 1e-3 of the spread: ratio 4.6e-7, review r1) is under the cut too: its clustered variance is then close to zero.
CLUSTER_OWN_RATIO = 1e-6


def _no_se_text(names, before: bool = True) -> tuple:
    """Message and action for parameters whose estimated variance is zero or negative (v2.12.15). before=False leaves
    out what the row showed before this version (mle already gave NaN there: review r2)."""
    who = ", ".join(str(n) for n in names)
    return (f"the estimated variance of {who} is zero or negative: there is no standard error, and the statistic, p and "
            "the interval are NaN" + (" (before v2.12.15 they were shown as an infinite statistic, p = 0 and an "
                                      "interval of width 0)" if before else ""),
            "do not report a p-value or an interval for it: look for a covariance that is not positive semi-definite, "
            "a quantity that does not depend on the parameters, an exact fit, or a parameter that was held fixed (then "
            "say that it was fixed, not estimated)")


def _cluster_own_text(who) -> str:
    """The warning of mle for parameters whose scores add to zero within every cluster (v2.12.18)."""
    who = ", ".join(str(n) for n in who)
    return (f"the scores of {who} add to zero within every cluster, as for a cluster fixed effect, a dummy for one "
            "cluster, or a parameter fixed by a constraint that holds inside every cluster. The clustered variance does "
            "not measure its uncertainty (it gave a standard error of rounding size with p = 0, or one several times "
            "too small when other parameters are estimated with it), so its standard error, statistic, p and interval "
            "are NaN, and so are its rows and columns of 'cov'; the other parameters keep their clustered standard "
            "errors. For a nuisance parameter such as a fixed effect, report the standard error of a fit with "
            "cov_type='hessian' or 'sandwich', which take the observations of a cluster as independent, and say so; or "
            "leave it out of the table. If it is an effect of interest that varies inside one cluster only, this fit "
            "has no cluster-robust inference for it: say so")


_ONE_CLUSTER_TEXT = ("one cluster only: a clustered variance compares the sums of the scores across clusters and there is "
                     "nothing to compare, so no parameter has a clustered standard error (all NaN; they were shown as "
                     "infinite before v2.12.18). Use cov_type='sandwich' or 'hessian', or a cluster variable with "
                     "several clusters")


def _table(est, cov, names, alpha=ALPHA, dist="z", df_resid=None):
    """Estimates with standard errors, statistic, p and interval. A variance that is zero or negative has no standard
    error (v2.12.15): the row gets NaN in se, statistic, p and interval, and its name goes to attrs["no_se"], which
    every caller turns into a warning. Before, a negative variance was cut to 0 and the row showed an infinite
    statistic and p = 0. A NaN variance (set by a caller that has already said why) gives NaN and no entry."""
    est = np.asarray(est, float)
    var = np.array(np.diag(np.atleast_2d(np.asarray(cov, float))), float)
    none = var <= 0
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.where(none, np.nan, var))
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = est / se
    if dist == "t" and df_resid:
        crit = stats.t.ppf(1 - alpha / 2, df_resid)
        p = 2 * stats.t.sf(np.abs(stat), df_resid)
    else:
        crit = stats.norm.ppf(1 - alpha / 2)
        p = 2 * stats.norm.sf(np.abs(stat))
    tab = pd.DataFrame({"estimate": est, "se": se, dist: stat, "p": p,
                        "ci_low": est - crit * se, "ci_high": est + crit * se}, index=names)
    tab.attrs["no_se"] = [n for n, b in zip(list(names), none) if b]
    return tab


def _cluster_meat(G, groups):
    """Sum over clusters of (sum of scores in cluster)(...)'. Returns meat and number of clusters. A missing label is
    refused (v2.12.18, review r1: its rows were added to the last cluster without a word), and so is a number of
    labels that is not the number of observations. The labels are read as before (one entry of a list, array or
    Series per observation; a tuple is one label: review r2), and a category that no row has is not a cluster (it was
    counted as one when it sorted before a used one, which made G / (G - 1) too small)."""
    try:
        lab = (groups if isinstance(groups, pd.Series) else pd.Series(groups)).reset_index(drop=True)
    except Exception as e:  # noqa: BLE001  (a 2-D array, a DataFrame: pandas refuses each in its own words)
        raise ValueError("cluster must have one label per observation, in the order of the data (a list, a 1-D "
                         f"array or a Series; for two variables, a list of tuples): {type(e).__name__}: {e}") from None
    if len(lab) != G.shape[0]:
        raise ValueError(f"cluster has {len(lab)} labels for {G.shape[0]} observations: give one label per observation, "
                         "in the order of the data")
    if lab.isna().any():
        raise ValueError(f"cluster has {int(lab.isna().sum())} missing label(s): drop those observations from the data "
                         "and from cluster, or give them a label; a missing label is not a cluster of its own")
    try:
        g = lab.astype("category").cat.remove_unused_categories().cat.codes.to_numpy()
    except TypeError as e:                 # review r3: a list of lists ended in Python's "unhashable type: 'list'"
        raise ValueError("cluster labels must be values that can be compared for equality, one per observation (for "
                         f"two variables, a list of tuples, not of lists): {type(e).__name__}: {e}") from None
    n_g = g.max() + 1
    S = np.zeros((n_g, G.shape[1]))
    np.add.at(S, g, G)
    return S.T @ S, n_g


def _cluster_own(G, meat):
    """Indices of the parameters whose scores add to zero within every cluster (v2.12.18): the diagonal of the clustered
    meat at or under CLUSTER_OWN_RATIO of the plain sum of squared scores. A parameter that belongs to single clusters
    (a cluster fixed effect, a dummy for one cluster) has its first-order condition inside its own cluster, so its
    clustered scores are zero up to convergence, and the clustered variance has nothing to measure its uncertainty
    with. A score column that is zero everywhere is not listed (the parameter enters nothing: other warnings)."""
    with np.errstate(divide="ignore", invalid="ignore"):          # 0 / 0 is NaN, and NaN <= cut is False
        ratio = np.diag(meat) / np.sum(np.asarray(G, float) ** 2, axis=0)
        return [int(j) for j in np.nonzero(ratio <= CLUSTER_OWN_RATIO)[0]]


# =============================================================================
# Maximum likelihood
# =============================================================================
def mle(loglik, theta0, args=(), names=None, method="newton", cov_type="hessian", cluster=None,
        score=None, maxiter=200, tol=1e-8, alpha=ALPHA) -> dict:
    """Maximum likelihood from a per-observation log-likelihood.

    loglik(theta, *args) must return an array of n log-likelihood contributions (not their sum):
    the contributions are what the OPG, sandwich and clustered covariances are built from.
    score(theta, *args), optional, returns the n x k matrix of per-observation scores.

    method   "newton": Newton-Raphson with step halving (falls back to BFGS if the Hessian is
             not negative definite); "bfgs": scipy's BFGS on the negative total log-likelihood, in
             parameters scaled by their size where that search starts (or the scale of their derivative
             step, when larger), followed by up to 25 Newton steps when the Hessian there is negative
             definite. maxiter limits the Newton steps of both; BFGS itself is given 50 maxiter iterations.
    cov_type "hessian" (inverse of the observed information; correct if the model is right),
             "opg" (outer product of gradients, BHHH), "sandwich" (robust to misspecification of
             the density, QMLE), or "cluster" (sandwich with scores summed within `cluster`).
             With "cluster" (v2.12.18), a parameter whose scores add to zero within every cluster (a cluster
             fixed effect, a dummy for one cluster) gets no clustered standard error: NaN in the table and in
             its rows and columns of "cov", with a warning that names it; the other parameters are not touched,
             and delta_method on a function of the others only still has its standard error. In a fit
             that did not converge the rule may name only some of them (the warnings about convergence stand:
             report no number of that table); searches from ordinary starts end far inside the limit. One cluster gives no standard error at all, and a missing label
             in `cluster` is refused.
             Its clustered variance was rounding (se 1e-13, p = 0) or, with a common slope in the model, a
             plausible number several times too small (the 95% interval covered 29% to 51% in three designs,
             200 samples each, against 94% to 95% with "hessian").
    Report the sandwich when the likelihood is a convenient approximation (e.g. Poisson QMLE for
    overdispersed counts): the point estimate stays consistent if the mean is right, the Hessian
    SEs do not.

    Units (v2.11.3): the derivative steps are chosen per parameter by stability (_stable_steps for the
    scores, _curvature_steps for the Hessian, which is built from second differences of the
    contributions unless score= is given), and convergence is judged by "step_se", the largest move of
    a parameter, in its own standard errors, that one more Newton step would make at the solution
    (converged below 1e-4, a warning above 1e-3). When the Hessian there is not negative definite, or
    not finite, step_se is NaN, the fit is reported as not converged and every standard error and
    "cov" are NaN, whatever cov_type. With starting values in the unit of each parameter, the
    estimates, the standard errors, "converged" and the warnings are the same whether a rate is per
    second or per day and whether returns are in decimals or in percent. A starting value of exactly 0
    carries no unit (its scale is taken as 1 until the data say otherwise): with a regressor in units
    of 1e6 or more, start from a value of the right order instead. Contributions of about 1e7 or more
    in absolute value (a constant added to each one) leave the numerical derivatives little to work
    with: drop the constants that do not depend on the parameters, or pass score=. A search that cannot improve the
    log-likelihood away from the maximum ends as not converged."""
    theta0 = np.asarray(theta0, float).copy()
    theta = theta0.copy()
    k = len(theta)
    names = list(names) if names is not None else [f"theta{j}" for j in range(k)]
    warn = []

    def contrib(th):
        # what the steps are chosen on: the scores when given (their derivative is the Hessian), otherwise the
        # contributions as one column (their derivative is the scores)
        if score is not None:
            return np.asarray(score(th, *args), float)
        return np.asarray(loglik(th, *args), float).reshape(-1, 1)

    chosen = {"at": None, "h": None}

    def steps(th):
        # chosen again only when a parameter has left the scale they were chosen for: choosing them at every
        # evaluation multiplied the calls of the moments by 6 in gmm (v2.8.0 review r4)
        if chosen["at"] is None or _moved(th, chosen["at"], chosen["h"]):
            # after the refinement at the solution, its second scale stays for any later choice (review r2, S2-1:
            # the continuation chose the steps again with theta0, went back to a biased point and judged itself
            # with those steps: converged, 0.16 standard errors off)
            chosen["at"], chosen["h"] = np.array(th, float), _stable_steps(contrib, th, chosen.get("scale2", theta0))
        return chosen["h"]

    def scores(th, h=None):
        if score is not None:
            return np.asarray(score(th, *args), float)
        return _obs_scores(loglik, th, args, steps(th) if h is None else h)

    def total(th):
        v = np.asarray(loglik(th, *args), float)
        return v.sum() if np.all(np.isfinite(v)) else -np.inf

    def total_grad(th):
        return scores(th).sum(0)

    def lobs(th):
        return np.asarray(loglik(th, *args), float)

    def hessian(th, se=None):
        h = steps(th)
        if score is not None:                           # differences of the scores given, with steps chosen on them
            with np.errstate(all="ignore"):
                return _hessian(lambda t: scores(t, h).sum(0), th, h)
        # second differences of the contributions, with their own steps (chosen with the first-derivative steps,
        # and again at the solution with the standard errors as two more candidates)
        if chosen.get("H_for") is not chosen["at"] or se is not None:
            chosen["H"], chosen["q"] = _curvature_steps(
                lobs, th, [np.abs(th), np.abs(theta0), np.ones(k), h / _EPS3], chosen.get("se") if se is None else se)
            chosen["H_for"] = chosen["at"]
        return _hessian_values(lobs, th, chosen["H"])

    def newton_move(g, H):
        """(step, largest |step_j| / se_j) of a Newton step, or (None, nan) when -H is not positive definite."""
        try:
            np.linalg.cholesky(-H)
        except np.linalg.LinAlgError:
            return None, np.nan
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            return None, np.nan
        cov = np.linalg.inv(-H)
        step = cov @ g
        with np.errstate(divide="ignore", invalid="ignore"):
            far = float(np.max(np.abs(step) / np.sqrt(np.diag(cov))))
        return step, far

    def newton(start, ll_start, iters):
        """Newton-Raphson with step halving from `start`. Returns (theta, ll, status, iterations): status
        "converged", "not negative definite", "no improvement" (the search found no higher log-likelihood away
        from the maximum) or "maxiter"."""
        x, val = start, ll_start
        for i in range(1, iters + 1):
            with np.errstate(all="ignore"):
                g = total_grad(x)
            step, far = newton_move(g, hessian(x))
            if step is None:
                return x, val, "not negative definite", i
            s, new = 1.0, total(x + step)
            floor = val - 1e-12 * (1 + abs(val))
            while (not np.isfinite(new) or new < floor) and s > 1e-8:
                s /= 2
                new = total(x + s * step)
            if not np.isfinite(new) or new < floor:
                # no point along the step is as high as here: the maximum to rounding when the step is negligible,
                # otherwise a failed search (until v2.11.2 this ended as converged, at the starting values)
                return x, val, ("converged" if far < STEP_SE_DONE else "no improvement"), i
            done = abs(new - val) < tol * (1 + abs(val)) and far < STEP_SE_DONE
            x, val = x + s * step, new
            if done:
                return x, val, "converged", i
        return x, val, "maxiter", iters

    converged, it = False, 0
    if method == "newton":
        ll = total(theta)
        if not np.isfinite(ll):
            raise ValueError("log-likelihood is not finite at theta0: choose other starting values")
        theta, ll, status, it = newton(theta, ll, maxiter)
        converged = status == "converged"
        if status == "not negative definite":
            warn.append("Hessian not negative definite during Newton steps: switched to BFGS")
            method = "bfgs"
        elif status == "no improvement":
            warn.append("Newton step halving found no higher log-likelihood although the solution is not at a "
                        "maximum: try other starting values or method='bfgs'")
    if method == "bfgs":
        # in units of each parameter where the search starts, so that the optimizer's tolerances mean the same for
        # a rate per second and per day: its size or, when larger, the scale of its derivative step. The size
        # alone made a parameter that starts at 1e-10 and belongs at 2 "converge" where it started (review r1-A,
        # S1-1: the scaled gradient was below gtol without the parameter moving).
        with np.errstate(all="ignore"):
            unit = np.maximum(np.abs(theta), steps(theta) / _EPS3)
        unit = np.where(np.isfinite(unit) & (unit > 0), unit, 1.0)

        def neg_grad(x):
            with np.errstate(all="ignore"):
                return -total_grad(x * unit) * unit

        res = optimize.minimize(lambda x: -total(x * unit), theta / unit, jac=neg_grad,
                                method="BFGS", options={"maxiter": maxiter * 50, "gtol": 1e-7})
        theta, it = res.x * unit, int(res.nit)
        ll = total(theta)
        status = "not negative definite"
        if np.isfinite(ll):
            theta, ll, status, polish = newton(theta, ll, min(25, maxiter))
            it += polish if status != "not negative definite" else 0
        converged = bool(res.success) or status == "converged"
        bfgs_message = str(res.message)

    # The solution is judged, and the covariance built, with steps chosen AT the solution: the ones in use may
    # have been chosen where the search passed, for another scale. When the search says it converged and, with
    # the new steps, one more Newton step still moves a parameter, it goes on from here (a search stopped by
    # maxiter is not continued).
    chosen["at"] = None
    ll = total(theta)
    H = hessian(theta) if np.isfinite(ll) else np.full((k, k), np.nan)
    if score is None and newton_move(np.zeros(k), H)[0] is not None:
        # with standard errors in hand: (1) the steps of the scores are chosen once more with se sqrt(n) as the
        # second scale in place of the starting value (the change that moves one observation's contribution by
        # about 1). For a slope estimated at about 0 the only small candidate was its own size, a step of 5e-7
        # standard errors: the gradient was noise of 2e-4 standard errors, and "converged" flipped from sample to
        # sample. (2) 0.1 and 1 standard error join the candidates of the second-difference steps.
        se0 = np.sqrt(np.diag(np.linalg.inv(-H)))
        chosen["scale2"], chosen["se"] = np.maximum(np.abs(theta0), se0 * np.sqrt(len(lobs(theta)))), se0
        chosen["h"] = _stable_steps(contrib, theta, chosen["scale2"])
        H = hessian(theta, se=se0)
    with np.errstate(all="ignore"):
        step, far = newton_move(total_grad(theta), H)
    if converged and step is not None and far >= STEP_SE_DONE:
        # the search stopped on steps chosen along the way: it goes on from here with the ones chosen at the solution
        theta, ll, _, more = newton(theta, ll, maxiter)
        it += more
        H = hessian(theta)
    ll_obs = np.asarray(loglik(theta, *args), float)
    n = len(ll_obs)
    with np.errstate(all="ignore"):
        G = scores(theta)
    grad_max = float(np.max(np.abs(G.sum(0))))
    _, step_se = newton_move(G.sum(0), H)
    # one rule for both methods and every unit: converged when one more Newton step would move no parameter by
    # 1e-4 of its standard error. Without standard errors (the Hessian is not negative definite, or not finite)
    # that cannot be checked, and the fit is not reported as converged whatever the search said (review r1-A,
    # S1-1 and S2-1: the optimizer's own report stood, and it was True at the starting values).
    searched = converged
    converged = bool(np.isfinite(step_se) and step_se < STEP_SE_DONE)
    if method == "bfgs" and not searched:
        warn.append(f"BFGS: {bfgs_message}")
    hq = chosen.get("q") if score is None else None
    if hq is not None and np.isfinite(step_se) and np.nanmax(np.where(np.isfinite(hq), hq, 0.0)) > 1e-4:
        j = int(np.nanargmax(np.where(np.isfinite(hq), hq, 0.0)))
        warn.append(f"the numerical Hessian is not stable for {names[j]}: its second differences at two steps "
                    f"differ by {hq[j]:.1g} (relative), so the Hessian-based standard errors are approximate to "
                    "about that much (a log-likelihood that is not smooth at the solution, or one whose curvature "
                    "no step tried could measure). Pass score= with the analytic scores, or check the model there")
    if np.isfinite(step_se):
        if step_se > STEP_SE_WARN:
            warn.append(f"gradient at the solution is not ~0 (one more Newton step would move a parameter by "
                        f"{step_se:.2g} standard errors; max |g| = {grad_max:.2e}): check convergence")
    else:
        # no standard errors to measure the step in: the gradient per unit of each parameter's own scale
        rel = float(np.max(np.abs(G.sum(0)) * steps(theta) / _EPS3))
        if not rel <= 1e-3 * max(1.0, n ** 0.5):
            warn.append(f"gradient at the solution is not ~0 (max |g| = {grad_max:.2e}): check convergence")
        if np.all(np.isfinite(H)):
            warn.append("Hessian not negative definite at the solution: it is not a maximum, or a parameter is not "
                        "identified; the Hessian-based standard errors are not valid")
    try:
        Hinv = np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        Hinv = np.linalg.pinv(-H)
        warn.append("singular information matrix: parameters may not be identified")
    n_clusters = None
    own = []
    if cov_type == "hessian":
        V = Hinv
    elif cov_type == "opg":
        V = np.linalg.inv(G.T @ G)
    elif cov_type == "sandwich":
        V = Hinv @ (G.T @ G) @ Hinv
    elif cov_type == "cluster":
        if cluster is None:
            raise ValueError("cov_type='cluster' needs cluster= (one label per observation)")
        meat, n_clusters = _cluster_meat(G, cluster)
        if n_clusters < 2:                       # review r1: n_clusters / (n_clusters - 1) gave infinite standard errors
            V = np.full_like(Hinv, np.nan)
        else:
            V = Hinv @ meat @ Hinv * n_clusters / (n_clusters - 1)
            own = _cluster_own(G, meat)
        if n_clusters < 2:
            warn.append(_ONE_CLUSTER_TEXT)
        elif n_clusters < 40:
            warn.append(f"only {n_clusters} clusters: clustered SEs are fragile (see wild_cluster_bootstrap)")
    else:
        raise ValueError("cov_type must be 'hessian', 'opg', 'sandwich' or 'cluster'")
    if not converged:
        warn.append("optimizer did not report convergence" if np.isfinite(step_se) or not searched else
                    "convergence could not be verified: there is no negative definite Hessian at the solution to "
                    "measure the next step in standard errors, so the fit is reported as not converged")
    # a variance that is not positive has no standard error (it was shown as 0, with p = 0)
    # ... and without a negative definite Hessian none of them has one, whatever cov_type: the sandwich of a
    # Hessian that is not negative definite is positive and means nothing (review r2, S3-1)
    Vt = np.array(V, float)
    # v2.12.18: a parameter of single clusters has no clustered standard error. Its clustered variance is rounding
    # (se 1e-13, p = 0) when nothing else is estimated with it, and a plausible number several times too small when a
    # common slope is (measured: se 0.06 to 0.07 against a spread of 0.21 to 0.32, the 95% interval covering 29% to
    # 51%; claude/scripts/v21218/m3b_causa.log). Named in a warning, NaN in the table and in its rows and columns
    # of "cov"; the other parameters are not touched. With a usable Hessian, converged or not (review r1): the ratio of
    # a cluster effect grows with the square of its step in standard errors (see CLUSTER_OWN_RATIO), so a fit stopped
    # early may have only some of them named (a step of 5e-4: all; of 0.04: none, in a normal, a Poisson and a logit
    # design); no common parameter was named in 1,253 fits that did not converge (review r2). The unnamed ones then
    # show a number next to the warnings about convergence. Asking for convergence here was tried and is worse: at a
    # step of 5e-4 the effects showed standard errors of 1e-4 (no slope) and 0.065 (with one) against a spread of 0.2.
    if own and np.isfinite(step_se):
        warn.append(_cluster_own_text([names[j] for j in own]))
        V = np.array(V, float)
        V[own, :] = np.nan
        V[:, own] = np.nan
        Vt = np.array(V, float)
    # v2.12.15, review r1 (F1): with a usable Hessian, a variance that is zero or negative is named in a warning, as
    # in the other callers of _table (the rows were NaN without a word)
    if np.isfinite(step_se):
        no_var = [names[j] for j in np.nonzero(np.diag(Vt) <= 0)[0]]
        if no_var:
            warn.append("; ".join(_no_se_text(no_var, before=False)))
        nan_var = [names[j] for j in np.nonzero(np.isnan(np.diag(Vt)))[0] if j not in own]       # review r2 (R5)
        if nan_var and n_clusters != 1:
            warn.append(f"the estimated variance of {', '.join(str(n) for n in nan_var)} is not a number (the scores "
                        "or the likelihood overflow in these units): there is no standard error, and the statistic, "
                        "p and the interval are NaN; rescale the data or the parameters and fit again, and do not "
                        "report a p-value or an interval from this fit")
    for j in (range(k) if not np.isfinite(step_se) else np.nonzero(~(np.diag(Vt) > 0))[0]):
        Vt[j, j] = np.nan
    llf = float(ll_obs.sum())
    for w in warn:
        warnings.warn(w)
    tab = _table(theta, Vt, names, alpha)
    # v2.12.15: the kind of standard error, for reporting.regression_table
    tab.attrs["se_type"] = {"hessian": "model-based (inverse Hessian)", "opg": "outer product of gradients (OPG)",
                            "sandwich": "QML sandwich (robust to the density)",
                            "cluster": "cluster-robust (QML sandwich by cluster)"}[cov_type]
    return {"method": f"MLE ({method})", "cov_type": cov_type, "params": pd.Series(theta, index=names),
            "table": tab,
            # without a valid Hessian the covariance is not reported either: delta_method on it gave a standard
            # error of 2.5e-9 and p = 0 at a saddle (review r3)
            "cov": pd.DataFrame(V if np.isfinite(step_se) else np.full((k, k), np.nan), index=names, columns=names),
            "loglik": llf, "n": n, "k": k, "aic": -2 * llf + 2 * k, "bic": -2 * llf + k * np.log(n),
            "converged": converged, "iterations": it, "grad_max": grad_max, "step_se": step_se,
            "n_clusters": n_clusters, "hessian": H, "warnings": warn}


def _restricted_mle(loglik, theta0, R, r, args, method, score):
    """Maximize under R theta = r by reparametrizing theta = theta_p + N phi (N spans null(R))."""
    R = np.atleast_2d(np.asarray(R, float))
    r = np.zeros(R.shape[0]) if r is None else np.atleast_1d(np.asarray(r, float))
    theta_p = np.linalg.lstsq(R, r, rcond=None)[0]
    _, s, Vt = np.linalg.svd(R)
    rank = int(np.sum(s > 1e-10 * s.max()))
    gap = float(np.max(np.abs(R @ theta_p - r)))
    if gap > 1e-8 * max(1.0, float(np.max(np.abs(r))), float(np.max(np.abs(R) @ np.abs(theta_p)))):
        # redundant rows that contradict each other: the "restricted" point did not satisfy H0, and LR and LM were
        # computed there (review r1-A, S2-2)
        raise ValueError(f"the restrictions R theta = r have no solution (the rows of R have rank {rank} out of "
                         f"{R.shape[0]} and r is not consistent with them; the closest theta misses by {gap:.3g}): "
                         "drop the redundant rows or correct r")
    N = Vt[rank:].T
    if N.shape[1] == 0:
        # H0 fixes every parameter: nothing to maximize (until v2.11.2 mle was called with no parameter and
        # failed with "need at least one array to concatenate")
        ll = np.asarray(loglik(theta_p, *args), float)
        if not np.all(np.isfinite(ll)):
            raise ValueError("the log-likelihood is not finite at the parameters H0 fixes (R theta = r): the "
                             "hypothesis puts them outside the model's domain")
        return theta_p, float(ll.sum()), rank, None
    phi0 = np.linalg.lstsq(N, np.asarray(theta0, float) - theta_p, rcond=None)[0]

    def ll_phi(phi, *a):
        return loglik(theta_p + N @ phi, *a)

    sc = None if score is None else (lambda phi, *a: np.asarray(score(theta_p + N @ phi, *a)) @ N)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = mle(ll_phi, phi0, args=args, method=method, score=sc)
    # the fit goes back to the caller, which reads "converged" and the warnings from it (None when H0 fixes every
    # parameter). It was kept in an attribute of this function, and with two threads one call read the other's.
    return theta_p + N @ fit["params"].to_numpy(), fit["loglik"], rank, fit


def trinity_test(loglik, theta0, R, r=None, args=(), names=None, method="newton", score=None,
                 unrestricted: dict | None = None) -> pd.DataFrame:
    """Likelihood-ratio, Wald and Lagrange-multiplier tests of H0: R theta = r.

    All three are asymptotically chi2(q), q = rank(R). Large disagreements between them signal a
    small sample or a badly behaved likelihood (Wald is not invariant to reparametrization; LR is
    usually the most reliable). Pass `unrestricted=` an mle() result to avoid refitting it. In
    theory the LM needs only the restricted model; here its derivative steps take their scales from
    the unrestricted estimates and standard errors, so this function fits both.

    A statistic is NaN, with a warning that says why, when a fit it rests on did not converge (all
    three on the unrestricted fit, whose estimates and standard errors scale the derivative steps of
    the LM too; LR and LM on the restricted one); LR and Wald are NaN when the restricted
    fit has the higher log-likelihood (the unrestricted maximum was not found); and LM is NaN when the
    observed information at the restricted estimates is not positive definite, which happens with
    likelihoods that are not concave when H0 is far from the estimates (the quadratic form can then be
    negative). Until v2.11.3 the numbers came out with no warning (an LR of
    -6e4, a Wald of -7e161, p = 1). The returned table carries attrs "restricted_params",
    "unrestricted_converged", "restricted_converged" and "warnings"."""
    R = np.atleast_2d(np.asarray(R, float))
    r_vec = np.zeros(R.shape[0]) if r is None else np.atleast_1d(np.asarray(r, float))
    if unrestricted is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            unrestricted = mle(loglik, theta0, args=args, names=names, method=method, score=score)
    th_u = unrestricted["params"].to_numpy()
    V_u = np.linalg.inv(-unrestricted["hessian"])
    th_r, ll_r, q, fit_r = _restricted_mle(loglik, th_u, R, r_vec, args, method, score)

    lr = 2 * (unrestricted["loglik"] - ll_r)
    # the Wald on a basis of the row space of R (q independent combinations of its rows): with redundant rows
    # R V R' is singular, and the solve gave an error or +-1e15
    U = np.linalg.svd(R)[0][:, :q]
    Rq, d = U.T @ R, U.T @ (R @ th_u - r_vec)
    wald = float(d @ np.linalg.solve(Rq @ V_u @ Rq.T, d))

    def contrib(th):
        if score is not None:
            return np.asarray(score(th, *args), float)
        return np.asarray(loglik(th, *args), float).reshape(-1, 1)

    # second scale of each step: the unrestricted estimate or, when larger, its standard error times sqrt(n) (the
    # change that moves one observation's contribution by about 1). Under a null that puts a parameter at exactly
    # 0 with an unrestricted estimate of about 0, neither size is a scale, and the score was 2e-5 off.
    with np.errstate(all="ignore"):
        wide = np.sqrt(np.diag(V_u) * unrestricted["n"])
    h_r = _stable_steps(contrib, th_r, np.where(np.isfinite(wide), np.maximum(np.abs(th_u), wide), np.abs(th_u)))

    def tg(th):
        G = np.asarray(score(th, *args)) if score is not None else _obs_scores(loglik, th, args, h_r)
        return G.sum(0)

    s_r = tg(th_r)
    if score is not None:
        H_r = _hessian(tg, th_r, h_r)
    else:                                   # second differences with their own steps, as in mle
        def lobs(th):
            return np.asarray(loglik(th, *args), float)
        # the unrestricted standard errors join the candidates: at a null that puts a parameter at exactly 0 its
        # own size is no scale, and the other candidates may all miss the curvature (LM 8e-4 off: review r1 fixes)
        with np.errstate(all="ignore"):
            se_u = np.sqrt(np.diag(V_u))
        H_r = _hessian_values(lobs, th_r, _curvature_steps(
            lobs, th_r, [np.abs(th_r), np.abs(th_u), np.ones(len(th_r)), h_r / _EPS3], se_u)[0])
    with np.errstate(all="ignore"):
        lm_pd = bool(np.all(np.isfinite(H_r)))
        try:
            if lm_pd:
                np.linalg.cholesky(-H_r)            # the observed information must be positive definite
            lm = float(s_r @ np.linalg.solve(-H_r, s_r))
        except np.linalg.LinAlgError:
            lm, lm_pd = np.nan, False

    def said_converged(fit):
        """False only when the fit says so: False, numpy's False or 0; a missing or None value is not a report."""
        c = None if fit is None else fit.get("converged")
        return c is None or (not isinstance(c, str) and bool(c)) or (isinstance(c, str) and c.lower() != "false")

    # a statistic from a fit that did not converge is not reported (review r2, S1-1)
    conv_u, conv_r = said_converged(unrestricted), said_converged(fit_r)
    notes = []
    # (the LM statistic takes the scales of its derivative steps from the unrestricted estimates and standard
    # errors: with those wrong it was 1e-93 for a closed form of 0.1)
    for name, ok, fit, lost in (("unrestricted", conv_u, unrestricted, "LR, Wald and LM"),
                                ("restricted", conv_r, fit_r, "LR and LM")):
        if not ok:
            why = "; ".join(str(m) for m in (fit.get("warnings") or [])[:3]) or "no reason recorded"
            notes.append(f"the {name} fit did not converge ({why}): {lost} are not reported (NaN). Start it from "
                         "values in the unit of each parameter, or rescale the regressors")
    if not conv_u:
        lr = wald = lm = np.nan
    if not conv_r:
        lr = lm = np.nan
    if conv_u and conv_r and not lm_pd:
        # the restricted fit has negative curvature in the directions it is free to move; in the one H0 fixes the
        # observed information can have a negative eigenvalue, and the quadratic form is then not a chi2 (review
        # r3, S1-1: LM = -17 with p = 1 next to LR = 4.9 and Wald = 14.4, no warning; as in v2.11.2)
        notes.append("the observed information at the restricted estimates is not positive definite, so the score "
                     "statistic computed with it is not a chi2 (it can be negative): LM is not reported (NaN). LR "
                     "and Wald do not use it")
        lm = np.nan
    if np.isfinite(lr) and lr < -1e-6 * max(1.0, abs(float(unrestricted["loglik"]))):
        # the Wald comes from the same unrestricted fit the warning calls invalid (review r3, S2-1: a Wald of 763
        # at a local maximum, where the global one gives 0.46)
        notes.append(f"the restricted fit has the higher log-likelihood (LR = {lr:.4g} < 0): the unrestricted "
                     "maximum was not found (a local maximum, or a search that stopped early); LR and Wald are not "
                     "reported (NaN). Refit the unrestricted model from other starting values")
        lr = wald = np.nan
    for m in notes:
        warnings.warn(f"trinity_test: {m}", stacklevel=2)
    out = pd.DataFrame({"statistic": [lr, wald, lm], "df": q,
                        "p": [stats.chi2.sf(v, q) if np.isfinite(v) else np.nan for v in (lr, wald, lm)]},
                       index=["LR", "Wald", "LM (score)"])
    out.attrs.update(restricted_params=th_r, unrestricted_converged=conv_u, restricted_converged=conv_r,
                     warnings=notes)
    return out


# =============================================================================
# Nonlinear least squares and the delta method
# =============================================================================
def nls(f, theta0, y, args=(), names=None, cov_type="HC1", alpha=ALPHA) -> dict:
    """Nonlinear least squares: minimize sum (y - f(theta, *args))^2.

    cov_type "classical" (s^2 (J'J)^-1, homoskedastic errors) or "HC1" (heteroskedasticity-robust,
    the default). Inference is asymptotic (t with n - k df). Try several starting values: NLS
    objectives often have local minima, and a solution that depends on theta0 is not identified
    by the data.

    v2.12.15: a fit that is exact to rounding (sqrt(SSR / sum y^2) of 2 machine epsilons or less: data without noise)
    has no standard errors: "table" has NaN in se, t, p and the interval, "cov" is NaN and "warnings" says so. Before,
    the residuals of rounding gave se = 0 or 1e-17, |t| of 1e15 and p = 0. A noise of 1e-15 of y still gets its
    standard errors (measured within 9% of the right ones); one of 3e-16 is below the cut. A Jacobian whose J'J cannot
    be inverted at the solution (a parameter that does not enter f) is refused with a ValueError that says so.
    "table".attrs["se_type"] records the kind of standard error, for reporting.regression_table."""
    y = np.asarray(y, float)
    theta0 = np.asarray(theta0, float)
    k = len(theta0)
    names = list(names) if names is not None else [f"theta{j}" for j in range(k)]
    def fitted(t):
        return np.asarray(f(t, *args), float).reshape(-1, 1)

    chosen = {"at": None, "h": None}

    def jac(t):
        # central differences with steps chosen by stability (v2.11.3). least_squares' own differences have an
        # absolute floor (h = sqrt(eps) max(|theta|, 1)): with a rate of 6e-6 the estimate moved in the 6th digit.
        if chosen["at"] is None or _moved(t, chosen["at"], chosen["h"]):
            chosen["at"], chosen["h"] = np.array(t, float), _stable_steps(fitted, t, theta0)
        with np.errstate(all="ignore"):
            return _jacobian(lambda u: f(u, *args), t, chosen["h"])

    start = theta0
    for _ in range(3):
        res = optimize.least_squares(lambda th: y - np.asarray(f(th, *args), float), start, jac=lambda t: -jac(t),
                                     method="lm" if len(y) >= k else "trf", xtol=1e-12, ftol=1e-12, gtol=1e-12)
        th = res.x
        e = y - np.asarray(f(th, *args), float)
        n = len(y)
        # the Jacobian of the covariance, and the check of the solution, with steps chosen AT the solution (the
        # search may have chosen its own where it passed): if a Gauss-Newton step from here still moves a parameter
        # by more than 1e-4 of its classical standard error, the search starts again from here
        chosen["at"], chosen["h"] = np.array(th, float), _stable_steps(fitted, th, theta0)
        with np.errstate(all="ignore"):
            J = _jacobian(lambda t: f(t, *args), th, chosen["h"])
        try:
            JtJ = np.linalg.inv(J.T @ J)
            with np.errstate(all="ignore"):
                far = np.max(np.abs(JtJ @ (J.T @ e)) / np.sqrt(np.diag(JtJ) * (e @ e) / max(n - k, 1)))
        except np.linalg.LinAlgError:
            break
        if not far > STEP_SE_DONE:
            break
        start = th
    try:
        JtJ_inv = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        raise ValueError("nls: J'J is exactly singular at the solution, so there are no standard errors: a parameter "
                         "does not enter f (fix it or drop it), or y is in units so small that J'J underflows "
                         "(rescale y). Parameters that only enter together (a*b, a + b) are usually NOT refused "
                         "here: they come back with huge standard errors and the condition-number warning") from None
    if cov_type == "classical":
        V = JtJ_inv * (e @ e) / (n - k)
    elif cov_type == "HC1":
        V = JtJ_inv @ (J.T * e ** 2) @ J @ JtJ_inv * n / (n - k)
    else:
        raise ValueError("cov_type must be 'classical' or 'HC1'")
    warn = [] if res.success else [f"least_squares: {res.message}"]
    # of the Jacobian with its columns at unit length: the condition number of the raw one grows with the units
    # of the parameters alone (8e5 for a decay rate per second, 6 per day, in the same regression)
    norms = np.linalg.norm(J, axis=0)
    cond = float(np.linalg.cond(J / np.where(norms > 0, norms, 1.0)))
    if cond > 1e8:
        warn.append(f"Jacobian condition number {cond:.1e}: parameters weakly identified or badly scaled")
    # v2.12.15: residuals that are rounding alone carry no information on the precision of the estimates
    # with y scaled to 1 first: with y near 1e160 the sums of squares overflow and inf <= inf read as "exact" (r1, F12)
    y_max = float(np.max(np.abs(y))) if len(y) else 0.0
    y_unit = y_max if np.isfinite(y_max) and y_max > 0 else 1.0
    if float(np.linalg.norm(e / y_unit)) <= NLS_EXACT_EPS * np.finfo(float).eps * float(np.linalg.norm(y / y_unit)):
        V = np.full((k, k), np.nan)
        warn.append("the fit is exact to rounding (sqrt(SSR / sum y^2) of 2 machine epsilons or less), so the "
                    "residuals say nothing about the precision of the estimates: standard errors, t, p and the "
                    "intervals are NaN. Do not report them; data without noise (a formula, a simulation without an "
                    "error term) have no sampling error to estimate")
    tab = _table(th, V, names, alpha, dist="t", df_resid=n - k)
    if tab.attrs["no_se"]:
        warn.append("; ".join(_no_se_text(tab.attrs["no_se"])))
    tab.attrs["se_type"] = "conventional (non-robust)" if cov_type == "classical" else "heteroskedasticity-robust (HC1)"
    return {"method": "NLS", "cov_type": cov_type, "params": pd.Series(th, index=names),
            "table": tab,
            "cov": pd.DataFrame(V, index=names, columns=names), "resid": e, "ssr": float(e @ e),
            "n": n, "k": k, "jacobian_cond": cond, "converged": bool(res.success), "warnings": warn}


def delta_method(g, theta, cov, names=None, alpha=ALPHA, df=None, show: bool = True) -> pd.DataFrame:
    """SE and CI of g(theta) by the delta method: Var(g) ~= J V J', J = dg/dtheta' at theta-hat.

    Returns a DataFrame (v2.12.8: columns exact), one row per function (names, else "g0", "g1", ...), columns
    ["estimate", "se", "z", "p", "ci_low", "ci_high"] with normal critical values, or ["estimate", "se", "t", "p",
    "ci_low", "ci_high"] from t(df) when df is given; attrs["cov"] is the joint covariance of the functions;
    attrs["warnings"] is a list of dicts with keys ["level", "message", "action"] (v2.12.15), printed when there is
    one and show is True.
    Example (d = the result): d.loc["g0", "ci_low"]; d.attrs["warnings"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    v2.12.18: a NaN row and column of cov (a parameter without a standard error) makes NaN only the functions whose
    derivative with respect to that parameter is not zero; a function of the other parameters keeps its standard error.
    The derivative is a central difference: a function that is flat in that parameter at the estimate, is symmetric
    around it (a kink or an extremum there), or moves by less than rounding, counts as not using it. NaN entries only:
    an infinite variance still makes NaN the functions that do not use that parameter (0 x inf), and gives an infinite
    standard error with no warning to those that do.

    v2.12.15, two findings (both "warning"). A variance J V J' that is zero or negative (a covariance that is not
    positive semi-definite, a g that does not depend on theta) has no standard error: se, the statistic, p and the
    interval are NaN (before: an infinite statistic and p = 0). A positive variance that is 1e-9 or less of the terms
    that cancel to give it (sum |J||V||J'|) keeps its numbers and is flagged: it is what rounding leaves when the true
    variance is 0 and it is right only if the covariance is known to that many digits. Measured along the null vector
    of a singular covariance: 98% of such cases fall below the cut with 2 to 5 parameters and standard deviations
    spanning 1e-3 to 1e3; fewer with more parameters (90% with 20, 71% with 30), so no flag is not a proof. For a - b
    with equal variances the share is (1 - rho)/(1 + rho): the flag starts at a correlation of 1 - 2e-9 (measured:
    none flagged at 1 - 1e-8).

    theta, cov: estimates and their covariance (Series/DataFrame from any fit, or arrays).
    g returns a scalar or a vector (several functions at once, with their joint covariance in
    .attrs["cov"]). Typical uses: elasticity at a point, long-run multiplier b/(1-phi), ratio of
    coefficients (willingness to pay), turning point -b1/(2 b2), exp(b) - 1. For ratios whose
    denominator is imprecise (|denominator/se| < ~3) the normal approximation is poor: bootstrap.
    df (v2.12.8): None gives normal critical values and p-values; otherwise a real number of at least 1 (not a
    bool). With a cluster-robust covariance from G
    clusters and few of them, pass df = G - 1 (t(G - 1), as the fits of the skill do); with a classical OLS
    covariance, df = the residual degrees of freedom reproduces the fit's own t intervals."""
    # review r1, S3-1: True was read as t(1), df < 1 gave intervals of +-6e151, and a string, list or array met numpy errors
    if df is not None:
        # review r2, S3-5: any real scalar float() converts (a 0-d array, a Fraction, np.longdouble) is taken as a float
        df_in = df
        try:
            ok_df = (not isinstance(df, (bool, np.bool_, str, bytes)) and np.ndim(df) == 0 and not np.iscomplexobj(df))
            df = float(df) if ok_df else None
        except (TypeError, ValueError):
            df = None
        if df is None or not (np.isfinite(df) and df >= 1):
            raise ValueError("df must be None or a real number of degrees of freedom of at least 1 (G - 1 with G "
                             f"clusters); got {df_in!r}")
    th = np.asarray(theta, float)
    V = np.asarray(cov, float)
    est = np.atleast_1d(np.asarray(g(th), float))
    # steps by stability, with each parameter's standard error as one of the scales tried (v2.11.3): the fixed step
    # eps^(1/3) max(|theta|, 1) gave an SE of 1/theta 10% too large at theta = 2e-5 and 54 times too large at 6e-6
    se = np.sqrt(np.clip(np.diag(np.atleast_2d(V)), 0, None))
    J = _jacobian(g, th, _stable_steps(lambda t: np.atleast_1d(np.asarray(g(t), float)).reshape(1, -1), th, se))
    # v2.12.18 (review r1): a parameter without a variance (NaN in its row and column of cov, as mle by cluster gives a
    # parameter of single clusters) reaches a function only if the function depends on it. 0 x NaN is NaN, so the
    # product was NaN for every function, also one of the other parameters alone.
    V2 = np.atleast_2d(V)
    miss = np.isnan(V2)
    if V.ndim == 2 and miss.any():
        # row by row (review r2): a function that is not finite near theta is NaN and leaves the others alone
        fin = np.all(np.isfinite(J), axis=1)
        Jf = np.where(fin[:, None], J, 0.0)
        used = (Jf != 0).astype(float)
        Vg = Jf @ np.where(miss, 0.0, V2) @ Jf.T
        Vg[(used @ miss.astype(float) @ used.T) > 0] = np.nan
        Vg[~fin, :] = np.nan
        Vg[:, ~fin] = np.nan
    else:
        Vg = J @ V @ J.T
    idx = list(names) if names is not None else [f"g{j}" for j in range(len(est))]
    out = _table(est, Vg, idx, alpha) if df is None else _table(est, Vg, idx, alpha, dist="t", df_resid=df)
    out.attrs["cov"] = Vg
    from reporting import _finding, _print_findings
    warns = []
    if out.attrs["no_se"]:
        warns.append(_finding("warning", *_no_se_text(out.attrs["no_se"])))
    # review r1 (F13): a covariance with missing entries (nls after an exact fit, mle without a usable Hessian) gave a
    # NaN row here without a word, the reason having been given one call earlier
    lost = [n for n, v in zip(idx, np.diag(np.atleast_2d(Vg))) if np.isnan(v)]
    if lost:
        warns.append(_finding(
            "warning", f"the variance of {', '.join(str(n) for n in lost)} is NaN (the covariance passed has missing "
            "entries, or g is not finite near theta): there is no standard error, and the statistic, p and the "
            "interval are NaN",
            "read the warnings of the fit the covariance came from (an exact fit, a Hessian that is not negative "
            "definite, a parameter of single clusters after cov_type='cluster'): a parameter the function uses has no "
            "standard error to carry over, or g is not finite near theta. Report the estimate without a p-value or an "
            "interval"))
    # v2.12.15: a variance that survives a cancellation of terms 1e9 times larger (measured, see DELTA_CANCEL)
    Va = np.abs(np.where(miss, 0.0, V2))                 # the missing entries a function does not use count as 0
    with np.errstate(invalid="ignore", over="ignore"):
        terms = np.einsum("ja,ab,jb->j", np.abs(J), Va, np.abs(J))
        vg = np.diag(Vg)
        thin = [n for n, v, s in zip(idx, vg, terms) if np.isfinite(s) and 0 < v <= DELTA_CANCEL * s]
    if thin:
        warns.append(_finding(
            "warning", f"the variance of {', '.join(str(n) for n in thin)} is 1e-9 or less of the terms that cancel to "
            "give it (sum |J||V||J'|): it may be what rounding leaves of a variance that is 0, and then the standard "
            "error, p and the interval mean nothing",
            "with a covariance straight from a fit, centre or rescale the regressors and fit again (a prediction at "
            "the mean of a regressor far from 0 cancels this way): a standard error that stays the same can be "
            "reported. With a covariance typed from a printed table (fewer than 9 digits), say that it does not have "
            "the precision to tell; if nothing moves it away from the cut, the function has no measurable sampling "
            "error here"))
    out.attrs["warnings"] = warns
    if show and warns:
        _print_findings(warns)
    return _quiet.tell(out, show, "estimation.delta_method")


# =============================================================================
# Bootstrap
# =============================================================================
def bootstrap(stat_fn, df: pd.DataFrame, B: int = 999, cluster: str | None = None, seed: int = 0,
              alpha: float = ALPHA) -> dict:
    """Pairs bootstrap (resample rows) or cluster bootstrap (resample whole clusters).

    Returns a dict (v2.7.3: keys exact):
      "method"         str, "pairs bootstrap" or "cluster bootstrap"
      "table"          DataFrame, one row per statistic (the Series' labels, else "stat0", "stat1", …), columns
                       ["estimate", "se", "ci_low", "ci_high", "ci_low_normal", "ci_high_normal", "bias"]; ci_low/high
                       are percentile limits
      "draws"          array (B_effective × number of statistics), the replications that gave finite values
      "B_effective"    int, replications kept (failed or non-finite ones are dropped)
      "n"              int, rows of df
      "warnings"       list of str (many failed replications; fewer than 30 clusters)
    Example (r = the result): r["table"]["se"].iloc[0]; r["table"]["ci_low"]

    stat_fn(df) -> float, array or Series (e.g. lambda d: smf.ols(...).fit().params["x"]).
    Returns the estimate on the original data, the bootstrap SE, percentile and normal CIs.
    Resample at the level of independence: rows for i.i.d. data, clusters otherwise. Not valid
    for time series (use a block bootstrap) or for statistics at the boundary (max, min, a
    parameter on the edge of its space). With few clusters prefer wild_cluster_bootstrap."""
    rng = np.random.default_rng(seed)
    est = stat_fn(df)
    names = list(est.index) if isinstance(est, pd.Series) else None
    est = np.atleast_1d(np.asarray(est, float))
    if cluster is not None:
        groups = {g: ix for g, ix in df.groupby(cluster, sort=False).indices.items()}
        keys = list(groups)
    draws, failed = [], 0
    for _ in range(B):
        if cluster is None:
            sample = df.iloc[rng.integers(0, len(df), len(df))]
        else:
            pick = rng.integers(0, len(keys), len(keys))
            sample = df.iloc[np.concatenate([groups[keys[i]] for i in pick])]
        try:
            v = np.atleast_1d(np.asarray(stat_fn(sample), float))
            if np.all(np.isfinite(v)):
                draws.append(v)
            else:
                failed += 1
        except Exception:
            failed += 1
    D = np.vstack(draws)
    se = D.std(axis=0, ddof=1)
    z = stats.norm.ppf(1 - alpha / 2)
    tab = pd.DataFrame({"estimate": est, "se": se,
                        "ci_low": np.quantile(D, alpha / 2, axis=0), "ci_high": np.quantile(D, 1 - alpha / 2, axis=0),
                        "ci_low_normal": est - z * se, "ci_high_normal": est + z * se,
                        "bias": D.mean(0) - est},
                       index=names or [f"stat{j}" for j in range(len(est))])
    warn = []
    if failed > 0.05 * B:
        warn.append(f"{failed} of {B} bootstrap replications failed: the statistic is unstable")
    if cluster is not None and len(keys) < 30:
        warn.append(f"only {len(keys)} clusters: the cluster bootstrap is unreliable, use wild_cluster_bootstrap")
    # v2.7.3 (review r1-A A13): "if cluster" called cluster=0 a pairs bootstrap
    return {"method": "cluster bootstrap" if cluster is not None else "pairs bootstrap", "table": tab, "draws": D,
            "B_effective": len(draws), "n": len(df), "warnings": warn}


_WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def wild_cluster_bootstrap(df: pd.DataFrame, formula: str, coef: str, cluster: str, null: float = 0.0,
                           B: int = 9999, weights: str = "auto", seed: int = 0, alpha: float = ALPHA,
                           ci: bool = True, ci_points: int = 81) -> dict:
    """Restricted wild cluster bootstrap-t (WCR) for one OLS coefficient.

    Returns a dict (v2.7.3: keys exact):
      "estimand"       str, the coefficient's name (coef)
      "method"         str, "wild cluster bootstrap-t (restricted, <weights>)", the weights used ("rademacher" or
                       "webb", never "auto")
      "estimate", "se"  float, OLS coefficient and its CR1 standard error
      "t"              float, (estimate − null) / se
      "p"              float, WCR bootstrap p-value of H0: coefficient = null
      "ci_low", "ci_high"  float, the CI by test inversion; NaN with ci=False (or when no point of the grid is
                       accepted)
      "p_cr1_t_G-1"    float, the analytic CR1 p with t(G − 1), for comparison (note the hyphen in the name)
      "null"           float, as passed
      "n", "n_clusters", "B"  int
      "warnings"       list of str (Rademacher weights with few clusters); a CI at the grid edge is a Python
                       warning instead
    Example (r = the result): r["p"]; r["ci_low"], r["ci_high"]; r["p_cr1_t_G-1"]

    With few clusters (G below ~30-40, or very unequal cluster sizes) the usual clustered SEs
    over-reject; WCR keeps the test size close to nominal even with G ~ 6-10 (Cameron, Gelbach &
    Miller 2008; MacKinnon & Webb 2017; Roodman, MacKinnon, Nielsen & Webb 2019).
    1. fit OLS, t = (b - null) / se_CR1;
    2. re-fit imposing the null, keep restricted fitted values and residuals;
    3. for each draw, flip each cluster's residuals by v_g (Rademacher +-1, or Webb's six-point
       weights when G < 12, since Rademacher allows only 2^G distinct draws) and recompute t*;
    4. p = share of |t*| >= |t|.
    The confidence interval inverts the test over a grid of nulls with the same draws.
    Report the number of clusters, not only N. A missing cluster label raises ValueError (v2.7.4).
    Caveat: what matters for a binary treatment that varies at the cluster level is the number of
    TREATED clusters. With very few treated clusters (roughly 1-5) every cluster-based method,
    WCR included, can over- or under-reject (MacKinnon & Webb 2017, 2018): add randomization
    inference (causal.randomization_inference) or Conley-Taber / Ferman-Pinto."""
    import statsmodels.formula.api as smf
    base = smf.ols(formula, df).fit()
    names = list(base.model.exog_names)
    if coef not in names:
        raise KeyError(f"{coef!r} not in {names}")
    X = base.model.exog
    y = base.model.endog
    rows = base.model.data.row_labels
    g_lab = pd.Series(df.loc[rows, cluster])
    if g_lab.isna().any():
        # v2.7.4: cat.codes gave -1 to a missing label and those rows were merged into the last cluster, silently
        raise ValueError(f"cluster {cluster!r} has {int(g_lab.isna().sum())} missing label(s) among the rows used: "
                         "drop those rows or fill the cluster id (a missing label is not a cluster of its own)")
    g_codes = pd.factorize(g_lab, sort=True)[0]   # review r1 S3: unused categories of a categorical are not clusters
    G = int(g_codes.max() + 1)
    n, K = X.shape
    k = names.index(coef)
    A = np.linalg.solve(X.T @ X, X.T)          # K x n
    a_k = A[k]
    c = G / (G - 1) * (n - 1) / (n - K)
    rng = np.random.default_rng(seed)
    if weights == "auto":
        weights = "webb" if G < 12 else "rademacher"
    if weights == "rademacher":
        V = rng.choice([-1.0, 1.0], size=(G, B))
    elif weights == "webb":
        V = rng.choice(_WEBB, size=(G, B))
    else:
        raise ValueError("weights must be 'rademacher', 'webb' or 'auto'")
    Vn = V[g_codes]                              # n x B

    def se_k(E):
        S = np.zeros((G, E.shape[1]) if E.ndim == 2 else G)
        np.add.at(S, g_codes, (a_k[:, None] * E) if E.ndim == 2 else a_k * E)
        return np.sqrt(c * (S ** 2).sum(0))

    b = A @ y
    se0 = float(se_k(y - X @ b))
    Xr = np.delete(X, k, axis=1)
    Ar = np.linalg.pinv(Xr) if Xr.shape[1] else None    # (K-1) x n, restricted OLS operator

    def pval(h0):
        t_obs = (b[k] - h0) / se0
        ys = y - h0 * X[:, k]
        fit_r = Xr @ (Ar @ ys) if Ar is not None else np.zeros(n)
        u_r = ys - fit_r
        Yb = (fit_r + h0 * X[:, k])[:, None] + u_r[:, None] * Vn
        Bb = A @ Yb
        tb = (Bb[k] - h0) / se_k(Yb - X @ Bb)
        return float(np.mean(np.abs(tb) >= abs(t_obs))), t_obs

    p, t_obs = pval(null)
    lo = hi = np.nan
    if ci:
        grid = b[k] + se0 * np.linspace(-6, 6, ci_points)
        keep = np.array([pval(h)[0] > alpha for h in grid])
        if keep.any():
            lo, hi = grid[keep].min(), grid[keep].max()
            if keep[0] or keep[-1]:
                warnings.warn("CI reaches the edge of the search grid: widen it (ci_points or the ±6 SE range)")
    p_cr1 = 2 * stats.t.sf(abs(t_obs), G - 1)
    warn = []
    if weights == "rademacher" and 2 ** G < 2 * B:
        warn.append(f"Rademacher weights with G={G} give only {2 ** G} distinct draws: use weights='webb'")
    return {"estimand": coef, "method": f"wild cluster bootstrap-t (restricted, {weights})",
            "estimate": float(b[k]), "se": se0, "t": float(t_obs), "p": p, "ci_low": lo, "ci_high": hi,
            "p_cr1_t_G-1": float(p_cr1), "null": null, "n": n, "n_clusters": G, "B": B, "warnings": warn}


# =============================================================================
# Generalized method of moments (v2.8.0)
# =============================================================================
_GMM_STEPS = ("one-step", "two-step", "iterated")
_GMM_KERNELS = ("bartlett", "truncated", "parzen")


def _hac_weight(kernel, j, lags):
    """Weight of autocovariance j with `lags` lags. Bartlett: 1 - j/(lags + 1). Parzen (v2.12.0), with
    x = j/(lags + 1): 1 - 6x^2 + 6x^3 for x <= 1/2 and 2(1 - x)^3 above (Gallant 1987; the kernel of Gallant and
    Tauchen 1996, whose truncation l = [n^(1/5)] is lags = l - 1 here, since their lag l has weight 0). Both are
    positive semidefinite. Truncated: 1."""
    x = j / (lags + 1.0)
    if kernel == "bartlett":
        return 1.0 - x
    if kernel == "parzen":
        return 1.0 - 6 * x ** 2 + 6 * x ** 3 if x <= 0.5 else 2 * (1 - x) ** 3
    return 1.0


def _gmm_S(G, lags, kernel, center):
    """Long-run covariance of the moment contributions G (n x m): Gamma_0 + sum_j w_j (Gamma_j + Gamma_j')."""
    n = G.shape[0]
    U = G - G.mean(0) if center else G
    S = U.T @ U / n
    for j in range(1, (lags or 0) + 1):
        w = _hac_weight(kernel, j, lags)
        Gam = U[j:].T @ U[:-j] / n
        S = S + w * (Gam + Gam.T)
    return (S + S.T) / 2


def _gmm_pilot_steps(th, th0):
    """Pilot central-difference steps: eps^(1/3) max(|theta|, |theta0|), 1 in place of the scale when both are 0."""
    sc = np.maximum(np.abs(np.asarray(th, float)), np.abs(np.asarray(th0, float)))
    return np.finfo(float).eps ** (1 / 3) * np.where(sc > 0, sc, 1.0)


def _stable_steps(G, th, th0):
    """Central-difference steps chosen per parameter by stability (v2.8.0 review r3, S2-2, for gmm; from v2.11.3
    also for mle, nls, delta_method and trinity_test, with G the contributions each of them differentiates: the
    log-likelihood contributions as one column, or the scores when given; the fitted values; g as one row. th0 is
    a second scale for each parameter: the starting values, or the standard errors in delta_method).

    Candidate scales s: |theta_j|, |theta0_j|, 1 and the response scale tau_j = rms(g_i) / rms(dg_i/dtheta_j) (the
    change in theta_j that moves the contributions by their own size, with the derivative from the pilot step). For
    each, the per-observation derivatives with h = eps^(1/3) s and with h/2; the step kept is the one whose two
    estimates agree best (rounding grows and truncation shrinks as h falls, and their disagreement tracks the error).
    A single scale failed somewhere: relative to theta with theta0 far from the estimate (a rate of 2e-4 started at
    1: Jacobian off by 7.6e-3, the estimate by 1.4e-4); relative to the estimate when it is 0 by chance (a slope at
    1e-14: off by 100%); the response scale with offsets (the residual is a cancellation of large terms) and far from
    the estimate (terms that do not depend on theta inflate rms(g)). Measured against analytic Jacobians in eleven
    designs (development repository, claude/desenho-r3-v2.8.0.md): best or tied everywhere. A candidate whose two
    differences are exactly 0 (a step below the resolution of the moments) or not finite is skipped; among those
    that agree about as well as the best (10x, or to 1e-11), the largest step is kept (less rounding); with none
    left, the pilot eps^(1/3) max(|theta|, |theta0|) (1 when both are 0). G returns the n x m contributions."""
    th = np.asarray(th, float)
    th0 = np.asarray(th0, float)
    k = len(th)
    hp = _gmm_pilot_steps(th, th0)
    out = hp.copy()
    eps3 = np.finfo(float).eps ** (1 / 3)
    with np.errstate(all="ignore"):                                 # a trial step outside the domain gives NaN
        try:
            g0 = np.asarray(G(th), float)
        except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
            return hp
        rg = float(np.sqrt(np.mean(g0 ** 2)))
        for j in range(k):
            def diff(h, j=j):
                e = np.zeros(k)
                e[j] = h
                try:
                    gp, gm = np.asarray(G(th + e), float), np.asarray(G(th - e), float)
                except (ValueError, FloatingPointError, OverflowError, ZeroDivisionError):
                    return None, None
                return (gp - gm) / (2 * h), (gp.mean(0) - gm.mean(0)) / (2 * h)
            cands = [abs(th[j]), abs(th0[j]), 1.0]
            dobs, _ = diff(hp[j])
            if dobs is not None:
                rd = float(np.sqrt(np.mean(dobs ** 2)))
                if np.isfinite(rd) and rd > 0 and np.isfinite(rg) and rg > 0:
                    cands.append(rg / rd)
            qs = []
            for sc in sorted(set(c for c in cands if np.isfinite(c) and c > 0)):
                h = eps3 * sc
                # agreement of the per-observation derivatives, which the rank test uses: on the mean the rounding
                # noise of a residual that cancels large terms (an offset of 1e4) averages out, and the mean picked a
                # step 3000x too small for the rank test (review r4 cycle)
                d1, _ = diff(h)
                d2, _ = diff(h / 2)
                if d1 is None or d2 is None or not (np.all(np.isfinite(d1)) and np.all(np.isfinite(d2))):
                    continue
                den = max(float(np.max(np.abs(d1))), float(np.max(np.abs(d2))))
                if den == 0:
                    continue
                qs.append((float(np.max(np.abs(d1 - d2))) / den, h))
            if qs:
                # among the steps that agree about as well as the best one (within 10x, or to 1e-11), the largest:
                # truncation there is already negligible and a larger step rounds less (moments linear in theta,
                # where every step is exact up to rounding and the smallest disagreement is chance)
                qmin = min(q for q, _ in qs)
                out[j] = max(h for q, h in qs if q <= max(10 * qmin, 1e-11))
    return out


_gmm_steps = _stable_steps      # the name gmm uses; one function, so gmm's numbers did not change in v2.11.3


def _gmm_rank_test(G_of, th, lags, h=None):
    """Cragg-Donald (1997) minimum-Wald test of H0: rank(D) <= k - 1, D = E[dg_i/dtheta'] (m x k).

    For each direction c (|c| = 1), the Wald statistic of E[dg_i/dtheta' c] = 0 uses the long-run covariance of
    the per-observation derivatives along c; the statistic is its minimum over c, chi2(m - k + 1) under H0. It does
    not depend on the units of theta or on invertible recombinations of the moments. It is a test of the RANK, not
    a measure of strength: under any fixed alternative it grows with n (its variance is centred, not taken under
    H0), so it is not a first-stage F and has no rule-of-thumb cut (v2.8.0 review r1).

    The covariance of vec(dg_i/dtheta') is computed once (Omega, mk x mk) and the variance along c is the quadratic
    form (c x I)' Omega (c x I). With lags it always uses the Bartlett kernel, which is positive semidefinite (a
    truncated kernel made the variance indefinite and the statistic negative; review r1). A direction in which the
    derivatives do not vary (variance ~0) but whose mean is not 0 is identified exactly: the statistic is inf.
    Moments that do not depend on some parameters (a block structure, a parameter outside the moments) are handled
    exactly within the search budget: the minimum is taken also inside each moment's null space, where that moment
    is dropped (search in _gmm_rank_search; v2.8.0 reviews r3 and r4). A parameter outside all moments gives 0.
    Precision: with a regressor stored with an offset up to 1e4, with or without HAC lags, the statistic matches the
    well-scaled one to 1e-6 and does not depend on the random starts of the search; with 3e4 and a small statistic
    (~1) the finite differences leave ~1e-5 (with exact derivatives 1e-7), and 1e5 matches to 1e-5. A regressor in
    units of 1e9 (a scale within one moment, along a parameter) gives the same statistic as in units of 1; a
    disparity not along a parameter (two collinear regressors in large units) is not covered. Centre a regressor with a
    large offset.
    Returns (stat, df, ac1, capped); (nan, df, nan, False) when the moments are not finite next to the estimate;
    capped is True when the candidate subspaces passed their cap (the statistic is then an upper bound). ac1 is the
    largest absolute first-order autocorrelation among the columns of vec(dg_i/dtheta') that vary: the persistence
    that makes the test over-reject (v2.8.0 review r2, S2-4; sizes measured in references/estimation-theory.md
    section 7)."""
    th = np.asarray(th, float)
    h = _steps(th) if h is None else np.asarray(h, float)
    k = len(th)
    cols = []
    try:
        for j in range(k):
            e = np.zeros(k)
            e[j] = h[j]
            cols.append((G_of(th + e) - G_of(th - e)) / (2 * h[j]))
    except ValueError:
        return float("nan"), None, float("nan"), False
    Di = np.stack(cols, axis=2)                                    # n x m x k
    n, m, _ = Di.shape
    if not np.all(np.isfinite(Di)):
        return float("nan"), m - k + 1, float("nan"), False
    Dbar = Di.mean(0)
    flat = Di.reshape(n, m * k)                                    # column j*k + a: moment j, parameter a
    Uc = flat - Dbar.reshape(1, m * k)
    ss = np.sum(Uc ** 2, 0)
    rms = np.sqrt(np.mean(flat ** 2, 0))
    var_ok = ss > (1e-12 * rms) ** 2 * n
    ac1 = float(np.max(np.abs(np.sum(Uc[1:, var_ok] * Uc[:-1, var_ok], 0) / ss[var_ok]))) if var_ok.any() and n > 2 \
        else 0.0
    Om = _gmm_S(flat, lags, "bartlett", True).reshape(m, k, m, k)
    M2 = (flat.T @ flat / n).reshape(m, k, m, k)                   # uncentred second moments: the scale of D_i
    best, capped = _gmm_rank_search(Di, Dbar, Om, M2)
    return best, m - k + 1, ac1, capped


# Singular-value ratio under which a moment's derivative matrix (n x k, each column divided by its own root mean square,
# so the ratio does not depend on the units of the parameters within the moment) is taken not to move in a direction.
# Measured on both sides (development repository, claude/desenho-r3-v2.8.0.md, P0, and desenho-r4): finite-difference
# noise in a structural null direction <= 1.3e-10; genuine directions >= 6.7e-6 with a regressor offset of 1e6, where
# the fit itself already breaks. The columns are equilibrated per moment because a global scale (v2.8.0 review r4,
# S1-a) took a regressor in units of 1e9 for a null direction and gave "not identified" (5.97 instead of 153.9).
_RANK_NULL_TOL = 1e-8
_RANK_MAX_SUBSPACES = 200
_RANK_BUDGET_EVALS = 150_000     # evaluations of the Wald for the null-space candidates (machine-independent)
_RANK_HYPER_EVALS = 3_000        # and for the hyperplanes, which never set "capped"


def _gmm_rank_search(Di, Dbar, Om, M2):
    """Minimum over directions c of the Wald statistic of E[dg_i/dtheta' c] = 0 (see _gmm_rank_test); (min, capped).

    The minimum is discontinuous where a moment stops depending on c: next to such a direction the moment's share is
    n mean^2 / variance of its derivative along c, whatever the distance, and in it the moment does not move and has
    no share. So the infimum lies on a set of measure zero (the moment's structural null space) that a search over all
    directions does not find (v2.8.0 review r3: a block of moments in theta1 alone hid the weak identification of
    theta2, 140.6 instead of 5.64; k = 3 gave 176 instead of 0.54; a parameter outside the moments crashed). The
    search therefore runs on candidates: the whole space and every non-trivial intersection of the moments' null
    spaces (each judged with that moment's columns equilibrated: review r4, S1-a), where the moments that vanish are
    dropped explicitly (none left: the statistic is 0). Inside each candidate the directions are searched in
    coordinates preconditioned by A = sum_j M2_jj / tr M2_jj restricted to it: a regressor stored with a large offset
    made a valley of width ~1/offset, and the result depended on the random starts (review r3, S2-1). The candidates
    beyond the whole space are searched from the largest down within a budget of _RANK_BUDGET_EVALS evaluations of
    the Wald and _RANK_MAX_SUBSPACES subspaces (fixed-effects designs with group dummies have many; review r4, S2-b;
    a count, not seconds, so the result does not depend on the machine: review r5); past either, capped is True and
    the statistic is an upper bound. The hyperplanes come last, with their own budget, and never set capped."""
    n, m, k = Di.shape
    M2j = [M2[j, :, j, :] for j in range(m)]
    tr = np.array([np.trace(B) for B in M2j])
    dead = ~(tr > 0)                                                 # a moment that does not depend on theta at all
    A = sum(M2j[j] / tr[j] for j in range(m) if not dead[j]) if (~dead).any() else np.eye(k)
    A = (A + A.T) / 2
    tol = _RANK_NULL_TOL
    Dj = [Di[:, j, :] for j in range(m)]                             # n x k, original coordinates

    def eq_null(j, S):
        # orthonormal basis (in the coordinates of S) of the directions of span(S) along which moment j does not move,
        # judged with the columns of Dj S equilibrated (each divided by its root mean square; a zero column is null)
        B = Dj[j] @ S
        sc = np.sqrt(np.mean(B ** 2, axis=0))
        live_c = sc > 0
        d = S.shape[1]
        if not live_c.any():
            return np.eye(d)
        Be = B[:, live_c] / sc[live_c]
        # full_matrices only when there are fewer rows than columns (then the missing rows of vt are null directions);
        # otherwise U would be n x n
        _, sv, vt = np.linalg.svd(Be, full_matrices=Be.shape[0] < Be.shape[1])
        sv = np.concatenate([sv, np.zeros(Be.shape[1] - len(sv))])
        null_e = vt.T[:, sv <= tol * sv[0]]                          # in equilibrated coordinates of the live columns
        basis = []
        for v in null_e.T:
            a_ = np.zeros(d)
            a_[live_c] = v / sc[live_c]
            basis.append(a_)
        for i in np.flatnonzero(~live_c):
            e_ = np.zeros(d)
            e_[i] = 1.0
            basis.append(e_)
        if not basis:
            return np.zeros((d, 0))
        return np.linalg.qr(np.column_stack(basis))[0]

    # the scale of each moment for the "does it move along c" test: the largest singular value of its equilibrated
    # matrix and the column scales, so the test is the same relative singular value as in eq_null
    colsc = [np.sqrt(np.diag(M2j[j])) for j in range(m)]
    topeq = np.zeros(m)
    for j in range(m):
        if not dead[j]:
            lc = colsc[j] > 0
            topeq[j] = np.linalg.norm(Dj[j][:, lc] / colsc[j][lc], 2) / np.sqrt(n)

    def moves(j, c):
        if dead[j]:
            return False
        lc = colsc[j] > 0
        ce = np.linalg.norm(colsc[j][lc] * c[lc])
        return np.linalg.norm(Dj[j] @ c) / np.sqrt(n) > tol * topeq[j] * ce if ce > 0 else False

    def dropped_on(S):
        return frozenset(j for j in range(m) if dead[j] or eq_null(j, S).shape[1] == S.shape[1])

    eye = np.eye(k)
    cands = [(eye, dropped_on(eye))]
    projs = [eye]
    queue, capped = [0], False
    while queue and not capped:
        S, drop = cands[queue.pop(0)]
        for j in range(m):
            if j in drop:
                continue
            a = eq_null(j, S)
            if a.shape[1] == 0 or a.shape[1] == S.shape[1]:
                continue
            Sn = np.linalg.qr(S @ a)[0]
            P = Sn @ Sn.T
            if any(np.max(np.abs(p - P)) < 1e-8 for p in projs):
                continue
            if len(cands) >= _RANK_MAX_SUBSPACES:
                capped = True
                break
            projs.append(P)
            cands.append((Sn, dropped_on(Sn)))
            queue.append(len(cands) - 1)

    n_eval = [0]

    def wald(c, drop):
        n_eval[0] += 1
        # Each moment is standardized by its own scale along c (root of the uncentred second moment of its derivative)
        # before any cut, so the cuts are scale-free per moment (review r2, S1-1); the Wald is invariant to that
        # diagonal rescaling.
        c = np.asarray(c, float)
        nc = np.linalg.norm(c)
        if not np.isfinite(nc) or nc == 0:
            return np.inf
        c = c / nc
        live = np.array([j not in drop and moves(j, c) for j in range(m)])
        if not live.any():
            return 0.0                                              # no moment moves along c: D c = 0
        V = np.einsum("iajb,a,b->ij", Om, c, c)[np.ix_(live, live)]
        dm = (Dbar @ c)[live]
        s = np.sqrt(np.maximum(np.einsum("iaib,a,b->i", M2, c, c)[live], 0.0))
        if not np.all(s > 0):
            return np.inf                                           # cannot happen: live moments move along c
        Vs = V / np.outer(s, s)
        ds = dm / s
        if np.any((np.diag(Vs) <= 1e-12) & (np.abs(ds) > 1e-6)):
            return np.inf                                           # a moment moves deterministically along c
        ev_, vec_ = np.linalg.eigh((Vs + Vs.T) / 2)
        proj = vec_.T @ ds
        keep = ev_ > 1e-12 * max(float(np.abs(ev_).max()), 1.0)
        if np.any(np.abs(proj[~keep]) > 1e-6):
            return np.inf                                           # a recombination of moments does
        return float(n * np.sum(proj[keep] ** 2 / ev_[keep]))

    def precond(S):
        # basis of span(S) in which the average second moment of the derivatives is the identity
        As = S.T @ A @ S
        ev, Q = np.linalg.eigh((As + As.T) / 2)
        return S @ (Q / np.sqrt(np.maximum(ev, max(float(ev.max()), np.finfo(float).tiny) * 1e-14)))

    # valleys: where a moment's mean derivative cancels (Dbar_j c = 0) its share drops from n mean^2 / var to ~0 over a
    # width ~ (its smallest relative dependence); a moment that depends on theta2 through 1e-9 theta2 w makes a valley
    # 1e-9 wide that no grid finds (review r4, S3-2: the statistic was overstated and hid a weak theta2). Each such
    # hyperplane is searched too, the moment kept (it may still vary there), and k = 2 polishes around its direction.
    hyper = []
    if k >= 2:
        for j in range(m):
            row = Dbar[j]
            if dead[j] or not np.any(row):
                continue
            H = np.linalg.svd(row[None, :], full_matrices=True)[2][1:].T          # k x (k - 1), orthonormal
            P = H @ H.T
            if any(np.max(np.abs(p - P)) < 1e-12 for p in projs):
                continue
            projs.append(P)
            hyper.append(H)

    rng = np.random.default_rng(0)
    best = np.inf
    n_null = len(cands)
    cands = cands + [(H, frozenset(j for j in range(m) if dead[j])) for H in hyper]
    # the whole space, then the null-space candidates from the largest down (their budget sets "capped": one left out
    # may hold the minimum), then the hyperplanes (a refinement: cheap, own budget, never "capped"; review r5, S1-2:
    # searched first and with multistart they made a plain IV design take 5x as long and say "capped" falsely)
    order = [0] + sorted(range(1, n_null), key=lambda i: -cands[i][0].shape[1]) + list(range(n_null, len(cands)))
    hyper_start = None
    # the Wald is inf along directions in which a moment moves deterministically: BFGS then differences inf and warns
    # (RuntimeWarning, noise in the user's console; review r2); the values it returns are still compared
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for idx in order:
            is_hyper = idx >= n_null
            if not is_hyper and idx > 0 and n_eval[0] > _RANK_BUDGET_EVALS:
                capped = True
                continue
            if is_hyper:
                if hyper_start is None:
                    hyper_start = n_eval[0]
                if n_eval[0] - hyper_start > _RANK_HYPER_EVALS:
                    break
            S, drop = cands[idx]
            Pm = precond(S)
            d = S.shape[1]
            f = (lambda a, Pm=Pm, drop=drop: wald(Pm @ np.atleast_1d(np.asarray(a, float)), drop))
            if d == 1:
                val = f([1.0])
                if k == 2 and is_hyper:
                    # polish around the direction: the valley may sit slightly off the plane (the moment's variance and
                    # its correlation with the others); bracket +-1e-3 rad, rescaled to (0, 1)
                    c0 = Pm[:, 0] / np.linalg.norm(Pm[:, 0])
                    a0 = float(np.arctan2(c0[1], c0[0]))
                    res = optimize.minimize_scalar(
                        lambda q, a0=a0, drop=drop: wald(np.array([np.cos(a0 - 1e-3 + 2e-3 * q),
                                                                   np.sin(a0 - 1e-3 + 2e-3 * q)]), drop),
                        bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-12})
                    val = min(val, float(res.fun))
            elif d == 2:
                g2 = (lambda t, f=f: f([np.cos(t), np.sin(t)]))
                grid = np.linspace(0.0, np.pi, 361)
                vals = [g2(t) for t in grid]
                i = int(np.argmin(vals))
                # the bracket rescaled to (0, 1): the bounded method's tolerance is relative to |x| (sqrt(eps) |x|),
                # 2e-8 rad next to pi/2, wider than the valley of a parameter in units of 1e8 (review r4, S1-a;
                # same lesson as v2.6.1)
                lo_, hi_ = grid[max(i - 1, 0)], grid[min(i + 1, 360)]
                res = optimize.minimize_scalar(lambda q, f=g2, lo_=lo_, hi_=hi_: f(lo_ + (hi_ - lo_) * q),
                                               bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-12})
                val = min(float(res.fun), float(vals[i]))
            else:
                # the statistic does not depend on |u|: unconstrained minimisation, from the axes and random starts
                # (hyperplanes: from the axes only)
                val = np.inf
                starts_ = [np.eye(d)[j] for j in range(d)]
                if not is_hyper:
                    starts_ += [rng.standard_normal(d) for _ in range(3 * d)]
                for a0 in starts_:
                    f0 = f(a0)
                    if not np.isfinite(f0):
                        continue
                    res = optimize.minimize(f, a0, method="BFGS",
                                            options={"gtol": 1e-10 * max(1.0, f0), "maxiter": 400})
                    val = min(val, float(res.fun), f0)
                    if is_hyper:
                        continue
                    res = optimize.minimize(f, res.x, method="Nelder-Mead",
                                            options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 200 * d})
                    val = min(val, float(res.fun))
            best = min(best, val)
    return best, capped


def _fd_column(fun, th, j, h, lo, hi):
    """d fun / d theta_j by finite differences with step h, inside [lo, hi]: central when theta +- h fit, else the
    one-sided second-order formula (-3 f0 + 4 f(h) - f(2h)) / 2h toward the free side; nan when neither fits."""
    e = np.zeros_like(th)
    e[j] = 1.0
    if th[j] - h >= lo[j] and th[j] + h <= hi[j]:
        return (fun(th + h * e) - fun(th - h * e)) / (2 * h)
    for sgn in (1.0, -1.0):
        if lo[j] <= th[j] + 2 * sgn * h <= hi[j]:
            f0, f1, f2 = fun(th), fun(th + sgn * h * e), fun(th + 2 * sgn * h * e)
            return sgn * (-3 * f0 + 4 * f1 - f2) / (2 * h)
    return np.full(np.shape(fun(th)), np.nan)


def _gmm_check_jacobian(gbar, Du, th0, lo, hi, tol=1e-3, ref_tol=1e-5, steps0=None, g_scale=1.0):
    """Compares a user Jacobian Du (taken at th0) with finite differences at th0, column by column, each moment (row)
    on the scale of its own contributions (g_scale), with gmm's steps (steps0) inside the bounds. It never refuses
    (v2.8.0, decision of 2026-11-26 after review r5); gmm runs it at theta0 and at the estimate (review r6, S1-1: a
    sign error in an exponent or a missing factor beta vanishes at the natural starts gamma = 0, beta = 1) and turns
    the result into warnings with _gmm_jacobian_findings:
      - "wrong": a disagreement above tol of the column's largest entry where the finite differences agree with
        themselves (steps h and h/4 to ref_tol); "shaky": the same disagreement with unstable finite differences;
      - "flat": finite differences that are 0 up to rounding (|d| h <= 4 eps on the moment's scale) where the
        Jacobian is not (a step function, a kink, a structural zero, a start outside the data);
      - "unchecked": moments not finite next to th0.
    Returns {"wrong", "shaky", "flat", "unchecked": [columns], "gap": largest gap among "wrong"}."""
    th0 = np.asarray(th0, float)
    steps0 = _gmm_pilot_steps(th0, th0) if steps0 is None else np.asarray(steps0, float)
    tiny = np.finfo(float).tiny
    res = 4 * np.finfo(float).eps
    bad, shaky, flat, unchecked = [], [], [], []
    gap_max = 0.0
    for j in range(len(th0)):
        h = steps0[j]
        d1 = _fd_column(gbar, th0, j, h, lo, hi)
        d2 = _fd_column(gbar, th0, j, h / 4, lo, hi)
        if not (np.all(np.isfinite(d1)) and np.all(np.isfinite(d2))):
            unchecked.append(j)
            continue
        gs = np.asarray(g_scale, float) * np.ones(len(d1))
        gs = np.where(np.isfinite(gs) & (gs > 0), gs, 1.0)
        d1, d2, du = d1 / gs, d2 / gs, Du[:, j] / gs
        dead = (np.abs(d1) * h <= res) & (np.abs(d2) * h / 4 <= res)
        if np.any(dead & (np.abs(du) * h > res)):
            flat.append(j)
        keep = ~dead
        if not keep.any():
            continue
        d1, d2, du = d1[keep], d2[keep], du[keep]
        scale = max(float(np.max(np.abs(d1))), float(np.max(np.abs(du))), res / h, tiny)
        gap = float(np.max(np.abs(du - d1))) / scale
        ref_err = float(np.max(np.abs(d1 - d2))) / scale
        if gap > tol:
            if ref_err <= ref_tol:
                bad.append(j)
                gap_max = max(gap_max, gap)
            else:
                shaky.append(j)
    return {"wrong": bad, "shaky": shaky, "flat": flat, "unchecked": unchecked, "gap": gap_max}


def _gmm_moment_ignores(gbar, th, j, lo, hi):
    """True when the mean moment is bit-for-bit the same with parameter j moved far on both sides of th (by 1, 10
    and 100 times 1 + |th_j|, inside the bounds; points where the moments are not finite or raise are skipped, and
    points clipped to the same bound count once) and at least one such point exists on each side (review r7, S3-2): the moments then appear not to depend on parameter j at all (review r6, S1-2: a
    made-up Jacobian column for a parameter outside the moments was used with a finite SE and no "do not report").
    A step function changes somewhere over that range unless the data all sit on one side of every probe."""
    th = np.asarray(th, float)
    with np.errstate(all="ignore"):
        try:
            g0 = np.asarray(gbar(th), float)
        except Exception:
            return False
    if not np.all(np.isfinite(g0)):
        return False
    span = 1.0 + abs(th[j])
    sides, tried = set(), set()
    for s_ in (-100.0, -10.0, -1.0, 1.0, 10.0, 100.0):
        t = th.copy()
        t[j] = min(max(th[j] + s_ * span, np.nextafter(lo[j], np.inf)), np.nextafter(hi[j], -np.inf))
        if t[j] == th[j] or t[j] in tried:
            continue
        tried.add(t[j])
        with np.errstate(all="ignore"):
            try:
                g1 = np.asarray(gbar(t), float)
            except Exception:
                continue
        if not np.all(np.isfinite(g1)):
            continue
        if not np.array_equal(g1, g0):
            return False
        sides.add(t[j] > th[j])
    return len(sides) == 2


def _gmm_jacobian_findings(chks, ignored):
    """Warnings from the checks of a user Jacobian at theta0 and at the estimate (chks: list of (where, result)) and
    the columns whose parameter the moments ignore (ignored). Returns (warnings, flat columns left)."""
    def union(key):
        return sorted({j for _, c in chks for j in c[key]})
    wrong = sorted(set(union("wrong")) | set(ignored))
    flat = [j for j in union("flat") if j not in wrong]
    shaky = [j for j in union("shaky") if j not in wrong and j not in flat]       # one warning per column (r7, S3-5)
    unchecked = [j for j in union("unchecked") if j not in wrong and j not in flat]
    out = []
    num = sorted({j for _, c in chks for j in c["wrong"]})
    if num:
        where = " and ".join(w for w, c in chks if c["wrong"])
        gap = max(c["gap"] for _, c in chks)
        out.append((f"jacobian disagrees with finite differences at {where} in column(s) {num} (largest gap "
                    f"{gap:.3g} of the column's largest entry), and the finite differences agree with themselves "
                    "there: the jacobian you passed is probably wrong (transposed, a wrong column, sign or factor), "
                    "and the estimates, SEs and tests computed with it are not reliable",
                    "do not report these results; check the jacobian (rows = moments, columns = parameters) at "
                    "theta0 and at the estimate, or run without it and compare"))
    if ignored:
        out.append((f"the moments do not change at all when the parameter(s) in column(s) {sorted(ignored)} move far "
                    "on both sides of the estimate, but your jacobian is not 0 there: the moments appear not to "
                    "depend on those parameters, so the jacobian is probably wrong and those parameters are not "
                    "identified",
                    "do not report these results; check that every parameter enters the moments, or run without the "
                    "jacobian and compare"))
    if shaky:
        out.append((f"jacobian disagrees with finite differences in column(s) {shaky}, but the finite differences "
                    "are unstable there (steps h and h/4 differ), so the check is not conclusive",
                    "the jacobian you passed was used; check it at theta0 and at the estimate, or run without it and "
                    "compare"))
    if flat:
        out.append((f"jacobian not checked in column(s) {flat}: the finite differences of the mean moment are 0 (up "
                    "to rounding) at theta0 or at the estimate where your jacobian is not; the moments may be step "
                    "functions (indicators, quantiles) or have a kink there",
                    "the jacobian you passed was used; do not report until it is checked (e.g. against a smoothed "
                    "version of the moments) and the criterion is plotted over a grid of those parameters"))
    if unchecked:
        out.append((f"jacobian not checked in column(s) {unchecked}: the moments are not finite next to theta0 or the "
                    "estimate (within the bounds)",
                    "the jacobian you passed was used; check it where the moments are defined, or run without it and "
                    "compare"))
    return out, flat


def _gmm_inv(S, strict=False):
    """Inverse of a covariance that should be positive definite; (inverse, smallest eigenvalue, ok).

    S is first put on the scale of its correlation matrix (each moment divided by its own standard deviation), so
    the check and the floor do not depend on the units of the moments: a moment that is a large offset times a
    constant plus a small variation made S look singular on its own scale and moved the estimate (v2.8.0 review r2;
    the inverse is the same when nothing is floored). The smallest eigenvalue returned is that of the correlation
    matrix. When it is not positive definite (a truncated kernel can give negative eigenvalues), the eigenvalues of
    the correlation matrix are floored at 1e-10 times the largest absolute one, so the weight stays positive
    definite."""
    d = np.sqrt(np.abs(np.diag(S)))
    if strict and not np.any(d > 0):
        # every moment has zero variance (step-function moments with a start outside the data, or an exact fit): the
        # weight S^-1 does not exist; the inverse overflowed and least squares stopped with scipy's "Residuals are not
        # finite in the initial point" (review r6, S3-4). Only when every moment is constant and only for the weight
        # updates: a calibration moment constant by construction next to others, or a one-step fit, keep the floor
        # and get a warning (review r7, S2-2)
        raise ValueError("every moment has zero variance across observations at the current estimate, so the "
                         "efficient weight S^-1 does not exist: with step-function moments (indicators, quantiles) "
                         "start inside the data (e.g. at a sample quantile); with an exact fit use steps='one-step'")
    d = np.where(d > 0, d, 1.0)
    C = S / np.outer(d, d)
    ev, vec = np.linalg.eigh((C + C.T) / 2)
    top = max(float(np.abs(ev).max()), np.finfo(float).tiny)
    ok = bool(ev.min() > 1e-12 * top)
    fl = ev if ok else np.maximum(ev, 1e-10 * top)
    inv = (vec / fl) @ vec.T / np.outer(d, d)
    return (inv + inv.T) / 2, float(ev.min()), ok


def gmm(moments, theta0, args=(), names=None, steps: str = "two-step", weight=None, hac_lags: int | None = None,
        kernel: str = "bartlett", center: bool = True, jacobian=None, bounds=None, maxiter: int = 100,
        tol: float = 1e-8, alpha: float = ALPHA, show: bool = True) -> dict:
    """Generalized method of moments from moment conditions E[g_i(theta)] = 0 that the user writes.

    Returns a dict (v2.8.0: keys exact):
      "estimand"   "theta"
      "method"     str, e.g. "GMM (two-step, Bartlett HAC with 4 lags)"
      "params"     Series of estimates, indexed by names
      "table"      DataFrame indexed by names, columns ["estimate", "se", "z", "p", "ci_low", "ci_high"]
      "cov"        DataFrame, covariance of the estimates (already divided by n)
      "j"          float, Hansen's J = n g' W g at the estimate (None with steps="one-step": not a test there)
      "j_df"       int, m - k (0 when exactly identified: J is 0 by construction, not a test)
      "j_p"        float, RIGHT-tail p-value, chi2.sf(J, m - k); this is the p-value
      "j_cdf"      float, chi2.cdf(J, m - k) = 1 - j_p: what some old tables print as "Prob" (not a p-value)
      "n", "m", "k"  observations, moments, parameters
      "weight"     ndarray m x m, final weighting matrix; "S" ndarray m x m, long-run covariance at the estimate
      "jacobian"   ndarray m x k, d mean(g) / d theta' at the estimate
      "objective"  float, mean(g)' W mean(g) at the estimate
      "converged"  bool; "iterations" int (weight updates)
      "rank_stat", "rank_df", "rank_p"  Cragg-Donald (1997) minimum-Wald test of rank(D) < k, chi2(m - k + 1);
                   a test of the rank only: rejecting it does not show strong identification (it grows with n
                   under any alternative; not a first-stage F). NaN when the moments are undefined next to the estimate
      "used"       dict, keys ["steps", "first_weight", "hac_lags", "kernel", "center", "bounds", "n", "m", "k",
                   "iterations", "converged", "rank_test_cov", "rank_test_ac1", "skill_version"]
      "warnings"   list of dicts with keys ["level", "message", "action"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    moments(theta, *args) returns the n x m matrix of moment contributions g_i(theta), one row per
    observation (not their mean), e.g. for an Euler equation with instruments z_t:
    (beta * c_growth**(-gamma) * R - 1)[:, None] * Z. jacobian(theta, *args), optional, returns the
    m x k Jacobian of the MEAN moment (rows = moments, columns = parameters). It is checked at theta0 and at the
    estimate, column by column, against finite differences inside the bounds; it never refuses: a column that
    disagrees is a "probably wrong" warning (do not report), or "not conclusive"; zero finite differences are "not
    checked" (a kink, a step function; the rank test is then not computed), or "probably wrong" when the moments do
    not change at all with that parameter moved far on both sides (it enters no moment). Without it, central
    differences whose step is chosen per parameter by stability (among scales |theta|, |theta0|, 1 and that of the
    response, the one where steps h and h/2 agree best): it depends neither on the units of theta nor on how far
    theta0 is from the estimate. A trial step of the search where the moments are NaN is skipped (the trust region
    shrinks); theta0 and the estimate must be finite.
    steps    "two-step" (default): first step with `weight` (identity if None; the first step depends on
             the units of the moments: scale them), then W = S^-1 at the first-step estimate; "iterated":
             repeat until the estimate stops moving (Hansen, Heaton and Yaron 1996); "one-step": `weight`
             only, sandwich SEs, and no J (J needs the efficient weight).
    hac_lags None: S = covariance of the contributions (independent observations, any heteroskedasticity);
             an integer L: HAC with L lags, `kernel` "bartlett" (Newey-West 1987, always positive
             semidefinite), "parzen" (v2.12.0; smoother weights, also positive semidefinite) or "truncated"
             (equal weights, Hansen-Singleton 1982 with a known MA(L) error; may be indefinite). Multi-period Euler equations have MA(n - 1) errors: hac_lags >= n - 1.
             A number only (v2.12.18): the rules "auto" and "andrews" of emm and indirect_inference do not exist
             here, and a name is refused with a message that says so.
    center   True: S from the demeaned contributions (Hall 2000; keeps J consistent under misspecification).
    bounds   optional list of (low, high) per parameter (None for no bound), e.g. a discount factor in (0, 1].
    Standard errors: (D'WD)^-1 D'WSWD (D'WD)^-1 / n with the final W and S at the estimate (= (D'S^-1 D)^-1 / n
    at the efficient weight when S is re-estimated there).
    J: n mean(g)'W mean(g) with the weight of the last step; chi2(m - k) under correct specification. Its p-value
    is the RIGHT tail (j_p). "Prob" columns in Hansen-Singleton (1982, 1983) are the CDF (j_cdf): a Prob of 0.967
    is p = 0.033, a rejection at 5%.
    Findings: exactly identified; a parameter at or within one SE of a bound (J, Wald and LR leave the chi2;
    Andrews 1999); an interval that passes a bound the estimate is not near (a notice, v2.12.18: the normal interval
    does not know the bound); a Jacobian whose rank test does not reject rank < k (may not be identified); fewer than 10
    observations per moment; S not positive definite; no convergence (report no number). The rank test (with lags,
    always on a Bartlett long-run covariance) only detects rank deficiency: identification can be weak even when it
    rejects. Weakness is judged by the criterion over a grid or an identification-robust S test (Stock and Wright
    2000), not by a cut on this statistic. Try several starting values: GMM criteria of
    nonlinear models have flat valleys (gamma and beta of an Euler equation trade off).
    Never pass moments computed on simulated rows (simulated method of moments, score matching): gmm takes the
    N simulated rows for the sample, so its standard errors ignore the n data rows and come out about
    sqrt(1 + N/n) times too small (4.6 with N = 20n), and its J is not a test of the model (v2.12.8). Use emm or
    indirect_inference, which count the data and the simulation."""
    from reporting import SKILL_VERSION, _finding, _print_findings
    if steps not in _GMM_STEPS:
        raise ValueError(f"steps must be one of {_GMM_STEPS}")
    if kernel not in _GMM_KERNELS:
        raise ValueError(f"kernel must be one of {_GMM_KERNELS}")
    if hac_lags is not None:
        # v2.12.18: a rule by name ("andrews", "auto") ended in Python's "invalid literal for int()"
        try:
            bad = int(hac_lags) != hac_lags or hac_lags < 0          # int("4") != "4": a name is never a number here
        except Exception:  # noqa: BLE001  (NaN, inf, a list: whatever is not a whole number of lags)
            bad = True
        if bad:
            raise ValueError(
                f"hac_lags must be None or a non-negative integer (a number of lags), not {hac_lags!r}"
                + (": the rules 'auto' and 'andrews' exist in emm and indirect_inference only" if isinstance(hac_lags, str)
                   else "")
                + ". In gmm, take the lags from the problem (an Euler equation over h periods has MA(h - 1) errors: "
                "hac_lags >= h - 1); without such a number, keep them few relative to n (a usual rule with the Bartlett "
                "kernel is 4 (n / 100)^(2/9), diagnostics.newey_west_lags(n)): with many lags the HAC variance is noise and too small. Report the number used and "
                "why")
        # a whole number written as a float (2.0) passed the check and then failed in range() with Python's TypeError
        hac_lags = int(hac_lags)
    theta0 = np.atleast_1d(np.asarray(theta0, float)).copy()
    k = len(theta0)
    names = list(names) if names is not None else [f"theta{j}" for j in range(k)]
    if len(names) != k:
        raise ValueError("names must have one entry per parameter")

    def G_raw(th):
        G = np.asarray(moments(th, *args), float)
        return G[:, None] if G.ndim == 1 else G

    def G_of(th):
        G = G_raw(th)
        if not np.all(np.isfinite(G)):
            raise ValueError(f"moments returned NaN or inf at theta = {np.array2string(np.asarray(th), precision=6)}: "
                             "the search reached values where they are undefined; set bounds or other starting values")
        return G

    try:
        G0 = G_of(theta0)
    except ValueError:
        raise ValueError("moments are not finite at theta0 (missing values in the data, or a bad start)") from None
    n, m = G0.shape
    if m < k:
        raise ValueError(f"{m} moments for {k} parameters: the model is not identified (need m >= k)")
    if hac_lags is not None and hac_lags >= n:
        raise ValueError("hac_lags must be smaller than the number of observations")

    if bounds is not None:
        if len(bounds) != k:
            raise ValueError("bounds must have one (low, high) pair per parameter")
        lo = np.array([-np.inf if b is None or b[0] is None else b[0] for b in bounds], float)
        hi = np.array([np.inf if b is None or b[1] is None else b[1] for b in bounds], float)
    else:
        lo, hi = np.full(k, -np.inf), np.full(k, np.inf)

    def gbar(th):
        # no error inside the search: a trial step where the moments are undefined returns NaN and the trust region
        # of least_squares shrinks (review r2, S2-1); theta0 and the estimate are checked by G_of. Nor numpy's
        # RuntimeWarnings of that step (the user's 1/theta at 0, then the matmul of NaN): noise in the user's console
        # (review r3, S3)
        with np.errstate(all="ignore"):
            return G_raw(th).mean(0)

    def D_user(th):
        Du = np.asarray(jacobian(th, *args), float)
        if Du.ndim == 1 and k == 1 and Du.shape[0] == m:
            Du = Du[:, None]
        if Du.shape != (m, k):
            raise ValueError(f"jacobian must return an array of shape (m, k) = ({m}, {k}) (rows = moments, "
                             f"columns = parameters); it returned shape {Du.shape}")
        return Du

    step_cache = {}

    def D_of(th, final=False):
        if jacobian is not None:
            return D_user(th)
        # the steps are chosen again only when a parameter has moved by a factor of 2 (or changed sign, or left 0)
        # since they were last chosen, and always at the estimate: choosing them takes ~10 evaluations of the moments
        # per parameter, and at every Jacobian of the search a fit made 6x as many calls (review r4, S3-1)
        th = np.asarray(th, float)
        ref = step_cache.get("th")
        if final or ref is None or np.any((np.abs(th) > 2 * np.abs(ref)) | (np.abs(th) < 0.5 * np.abs(ref))
                                          | (np.sign(th) != np.sign(ref))):
            step_cache["th"], step_cache["h"] = th.copy(), _gmm_steps(G_raw, th, theta0)
        return _jacobian(gbar, th, step_cache["h"])

    warns = []
    flat_cols = []
    gs0 = np.sqrt(np.mean(G0 ** 2, axis=0))
    gs0 = np.where(np.isfinite(gs0) & (gs0 > 0), gs0, 1.0)
    chks = []
    if jacobian is not None:
        chks.append(("theta0", _gmm_check_jacobian(gbar, D_user(theta0), theta0, lo, hi,
                                                   steps0=_gmm_steps(G_raw, theta0, theta0), g_scale=gs0)))

    def fit(W, start):
        # n * gbar' W gbar = || sqrt(n) L' gbar ||^2 with W = L L': least squares on r(theta) = sqrt(n) L' gbar
        L = np.linalg.cholesky((W + W.T) / 2)
        rn = np.sqrt(n)
        start = np.clip(start, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))
        def jac_fit(th):
            # the Jacobian is taken only at accepted points; non-finite there (a difference step crossed into a
            # region where the moments are undefined) is not recoverable by the trust region
            D = D_of(th)
            if not np.all(np.isfinite(D)):
                raise ValueError(f"moments returned NaN or inf at theta = "
                                 f"{np.array2string(np.asarray(th), precision=6)} plus a difference step (in the "
                                 "Jacobian): the search "
                                 "reached values where they are undefined; set bounds or other starting values")
            return rn * (L.T @ D)

        def resid(th):
            with np.errstate(all="ignore"):
                return rn * (L.T @ gbar(th))

        res = optimize.least_squares(resid, start, jac=jac_fit, bounds=(lo, hi),
                                     method="trf", x_scale="jac", xtol=1e-12, ftol=1e-14, gtol=1e-12,
                                     max_nfev=200 * (k + 1))
        return res.x, bool(res.status > 0)

    W1 = np.eye(m) if weight is None else np.asarray(weight, float)
    if W1.shape != (m, m):
        raise ValueError(f"weight must be {m} x {m}")
    try:
        np.linalg.cholesky((W1 + W1.T) / 2)
    except np.linalg.LinAlgError:
        raise ValueError("weight must be positive definite") from None
    th, conv = fit(W1, theta0)
    W, it = W1, 0
    S_pd_ok, s_min_all = True, np.inf
    if steps in ("two-step", "iterated"):
        cap = 1 if steps == "two-step" else maxiter
        for it in range(1, cap + 1):
            S_w = _gmm_S(G_of(th), hac_lags, kernel, center)
            W, s_w, ok = _gmm_inv(S_w, strict=True)
            S_pd_ok &= ok
            s_min_all = min(s_min_all, s_w)
            th_new, conv = fit(W, th)
            moved = np.max(np.abs(th_new - th) / (1.0 + np.abs(th)))
            th = th_new
            if steps == "iterated" and moved < tol:
                break
        else:
            if steps == "iterated":
                conv = False
                warns.append(_finding("warning", f"iterated GMM did not settle in {maxiter} weight updates",
                                      "report the two-step estimate, or raise maxiter and check the starting values"))
    Gh = G_of(th)
    g = Gh.mean(0)
    D = D_of(th, final=True)
    if jacobian is not None:
        if not np.array_equal(th, theta0):
            gs1 = np.sqrt(np.mean(np.asarray(G_raw(th), float) ** 2, axis=0))
            chks.append(("the estimate", _gmm_check_jacobian(gbar, D, th, lo, hi, steps0=_gmm_steps(G_raw, th, theta0),
                                                             g_scale=gs1)))
        # a "flat" column already moves the moments above rounding over one difference step, so when the moments
        # ignore that parameter the column is wrong (review r7, S3-1: a filter for columns below rounding over the
        # probes was never reached and is gone)
        cand = sorted({j for _, c in chks for j in c["flat"]})
        ign = [j for j in cand if _gmm_moment_ignores(gbar, th, j, lo, hi)]
        for _, c in chks:
            c["flat"] = [j for j in c["flat"] if j not in ign]
        jw, flat_cols = _gmm_jacobian_findings(chks, ign)
        for msg_, act_ in jw:
            warns.append(_finding("warning", msg_, act_))
    S = _gmm_S(Gh, hac_lags, kernel, center)
    Sinv_fin, s_min, ok = _gmm_inv(S)
    zero_var = np.flatnonzero(~(np.abs(np.diag(S)) > 0)).tolist()
    if zero_var:
        warns.append(_finding(
            "warning", f"moment(s) {zero_var} have zero variance across observations at the estimate (constant by "
            "construction, such as a calibration moment, an exact fit, or step functions): S is singular there, and "
            "SEs and J that involve them are not meaningful",
            "fix calibrated parameters instead of adding constant moments, and check the fit; do not report SEs or J "
            "that depend on those moments"))
    S_pd_ok &= ok
    s_min_all = min(s_min_all, s_min)
    if not ok:                                   # the floored S, the one whose inverse was used
        S = np.linalg.inv(Sinv_fin)
    # pseudo-inverse on the scale of the parameters (Jacobi): a regressor stored with an offset makes D'WD
    # ill-conditioned (1.4e16 at offset 1e4) and the plain pinv cut a direction, moving the SE by 0.2% (review r2)
    M_dwd = D.T @ W @ D
    q_dwd = np.sqrt(np.abs(np.diag(M_dwd)))
    q_dwd = np.where(q_dwd > 0, q_dwd, 1.0)
    A = np.linalg.pinv(M_dwd / np.outer(q_dwd, q_dwd)) / np.outer(q_dwd, q_dwd)
    V = A @ D.T @ W @ S @ W @ D @ A / n
    V = (V + V.T) / 2
    tab = _table(th, V, names, alpha)
    if tab.attrs["no_se"]:                                   # v2.12.15
        warns.append(_finding("warning", *_no_se_text(tab.attrs["no_se"])))
    tab.attrs["se_type"] = ("GMM sandwich, " + (f"HAC ({int(hac_lags)} lags, {kernel} kernel)" if hac_lags
                                                else "heteroskedasticity-robust moments"))
    se = tab["se"].to_numpy()
    df_j = m - k
    if steps == "one-step":
        J = None
        j_p = j_cdf = None
    else:
        J = float(n * g @ W @ g)
        j_p = float(stats.chi2.sf(J, df_j)) if df_j > 0 else None
        j_cdf = float(stats.chi2.cdf(J, df_j)) if df_j > 0 else None
    # findings
    if not conv:
        warns.append(_finding("warning", "the optimizer did not report convergence",
                              "do not report these numbers: try other starting values, rescale the moments or set bounds"))
    if df_j == 0:
        warns.append(_finding("notice", f"exactly identified ({m} moments, {k} parameters): J is 0 by construction",
                              "J tests nothing here; add moments (instruments) to test the model's restrictions"))
    elif steps == "one-step":
        warns.append(_finding("notice", "one-step GMM: no J statistic (J needs the efficient weight S^-1)",
                              "use steps='two-step' or 'iterated' to test the overidentifying restrictions"))
    for j in range(k):
        for side, b in (("lower", lo[j]), ("upper", hi[j])):
            if _near_bound(th[j], se[j], b):       # review r1 (F3): also with no standard error (NaN since v2.12.15)
                where = f"is within one SE ({se[j]:.3g}) of" if np.isfinite(se[j]) else "is at"
                warns.append(_finding(
                    "warning", f"{names[j]} = {th[j]:.6g} {where} its {side} bound {b:g}",
                    "near a bound the t-ratio, the CI and the chi2 references of J, Wald and LR are not valid "
                    "(Andrews 1999); report the bound as binding and use a boundary-aware test or a bootstrap"))
    # v2.12.18: as in emm and indirect_inference since v2.12.1, a notice when the interval passes a bound the estimate
    # is not within one SE of
    warns += _ci_bound_findings(names, tab, lo, hi, _finding, how="a bootstrap")
    th_start = np.clip(theta0, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))
    at_start = np.array_equal(th, th_start)
    zero_cols = [j for j in range(k) if jacobian is None and not np.any(D[:, j]) and th[j] == th_start[j]]
    if zero_cols:
        # step-function moments without a jacobian returned theta0 with SE 0 and converged=True (review r4, S2-e); a
        # stationary point at the start looks the same locally (review r5, S2-2), so this is a warning, not an error
        warns.append(_finding(
            "warning", f"the numerical derivatives are 0 at the estimate in column(s) {zero_cols} and those "
            "parameters are exactly at theta0: the moments may be step functions (indicators, quantiles), have a "
            "stationary point at the start, or not depend on that parameter; the search did not move and the SEs "
            "are not meaningful",
            "pass a jacobian (for step functions, e.g. a kernel density estimate) or try another start; do not "
            "report these estimates"))
    if flat_cols and at_start:
        warns.append(_finding(
            "warning", "the estimate is exactly theta0: with step-function moments the search could not move from the "
            "start (the mean moment is flat between data points)",
            "start inside the data (e.g. at a sample quantile) and compare with a grid of the criterion"))
    if flat_cols:
        # the rank test differentiates each contribution numerically: with step-function moments those differences
        # are 0 and the statistic would say "not identified" for any data (v2.8.0 review r3, S2-5)
        rank_stat, rank_df, rank_ac1, rank_capped = float("nan"), m - k + 1, float("nan"), False
    else:
        rank_stat, rank_df, rank_ac1, rank_capped = _gmm_rank_test(G_of, th, hac_lags,
                                                                   step_cache["h"] if jacobian is None
                                                                   else _gmm_steps(G_raw, th, theta0))
    if rank_df is None:
        rank_df = m - k + 1
    if rank_capped:
        warns.append(_finding(
            "notice", f"the rank test did not search every subspace in which some moments do not depend on the "
            f"parameters (past {_RANK_MAX_SUBSPACES} subspaces or {_RANK_BUDGET_EVALS} evaluations; designs with "
            "many group dummies have many): the statistic is an upper bound and may overstate identification",
            "check identification also by the criterion over a grid of the parameters"))
    rank_p = float(stats.chi2.sf(rank_stat, rank_df))              # nan when the test was not computed
    if not np.isfinite(rank_p) and flat_cols:
        warns.append(_finding(
            "notice", "the rank test of the Jacobian was not computed: it differentiates the moments numerically, and "
            "their finite differences are 0 (step functions or a kink)",
            "judge identification by the criterion over a grid of the parameters (a jacobian you passed was not "
            "checked there, so its rank is not evidence)"))
    elif not np.isfinite(rank_p):
        warns.append(_finding(
            "notice", "the rank test of the Jacobian was not computed: the moments are undefined next to the estimate",
            "check identification by the criterion over a grid of the parameters"))
    elif not rank_p < alpha:
        warns.append(_finding(
            "warning", f"the parameters may not be identified: the rank test of the Jacobian does not reject "
            f"rank < {k} (Cragg-Donald minimum Wald {rank_stat:.3g}, df {rank_df}, p = {rank_p:.3g})",
            "do not report the estimates or their SEs; add informative moments or fix a parameter from theory"))
    # persistence of the derivatives (review r2, S2-4): with persistent dg_i/dtheta' the iid or short-HAC variance of
    # the rank test is too small and its size is well above 5%. Warn when the largest lag-1 autocorrelation passes the
    # cut AND the statistic, divided by the AR(1) factor of the long-run variance the kernel misses, no longer rejects.
    # The row order is read as time order: a cross-section sorted by a variable gives a lag-1 autocorrelation of 0.97
    # with iid data, so the text says the warning holds only for rows in time order (review r3, S2-3; decision of the
    # user, 2026-11-26: always warn, with that condition in the text)
    ac_cut = 0.4 if not hac_lags else 0.6
    if np.isfinite(rank_p) and rank_p < alpha and np.isfinite(rank_ac1) and rank_ac1 >= ac_cut:
        r_ = min(rank_ac1, 0.99)
        L_ = int(hac_lags or 0)
        f_res = ((1 + r_) / (1 - r_)) / (1 + 2 * sum((1 - j / (L_ + 1)) * r_ ** j for j in range(1, L_ + 1)))
        p_defl = float(stats.chi2.sf(rank_stat / f_res, rank_df))
        if p_defl >= alpha:
            lag_txt_r = "without hac_lags" if not hac_lags else f"with hac_lags = {hac_lags}"
            warns.append(_finding(
                "warning", f"the rank test rejects rank < {k} (p = {rank_p:.3g}), but the derivatives of the moments "
                f"are persistent (largest lag-1 autocorrelation {rank_ac1:.2f}) and it was computed {lag_txt_r}: its "
                f"size can be well above 5% (with n = 240, about 0.20 at 0.5 without lags and 0.40 at 0.9 with 4 "
                f"lags), and divided by the long-run variance factor it misses ({f_res:.3g}) the statistic gives "
                f"p = {p_defl:.3g}; if the rows are in time order, the rejection is not reliable evidence of "
                f"identification (in a cross-section the row order means nothing and this warning does not apply)",
                "for a time series: pass hac_lags (or more lags), and judge identification also by the precision of "
                "the estimates and by the criterion over a grid of the parameters; the check sees only lag-1 "
                "persistence, so its absence does not validate a rejection with seasonal persistence"))
    if n < 10 * m:
        warns.append(_finding("notice", f"{n} observations for {m} moments (< 10 per moment): S is estimated with "
                              "noise and J tends to over-reject",
                              "use fewer moments (fewer instrument lags) or report J with that caveat"))
    if not S_pd_ok:
        warns.append(_finding("warning", f"S is not positive definite (smallest eigenvalue of its correlation matrix "
                              f"{s_min_all:.3g}): those eigenvalues were floored at 1e-10 of the largest",
                              "use kernel='bartlett' (always positive semidefinite) or drop redundant moments"))
    lag_txt = "" if hac_lags is None else f", {kernel.capitalize()} HAC with {hac_lags} lags"
    method = f"GMM ({steps}{lag_txt})"
    used = {"steps": steps, "first_weight": "identity" if weight is None else "user", "hac_lags": hac_lags,
            "kernel": kernel if hac_lags is not None else None, "center": center,
            "bounds": None if bounds is None else [tuple(b) if b is not None else None for b in bounds],
            "n": n, "m": m, "k": k, "iterations": it, "converged": conv,
            "rank_test_cov": "iid" if not hac_lags else f"Bartlett HAC with {hac_lags} lags",
            "rank_test_ac1": None if not np.isfinite(rank_ac1) else float(rank_ac1),
            "skill_version": SKILL_VERSION}
    out = {"estimand": "theta", "method": method, "params": pd.Series(th, index=names), "table": tab,
           "cov": pd.DataFrame(V, index=names, columns=names), "j": J, "j_df": df_j, "j_p": j_p, "j_cdf": j_cdf,
           "n": n, "m": m, "k": k, "weight": W, "S": S, "jacobian": D, "objective": float(g @ W @ g),
           "converged": conv, "iterations": it, "rank_stat": rank_stat, "rank_df": rank_df,
           "rank_p": rank_p, "used": used, "warnings": warns}
    if show:
        print(f"\n{method}: n = {n}, {m} moments, {k} parameters")
        print(tab.to_string(float_format=lambda v: f"{v:.6g}"))
        if J is not None and df_j > 0:
            print(f"Hansen J = {J:.4f}, df = {df_j}, p (right tail) = {j_p:.4f}"
                  f"   [chi2 CDF = {j_cdf:.4f}: what old tables print as 'Prob'; not the p-value]")
        print(f"Identification (rank of the Jacobian): Cragg-Donald minimum Wald = {rank_stat:.4g}, df = {rank_df}, "
              f"p = {rank_p:.4g} (tests rank < {k} only; a rejection does not rule out weak identification)")
        _print_findings(warns)
    return _quiet.tell(out, show, "estimation.gmm")


def lr_test(unrestricted: dict, restricted: dict, df: int | None = None, boundary: bool = False,
            alpha: float = ALPHA, show: bool = True) -> dict:
    """Likelihood-ratio test between two nested models fitted by `mle` on the SAME sample, for restrictions of
    any form (trinity_test handles only linear R theta = r). Example: Hansen and Singleton (1983) test the
    cross-equation restrictions of an asset-pricing model against an unrestricted VAR.

    Returns a dict (v2.8.0: keys exact):
      "estimand"  "LR"
      "statistic" float, 2 (loglik_unrestricted - loglik_restricted)
      "df"        int (default: k_unrestricted - k_restricted)
      "p"         float, RIGHT-tail p-value (with boundary=True and df=1, the 50:50 mixture of chi2(0) and chi2(1))
      "chi2_cdf"  float, chi2.cdf(statistic, df) = 1 - p without boundary: what H-S print in parentheses
      "reject"    bool, p < alpha
      "used"      dict, keys ["df", "boundary", "n", "alpha", "skill_version"]
      "warnings"  list of dicts with keys ["level", "message", "action"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    unrestricted, restricted : results of `mle` (they carry "loglik", "n", "k", "converged"). Both
    log-likelihoods must be evaluated on the same observations: an LR between different effective samples
    (e.g. a VAR with more lags losing initial rows) has no chi2 distribution. The function refuses fits with a
    different n; it cannot see whether two fits with the same n used the same rows: check that yourself.
    boundary : True when the null puts a parameter on the edge of its space (a variance of 0, an ARCH
    coefficient of 0): with one such parameter and every other parameter identified under the null (ARCH(1)
    against constant variance, one variance component) the reference is the 50:50 mixture (Self and Liang 1987);
    with more, the mixture weights depend on the model and the chi2 p-value is conservative. Neither holds when
    another parameter is not identified under the null (v2.12.8): GARCH(1,1) against constant variance, where
    beta means nothing once alpha = 0, or a mixture weight of 0. The reference is then a supremum (Andrews and
    Ploberger 1994; Andrews 2001). Measured with iid normal returns, n 500 and 2000, 1000 or 2000 samples per cell,
    two sets of seeds, arch's default start or five starts (Monte Carlo SE about 1 point): the mixture p rejected
    20.2% to 23.4% at 5%, chi2(1) 10.6% to 12.3%, chi2(2) 3.8% to 4.6%; the ARCH(1) with the mixture 4.7% and
    4.0% (default start). There, bootstrap the LR from the restricted fit or use a
    sup-type test, and say that the chi2 p-value is approximate."""
    from reporting import SKILL_VERSION, _finding, _print_findings
    for name, f in (("unrestricted", unrestricted), ("restricted", restricted)):
        if not isinstance(f, dict) or "loglik" not in f or "n" not in f:
            raise ValueError(f"{name} must be an mle() result (a dict with 'loglik' and 'n')")
    if int(unrestricted["n"]) != int(restricted["n"]):
        raise ValueError(f"the fits use different samples (n = {unrestricted['n']} and {restricted['n']}): "
                         "evaluate both on the same observations")
    if df is None:
        df = int(unrestricted.get("k", 0)) - int(restricted.get("k", 0))
    if int(df) != df or df < 1:
        raise ValueError("df must be a positive integer (the number of independent restrictions)")
    df = int(df)
    lr = 2.0 * (float(unrestricted["loglik"]) - float(restricted["loglik"]))
    warns = []
    for name, f in (("unrestricted", unrestricted), ("restricted", restricted)):
        if f.get("converged") is False:
            warns.append(_finding("warning", f"the {name} fit did not converge",
                                  "do not report the LR until both fits converge"))
    if lr < -1e-6 * max(1.0, abs(float(unrestricted["loglik"]))):
        warns.append(_finding("warning", f"the restricted fit has the higher log-likelihood (LR = {lr:.4g} < 0): "
                              "the unrestricted optimum was not found or the models are not nested",
                              "refit the unrestricted model from the restricted estimates"))
    lr_pos = max(lr, 0.0)
    cdf = float(stats.chi2.cdf(lr_pos, df))
    if boundary and df == 1:
        p = float(0.5 * stats.chi2.sf(lr_pos, 1)) if lr_pos > 0 else 1.0
        warns.append(_finding("notice", "boundary null with one restriction: p from the 50:50 mixture of chi2(0) "
                              "and chi2(1) (Self and Liang 1987), half the chi2(1) p-value. It holds only when every "
                              "other parameter is identified under the null (ARCH(1) against constant variance), not "
                              "when one is not (GARCH(1,1) against constant variance: beta means nothing once alpha = "
                              "0; with iid normal returns this p rejected about 20% to 23% at 5%)",
                              "say that the null is on the boundary when you report the test; if another parameter is "
                              "not identified under the null, bootstrap the LR from the restricted fit instead of "
                              "using this p"))
    else:
        p = float(stats.chi2.sf(lr_pos, df))
        if boundary:
            warns.append(_finding("warning", f"boundary null with {df} restrictions: the chi2({df}) p-value is "
                                  "approximate. It is conservative when every parameter is identified under the null "
                                  "(the reference is a mixture whose weights depend on the model); when one is not "
                                  "(GARCH's beta once alpha = 0, a mixture's component) the reference is a supremum",
                                  "report it as approximate (an upper bound only in the identified case), or "
                                  "bootstrap the LR under the null from the restricted fit"))
    used = {"df": df, "boundary": boundary, "n": int(unrestricted["n"]), "alpha": alpha,
            "skill_version": SKILL_VERSION}
    out = {"estimand": "LR", "statistic": lr, "df": df, "p": p, "chi2_cdf": cdf, "reject": bool(p < alpha),
           "used": used, "warnings": warns}
    if show:
        print(f"\nLR = {lr:.4f}, df = {df}, p (right tail) = {p:.4f}   [chi2 CDF = {cdf:.4f}: not the p-value]")
        _print_findings(warns)
    return _quiet.tell(out, show, "estimation.lr_test")


# =============================================================================
# Estimation by simulation (v2.12.0): score matching (EMM) and indirect inference
# =============================================================================
EMM_SCORE_TOL = 0.05     # emm stops when the mean data score at theta is this many of its standard errors from zero
EMM_HAC_RATIO = 1.25     # emm warns when a Parzen HAC variance of a score exceeds its outer product by this factor
SIM_NOTICE = 0.1         # n/N above which emm and indirect_inference say that simulation error is not negligible
HAC_BAND_Z = 3.0         # the wide-band variance must exceed the one used by this many of its standard deviations
                         # (one column; with m columns, the normal quantile of the same tail probability divided by m)
SIM_SHORT_N = 1000       # emm warns below this many simulated rows (the factor 1 + n/N is first order only)
# v2.12.20 (EMM-01): the notice of emm on its asymptotic intervals, with the coverage measured
_EMM_ASYM_TEXT = ("the standard errors and intervals are asymptotic, and in a model with a persistent latent variable "
                  "they can be short with no other sign: in stochastic volatility (persistence 0.9) through a "
                  "GARCH(1,1)-t score, the 95% interval of the scale covered 84.1% of the samples at n = 1000 and "
                  "86.8% at n = 2000 (v2.12.20; 396 and 400 samples), and no finding of this function separated the samples where it "
                  "missed")
_EMM_ASYM_ACTION = ("check the intervals with estimation.sim_bootstrap(estimation.emm, args, draw_data, draw_sim), a "
                    "bootstrap from the simulator: its studentized interval covered the scale 89.4% and 91.0% "
                    "there, which is better and still short, and 93.8% to 96.5% in an AR(1) where the asymptotic one is "
                    "right; report which interval you give and that it is checked by simulation")
COV_SHOCKS_FEW = 60      # indirect_inference warns when cov_shocks has fewer data sets than this,
COV_SHOCKS_PER_STAT = 20 # or than this many per statistic


T_ONE_SIZE = 0.03        # with m - k = 1, the t are read as one size when their spread is at most this share of the largest
                         # (review r2, S3-2: interior optima reached 1.95% in M1; a bound 1e-4 from the optimum gave 5.6%)


def _one_size_line(t, df_j, noun):
    """The line emm and indirect_inference print under their t when m - k = 1 (v2.12.8; review r1, S2-1). At an interior
    optimum with the efficient weight every |t| is sqrt(J); with a bound active, no convergence, or a weight estimated at
    another point (cov_shocks=) they differ, so the line is decided by the t themselves, not by df_j, and its value is
    theirs. None when m - k is not 1 or some t is not finite."""
    t = np.abs(np.asarray(t, float))
    if df_j != 1 or t.size == 0 or not np.all(np.isfinite(t)):
        return None
    if np.ptp(t) <= T_ONE_SIZE * np.max(t):
        return (f"  m - k = 1: every |t| is {np.mean(t):.2f} (one size: sqrt(J) at an interior optimum with the efficient "
                f"weight, times sqrt(cov_shocks_factor) with cov_shocks=); they do not say which {noun} fails")
    return ("  m - k = 1, but the |t| differ (a bound, no convergence, or a weight estimated at another point, as with "
            "cov_shocks=): read them with J, not one by one")


def _as_starts(rho0, starts, lo, hi):
    """rho0, the user's other starts and, when there are none, 0.75 rho0 and 1.25 rho0 (a component of rho0 that is
    exactly 0 moves to -0.25 and 0.25: a multiple of 0 would leave it where it is), inside the bounds."""
    inside = lambda s: np.clip(np.asarray(s, float), np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))
    cand = [rho0] + ([np.where(rho0 == 0, -0.25, 0.75 * rho0), np.where(rho0 == 0, 0.25, 1.25 * rho0)]
                     if starts is None else [np.atleast_1d(np.asarray(s, float)) for s in starts])
    out = []
    for s in cand:
        if len(s) != len(rho0):
            raise ValueError("every entry of starts must have one value per parameter")
        s = inside(s)
        if not any(np.array_equal(s, o) for o in out):
            out.append(s)
    return out


_ANDREWS_C = {"parzen": (2.6614, 0.2), "bartlett": (1.1447, 1 / 3)}   # Andrews (1991), Table I / eq. (6.2)


def _andrews_bandwidth(X, kernel):
    """Andrews (1991) AR(1) plug-in bandwidth S_T for the columns of X (n x m), each centred and standardized to
    unit variance first so that the choice does not depend on their units (sandwich::bwAndrews on the same
    standardized matrix gives the same S_T; it is Andrews' rule with weights 1 / variance^2). Per column a, an
    AR(1) by least squares with intercept gives rho_a and the innovation SD s_a; with D = sum s^4 / (1 - rho)^4,
      Parzen:   alpha2 = sum 4 rho^2 s^4 / (1 - rho)^8 / D,               S_T = 2.6614 (n alpha2)^(1/5)
      Bartlett: alpha1 = sum 4 rho^2 s^4 / ((1 - rho)^6 (1 + rho)^2) / D,  S_T = 1.1447 (n alpha1)^(1/3).
    The kernel weight is k(j / S_T) and the lags here are whole, so they are round(S_T) - 1 (the weight of lag j is
    k(j / (lags + 1))), at least 0 and at most n/4: beyond that a variance is noise (as in _hac_band).
    Returns (S_T, lags, rho per column, round(S_T) - 1 before the cap of n/4)."""
    n = X.shape[0]
    if n < 8 or not np.all(np.isfinite(X)):
        raise ValueError("Andrews' rule needs at least 8 rows and finite values; pass hac_lags as a number")
    U = X - X.mean(0)
    sd = U.std(0)
    if not np.all(sd > 1e-10 * np.max(np.abs(X), axis=0)):
        raise ValueError("a column does not vary: Andrews' rule needs columns with a variance; pass hac_lags as a "
                         "number")
    Z = U / sd
    rho, s = np.empty(X.shape[1]), np.empty(X.shape[1])
    for a in range(X.shape[1]):
        z1, z0 = Z[1:, a], Z[:-1, a]
        z0c = z0 - z0.mean()
        den = float(z0c @ z0c)
        if not den > 0:
            # v2.12.7 (review r3 of v2.12.6, S3-5): a column constant but for its last value; the division by zero
            # made emm and indirect_inference raise ZeroDivisionError even without hac_lags="andrews"
            raise ValueError("a column is constant but for its last value: Andrews' rule needs columns with a "
                             "variance; pass hac_lags as a number")
        rho[a] = float(z0c @ (z1 - z1.mean())) / den
        e = (z1 - z1.mean()) - rho[a] * z0c
        s[a] = np.sqrt(float(e @ e) / (n - 1))
    if not np.all(np.abs(rho) < 1):
        raise ValueError("an AR(1) coefficient of the columns is at or beyond 1 in absolute value: Andrews' rule "
                         "needs stationary columns; pass hac_lags as a number")
    D = float(np.sum(s ** 4 / (1 - rho) ** 4))
    if kernel == "parzen":
        alpha = float(np.sum(4 * rho ** 2 * s ** 4 / (1 - rho) ** 8)) / D
    else:
        alpha = float(np.sum(4 * rho ** 2 * s ** 4 / ((1 - rho) ** 6 * (1 + rho) ** 2))) / D
    c, p = _ANDREWS_C[kernel]
    S_T = c * (n * alpha) ** p
    raw = max(int(np.floor(S_T + 0.5)) - 1, 0)
    return S_T, int(min(raw, n // 4)), rho, raw


PREWHITEN_RHO_MAX = 0.97   # Andrews and Monahan (1992): the prewhitening AR(1) coefficient is capped in absolute value
LEVELS_LAG1 = 0.93         # v2.12.6: a lag-1 autocorrelation above this reads as a level or trend, not returns or changes
                           # (pairs of independent series, both ranks above it: random walks 91% at n 250, 100% at
                           # n 1000; AR(1) 0.9 never; AR(1) 0.95 20% at n 250, 64% at n 1000. Per series the shares
                           # are higher: random walk 95%, AR(1) 0.95 46% at n 250; claude/scripts/v2126 and review r1)


def _lrv_prewhitened(u):
    """Long-run variance of a series u (sum of all its autocovariances) by Andrews and Monahan (1992): prewhitening
    by an AR(1) without intercept on the centred series, Andrews' (1991) AR(1) plug-in Bartlett bandwidth S_T on the
    residuals (real-valued, not rounded: weight 1 - j/S_T for j < S_T), and recolouring by 1/(1 - rho)^2. The sum
    of residual cross-products is divided by the original n. This is sandwich::lrvar(u, type = "Andrews",
    prewhite = TRUE, adjust = FALSE, kernel = "Bartlett") times n (v2.12.6, checked against R), except that rho is
    capped at +-PREWHITEN_RHO_MAX (sandwich does not cap; near a unit root the recolouring blows up).
    Returns (lrv, info) with info = {"rho", "rho_capped", "bandwidth"}; lrv is NaN when u has fewer than 10 values,
    a non-finite value or no variance, when Andrews' rule cannot be applied (a residual constant but for one value)
    and when the result is not finite (|u| beyond about 1e154)."""
    u = np.asarray(u, float).ravel()
    n = len(u)
    nan = (float("nan"), {"rho": float("nan"), "rho_capped": False, "bandwidth": float("nan")})
    if n < 10 or not np.all(np.isfinite(u)):
        return nan
    c = u - u.mean()
    scale = float(np.max(np.abs(c)))
    if not scale > 0:
        return nan
    c = c / scale                       # v2.12.6 (review r1, S3-5): the checks and the AR(1) do not depend on units
    den = float(c[:-1] @ c[:-1])
    if not den > 0 or not float(c @ c) > (1e-14 * float(np.max(np.abs(u))) / scale) ** 2 * n:
        return nan
    rho = float(c[1:] @ c[:-1]) / den
    capped = abs(rho) > PREWHITEN_RHO_MAX
    rho = float(np.clip(rho, -PREWHITEN_RHO_MAX, PREWHITEN_RHO_MAX))
    e = c[1:] - rho * c[:-1]
    try:
        S_T = float(_andrews_bandwidth(e[:, None], "bartlett")[0])
    except (ValueError, ArithmeticError):   # v2.12.6 (review r2, S2-1): a residual constant but for its last value
        return nan                            # made _andrews_bandwidth divide by zero
    if not np.isfinite(S_T):
        return nan
    m = len(e)
    s = float(e @ e)
    j = 1
    while j < S_T and j < m:
        s += 2.0 * (1.0 - j / S_T) * float(e[j:] @ e[:-j])
        j += 1
    lrv = float(s / n / (1.0 - rho) ** 2 * np.float64(scale) * np.float64(scale))
    if not np.isfinite(lrv):            # v2.12.7 (review r3, S3-6): beyond about 1e154 the product overflowed to inf
        return nan
    return lrv, {"rho": rho, "rho_capped": bool(capped), "bandwidth": S_T}


def _andrews_capped(names, rho, raw, cap, used_it, kernel, _finding):
    """The finding when Andrews' rule asks for more than n/4 lags (reviews r1 and r2 of v2.12.1): a warning when
    those lags were used, a notice otherwise. It names the column that weighs most in the rule: its term of
    alpha, with the innovation variance 1 - rho^2 of a standardized AR(1) (a rho near -1 asks for few lags)."""
    rho = np.asarray(rho, float)
    term = 4 * rho ** 2 * (1 - rho ** 2) ** 2 / ((1 - rho) ** 8 if kernel == "parzen" else
                                                 (1 - rho) ** 6 * (1 + rho) ** 2)
    j = int(np.argmax(term))
    return _finding(
        "warning" if used_it else "notice",
        f"Andrews' rule asks for {raw} lags, more than n/4 = {cap} ({names[j]} has an AR(1) coefficient "
        f"of {rho[j]:.3f}): a variance with that many lags is noise"
        + (f", so {cap} lags were used and the standard errors are still too small" if used_it else
           f", so hac_lags='andrews' would stop at {cap} lags and leave the standard errors too small: it is not "
           "suggested here"),
        "no bandwidth settles a series this persistent: enrich the auxiliary model, or for moments of a time series "
        "use cov_shocks=")


def _lags_arg(hac_lags, n, X=None, kernel="parzen"):
    """hac_lags as a number of lags: None stays None, "auto" is [n^(1/5)] - 1 (Gallant and Tauchen 1996),
    "andrews" is Andrews' (1991) AR(1) plug-in on the columns of X (_andrews_bandwidth)."""
    if hac_lags is None:
        return None
    if isinstance(hac_lags, str) and hac_lags == "auto":
        return max(int(n ** 0.2) - 1, 0)
    if isinstance(hac_lags, str) and hac_lags == "andrews":
        if X is None:
            raise ValueError("hac_lags='andrews' needs the columns the variance is taken of")
        return _andrews_bandwidth(X, kernel)[1]
    bad = isinstance(hac_lags, (bool, np.bool_, str)) or not np.isscalar(hac_lags)
    if not bad:
        try:
            bad = not np.isfinite(hac_lags) or int(hac_lags) != hac_lags or hac_lags < 0 or hac_lags >= n
        except (TypeError, ValueError, OverflowError):
            bad = True
    if bad:
        raise ValueError("hac_lags must be None, 'auto', 'andrews' or a non-negative integer smaller than n")
    return int(hac_lags)


def _hac_band(X, lags, kernel, center):
    """Is there autocorrelation in the columns of X beyond the variance used (outer product, or `kernel` with
    `lags`)? Compares it with a Parzen variance on a wide band, Lw = max(4 [n^(1/5)], 2 (lags + 1)) - 1 lags. The
    excess (wide - used) / used of a column counts when it passes both EMM_HAC_RATIO - 1 and z standard deviations
    of the difference under no autocorrelation, sd^2 = 4 sum_j dw_j^2 mean(u_t^2 u_{t-j}^2) / n (dw_j the
    difference of the two weights at lag j; robust to conditional heteroskedasticity). z is HAC_BAND_Z for one
    column and, for m columns, the normal quantile whose tail probability is that of HAC_BAND_Z divided by m, so
    that the chance of a false flag in some column does not grow with m. A band beyond n/4 lags is not compared
    (a variance with so many lags is noise): flag False and ratio NaN.
    Returns (flag, column, ratio wide / used of that column, Lw)."""
    n = X.shape[0]
    Lw = max(4 * max(int(n ** 0.2), 1), 2 * ((lags or 0) + 1)) - 1
    if Lw > n // 4 or Lw <= (lags or 0):
        return False, 0, float("nan"), Lw
    z = float(stats.norm.isf(stats.norm.sf(HAC_BAND_Z) / X.shape[1]))
    U = X - X.mean(0) if center else X
    used = np.diag(_gmm_S(X, lags or None, kernel, center))
    wide = np.diag(_gmm_S(X, Lw, "parzen", center))
    v = np.zeros(X.shape[1])
    for j in range(1, Lw + 1):
        dw = _hac_weight("parzen", j, Lw) - (_hac_weight(kernel, j, lags) if lags and j <= lags else 0.0)
        v += 4 * dw ** 2 * (U[j:] ** 2 * U[:-j] ** 2).mean(0) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        exc = (wide - used) / used
        cut = np.maximum(EMM_HAC_RATIO - 1, z * np.sqrt(v) / used)
    gap = np.where(np.isfinite(exc - cut), exc - cut, -np.inf)
    i = int(np.argmax(gap))
    return bool(gap[i] > 0), i, 1 + float(exc[i]), Lw


def _check_fixed_shocks(sim, rho0):
    """The simulated series at rho0, after checking that two calls give the same series."""
    y1, y2 = np.asarray(sim(rho0), float), np.asarray(sim(rho0), float)
    if y1.shape != y2.shape or not np.array_equal(y1, y2, equal_nan=True):
        raise ValueError("simulate(rho, shocks) returned two different series for the same rho: it must be a "
                         "function of the shocks it receives and draw nothing itself (common random numbers). Draw "
                         "the shocks once, e.g. np.random.default_rng(seed).standard_normal(N), and pass them as "
                         "shocks; with fresh draws at every call the criterion is jagged and has no derivative")
    if not np.all(np.isfinite(y1)):
        raise ValueError("simulate returned NaN or inf at rho0: start from values where the model can be simulated")
    return y1


def _same_minimum(a, b, se):
    """Did two searches stop at the same point? Within 0.1 standard error of each parameter, or, without standard
    errors, within 1e-4 of the size of the parameter."""
    tol = np.where(np.isfinite(se) & (se > 0), 0.1 * se, 1e-4 * np.maximum(np.abs(a), np.abs(b)) + 1e-12)
    return bool(np.all(np.abs(a - b) <= tol))


def _starts_findings(rows, best, se, crit_gap, _finding, what, errors=(), zero_start=False):
    """Findings from the searches that started elsewhere. rows: (start, estimate, criterion in J units, converged);
    errors: the messages of the starts whose search failed. Returns (findings, flat): flat when another start
    ended at different parameters with a criterion within crit_gap of the best one."""
    out, other, local = [], [], []
    for i, (_, est, jv, cv) in enumerate(rows):
        if i == best or not cv or _same_minimum(est, rows[best][1], se):
            continue
        (other if jv - rows[best][2] < crit_gap else local).append(i)
    if other:
        out.append(_finding(
            "warning", f"{len(other)} of {len(rows)} starting values ended at different parameters whose criterion "
            f"is statistically as low as the best one (within {crit_gap:.3g}): the criterion has a flat valley or "
            f"several minima, so {what} may not identify the parameters",
            "do not report these estimates as identified: see the 'starts' table, add features of the data that "
            "separate the parameters to the auxiliary model or the statistics, or fix a parameter from theory"))
    if local:
        out.append(_finding(
            "notice", f"{len(local)} of {len(rows)} starting values ended at a local minimum with a higher criterion; "
            "the estimate reported is the lowest one found",
            "try more starting values (starts=): the lowest criterion found is not proved to be the global minimum"))
    not_conv = sum(1 for r in rows if not r[3])
    if not_conv and rows[best][3]:
        out.append(_finding("notice", f"{not_conv} of {len(rows)} starting values did not converge and were left out",
                            "see the 'starts' table; other starting values or bounds may help"))
    if errors:
        out.append(_finding("notice", f"{len(errors)} starting value(s) failed and are not in the 'starts' table: "
                            + errors[0], "set bounds, or pass starts= inside the region where the model simulates"))
    if zero_start:
        out.append(_finding("notice", "rho0 has component(s) equal to 0: the default starting values move them to "
                            "-0.25 and 0.25, or to a bound that is nearer (see 'starts'); that may be far or near "
                            "on the scale of that parameter", "pass starts= with values on the scale of the parameters"))
    return out, bool(other)


def _near_bound(e, s, b):
    """Is the estimate e at or within one SE s of the finite bound b?"""
    return bool(np.isfinite(b) and abs(e - b) <= (max(s, 1e-8 * (1 + abs(b))) if np.isfinite(s) else 1e-8 * (1 + abs(b))))


def _bound_findings(names, est, se, lo, hi, _finding):
    out = []
    for j in range(len(est)):
        for side, b in (("lower", lo[j]), ("upper", hi[j])):
            if _near_bound(est[j], se[j], b):
                # v2.12.2: with no standard error (NaN) only an estimate on the bound itself gets here
                where = "at or within one SE of" if np.isfinite(se[j]) else "at"
                out.append(_finding(
                    "warning", f"{names[j]} = {est[j]:.6g} is {where} its {side} bound {b:g}",
                    "near a bound the t-ratio, the CI and the chi2 reference of J are not valid (Andrews 1999); "
                    "report the bound as binding: a bootstrap from the simulator (estimation.sim_bootstrap) is not "
                    "valid at a bound either (Andrews 2000)"))
    return out


def _ci_bound_findings(names, tab, lo, hi, _finding,
                       how="the studentized interval of estimation.sim_bootstrap cut at the bound (cutting does not "
                           "change its coverage; its percentile interval stays inside the bounds but covered much "
                           "less where it was measured: v2.12.20, stochastic volatility, a 52% to 70% and s_y 44% to "
                           "57% against 89% to 98%; review r2 of v2.12.20)"):
    """v2.12.1: a notice for each parameter whose normal interval crosses a bound it is not already near (those
    have the warning of _bound_findings): the interval covers values the model excludes. how: the bootstrap the
    caller has (gmm has no simulator: review r1 of v2.12.18)."""
    out = []
    for j, nm in enumerate(names):
        cl, ch, b_lo, b_hi = tab["ci_low"].iloc[j], tab["ci_high"].iloc[j], lo[j], hi[j]
        e, s = tab["estimate"].iloc[j], tab["se"].iloc[j]
        if _near_bound(e, s, b_lo) or _near_bound(e, s, b_hi):
            continue
        sides = [s for s, crossed in (("lower", np.isfinite(b_lo) and np.isfinite(cl) and cl < b_lo),
                                      ("upper", np.isfinite(b_hi) and np.isfinite(ch) and ch > b_hi)) if crossed]
        if sides:
            bnd = " and ".join(f"{s} bound {b:g}" for s, b in zip(("lower", "upper"), (b_lo, b_hi)) if s in sides)
            out.append(_finding(
                "notice", f"the interval of {nm} [{cl:.6g}, {ch:.6g}] passes its {bnd}: the normal interval does not "
                "know the bound, so part of it is outside the values the model allows",
                "report the interval cut at the bound with this caveat, or use a profile of the criterion or "
                f"{how} for an interval that respects it"))
    return out


def _md_cov(D, W, Vd):
    """(D'WD)^-1 D'W Vd W D (D'WD)^-1 with the inverse taken on the scale of the parameters; (cov, ok)."""
    M = D.T @ W @ D
    q = np.sqrt(np.abs(np.diag(M)))
    if not np.all(np.isfinite(M)) or not np.all(q > 0):
        return np.full(M.shape, np.nan), False
    C = M / np.outer(q, q)
    ev = np.linalg.eigvalsh((C + C.T) / 2)
    if not ev.min() > 1e-12 * max(ev.max(), np.finfo(float).tiny):
        return np.full(M.shape, np.nan), False
    A = np.linalg.inv(C) / np.outer(q, q)
    V = A @ D.T @ W @ Vd @ W @ D @ A
    return (V + V.T) / 2, True


def _md_fit(rows, start, W, lo, hi, th0, scale):
    """Minimize scale * gbar(rho)' W gbar(rho), gbar the column means of rows(rho) (r x m: the simulated scores, or
    one row with a distance vector), by the least squares gmm uses (trust region on sqrt(scale) L'gbar, W = LL'),
    with a central-difference Jacobian whose steps are chosen by stability (_stable_steps) and chosen again when a
    parameter moves by a factor of 2, and at the solution. Returns (rho, converged, Jacobian m x k, steps,
    gbar' W gbar). A test keeps it equal to gmm(steps="one-step", weight=W) on the same moments."""
    L = np.linalg.cholesky((W + W.T) / 2)
    rs = np.sqrt(scale)
    cache = {}

    def raw(th):
        G = np.asarray(rows(th), float)
        return G[None, :] if G.ndim == 1 else G

    def gbar(th):
        with np.errstate(all="ignore"):
            return raw(th).mean(0)

    def D_of(th, final=False):
        th = np.asarray(th, float)
        ref = cache.get("th")
        if final or ref is None or np.any((np.abs(th) > 2 * np.abs(ref)) | (np.abs(th) < 0.5 * np.abs(ref))
                                          | (np.sign(th) != np.sign(ref))):
            cache["th"], cache["h"] = th.copy(), _stable_steps(raw, th, th0)
        return _jacobian(gbar, th, cache["h"])

    def jac_fit(th):
        D = D_of(th)
        if not np.all(np.isfinite(D)):
            raise ValueError(f"the simulated moments are NaN or inf at rho = {np.array2string(np.asarray(th), precision=6)} "
                             "plus a difference step: the search reached values where the model cannot be "
                             "simulated; set bounds or other starting values")
        return rs * (L.T @ D)

    start = np.clip(start, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))
    g0 = gbar(start)
    if not np.all(np.isfinite(g0)):
        raise ValueError(f"the simulated moments are NaN or inf at the starting value "
                         f"{np.array2string(start, precision=6)}")
    res = optimize.least_squares(lambda th: rs * (L.T @ gbar(th)), start, jac=jac_fit, bounds=(lo, hi), method="trf",
                                 x_scale="jac", xtol=1e-12, ftol=1e-14, gtol=1e-12, max_nfev=200 * (len(start) + 1))
    g = gbar(res.x)
    if not np.all(np.isfinite(g)):
        raise ValueError("the simulated moments are NaN or inf at the solution of the search")
    return res.x, bool(res.status > 0), D_of(res.x, final=True), cache["h"], float(g @ W @ g)


def emm(simulate, shocks, y, aux_loglik, rho0, theta0=None, theta=None, aux_score=None, sim_args=(), aux_args=(),
        names=None, aux_names=None, hac_lags=None, kernel: str = "parzen", starts=None, bounds=None,
        alpha: float = ALPHA, show: bool = True) -> dict:
    """Efficient method of moments (Gallant and Tauchen 1996): estimate a model that can be simulated but has no
    likelihood, by making the score of an auxiliary model average zero on data simulated from it.

    Returns a dict (v2.12.0: keys exact):
      "estimand"   "rho"
      "method"     str, e.g. "EMM (score of a 4-parameter auxiliary model, outer-product weight)"
      "params"     Series of structural estimates, indexed by names
      "table"      DataFrame indexed by names, columns ["estimate", "se", "z", "p", "ci_low", "ci_high"]
      "cov"        DataFrame, covariance of the estimates, simulation factor included (NaN when not identified)
      "j"          float, n * criterion / (1 + n/N): test of the structural model through the auxiliary one
      "j_df"       int, m - k (auxiliary minus structural parameters; 0: no test)
      "j_p"        float, RIGHT-tail p-value chi2.sf(j, j_df) (None when j_df is 0; NaN when not identified)
      "quasi_t"    Series indexed by aux_names: sqrt(n) * mean simulated score / its SE; which feature of the
                   data the structural model fails to reproduce (NaN when j_df is 0)
      "theta"      Series, the auxiliary estimate the scores are evaluated at, indexed by aux_names
      "aux"        the `mle` result of the auxiliary fit (None when theta= was passed)
      "n", "N", "m", "k"  data rows of the score, simulated rows, auxiliary and structural parameters
      "sim_factor" float, 1 + n/N: what simulation multiplies the variance by
      "score_cov"  ndarray m x m, variance of the auxiliary score on the data (the inverse of the weight)
      "jacobian"   ndarray m x k, d mean simulated score / d rho' at the estimate
      "objective"  float, mean score' W mean score at the estimate
      "converged"  bool
      "starts"     DataFrame, one row per starting value: ["start", "estimate", "j", "converged"]
      "rank_stat", "rank_p"  Cragg-Donald test of rank(jacobian) < k from the simulated draws (see below)
      "used"       dict, keys ["n", "N", "sim_factor", "weight", "hac_lags", "kernel", "starts", "bounds",
                   "score_var_ratio", "theta_source", "hac_rule", "andrews_bandwidth", "andrews_lags",
                   "andrews_rho", "band_check_lags", "rank_test_alpha", "skill_version"]
      "warnings"   list of dicts with keys ["level", "message", "action"]

    show=False: a warning returned to the script's own call is still printed (_quiet.py).

    Use it only when the likelihood of the structural model cannot be written (stochastic volatility, latent
    states, structural models solved numerically): with a likelihood, `mle` is simpler and efficient.
    simulate(rho, shocks, *sim_args) returns the simulated series for structural parameters rho from FIXED shocks:
    draw them once (np.random.default_rng(seed).standard_normal(N), or a tuple of arrays) and pass them here; the
    function calls it twice at rho0 and refuses a simulator that draws its own numbers. Discard the initial
    transient inside simulate, or start from the stationary distribution.
    aux_loglik(theta, y, *aux_args) returns the log density of each observation under the auxiliary model, a
    model with a likelihood that describes the data well (an AR or VAR, a GARCH for returns); its parameters
    have no structural meaning. aux_score(theta, y, *aux_args), optional, returns its n x m analytic scores;
    otherwise they are central differences with steps chosen by stability at the data.
    theta0 starts the auxiliary fit (`mle`, which must converge); or pass theta=, an estimate you obtained. Either
    way the mean score on the data must be zero at theta (within 0.05 of its standard error): if not, theta is not
    the maximizer (or it is on a boundary) and the moment conditions are biased, so the function stops.
    Weight: the inverse of the outer product of the data scores (hac_lags=None), valid when the scores are not
    serially correlated; hac_lags=L, "auto" ([n^(1/5)] - 1) or "andrews" uses a HAC variance with `kernel`
    "parzen" (Gallant and Tauchen's) or "bartlett". "auto" is their rule for scores that are nearly uncorrelated
    and corrects little under strong autocorrelation; "andrews" (v2.12.1) is Andrews' (1991) AR(1) plug-in on the
    data scores, each standardized (sandwich::bwAndrews on that matrix, prewhite = 0), lags = round(S_T) - 1, which
    grows with the persistence of the scores, up to n/4 (a warning when the rule asks for more: no bandwidth
    settles a score that persistent); it improves the standard errors and does not guarantee them.
    In "used" (v2.12.1): hac_rule is None, "auto", "andrews" or "user"; andrews_bandwidth (S_T, before the cap),
    andrews_lags and andrews_rho (the AR(1) coefficient of each score) are Andrews' on the data scores with
    `kernel` whatever the weight used (NaN and None when a score is not stationary); band_check_lags are the lags
    of the wide-band check (None when it is not made). Whatever the weight, a warning compares its variance with a Parzen one on a wide
    band (4 [n^(1/5)] - 1 lags, or twice the lags used, up to n/4) and names the lags to pass; its power is low
    for mild autocorrelation with n in the hundreds, and more lags improve the standard errors without
    guaranteeing them (coverage 0.85 to 0.95 for a mean with AR(1) errors after following it).
    Inference: cov = (M'WM)^-1 (1 + n/N) / n (their Theorem 1, with the simulation factor of Duffie and Singleton
    1993); J = n q / (1 + n/N) is chi2(m - k) when the structural model is right. The factor is first order: with
    N under 1000 rows the standard errors are still too small (a warning). Measured (v2.12.1, tools/mc_emm.py:
    stochastic volatility with a = 0.9, s_w = 0.3, s_y = 1, a GARCH(1,1)-t auxiliary, N = 25n, the default
    starts, 200 samples per cell, statistics over the 198 to 200 fits with finite standard errors): J rejected
    3% to 5% at 5%; the estimates lean toward less persistence and a smaller s_y (bias of s_y about -0.10 with
    both n = 1000 and n = 2000), so the 95% interval of s_y covered 77% to 87%, while those of a and s_w covered
    94% to 100% (median standard error 1.3 to 1.6 times the spread of the estimates); hac_lags="andrews" changed
    the coverage little there and cut the warning about the scores from 56%-93% of the samples to 23%-37%. With
    n = 20000 (60 samples per weight) the bias of s_y was -0.04 (simulation SE 0.007): it shrinks slowly, and
    whether it goes away was not established. There, with the outer product, the mean standard error was 0.58 to
    0.92 of the spread of the estimates, the intervals covered 67% to 80% and J rejected 18%, with the warning
    about serially correlated scores in every sample; with hac_lags="andrews" the mean standard error was 0.85 to
    1.21 of the spread, the intervals covered 90% to 97% and J rejected 8% (the warning in 65%; 5 and 11 rejections
    in 60): follow that warning. The median standard error was 0.5 to 0.65 of the spread with either weight, a
    median against a standard deviation: the standard errors are skewed, several times larger in the samples whose
    scores are persistent.
    The interval of s_y is short of 95% at n = 1000 and 2000 (165 of 198 and 173 of 200 samples) and covered 90% at
    n = 20000 (54 of 60, which alone does not establish a shortfall), and no warning separates the samples where it
    misses (v2.12.18, the same samples with the record of each one kept): with "andrews" it covered 82% of the samples
    with the warning about the scores and 84% of those without at n = 1000, 86% and 87% at n = 2000, 92% and 86% at
    n = 20000. The bias of s_y does not come from the length of the simulation (N = 25n, 100n and 250n gave -0.099,
    -0.103 and -0.101 at n = 1000) nor from the starting values (from the true ones: -0.100). The errors of s_y
    and of a move together (correlation 0.23, 0.40 and 0.77 at n = 1000, 2000 and 20000): the scale and the
    persistence of a latent variable are poorly separated through this auxiliary model, which no finding of this
    function reports. Since v2.12.20 every fit with standard errors carries a notice that says so, and the check is
    sim_bootstrap(emm, args, draw_data, draw_sim): data sets simulated at the estimate and estimated again. Measured
    there (v2.12.20, 396 and 400 samples, 399 refits each): its studentized interval covered s_y 89.4% (n = 1000) and
    91.0% (n = 2000) where this one covered 84.1% and 86.8%; the percentile, basic and normal intervals of the
    same refits covered s_y less than this one (43.5% to 71.2%), because the spread of the refits is narrower than that
    of the estimates. Report the studentized interval, say that it was checked by simulation, and that it is still
    short for the scale of a persistent latent variable.
    m >= k is necessary, not sufficient:
    the search runs from rho0 and from `starts` (default 0.75 rho0 and 1.25 rho0; a zero component moves to -0.25
    and 0.25), and the standard errors are NaN, with a warning, when the rank test does not reject rank < k at 5%
    (alpha sets the confidence level only), when m = k and the criterion is not zero, when a column of the Jacobian
    is zero, or when two starts end at different parameters with criteria within 3.84 of each other. The rank
    test uses the N simulated draws, so it detects a deficient rank, not weak identification, which shows as
    very wide intervals (often with the bound warning) while the starts may agree. A simulator in steps is caught
    only when the derivative is exactly zero: with a very long simulation the steps blur into a noisy derivative
    and a wrong standard error, with no warning. Starting values near each other do not find a second answer far
    away (the non-invertible twin of a moving average): bound the parameters to the region you mean. A notice
    (v2.12.1) names a parameter whose normal interval passes one of its bounds without the estimate being within
    one SE of it (that case has the warning): the interval does not know the bound.
    Reading quasi_t (v2.12.8): it says which auxiliary score the structural model fails to reproduce, not why, and
    it is not adjusted for looking at m scores. With the model right (an AR(1) with rho 0.5 matched by an AR(3)
    auxiliary, n = 500, N = 20n, 1000 samples), some |quasi-t| was above 2 in 10.7% of the samples while J rejected
    4.5% at 5%. With the model wrong, the parameters adjust to every score and a missing feature shows in others: an
    AR(2) (0.5, 0.3) fitted by that AR(1) had its largest |quasi-t| in the lag-2 score, the feature it lacks, in
    19.8% of 398 samples and in sigma's in 79.6%. At an interior optimum with the efficient weight and m - k = 1,
    every |quasi-t| equals sqrt(J) (an AR(2) auxiliary in the first design): they do not say which score fails; the
    printed line takes the size from the t and says so when they differ (a bound, no convergence). Read the quasi-t
    after J and name the score that is not reproduced. To find the feature, match subsets of the scores: the score
    whose removal stops J from rejecting points at it (in that AR(2) design, dropping the lag-2 score gave the
    largest J p-value in 119 of 119 samples). Refitting with a feature added can pass J for a wrong feature too (an
    MA(1) did in 49 of 119, the missing lag in 116): compare the candidates, do not stop at the first that passes. emm and indirect_inference run on the same simulator and the same shocks are not independent
    routes: their agreement does not confirm a number (reporting.cross_check takes routes that can disagree)."""
    out = _emm(simulate, shocks, y, aux_loglik, rho0, theta0, theta, aux_score, sim_args, aux_args, names, aux_names,
               hac_lags, kernel, starts, bounds, alpha, show)
    return _quiet.tell(out, show, "estimation.emm")


def _emm(simulate, shocks, y, aux_loglik, rho0, theta0, theta, aux_score, sim_args, aux_args, names, aux_names,
         hac_lags, kernel, starts, bounds, alpha, show, rank_test=True):
    """The body of emm. rank_test=False (v2.12.20, the refits of sim_bootstrap): the Cragg-Donald test of the
    Jacobian is not run (85% to 90% of the time of a refit); rank_stat and rank_p are NaN and identification rests
    on the other checks (an invertible M'WM, no zero column, a root when m = k)."""
    from reporting import SKILL_VERSION, _finding, _print_findings
    if kernel not in ("parzen", "bartlett"):
        raise ValueError("kernel must be 'parzen' or 'bartlett'")
    rho0 = np.atleast_1d(np.asarray(rho0, float)).copy()
    k = len(rho0)
    names = list(names) if names is not None else [f"rho{j}" for j in range(k)]
    if len(names) != k:
        raise ValueError("names must have one entry per structural parameter")
    if (theta is None) == (theta0 is None):
        raise ValueError("pass theta0 (starting values: the auxiliary model is fitted here by mle) or theta (an "
                         "auxiliary estimate you already have), one of the two")
    if bounds is not None and len(bounds) != k:
        raise ValueError("bounds must have one (low, high) pair per structural parameter")
    lo = np.array([-np.inf if bounds is None or b is None or b[0] is None else b[0]
                   for b in (bounds or [None] * k)], float)
    hi = np.array([np.inf if bounds is None or b is None or b[1] is None else b[1]
                   for b in (bounds or [None] * k)], float)
    y = np.asarray(y, float)
    if not np.all(np.isfinite(y)):
        raise ValueError("y has NaN or inf: the auxiliary likelihood needs complete data")
    warns = []

    def ll(th, data):
        return np.asarray(aux_loglik(th, data, *aux_args), float)

    # 1. the auxiliary estimate
    aux = None
    if theta is None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            aux = mle(lambda th: ll(th, y), theta0, names=aux_names, cov_type="sandwich",
                      score=None if aux_score is None else (lambda th: np.asarray(aux_score(th, y, *aux_args), float)),
                      alpha=alpha)
        if not aux["converged"]:
            raise ValueError("the auxiliary model did not converge by mle ("
                             + "; ".join(str(c.message) for c in caught if issubclass(c.category, UserWarning)
                                         and not issubclass(c.category, RuntimeWarning))
                             + "): fit it yourself (other starting values, a reparametrization that keeps it "
                             "inside its domain) and pass theta=, or simplify the auxiliary model")
        th_aux = aux["params"].to_numpy()
    else:
        th_aux = np.atleast_1d(np.asarray(theta, float)).copy()
    m = len(th_aux)
    aux_names = list(aux_names) if aux_names is not None else [f"theta{j}" for j in range(m)]
    if len(aux_names) != m:
        raise ValueError("aux_names must have one entry per auxiliary parameter")
    if m < k:
        raise ValueError(f"the auxiliary model has {m} parameters for {k} structural ones: the order condition "
                         "m >= k fails; use a richer auxiliary model")

    # 2. scores of the auxiliary model, on the data and on any simulated series
    if aux_score is not None:
        def scores(data):
            S = np.asarray(aux_score(th_aux, data, *aux_args), float)
            return S[:, None] if S.ndim == 1 else S
    else:
        h_aux = _stable_steps(lambda th: ll(th, y)[:, None], th_aux, th_aux if theta0 is None else
                              np.atleast_1d(np.asarray(theta0, float)))

        def scores(data):
            with np.errstate(all="ignore"):
                return _obs_scores(lambda th: ll(th, data), th_aux, (), h_aux)
    Sd = scores(y)
    if Sd.ndim != 2 or Sd.shape[1] != m or not np.all(np.isfinite(Sd)):
        raise ValueError("the auxiliary scores on the data are not an n x m finite matrix: check aux_loglik (one "
                         "log density per observation) at theta and near it")
    n = Sd.shape[0]
    sd_s = Sd.std(0)
    if not np.all(sd_s > 0):
        raise ValueError(f"auxiliary score component(s) {np.flatnonzero(~(sd_s > 0)).tolist()} do not vary across "
                         "observations: that parameter does not enter the auxiliary likelihood")
    t_mean = np.sqrt(n) * Sd.mean(0) / sd_s
    if np.max(np.abs(t_mean)) > EMM_SCORE_TOL:
        j_ = int(np.argmax(np.abs(t_mean)))
        raise ValueError(f"the mean auxiliary score on the data is not zero at theta ({aux_names[j_]}: "
                         f"{t_mean[j_]:.3g} standard errors; limit {EMM_SCORE_TOL:g}): theta is not the maximizer of the "
                         "auxiliary likelihood, or it is on a boundary of its parameter space. Score matching "
                         "needs the first-order condition to hold on the data: maximize more tightly, or "
                         "reparametrize the auxiliary model so that its estimate is interior")
    lags = _lags_arg(hac_lags, n, Sd, kernel)
    try:
        and_S, and_L, and_rho, and_raw = _andrews_bandwidth(Sd, kernel)
    except ValueError:
        and_S, and_L, and_rho, and_raw = float("nan"), None, np.full(m, np.nan), None
    and_cap = and_L is not None and and_raw > and_L
    if and_cap and hac_lags == "andrews":
        warns.append(_andrews_capped(["the score of " + a for a in aux_names], and_rho, and_raw, and_L, True, kernel,
                                     _finding))
    I_op = _gmm_S(Sd, None, kernel, False)
    I_n = I_op if not lags else _gmm_S(Sd, lags, kernel, False)
    W, s_min, pd_ok = _gmm_inv(I_n)
    if not pd_ok:
        raise ValueError(f"the variance of the auxiliary scores is singular (smallest eigenvalue of its correlation "
                         f"matrix {s_min:.3g}): the auxiliary model has redundant parameters; drop or fix one")
    lags_auto = max(int(n ** 0.2) - 1, 1)
    ratio = float(np.max(np.diag(_gmm_S(Sd, lags_auto, "parzen", False)) / np.diag(I_op)))
    band, j_b, r_b, lags_w = _hac_band(Sd, lags, kernel, False)
    lags_cmp = lags_w
    if not lags and ratio > EMM_HAC_RATIO and not band:      # the short band sees it and the wide one is too noisy
        band, j_b, r_b, lags_cmp = True, int(np.argmax(np.diag(_gmm_S(Sd, lags_auto, "parzen", False))
                                                          / np.diag(I_op))), ratio, lags_auto
    if band:
        w_used = "outer product" if not lags else f"{kernel.capitalize()} variance with {lags} lags"
        warns.append(_finding(
            "warning", f"the auxiliary scores are serially correlated on the data beyond the weight used: a Parzen "
            f"HAC variance with {lags_cmp} lags is {r_b:.2f} times the {w_used} used as the weight (score of "
            f"{aux_names[j_b]}), so the standard errors are too small and J is not chi2 (the auxiliary model misses "
            "dynamics of the data)",
            "best, enrich the auxiliary model until its scores are not autocorrelated; otherwise pass "
            + (f"hac_lags='andrews' (Andrews' 1991 rule picks {and_L} lags from the AR(1) of each score here) or "
               if and_L is not None and not and_cap and and_L > (lags or 0) else "")
            + f"hac_lags={lags_w}"
            + (" and raise the lags until the standard errors stop changing (if the warning is still there, a "
               "score has long memory and only a richer auxiliary model removes it)"
               if 2 * (lags_w + 1) - 1 <= n // 4 else
               f", the last step that n = {n} allows: with those lags the comparison is no longer made (it would "
               "need more than n/4 lags), so no warning then does not mean the correlation is dealt with")
            + ". More lags improve the standard errors and do not guarantee them: with strong persistence they "
            "stay too small after the warning stops. hac_lags='auto' is the rule of Gallant and Tauchen for scores "
            "that are nearly uncorrelated: it corrects little when the correlation is strong"))
        if and_cap and hac_lags != "andrews":
            warns.append(_andrews_capped(["the score of " + a for a in aux_names], and_rho, and_raw, and_L, False,
                                         kernel, _finding))
    elif lags and not np.isfinite(r_b):
        warns.append(_finding(
            "notice", f"with hac_lags={lags} and n = {n} there is no room to check whether serial correlation "
            f"remains (the comparison would need {lags_w} lags, over n/4)",
            "do not read the absence of a warning as a check passed; more lags would only add noise: enrich the "
            "auxiliary model"))

    # 3. the search, from each starting value, with gmm's least squares and Jacobian (its inference is not used:
    # gmm takes the N simulated rows for the sample)
    def sim(r):
        return simulate(np.asarray(r, float), shocks, *sim_args)

    _check_fixed_shocks(sim, np.clip(rho0, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf)))

    def G_sim(r):
        return scores(np.asarray(sim(r), float))

    fits, errors = [], []
    for s in _as_starts(rho0, starts, lo, hi):
        try:
            x_, c_, D_, h_, q_ = _md_fit(G_sim, s, W, lo, hi, rho0, n)
            fits.append((s, {"params": x_, "converged": c_, "jacobian": D_, "h": h_, "objective": q_}))
        except ValueError as e:
            errors.append(str(e))
    if not fits:
        raise ValueError("the search failed from every starting value: " + errors[0])
    N = int(np.asarray(G_sim(fits[0][1]["params"])).shape[0])
    fac = 1.0 + n / N
    jv = lambda f: n * f["objective"] / fac
    conv_any = any(f["converged"] for _, f in fits)
    best = min((i for i, (_, f) in enumerate(fits) if f["converged"] or not conv_any),
               key=lambda i: fits[i][1]["objective"])
    fb = fits[best][1]
    rho, M, q = fb["params"], fb["jacobian"], fb["objective"]
    conv = bool(fb["converged"])
    df_j = m - k
    J = float(jv(fb))

    # 4. identification, then inference
    zero_cols = [names[j] for j in range(k) if not np.any(M[:, j])]
    if zero_cols or not rank_test:
        rank_stat = rank_p = float("nan")
    else:
        def G_checked(r):
            G = G_sim(r)
            if not np.all(np.isfinite(G)):
                raise ValueError("simulated scores not finite next to the estimate")
            return G
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rank_stat = float(_gmm_rank_test(G_checked, rho, None, fb["h"])[0])
            rank_p = float(stats.chi2.sf(rank_stat, m - k + 1))
        except ValueError:
            rank_stat = rank_p = float("nan")
    no_root = df_j == 0 and J > 1e-6
    V, inv_ok = _md_cov(M, W, I_n)
    V = V * fac / n
    identified = inv_ok and not zero_cols and not no_root and (bool(rank_p < ALPHA) or not rank_test)
    if not conv:
        warns.append(_finding("warning", "the search did not converge from any starting value",
                              "do not report these numbers: try other starting values (starts=), set bounds, or "
                              "check that the simulator is smooth in the parameters"))
    if zero_cols:
        warns.append(_finding(
            "warning", f"the mean simulated score does not change with {zero_cols} at the estimate (numerical "
            "derivative exactly 0): the simulator has discrete choices or thresholds (a criterion in steps), or "
            "those parameters do not affect the simulated series",
            "a derivative-based search does not fit a step criterion: smooth the simulator, or check that every "
            "parameter enters it; do not report these estimates"))
    elif no_root:
        warns.append(_finding(
            "warning", f"with as many auxiliary as structural parameters ({m}) the simulated score should be set "
            f"to zero exactly, but the criterion is {J:.3g} (in J units) at the estimate: the auxiliary score "
            "cannot be matched, so it does not identify every structural parameter (the order condition is "
            "necessary, not sufficient) or the search stopped at a bound",
            "do not report the estimates or standard errors: use an auxiliary model that records the features "
            "the structural parameters govern (e.g. GARCH terms for volatility dynamics)"))
    elif (rank_test and not (rank_p < ALPHA)) or not inv_ok:
        warns.append(_finding(
            "warning", f"the structural parameters may not be identified by this auxiliary model: the rank test "
            f"of the Jacobian does not reject rank < {k} (statistic {rank_stat:.3g}, p = {rank_p:.3g})",
            "do not report the estimates or standard errors: enrich the auxiliary model or fix a parameter"))
    if not identified:
        V = np.full((k, k), np.nan)
    tab = _table(rho, V, names, alpha)
    se = tab["se"].to_numpy()
    rows = [(s, f["params"], float(jv(f)), bool(f["converged"])) for s, f in fits]
    sf, flat = _starts_findings(rows, best, se, float(stats.chi2.ppf(1 - ALPHA, 1)), _finding, "this auxiliary model",
                                errors, starts is None and bool(np.any(rho0 == 0)))
    warns += sf
    if flat:                                 # two different answers fit the data equally: no standard errors
        identified = False
        V = np.full((k, k), np.nan)
        tab = _table(rho, V, names, alpha)
    # v2.12.2: after the standard errors are final, so that no finding quotes an SE that the result does not report
    if tab.attrs["no_se"]:                                   # v2.12.15
        warns.append(_finding("warning", *_no_se_text(tab.attrs["no_se"])))
    warns += _bound_findings(names, rho, tab["se"].to_numpy(), lo, hi, _finding)
    warns += _ci_bound_findings(names, tab, lo, hi, _finding)
    if rank_test and np.any(np.isfinite(tab["se"].to_numpy())):
        # v2.12.20 (EMM-01): no finding of the sample separates the intervals that miss (v2.12.18, M1), so it is said
        # for every fit with standard errors; the numbers are those of claude/medicoes-v2.12.20.md (dev repository)
        warns.append(_finding("notice", _EMM_ASYM_TEXT, _EMM_ASYM_ACTION))
    if df_j > 0 and identified:
        A = np.linalg.inv(M.T @ W @ M)
        dv = np.diag(fac * (I_n - M @ A @ M.T))
        with np.errstate(divide="ignore", invalid="ignore"):
            qt = np.where(dv > 1e-10 * np.diag(I_n), np.sqrt(n) * G_sim(rho).mean(0) / np.sqrt(np.abs(dv)), np.nan)
        j_p = float(stats.chi2.sf(J, df_j))
    else:
        qt = np.full(m, np.nan)
        j_p = None if df_j == 0 else float("nan")
    if df_j == 0:
        warns.append(_finding("notice", f"exactly identified ({m} auxiliary and {k} structural parameters): no "
                              "overidentifying restriction, so J tests nothing",
                              "to test the structural model, use an auxiliary model with more parameters"))
    if n / N > SIM_NOTICE:
        warns.append(_finding(
            "notice", f"simulation error is not negligible: N = {N} simulated rows for n = {n} data rows multiply "
            f"the variance by {fac:.3g} (standard errors {100 * (np.sqrt(fac) - 1):.1f}% larger than with a long "
            "simulation)", f"simulate more: N of at least {100 * n} keeps that under 0.5% (the factor is a "
            "first-order correction: with few simulated rows the standard errors are too small beyond it)"))
    if N < SIM_SHORT_N:
        warns.append(_finding(
            "warning", f"short simulation (N = {N} rows): the factor 1 + n/N is a first-order correction, and with "
            "few simulated rows the standard errors are still too small (in an AR(1) matched by an AR(2) score "
            "their spread over the mean SE was 1.20 with N = n = 200, 1.11 with N = 400 and 1.08 with N = n = 500, "
            "against 1.01 with N = 4000)", f"simulate at least {max(SIM_SHORT_N, 20 * n)} rows"))
    wtxt = "outer-product weight" if not lags else f"{kernel.capitalize()} HAC weight with {lags} lags"
    method = f"EMM (score of a {m}-parameter auxiliary model, {wtxt})"
    st = pd.DataFrame({"start": [r[0] for r in rows], "estimate": [r[1] for r in rows],
                       "j": [r[2] for r in rows], "converged": [r[3] for r in rows]})
    used = {"n": n, "N": N, "sim_factor": fac, "weight": "outer product" if not lags else "HAC",
            "hac_lags": lags, "kernel": kernel if lags else None, "starts": len(rows),
            "bounds": None if bounds is None else [tuple(b) if b is not None else None for b in bounds],
            "score_var_ratio": ratio, "theta_source": "mle" if aux is not None else "user",
            "hac_rule": None if hac_lags is None else (hac_lags if isinstance(hac_lags, str) else "user"),
            "andrews_bandwidth": and_S, "andrews_lags": and_L, "andrews_rho": [float(v) for v in and_rho],
            "band_check_lags": lags_cmp if band or np.isfinite(r_b) else None,
            "rank_test_alpha": ALPHA, "skill_version": SKILL_VERSION}
    out = {"estimand": "rho", "method": method, "params": pd.Series(rho, index=names), "table": tab,
           "cov": pd.DataFrame(V, index=names, columns=names), "j": J, "j_df": df_j, "j_p": j_p,
           "quasi_t": pd.Series(qt, index=aux_names), "theta": pd.Series(th_aux, index=aux_names), "aux": aux,
           "n": n, "N": N, "m": m, "k": k, "sim_factor": fac, "score_cov": I_n, "jacobian": M,
           "objective": float(q), "converged": conv, "starts": st, "rank_stat": rank_stat, "rank_p": rank_p,
           "used": used, "warnings": warns}
    if show:
        print(f"\n{method}: n = {n} data rows, N = {N} simulated rows (variance x {fac:.4g})")
        print("Auxiliary estimate (no structural meaning): "
              + ", ".join(f"{a} = {v:.5g}" for a, v in zip(aux_names, th_aux)))
        print(tab.to_string(float_format=lambda v: f"{v:.6g}"))
        if df_j > 0:
            print(f"J = {J:.4f}, df = {df_j}, p (right tail) = {j_p:.4f}   [tests the structural model through the "
                  "auxiliary one]")
            # v2.12.8 (R1 of the D/C triage): the old header read "|t| > 2: a feature the structural model misses";
            # with the model right, some |quasi-t| > 2 came out in 10.7% of samples while J rejected 4.5% (AR(1) with
            # an AR(3) auxiliary, n 500, N = 20n; claude/scripts/v2128/m1_quasi_t.log of the development repository)
            # review r1, S2-2: the parameters adjust to every score, so a missing feature shows in other scores (an AR(2)
            # fitted by an AR(1) with an AR(3) auxiliary: the largest |quasi-t| was the lag-2 score in 19.8% of samples,
            # sigma's in 79.6%; claude/scripts/v2128/m8_quasi_t_maespecificado.log)
            print(f"Quasi-t of each auxiliary score (which score the structural model fails to reproduce, not why: the "
                  f"parameters adjust to every score, so a missing feature can show in another one; |t| > 2 is not "
                  f"adjusted for looking at {m} of them): "
                  + ", ".join(f"{a} {v:.2f}" for a, v in zip(aux_names, qt)))
            line = _one_size_line(qt, df_j, "score")
            if line:
                print(line)
        print(f"Searches: {len(rows)} starting values, {sum(r[3] for r in rows)} converged; rank test of the "
              f"Jacobian (simulated draws): {rank_stat:.4g}, p = {rank_p:.4g}")
        _print_findings(warns)
    return out


def indirect_inference(simulate, shocks, y, statistic, rho0, cov=None, influence=None, cov_shocks=None,
                       hac_lags=None, kernel: str = "parzen", weight=None, sim_args=(), stat_args=(), names=None,
                       stat_names=None, starts=None, bounds=None, alpha: float = ALPHA, show: bool = True) -> dict:
    """Indirect inference (Gourieroux, Monfort and Renault 1993; Smith 1993): estimate a model that can be
    simulated by making statistics of its simulated data equal those of the observed data.

    Returns a dict (v2.12.0: keys exact):
      "estimand"   "rho"
      "method"     str, e.g. "Indirect inference (3 statistics, 10 simulated data sets, efficient weight)"
      "params"     Series of structural estimates, indexed by names
      "table"      DataFrame indexed by names, columns ["estimate", "se", "z", "p", "ci_low", "ci_high"]
      "cov"        DataFrame, covariance of the estimates, simulation factor included (NaN without a
                   covariance of the statistics, or when not identified)
      "j"          float, distance' V^-1 distance / (1 + n/N) with the efficient weight (None otherwise)
      "j_df"       int, m - k (statistics minus parameters; 0: no test)
      "j_p"        float, RIGHT-tail p-value chi2.sf(j, j_df) (None when j is None or j_df is 0; NaN when not
                   identified)
      "statistic"  Series, the statistics of the data, indexed by stat_names
      "simulated"  Series, their average over the simulated data sets at the estimate
      "distance_t" Series, (data - simulated) / its SE per statistic: what the model fails to reproduce
                   (NaN when j_p is None)
      "n", "N", "H", "m", "k"  data rows, simulated rows in all, simulated data sets, statistics, parameters
      "sim_factor" float, 1 + n/N (1 + 1/H with H sets of the size of the data; 1 + n mean(1/n_h) / H if they differ)
      "stat_cov"   ndarray m x m, covariance of the data statistics used (None when none was available)
      "jacobian"   ndarray m x k, d simulated statistics / d rho' at the estimate (the binding function's)
      "objective"  float, distance' W distance at the estimate
      "converged"  bool
      "starts"     DataFrame, one row per starting value: ["start", "estimate", "criterion", "converged"]
      "used"       dict, keys ["n", "N", "H", "sim_factor", "weight", "cov_source", "hac_lags", "kernel",
                   "starts", "bounds", "hac_rule", "andrews_bandwidth", "andrews_lags", "andrews_rho",
                   "band_check_lags", "cov_shocks_factor", "skill_version"]
      "warnings"   list of dicts with keys ["level", "message", "action"]

    show=False: a warning returned to the script's own call is still printed (_quiet.py).

    statistic(y, *stat_args) returns a vector: the estimates of an auxiliary model (an AR fitted by least
    squares, a regression), or chosen moments (variance, autocorrelations, kurtosis), which is the simulated
    method of moments (Duffie and Singleton 1993). simulate(rho, shock, *sim_args) returns one simulated data set
    from FIXED shocks; `shocks` is a list with one entry per simulated data set (H entries, each an array or a
    tuple of arrays drawn once). Simulated sets of the size of the data also reduce the small-sample bias of the
    statistic; one long set is allowed and does not.
    Covariance of the data statistics, needed for standard errors and for the efficient weight; one of:
    cov= (m x m, already divided by n, e.g. mle(...)["cov"] of the auxiliary fit with cov_type="sandwich");
    influence= (contributions of the observed data, one row per observation, whose mean is the statistic up to
    a constant; their variance, HAC with hac_lags (a number, "auto" or "andrews") and `kernel`, divided by the
    rows; a warning when they are
    serially correlated beyond the variance used, as moments of a time series are); cov_shocks= (a list of
    shock entries for data sets of the size of the data: the covariance of the statistic across them, simulated
    at the estimate, in two steps; the choice for moments of a time series. At least 20; a warning under the
    larger of 60 and 20 per statistic, since the inverse of an estimated covariance is too large; with the
    efficient weight and B sets for m statistics, B > m + 2, J is divided by (B - 1) / (B - m - 2) and the
    covariance of the estimates multiplied by it (v2.12.1, "used"["cov_shocks_factor"]), which corrects the
    average but not the extra spread a noisy weight gives the estimate. From that size up the inference was close
    to nominal (v2.12.18: an AR(1) matched by its first 2, 4, 8 and 12 autocorrelations, n 500 and 2000,
    B at the size of the warning, twice it and 1000, 10 simulated sets, 1000 samples per cell: the 95% interval
    covered 93% to 96%, the mean standard error was 0.96 to 1.04 of the spread of the estimates and J rejected
    3.8% to 6.6% at 5%; over the 24 cells J rejected 5.5%, more than 5% by more than the simulation error, and at
    the size of the warning the interval covered 94.0% with a mean standard error 0.97 of the spread).
    With none, only the estimates are returned (standard errors NaN, a warning).
    weight: the inverse of that covariance by default (efficient; J available); another positive definite matrix
    gives sandwich standard errors and no J.
    Inference: cov = (B'WB)^-1 B'W V W B (B'WB)^-1 (1 + n/N), B the Jacobian. m >= k is necessary, not sufficient:
    the search runs from rho0 and from `starts` (default 0.75 rho0 and 1.25 rho0; a zero component moves to -0.25
    and 0.25); standard errors are NaN, with a warning, when B has deficient rank, a zero column, m = k and the
    distance is not zero, or two starts end at different parameters with the same criterion (within 3.84 with
    the efficient weight). There is no rank test here: weak identification shows as very wide intervals, and the
    starts may agree; starts near each other do not find a second answer far away (the non-invertible twin of
    a moving average). A statistic computed by an optimizer needs a tight tolerance, or its noise becomes a
    distance. With m - k = 1 every distance_t has the same size (sqrt(J) at an interior optimum with the efficient
    weight): it does not say which statistic fails.
    As in emm, a notice (v2.12.1) names a parameter whose normal interval passes one of its bounds. In "used"
    (v2.12.1): hac_rule, andrews_bandwidth, andrews_lags and band_check_lags as in emm, from influence= (None or
    NaN otherwise); cov_shocks_factor is (B - 1) / (B - m - 2) with cov_shocks= and the efficient weight, else 1.
    Reading distance_t (v2.12.8): it says which statistic the structural model fails to reproduce, not why (the
    parameters adjust to every statistic, so a missing feature can show in another one), and it is not adjusted
    for looking at m statistics (emm's quasi-t: some |t| above 2 in 10.7% of samples of a right model while J
    rejected 4.5%; with a wrong model the largest |quasi-t| was the missing feature's in 19.8%). With m - k = 1 the
    sqrt(J) size holds only at an interior optimum with the efficient weight (with cov_shocks= the t are about
    sqrt(J times cov_shocks_factor)); the printed line takes the size from the t. To find the feature, match subsets
    of the statistics and compare the candidates, as in emm. emm and indirect_inference run on the same simulator and the same shocks are not
    independent routes: their agreement does not confirm a number (reporting.cross_check takes routes that can
    disagree)."""
    from reporting import SKILL_VERSION, _finding, _print_findings
    if kernel not in ("parzen", "bartlett"):
        raise ValueError("kernel must be 'parzen' or 'bartlett'")
    rho0 = np.atleast_1d(np.asarray(rho0, float)).copy()
    k = len(rho0)
    names = list(names) if names is not None else [f"rho{j}" for j in range(k)]
    if len(names) != k:
        raise ValueError("names must have one entry per structural parameter")
    if sum(v is not None for v in (cov, influence, cov_shocks)) > 1:
        raise ValueError("pass at most one of cov, influence and cov_shocks")
    if not isinstance(shocks, list) or len(shocks) < 1:
        raise ValueError("shocks must be a list with one entry per simulated data set, e.g. "
                         "[rng.standard_normal(n) for _ in range(10)]; for one long simulation, a list with one entry")
    if bounds is not None and len(bounds) != k:
        raise ValueError("bounds must have one (low, high) pair per structural parameter")
    lo = np.array([-np.inf if bounds is None or b is None or b[0] is None else b[0]
                   for b in (bounds or [None] * k)], float)
    hi = np.array([np.inf if bounds is None or b is None or b[1] is None else b[1]
                   for b in (bounds or [None] * k)], float)
    y = np.asarray(y, float)
    warns = []

    def stat(data):
        return np.atleast_1d(np.asarray(statistic(data, *stat_args), float))

    def sim(r, sh):
        return np.asarray(simulate(np.asarray(r, float), sh, *sim_args), float)

    b_data = stat(y)
    m = len(b_data)
    if b_data.ndim != 1 or not np.all(np.isfinite(b_data)):
        raise ValueError("statistic(y) must return a finite vector")
    stat_names = list(stat_names) if stat_names is not None else [f"stat{j}" for j in range(m)]
    if len(stat_names) != m:
        raise ValueError("stat_names must have one entry per statistic")
    if m < k:
        raise ValueError(f"{m} statistics for {k} parameters: the order condition m >= k fails; add statistics")
    n = y.shape[0]
    H = len(shocks)
    r_in = np.clip(rho0, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))
    sizes = [_check_fixed_shocks(lambda r, sh=sh: sim(r, sh), r_in).shape[0] for sh in shocks]
    N = int(sum(sizes))
    # the simulated statistic is the plain mean over the H sets, so its variance is V n mean(1/n_h) / H
    fac = 1.0 + n / N if len(set(sizes)) == 1 else 1.0 + n * float(np.mean(1.0 / np.asarray(sizes, float))) / H

    def b_sim(r, sets=None):
        return np.array([stat(sim(r, sh)) for sh in (shocks if sets is None else sets)])

    def dist(r):
        B = b_sim(r)
        if B.shape != (H, m):
            raise ValueError("statistic returned vectors of different lengths on the data and on simulated data")
        return b_data - B.mean(0)

    # covariance of the data statistics
    def V_boot(r):
        B = []
        for sh in cov_shocks:
            d = sim(r, sh)
            if d.shape[0] != n:
                raise ValueError(f"a data set simulated from cov_shocks has {d.shape[0]} rows and the data {n}: "
                                 "the covariance of the statistic depends on the sample size; draw shocks for n rows")
            B.append(stat(d))
        B = np.array(B)
        if not np.all(np.isfinite(B)):
            raise ValueError("the statistic is NaN or inf on a data set simulated from cov_shocks")
        return np.atleast_2d(np.cov(B.T))

    lags, and_S, and_L, band_lags, f_cs, and_rho = None, float("nan"), None, None, 1.0, None
    if cov is not None:
        V, src = np.atleast_2d(np.asarray(cov, float)), "cov"
        if V.shape != (m, m):
            raise ValueError(f"cov must be {m} x {m}, the covariance of the statistic (already divided by n)")
        if not np.all(np.isfinite(V)) or not np.allclose(V, V.T, rtol=1e-8, atol=1e-12 * np.max(np.abs(V))):
            raise ValueError("cov must be a finite symmetric matrix")
    elif influence is not None:
        Fi = np.asarray(influence, float)
        Fi = Fi[:, None] if Fi.ndim == 1 else Fi
        if Fi.ndim != 2 or Fi.shape[1] != m or not np.all(np.isfinite(Fi)):
            raise ValueError(f"influence must be a finite matrix with {m} columns, one row per observation")
        if Fi.shape[0] > n:
            raise ValueError(f"influence has {Fi.shape[0]} rows and the data {n}: pass the contributions of the "
                             "observed data, one row per observation (rows of a simulated series would divide the "
                             "variance by its length, not by n)")
        if Fi.shape[0] < 0.9 * n:
            warns.append(_finding(
                "warning", f"influence has {Fi.shape[0]} rows for n = {n} data rows: the variance of the statistic "
                "is divided by the rows of influence, so it is too large if the statistic uses every observation",
                "pass one row per observation (a few fewer when lags are lost), or pass cov="))
        lags = _lags_arg(hac_lags, Fi.shape[0], Fi, kernel)
        try:
            and_S, and_L, and_rho, and_raw = _andrews_bandwidth(Fi, kernel)
            and_rho = [float(v) for v in and_rho]
        except ValueError:
            and_S, and_L, and_rho, and_raw = float("nan"), None, [float("nan")] * m, None
        and_cap = and_L is not None and and_raw > and_L
        if and_cap and hac_lags == "andrews":
            warns.append(_andrews_capped(["the contribution of " + s_ for s_ in stat_names], and_rho, and_raw, and_L,
                                         True, kernel, _finding))
        V, src = _gmm_S(Fi, lags or None, kernel, True) / Fi.shape[0], "influence"
        band, j_b, r_b, lags_w = _hac_band(Fi, lags, kernel, True)
        band_lags = lags_w if band or np.isfinite(r_b) else None
        if lags and not np.isfinite(r_b):
            warns.append(_finding(
                "notice", f"with hac_lags={lags} and {Fi.shape[0]} rows there is no room to check whether serial "
                f"correlation remains (the comparison would need {lags_w} lags, over a quarter of the rows)",
                "do not read the absence of a warning as a check passed; more lags would only add noise: use "
                "cov_shocks= for moments of a time series"))
        if band:
            w_used = "plain variance" if not lags else f"{kernel.capitalize()} variance with {lags} lags"
            warns.append(_finding(
                "warning", f"the contributions in influence are serially correlated beyond the variance used: a "
                f"Parzen HAC variance with {lags_w} lags is {r_b:.2f} times the {w_used} (statistic "
                f"{stat_names[j_b]}), so the standard errors are too small and J is not chi2",
                "for moments of a time series use cov_shocks= (the covariance across simulated data sets needs "
                "no bandwidth); otherwise pass "
                + (f"hac_lags='andrews' (Andrews' 1991 rule picks {and_L} lags here) or "
                   if and_L is not None and not and_cap and and_L > (lags or 0) else "")
                + f"hac_lags={lags_w}"
                + (" and raise the lags until the standard errors stop changing"
                   if 2 * (lags_w + 1) - 1 <= Fi.shape[0] // 4 else
                   ", the last step these rows allow: with those lags the comparison is no longer made, so no "
                   "warning then does not mean the correlation is dealt with")
                + " (more lags improve the standard errors and do not guarantee them). hac_lags='auto' is a rule "
                "for scores that are nearly uncorrelated"))
            if and_cap and hac_lags != "andrews":
                warns.append(_andrews_capped(["the contribution of " + s_ for s_ in stat_names], and_rho, and_raw,
                                             and_L, False, kernel, _finding))
    elif cov_shocks is not None:
        if not isinstance(cov_shocks, list) or len(cov_shocks) < 20:
            raise ValueError("cov_shocks must be a list of at least 20 shock entries (100 or more is better)")
        V, src = V_boot(r_in), "cov_shocks"
        n_cs, need = len(cov_shocks), max(COV_SHOCKS_FEW, COV_SHOCKS_PER_STAT * m)
        if n_cs < need and weight is not None:
            warns.append(_finding(
                "notice", f"cov_shocks has {n_cs} data sets for {m} statistics: a covariance from so few is noisy, "
                "so the sandwich standard errors vary more from sample to sample (weight= does not invert it, so "
                "they are not biased the way the efficient weight's are)",
                f"{need} entries or more make them steadier"))
        elif n_cs < need:
            warns.append(_finding(
                "warning", f"cov_shocks has {n_cs} data sets for {m} statistics: the inverse of a covariance "
                "estimated from so few is too large, by (B - 1) / (B - m - 2) on average"
                + (f" ({(n_cs - 1) / (n_cs - m - 2):.3g} here). J is divided by that factor and the variance of the "
                   "estimates multiplied by it (v2.12.1), which corrects the average; the standard errors stay "
                   "short when the sets are few for the statistics, because the noisy weight also spreads the "
                   "estimate (after the correction, in two designs measured with 8 statistics and 20 to 60 sets: "
                   "standard errors 0.83 to 0.95 of the spread of the estimates and J rejecting 7% to 10% at 5%; with "
                   "4 statistics, within the simulation error)" if n_cs > m + 2 else
                   ", and with so few it cannot be corrected: the standard errors and J cannot be trusted at all"),
                f"pass at least {need} entries in cov_shocks (the larger of {COV_SHOCKS_FEW} and "
                f"{COV_SHOCKS_PER_STAT} per statistic), or fewer statistics"))
        if weight is None and n_cs > m + 2:
            # v2.12.1: E[S^-1] = (B - 1) / (B - m - 2) Sigma^-1 for a covariance S from B normal draws
            f_cs = (n_cs - 1) / (n_cs - m - 2)
    else:
        V, src = None, None
    if hac_lags is not None and influence is None:
        raise ValueError("hac_lags applies to influence=; with cov= or cov_shocks= the covariance is already given")

    def pd_inv(S, what):
        Wi, smin, ok = _gmm_inv(S)
        if not ok or not np.all(np.isfinite(Wi)):
            raise ValueError(f"{what} is not positive definite (smallest eigenvalue of its correlation matrix "
                             f"{smin:.3g}): statistics that are functions of each other, or too few data sets in "
                             "cov_shocks; drop a statistic")
        return Wi

    if V is not None and weight is not None:
        # a sandwich does not invert V: it only has to be a covariance (positive semidefinite, rank may be short)
        ev_v = np.linalg.eigvalsh((V + V.T) / 2)
        if not np.all(np.isfinite(ev_v)) or ev_v.min() < -1e-10 * max(ev_v.max(), np.finfo(float).tiny) \
                or not ev_v.max() > 0:
            raise ValueError("the covariance of the statistics is not positive semidefinite (smallest eigenvalue "
                             f"{ev_v.min():.3g}, largest {ev_v.max():.3g}): it is not a covariance matrix")
    if weight is not None:
        W = np.atleast_2d(np.asarray(weight, float))
        if W.shape != (m, m):
            raise ValueError(f"weight must be {m} x {m}")
        try:
            np.linalg.cholesky((W + W.T) / 2)
        except np.linalg.LinAlgError:
            raise ValueError("weight must be positive definite") from None
        wsrc = "user"
    elif V is not None:
        W, wsrc = pd_inv(V, "the covariance of the statistics"), "efficient"
    else:
        W, wsrc = np.eye(m), "identity"

    def search(Wm):
        fits_ = []
        errs_.clear()
        for s in _as_starts(rho0, starts, lo, hi):
            try:
                x_, c_, D_, h_, q_ = _md_fit(dist, s, Wm, lo, hi, rho0, 1.0)
                fits_.append((s, x_, q_, c_, D_))
            except ValueError as e:
                errs_.append(str(e))
        if not fits_:
            raise ValueError("the search failed from every starting value: " + errs_[0])
        any_c = any(f[3] for f in fits_)
        b_ = min((i for i, f in enumerate(fits_) if f[3] or not any_c), key=lambda i: fits_[i][2])
        return fits_, b_

    errs_ = []
    fits, best = search(W)
    if src == "cov_shocks":
        # the covariance at the first estimate gives the weight; the one at the second, the variance reported
        if weight is None:
            W = pd_inv(V_boot(fits[best][1]), "the covariance of the statistics across cov_shocks")
            fits, best = search(W)
        V = V_boot(fits[best][1])
    _, rho, q, conv, D = fits[best]
    Bj = -D                                                       # d simulated statistics / d rho'
    df_j = m - k
    efficient = wsrc == "efficient"
    crit = (lambda qv: qv / fac / f_cs) if efficient else (lambda qv: qv)
    J = float(crit(q)) if efficient else None

    zero_cols = [names[j] for j in range(k) if not np.any(D[:, j])]
    scale_q = float(b_data @ W @ b_data)
    no_root = df_j == 0 and (q / fac > 1e-6 if efficient else q > 1e-10 * max(scale_q, np.finfo(float).tiny))
    if V is not None:
        Vr, inv_ok = _md_cov(D, W, fac * V)
        Vr = Vr * f_cs
    else:
        _, inv_ok = _md_cov(D, W, np.eye(m))
        Vr = np.full((k, k), np.nan)
    identified = inv_ok and not zero_cols and not no_root
    if not conv:
        warns.append(_finding("warning", "the search did not converge from any starting value",
                              "do not report these numbers: try other starting values (starts=), set bounds, or "
                              "check that the simulated statistics are smooth in the parameters"))
    if zero_cols:
        warns.append(_finding(
            "warning", f"the simulated statistics do not change with {zero_cols} at the estimate (numerical "
            "derivative exactly 0): the simulator or the statistic has discrete steps, or those parameters do not "
            "affect the statistics",
            "choose statistics that respond to every parameter, or smooth the simulator; do not report these "
            "estimates"))
    elif no_root:
        warns.append(_finding(
            "warning", f"with as many statistics as parameters ({m}) the simulated statistics should equal the "
            "data's exactly, but a distance remains at the estimate: these statistics do not identify every "
            "parameter (the order condition is necessary, not sufficient), the model cannot reproduce one of them, "
            "the search stopped at a bound, or the statistic is itself noisy or in steps (computed by a numerical "
            "optimizer with a loose tolerance, or a count)",
            "do not report the estimates or standard errors: compare 'statistic' and 'simulated', use statistics "
            "that the parameters govern, and tighten the tolerance of any optimizer inside statistic()"))
    elif not inv_ok:
        warns.append(_finding(
            "warning", "the Jacobian of the simulated statistics has deficient rank at the estimate: some "
            "combination of the parameters does not move the statistics",
            "do not report the estimates or standard errors: add statistics or fix a parameter"))
    if not identified:
        Vr = np.full((k, k), np.nan)
    if V is None:
        warns.append(_finding(
            "warning", "no covariance of the data statistics was given: the estimates have no standard errors"
            + (" and the weight is the identity (the estimate then depends on the units of the statistics)"
               if weight is None else ""),
            "pass cov= (the covariance of the auxiliary estimates), influence= or cov_shocks="))
    tab = _table(rho, Vr, names, alpha)
    se = tab["se"].to_numpy()
    rows = [(f[0], f[1], float(crit(f[2])), bool(f[3])) for f in fits]
    # without the efficient weight the criterion has no chi2 scale: "as low" is then equal up to rounding
    gap = float(stats.chi2.ppf(1 - ALPHA, 1)) if efficient else max(1e-6 * rows[best][2], 1e-10 * scale_q)
    sf, flat = _starts_findings(rows, best, se, gap, _finding, "these statistics", errs_,
                                starts is None and bool(np.any(rho0 == 0)))
    warns += sf
    if flat:                                 # two different answers fit the data equally: no standard errors
        identified = False
        Vr = np.full((k, k), np.nan)
        tab = _table(rho, Vr, names, alpha)
    # v2.12.2: after the standard errors are final, so that no finding quotes an SE that the result does not report
    if tab.attrs["no_se"]:                                   # v2.12.15
        warns.append(_finding("warning", *_no_se_text(tab.attrs["no_se"])))
    warns += _bound_findings(names, rho, tab["se"].to_numpy(), lo, hi, _finding)
    warns += _ci_bound_findings(names, tab, lo, hi, _finding)
    b_hat = b_data - dist(rho)
    dt = np.full(m, np.nan)
    j_p = None
    if efficient and df_j > 0:
        j_p = float(stats.chi2.sf(J, df_j)) if identified else float("nan")
        if identified:
            A = np.linalg.inv(D.T @ W @ D)
            dv = np.diag(fac * (V - D @ A @ D.T))
            with np.errstate(divide="ignore", invalid="ignore"):
                dt = np.where(dv > 1e-10 * np.diag(V), (b_data - b_hat) / np.sqrt(np.abs(dv)), np.nan)
    if df_j == 0:
        warns.append(_finding("notice", f"exactly identified ({m} statistics, {k} parameters): no overidentifying "
                              "restriction, so there is no test of the model",
                              "to test the structural model, match more statistics than parameters"))
    elif not efficient and V is not None:
        warns.append(_finding("notice", "a weight other than the inverse covariance of the statistics: sandwich "
                              "standard errors and no J statistic", "omit weight= to test the model with J"))
    if fac - 1 > SIM_NOTICE + 1e-12:
        uneven = "" if len(set(sizes)) == 1 else (f" (sets of {min(sizes)} to {max(sizes)} rows: the statistic is "
                                                  "averaged over the sets, so the short ones count as much)")
        warns.append(_finding(
            "notice", f"simulation error is not negligible: {H} simulated data set(s) with {N} rows in all for "
            f"n = {n} multiply the variance by {fac:.3g}{uneven} (standard errors {100 * (np.sqrt(fac) - 1):.1f}% "
            "larger than with many simulated sets)",
            "use more simulated data sets of the size of the data: 10 or more keep that under 5%"))
    method = (f"Indirect inference ({m} statistics, {H} simulated data set{'s' if H > 1 else ''}, "
              f"{wsrc} weight)")
    st = pd.DataFrame({"start": [r[0] for r in rows], "estimate": [r[1] for r in rows],
                       "criterion": [r[2] for r in rows], "converged": [r[3] for r in rows]})
    used = {"n": n, "N": N, "H": H, "sim_factor": fac, "weight": wsrc, "cov_source": src, "hac_lags": lags,
            "kernel": kernel if lags else None, "starts": len(rows),
            "bounds": None if bounds is None else [tuple(b) if b is not None else None for b in bounds],
            "hac_rule": None if hac_lags is None else (hac_lags if isinstance(hac_lags, str) else "user"),
            "andrews_bandwidth": and_S, "andrews_lags": and_L, "andrews_rho": and_rho,
            "band_check_lags": band_lags,
            "cov_shocks_factor": f_cs, "skill_version": SKILL_VERSION}
    out = {"estimand": "rho", "method": method, "params": pd.Series(rho, index=names), "table": tab,
           "cov": pd.DataFrame(Vr, index=names, columns=names), "j": J, "j_df": df_j, "j_p": j_p,
           "statistic": pd.Series(b_data, index=stat_names), "simulated": pd.Series(b_hat, index=stat_names),
           "distance_t": pd.Series(dt, index=stat_names), "n": n, "N": N, "H": H, "m": m, "k": k,
           "sim_factor": fac, "stat_cov": V, "jacobian": Bj, "objective": float(q), "converged": bool(conv),
           "starts": st, "used": used, "warnings": warns}
    if show:
        print(f"\n{method}: n = {n}, N = {N} simulated rows (variance x {fac:.4g})")
        print(pd.DataFrame({"data": b_data, "simulated": b_hat, "t": dt}, index=stat_names)
              .to_string(float_format=lambda v: f"{v:.5g}"))
        print(tab.to_string(float_format=lambda v: f"{v:.6g}"))
        if j_p is not None:
            print(f"J = {J:.4f}, df = {df_j}, p (right tail) = {j_p:.4f}   [tests the structural model through the "
                  "statistics]")
            # v2.12.8 (R1 of the D/C triage; review r1, S2-1, S2-2 and S3-6): the same reading as emm's quasi-t, after J
            print(f"t = (data - simulated) / its SE: which statistic the structural model fails to reproduce, not why: "
                  f"the parameters adjust to every statistic, so a missing feature can show in another one; |t| > 2 is "
                  f"not adjusted for looking at {m} of them")
            line = _one_size_line(dt, df_j, "statistic")
            if line:
                print(line)
        print(f"Searches: {len(rows)} starting values, {sum(r[3] for r in rows)} converged")
        _print_findings(warns)
    return _quiet.tell(out, show, "estimation.indirect_inference")


# --- v2.12.20: bootstrap from the simulator for emm and indirect_inference ---------------------------------------
SIMBOOT_INTERVAL = "studentized"   # v2.12.20, M1 to M3 (claude/medicoes-v2.12.20.md of the development repository)
SIMBOOT_KINDS = ("percentile", "basic", "bias-corrected normal", "studentized")
SIMBOOT_FAIL_SHARE = 0.05    # sim_bootstrap warns when more than this share of the refits is lost
# review r1 of v2.12.20, S2-3: what sim_bootstrap(emm, ...) says every time
_SIMBOOT_EMM_TEXT = ("a bootstrap from the simulator is a partial remedy for emm: in stochastic volatility (persistence "
                     "0.9) through a GARCH(1,1)-t score its studentized interval covered the scale 89.4% (n = 1000, "
                     "396 samples) and 91.0% (n = 2000, 400 samples), against 84.1% and 86.8% for the asymptotic one; "
                     "the other parameters 96.2% to 98.3% (v2.12.20)")
_SIMBOOT_EMM_ACTION = ("report the studentized interval as checked by simulation and, for the scale of a persistent "
                       "latent variable, as still short of its nominal level")


def _sb_shape(x):
    """The structure of a shocks argument: nested sequences (length) down to the shape of each array."""
    if isinstance(x, (list, tuple)):
        return ("seq", len(x), tuple(_sb_shape(e) for e in x))
    return np.shape(x)


def _sb_refit(job):
    """One refit of sim_bootstrap (a module-level function, so that processes can run it)."""
    st, b, ss = job
    rng = np.random.default_rng(ss)
    a = dict(st["args"])
    sim_args = a.get("sim_args") or ()
    try:
        d = st["draw_data"](rng)
        y_b = np.asarray(a["simulate"](np.asarray(st["rho"], float), d, *sim_args), float)
        if y_b.shape[0] != st["n_rows"]:
            return ("size", f"draw_data gave a data set of {y_b.shape[0]} rows for {st['n_rows']} in y")
        sims = st["draw_sim"](rng)
        if _sb_shape(sims) != st["shocks_shape"]:
            return ("shape", "draw_sim gave shocks of another structure or size than args['shocks'] (" +
                    str(_sb_shape(sims))[:120] + " against " + str(st["shocks_shape"])[:120] + ")")
        a["y"], a["shocks"], a["rho0"], a["starts"], a["show"] = y_b, sims, st["rho"], [], False
        if st["kind"] == "emm":
            a["theta0"], a["theta"] = st["theta"], None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = _emm(**a, rank_test=False)
        else:
            if st["cov_shocks_n"]:
                a["cov_shocks"] = [st["draw_data"](rng) for _ in range(st["cov_shocks_n"])]
            elif st["stat_cov"] is not None:
                a["cov"], a["influence"], a["hac_lags"] = st["stat_cov"], None, None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = indirect_inference(**a)
    except Exception as e:                                   # a failed refit is counted, not hidden
        return ("error", f"{type(e).__name__}: {e}"[:200])
    est_b, se_b = f["params"].to_numpy(float), f["table"]["se"].to_numpy(float)
    if not f["converged"]:
        return ("not converged", None)
    if not np.all(np.isfinite(est_b)):
        return ("not finite", None)
    return ("ok", (est_b, se_b))


def _sb_intervals(rho, se, E, S, alpha):
    """The four intervals of sim_bootstrap from the kept refits E (B x k) and their standard errors S."""
    ql, qh = np.quantile(E, alpha / 2, axis=0), np.quantile(E, 1 - alpha / 2, axis=0)
    sd, bias = E.std(0, ddof=1), E.mean(0) - rho
    z = stats.norm.isf(alpha / 2)
    lo_t, hi_t = np.full(len(rho), np.nan), np.full(len(rho), np.nan)
    n_t = np.zeros(len(rho), int)
    for j in range(len(rho)):
        good = np.isfinite(S[:, j]) & (S[:, j] > 0)
        n_t[j] = int(good.sum())
        if good.sum() >= 20 and np.isfinite(se[j]) and se[j] > 0:
            t = (E[good, j] - rho[j]) / S[good, j]
            lo_t[j], hi_t[j] = rho[j] - np.quantile(t, 1 - alpha / 2) * se[j], rho[j] - np.quantile(t, alpha / 2) * se[j]
    return {"percentile": (ql, qh), "basic": (2 * rho - qh, 2 * rho - ql),
            "bias-corrected normal": (rho - bias - z * sd, rho - bias + z * sd), "studentized": (lo_t, hi_t)}, sd, bias, n_t


def sim_bootstrap(estimator, args: dict, draw_data, draw_sim, B: int = 399, seed: int = 0, alpha: float | None = None,
                  interval: str | None = None, procs: int = 1, show: bool = True) -> dict:
    """Bootstrap from the simulator (parametric bootstrap) for `emm` and `indirect_inference` (v2.12.20): simulate
    data sets at the estimate, estimate again on each, and read the interval from the spread of those estimates.

    Returns a dict (v2.12.20: keys exact):
      "estimand"   "rho"
      "method"     str, e.g. "Bootstrap from the simulator (emm, 199 refits, basic interval)"
      "table"      DataFrame indexed by the parameter names, columns ["estimate", "se", "bias", "ci_low", "ci_high",
                   "asym_ci_low", "asym_ci_high"]: the original estimate, the SD of the refits, their mean minus
                   the estimate, the interval chosen and the asymptotic one of the original fit
      "intervals"  DataFrame, the four intervals (MultiIndex columns: kind, "low"/"high"), for comparison only
      "draws"      ndarray (B_kept x k), the refits kept
      "fit"        the result of the original call (estimator(**args))
      "B", "B_kept"  refits asked for and kept
      "failures"   dict, refits lost by cause: "error", "not converged", "not finite"
      "used"       dict, keys ["estimator", "B", "B_kept", "seed", "alpha", "interval", "procs", "refit_starts",
                   "rank_test_in_refits", "cov_in_refits", "skill_version"]
      "warnings"   list of dicts with keys ["level", "message", "action"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    estimator is estimation.emm or estimation.indirect_inference, and args the dict of the arguments of the call
    (by name: simulate, shocks, y, aux_loglik or statistic, rho0 and the others). The function makes that call itself
    (show=False), so the estimate and the refits come from the same settings.
    draw_data(rng) returns the shocks of ONE data set of the size of y, so that simulate(rho, draw_data(rng),
    *sim_args) has as many rows as y (checked); draw_sim(rng) returns a new `shocks` argument for the estimator (a
    long draw for emm, a list of H entries for indirect_inference), with the structure and sizes of args["shocks"]
    (checked: a shorter simulation would be another estimator). rng is a numpy Generator. alpha=None takes the alpha
    of args (or 0.05), so that the bootstrap and the asymptotic intervals have the same level; two different alphas
    are refused. An original fit that did not converge is refused; a parameter without a standard error in the
    original fit (not identified there) gets no interval, with a warning; the warnings of the original fit are
    relayed as warnings. With emm, every call carries a notice that the remedy is partial (the coverage below).
    Each refit: data simulated at the estimate from fresh shocks, fresh simulation shocks, the search from the
    estimate only (starts=[]); in emm the auxiliary model refitted from the original auxiliary estimate and no rank
    test (it is most of the time of a fit, and the original fit has it); in indirect_inference with cov_shocks= the
    covariance is drawn again from fresh data-size shocks (draw_data), with cov= or influence= the original
    covariance of the statistics is kept (it cannot be recomputed from simulated data; the refits' standard errors
    then vary only with the Jacobian, and the studentized interval comes close to the basic one). With theta= in
    emm the refits fit the auxiliary model by mle from that theta, not by the route the user took to it. Refits that
    raise, do not converge or give NaN are left out and counted (a warning above 5%); refits without a standard error
    are left out of the studentized interval only, counted in used["studentized_refits"] (a notice above 5%).
    No interval here knows the bounds: a notice names a parameter whose interval passes one (the percentile one
    stays inside them), and a warning one whose refits pile on a bound.
    Interval (v2.12.20, measured before it was chosen; claude/medicoes-v2.12.20.md of the development repository):
    "studentized" (the default) is estimate - q(t) * se, t = (refit - estimate) / refit SE, with the quantiles of t
    at 1 - alpha/2 and alpha/2; "percentile", "basic" (2 estimate - the percentile limits) and "bias-corrected
    normal" are in "intervals" for comparison. In stochastic volatility through a GARCH(1,1)-t score (a = 0.9,
    s_w = 0.3, s_y = 1; 396 samples at n = 1000 and 400 at n = 2000, B = 399) the studentized interval covered a and s_w 96.2% to 98.3%, s_y 89.4% (n = 1000) and 91.0% (n = 2000), the asymptotic one of emm
    covered s_y 84.1% and 86.8%, and the percentile, basic and normal ones covered s_y only 43.5% to 71.2% (the
    refits spread less than the estimates do); in an AR(1) through emm and through indirect_inference, where the
    asymptotic interval is right, the studentized one covered 93.8% to 96.5%. So it is better than the asymptotic one and
    still short for the scale of a persistent latent variable: say so. B = 399 by default: with B = 199 the
    studentized interval covered 92.5% to 95.3% in those AR(1) designs and s_y 88.6% and 89.7%; with B = 99, 92.5%
    to 94.5% and 87.9% and 90.2%; a notice comes when B alpha / 2 is under 2.5. Time: a refit of emm in that model
    took a median of 1.0 s (n = 1000) and 1.8 s (n = 2000) on a GitHub Actions runner, so B = 399 is about 7 and 12
    minutes; procs= divides that.
    Seeds: np.random.SeedSequence(seed).spawn(B), one per refit (seed must be an integer), so the result is the same with any `procs`; in each
    refit draw_data is called first, then draw_sim, then draw_data again for the sets of cov_shocks. procs
    > 1 runs the refits in processes; the simulator, the statistic and the draw functions must then be importable
    (defined at the top of a module, not lambdas), and on Windows the script needs `if __name__ == "__main__":`.
    """
    from reporting import SKILL_VERSION, _finding, _print_findings
    import inspect
    if estimator is emm:
        kind = "emm"
    elif estimator is indirect_inference:
        kind = "indirect_inference"
    else:
        raise ValueError("estimator must be estimation.emm or estimation.indirect_inference (the function object)")
    if not isinstance(args, dict):
        raise ValueError("args must be a dict with the arguments of the call, by name")
    if not callable(draw_data) or not callable(draw_sim):
        raise ValueError("draw_data and draw_sim must be functions of a numpy Generator")
    B = int(B)
    if B < 50:
        raise ValueError("B must be at least 50 (the tails of an interval need the refits)")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer, so that the refits can be drawn again (review r1 of v2.12.20)")
    # review r1 of v2.12.20, S2-1: one alpha per analysis (SKILL.md section 4): the bootstrap's and the fit's
    a_alpha = args.get("alpha")
    if alpha is None:
        alpha = ALPHA if a_alpha is None else a_alpha
    elif a_alpha is not None and float(a_alpha) != float(alpha):
        raise ValueError(f"alpha = {alpha} here and alpha = {a_alpha} in args: one alpha per analysis, so that the "
                         "bootstrap interval and the asymptotic one have the same level; pass it once")
    alpha = float(alpha)
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    interval = SIMBOOT_INTERVAL if interval is None else interval
    if interval not in SIMBOOT_KINDS:
        raise ValueError(f"interval must be one of {SIMBOOT_KINDS}")
    if int(procs) < 1:
        raise ValueError("procs must be 1 or more")
    try:
        bound = inspect.signature(estimator).bind(**{k: v for k, v in args.items() if k != "show"})
    except TypeError as e:
        raise ValueError(f"args does not match the arguments of {kind}: {e}") from None
    bound.apply_defaults()
    a = dict(bound.arguments)
    a["show"], a["alpha"] = False, alpha
    fit = estimator(**a)
    if not fit["converged"]:                                     # review r1, S2-2
        raise ValueError(f"the original {kind} fit did not converge: there is no estimate to simulate at; make it "
                         "converge first (starts=, bounds, a smoother simulator)")
    names = list(fit["params"].index)
    rho = fit["params"].to_numpy(float)
    se = fit["table"]["se"].to_numpy(float)
    n_rows = int(np.asarray(a["y"]).shape[0])
    st = {"args": a, "rho": rho, "draw_data": draw_data, "draw_sim": draw_sim, "n_rows": n_rows, "kind": kind,
          "theta": fit["theta"].to_numpy(float) if kind == "emm" else None,
          "cov_shocks_n": len(a["cov_shocks"]) if kind != "emm" and a.get("cov_shocks") is not None else 0,
          "stat_cov": fit["stat_cov"] if kind != "emm" else None, "shocks_shape": _sb_shape(a["shocks"])}
    jobs = [(st, b, ss) for b, ss in enumerate(np.random.SeedSequence(seed).spawn(B))]
    if int(procs) == 1:
        res = [_sb_refit(j) for j in jobs]
    else:
        import pickle
        from concurrent.futures import ProcessPoolExecutor
        try:
            pickle.dumps(st)
        except Exception as e:
            raise ValueError(f"procs > 1 needs functions that can be sent to processes ({type(e).__name__}: {e}): "
                             "define simulate, the statistic or auxiliary likelihood and the draw functions at the "
                             "top of a module (not lambdas), or use procs=1") from None
        from concurrent.futures.process import BrokenProcessPool
        try:
            with ProcessPoolExecutor(int(procs)) as ex:
                res = list(ex.map(_sb_refit, jobs, chunksize=max(1, B // (4 * int(procs)))))
        except BrokenProcessPool as e:
            raise ValueError(f"the processes stopped ({e}): where processes start by importing the main script "
                             "(Windows, macOS, notebooks), the functions must live in a module that can be imported "
                             "and the call must be under `if __name__ == \"__main__\":`; or use procs=1") from None
    sizes = [r[1] for r in res if r[0] == "size"]
    if sizes:
        raise ValueError(sizes[0] + ": draw_data must return the shocks of one data set of the size of y")
    shapes = [r[1] for r in res if r[0] == "shape"]
    if shapes:                                                    # review r1, S2-5
        raise ValueError(shapes[0] + ": draw_sim must return shocks like the ones of the original call, or the "
                         "refits are another estimator (a shorter simulation has a larger simulation error)")
    kept = [r[1] for r in res if r[0] == "ok"]
    fail = {c: sum(r[0] == c for r in res) for c in ("error", "not converged", "not finite")}
    errs = [r[1] for r in res if r[0] == "error"]
    if len(kept) < 20:
        raise ValueError(f"only {len(kept)} of {B} refits gave an estimate ({fail}; first error: "
                         f"{errs[0] if errs else 'none'}): check that the model can be simulated and estimated near "
                         "the estimate, or set bounds")
    E = np.array([k_[0] for k_ in kept])
    S = np.array([k_[1] for k_ in kept])
    ivs, sd, bias, n_t = _sb_intervals(rho, se, E, S, alpha)
    # review r1, S2-2: not identified in the original fit (indirect_inference without a covariance of the statistics
    # has no standard errors by design: that is not a failure of identification)
    noid = ~np.isfinite(se) & (kind == "emm" or fit["stat_cov"] is not None)
    if np.any(noid):
        ivs = {k_: (np.where(noid, np.nan, l_), np.where(noid, np.nan, h_)) for k_, (l_, h_) in ivs.items()}
    lo, hi = ivs[interval]
    tab = pd.DataFrame({"estimate": rho, "se": sd, "bias": bias, "ci_low": lo, "ci_high": hi,
                        "asym_ci_low": fit["table"]["ci_low"].to_numpy(float),
                        "asym_ci_high": fit["table"]["ci_high"].to_numpy(float)}, index=names)
    allv = pd.DataFrame({(k_, side): v for k_, (l_, h_) in ivs.items() for side, v in (("low", l_), ("high", h_))},
                        index=names)
    warns = []
    lost = B - len(kept)
    if lost > SIMBOOT_FAIL_SHARE * B:
        warns.append(_finding(
            "warning", f"{lost} of {B} refits were lost ({fail['error']} raised an error, {fail['not converged']} "
            f"did not converge, {fail['not finite']} gave NaN" + (f"; first error: {errs[0]}" if errs else "") + "): "
            "the refits that fail are not a random part of the draws, so the interval may be too short",
            "look at why they fail (bounds, starting values, a simulator that breaks near the estimate) before "
            "reporting the interval; say how many were lost"))
    elif lost:
        warns.append(_finding("notice", f"{lost} of {B} refits were lost and left out ({fail})",
                              "say so when reporting the interval"))
    if np.any(noid):
        warns.append(_finding(
            "warning", "the original fit has no standard error for " + ", ".join(nm for nm, b_ in zip(names, noid) if b_)
            + " (its warnings give the cause), so no bootstrap interval is given for them",
            "do not report those estimates; act on the warnings of the original fit first"))   # review r2, S3-4
    nan_st = [nm for nm, v, b_ in zip(names, ivs["studentized"][0], noid) if not np.isfinite(v) and not b_]
    if interval == "studentized" and nan_st:
        warns.append(_finding(
            "warning", "the studentized interval needs the standard errors of the original fit and of at least 20 "
            "refits; it is NaN for "
            + ", ".join(nan_st), "use another interval (interval=) for those parameters"))
    short_t = [f"{nm} ({len(E) - c_} of {len(E)})" for nm, c_, b_ in zip(names, n_t, noid)
               if not b_ and nm not in nan_st and len(E) - c_ > SIMBOOT_FAIL_SHARE * len(E)]
    if interval == "studentized" and short_t:                    # review r1, S3-5
        warns.append(_finding(
            "notice", "refits without a standard error are left out of the studentized interval: " + ", ".join(short_t),
            "say so; those refits are not a random part of them"))
    if B * alpha / 2 < 2.5:                                      # review r1, S3-4
        warns.append(_finding(
            "notice", f"with B = {B} and alpha = {alpha:g} fewer than 2.5 refits lie beyond each limit on average: the "
            "limits are noisy", f"raise B (at least {int(np.ceil(5 / alpha))})"))
    for w in fit["warnings"]:                                     # review r1, S2-2: at their own level
        if w.get("level") == "warning":
            warns.append(_finding("warning", f"the original fit has a warning: {w['message'][:200]}",
                                  "read the warnings of the original fit ('fit'); the bootstrap does not remove them"))
    if kind == "emm":                                             # review r1, S2-3: a partial remedy, every time
        warns.append(_finding("notice", _SIMBOOT_EMM_TEXT, _SIMBOOT_EMM_ACTION))
    bnds = a.get("bounds") or [None] * len(rho)
    lo_b = np.array([np.nan if b_ is None or b_[0] is None else b_[0] for b_ in bnds], float)
    hi_b = np.array([np.nan if b_ is None or b_[1] is None else b_[1] for b_ in bnds], float)
    piled = [nm for j, nm in enumerate(names)
             if (np.isfinite(lo_b[j]) and np.mean(E[:, j] <= lo_b[j] + 1e-8 * (1 + abs(lo_b[j]))) > 0.05)
             or (np.isfinite(hi_b[j]) and np.mean(E[:, j] >= hi_b[j] - 1e-8 * (1 + abs(hi_b[j]))) > 0.05)]
    if piled:
        warns.append(_finding(
            "warning", f"more than 5% of the refits of {piled} end on a bound: near a bound the bootstrap "
            "intervals are not valid either (Andrews 2000)",
            "report the bound as binding; the interval of that parameter is not a 95% interval"))
    for j, nm in enumerate(names):                                # review r1, S2-4
        if nm in piled or noid[j]:
            continue
        sides = [f"{sd_} bound {b_:g}" for sd_, b_, crossed in
                 (("lower", lo_b[j], np.isfinite(lo_b[j]) and np.isfinite(lo[j]) and lo[j] < lo_b[j]),
                  ("upper", hi_b[j], np.isfinite(hi_b[j]) and np.isfinite(hi[j]) and hi[j] > hi_b[j])) if crossed]
        if sides:
            warns.append(_finding(
                "notice", f"the {interval} interval of {nm} [{lo[j]:.6g}, {hi[j]:.6g}] passes its "
                + " and ".join(sides) + f": the {interval} interval does not know the bound",
                "report it cut at the bound, which does not change its coverage, and say so; do not swap in the "
                "percentile interval: it stays inside the bounds but covered much less where it was measured "
                "(v2.12.20, stochastic volatility: a 52% to 70%, s_y 44% to 57%, against 89% to 98% for the studentized one)"))                                       # review r2 of v2.12.20, S2-1
    method = f"Bootstrap from the simulator ({kind}, {B} refits, {interval} interval)"
    used = {"estimator": kind, "B": B, "B_kept": len(kept), "seed": seed, "alpha": alpha, "interval": interval,
            "procs": int(procs), "refit_starts": "the estimate only",
            "studentized_refits": dict(zip(names, (int(c_) for c_ in n_t))), "rank_test_in_refits": False if kind == "emm"
            else None, "cov_in_refits": None if kind == "emm" else ("cov_shocks drawn again" if st["cov_shocks_n"]
                                                                   else ("original" if st["stat_cov"] is not None
                                                                         else None)),
            "skill_version": SKILL_VERSION}
    out = {"estimand": "rho", "method": method, "table": tab, "intervals": allv, "draws": E, "fit": fit, "B": B,
           "B_kept": len(kept), "failures": fail, "used": used, "warnings": warns}
    if show:
        print(f"\n{method}: {len(kept)} of {B} refits kept; seed {seed}")
        print(tab.to_string(float_format=lambda v: f"{v:.6g}"))
        _print_findings(warns)
    return _quiet.tell(out, show, "estimation.sim_bootstrap")
