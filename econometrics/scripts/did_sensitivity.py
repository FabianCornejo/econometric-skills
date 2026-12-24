"""
Sensitivity of an event study to violations of parallel trends (Rambachan & Roth, 2023, "A More Credible Approach
to Parallel Trends", Review of Economic Studies 90(5): 2555-2591), v2.10.0.

A pre-trend test that does not reject is weak evidence (Roth, 2022): it has little power against the violations
that matter. The question this module answers is the one the test cannot: how large a violation of parallel
trends would overturn the result? The answer is a robust confidence interval for each size of violation and the
breakdown value, the smallest size at which the interval includes zero.

Two restrictions on the post-treatment violation delta_post, given the pre-period coefficients (= delta_pre under
no anticipation):
  relative magnitudes (Delta^RM(Mbar)) : no post-period change in delta larger than Mbar times the largest
                                         pre-period change between consecutive periods. Mbar = 1: the post
                                         violation is no worse than the worst pre-period one.
  smoothness (Delta^SD(M))             : the slope of delta changes by at most M per period (second differences
                                         bounded by M). M = 0: the violation is exactly the linear extrapolation of
                                         the pre-trend. M is in the units of the coefficients per period squared.

Functions
---------
honest_did(betahat, sigma, n_pre, n_post, restriction, M, l_vec, alpha)
                                 robust CIs over a grid of M (or Mbar), the CI under parallel trends, the identified
                                 set, the breakdown value; findings with level and action
honest_did_from(res, restriction, e, ...)
                                 the same from causal.att_gt(base_period="universal") or causal.event_study(
                                 bin_endpoints=False): takes the coefficients and their covariance, checks the base

Methods (the defaults of the R package HonestDiD 0.2.8, MIT licence, by Rambachan and Roth; the inference code
here is adapted from it, with the attribution its licence asks for):
  relative magnitudes -> the conditional test of Andrews, Roth & Pakes with the least-favorable hybrid ("C-LF",
                         first-stage size kappa = alpha/10, critical value from 1000 simulations), inverted over a
                         grid of 1000 points in +-20 SE(theta); hybrid="ARP" gives the purely conditional test.
  smoothness          -> the fixed-length CI (FLCI) of Armstrong & Kolesar: the affine estimator with the shortest
                         CI under the worst-case bias. Here it is computed as one smooth convex problem (the bias is
                         the L1 norm of the second-difference representation of the weights; the half-length is the
                         perspective of the folded-normal quantile), not by the package's search over the SD bound;
                         the folded-normal quantile is exact, where the package uses 10^6 draws.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
import _console  # noqa: F401  (Windows-safe console output, see _console.py)
import _quiet

_RESTRICTIONS = ("relative_magnitude", "smoothness")
_LP_OPTS = {"presolve": True}


def _sv():
    from reporting import SKILL_VERSION
    return SKILL_VERSION


# ------------------------------------------------------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------------------------------------------------------
def _lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None):
    """linprog (HiGHS) with free variables by default; returns the scipy result."""
    n = len(c)
    if bounds is None:
        bounds = [(None, None)] * n
    return optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs",
                            options=_LP_OPTS)


def _norminvp(p, lo, hi):
    """p-quantile of a standard normal truncated to [lo, hi] (the package uses TruncatedNormal::norminvp). Inverted
    in closed form on the log scale (scipy.special.log_ndtr and its inverse ndtri_exp), on the lower tail when lo < 0
    and on the upper tail (by symmetry) when lo >= 0, so far tails keep their precision."""
    from scipy.special import log_ndtr, ndtri_exp
    lo, hi = float(lo), float(hi)
    if not lo < hi:
        return lo
    if lo >= 0:                     # right tail: x = -ndtri_exp(log S(x)), S = survival = Phi(-x)
        sa, sb = log_ndtr(-lo), log_ndtr(-hi)
        mass = sa + np.log1p(-np.exp(sb - sa)) if np.isfinite(sb) else sa
        target = np.logaddexp(sb, np.log1p(-p) + mass) if np.isfinite(sb) else np.log1p(-p) + mass
        x = -float(ndtri_exp(min(target, 0.0)))
    else:
        la, lb = log_ndtr(lo), log_ndtr(hi)
        mass = lb + np.log1p(-np.exp(la - lb)) if np.isfinite(la) else lb
        target = np.logaddexp(la, np.log(p) + mass) if np.isfinite(la) else np.log(p) + mass
        x = float(ndtri_exp(min(target, 0.0)))
    return float(min(max(x, lo), hi))


def folded_normal_quantile(p: float, mu: float) -> float:
    """p-quantile of |N(mu, 1)| (exact: root of Phi(c - mu) - Phi(-c - mu) = p).

    Returns a float (v2.10.0): c with P(|N(mu, 1)| <= c) = p; at mu = 0 it is z_{(1+p)/2}.
    Example (r = the result): r * sd is the half-length of a CI with worst-case bias mu * sd."""
    mu = abs(float(mu))
    # special.ndtr is the standard normal cdf (what stats.norm.cdf calls) without its per-call overhead
    f = lambda c: special.ndtr(c - mu) - special.ndtr(-c - mu) - p
    hi = mu + special.ndtri(p) + 10.0
    return float(optimize.brentq(f, 0.0, hi, xtol=1e-14, rtol=1e-14))


def _gamma(l: np.ndarray) -> np.ndarray:
    """Invertible matrix with l' as first row and unit vectors as the others: the unit vector of the LAST nonzero
    entry of l is left out (the pivot choice of the reduced row echelon form used by the R package)."""
    T = len(l)
    nz = np.nonzero(np.abs(l) > 0)[0]
    if not len(nz):
        raise ValueError("l_vec must have a nonzero entry")
    drop = nz[-1]
    rows = [l] + [np.eye(T)[j] for j in range(T) if j != drop]
    return np.vstack(rows)


# ------------------------------------------------------------------------------------------------------------------
# restrictions as A delta <= d (delta = (delta_pre, delta_post), the reference period dropped)
# ------------------------------------------------------------------------------------------------------------------
def _A_rm(K: int, T: int, Mbar: float, s: int, max_positive: bool) -> np.ndarray:
    """Delta^RM_{s,+/-}(Mbar): every first difference of delta (pre and post, with delta_0 = 0) is bounded in absolute
    value by the change at pre period s (s = -(K-1), ..., 0; the change from s-1 to s), times Mbar for the post ones;
    + or - fixes the sign of that change."""
    n = K + T + 1                                        # periods -K..T, index K is the reference 0
    At = np.zeros((K + T, n))
    for r in range(K + T):
        At[r, r:r + 2] = (-1.0, 1.0)
    v = np.zeros(n)
    v[K + s - 1:K + s + 1] = (-1.0, 1.0)
    if not max_positive:
        v = -v
    ub = np.vstack([np.tile(v, (K, 1)), np.tile(Mbar * v, (T, 1))])
    A = np.vstack([At - ub, -At - ub])
    A = A[np.einsum("ij,ij->i", A, A) > 1e-10]
    return np.delete(A, K, axis=1)


def _A_sd(K: int, T: int) -> np.ndarray:
    """Delta^SD(M): |second difference of delta| <= M at every period (delta_0 = 0)."""
    n = K + T + 1
    At = np.zeros((K + T - 1, n))
    for r in range(K + T - 1):
        At[r, r:r + 3] = (1.0, -2.0, 1.0)
    At = np.delete(At, K, axis=1)
    return np.vstack([At, -At])


def _idset_lp(A, d, beta, l, K, T):
    """Identified set of theta = l'tau_post when delta_pre = beta_pre and A delta <= d: [l'b_post - max l'delta_post,
    l'b_post - min l'delta_post]. Returns (lb, ub) or (nan, nan) when the restriction is incompatible with beta_pre."""
    c = np.r_[np.zeros(K), l]
    Aeq = np.hstack([np.eye(K), np.zeros((K, T))])
    lo = _lp(c, A, d, Aeq, beta[:K])
    hi = _lp(-c, A, d, Aeq, beta[:K])
    if lo.status != 0 or hi.status != 0:
        return np.nan, np.nan
    pt = float(l @ beta[K:])
    return pt + hi.fun, pt - lo.fun


def identified_set(betahat, n_pre: int, n_post: int, restriction: str, M: float, l_vec=None) -> tuple:
    """Population identified set of theta = l'tau_post when the coefficients equal betahat (no sampling error).

    Returns a tuple (v2.10.0): (lower, upper); (nan, nan) when the restriction cannot hold with these pre-period
    coefficients (e.g. smoothness with a small M and a clearly curved pre-trend).
    Example (r = the result): r[1] - r[0] is the width the restriction alone allows at M."""
    b = np.asarray(betahat, float)
    K, T = int(n_pre), int(n_post)
    l = _lvec(l_vec, T)
    if restriction == "smoothness":
        A = _A_sd(K, T)
        return _idset_lp(A, np.full(len(A), float(M)), b, l, K, T)
    if restriction != "relative_magnitude":
        raise ValueError(f"restriction must be one of {_RESTRICTIONS}")
    lows, highs = [], []
    for s in range(-(K - 1), 1):
        for pos in (True, False):
            A = _A_rm(K, T, float(M), s, pos)
            lb, ub = _idset_lp(A, np.zeros(len(A)), b, l, K, T)
            if np.isfinite(lb):
                lows.append(lb)
                highs.append(ub)
    if not lows:
        return np.nan, np.nan
    return min(lows), max(highs)


def _lvec(l_vec, T):
    if l_vec is None:
        l = np.zeros(T)
        l[0] = 1.0
        return l
    if isinstance(l_vec, str):
        if l_vec != "average":
            raise ValueError("l_vec must be None (first post period), 'average' or a vector of length n_post")
        return np.full(T, 1.0 / T)
    l = np.asarray(l_vec, float).ravel()
    if len(l) != T or not np.all(np.isfinite(l)) or not np.any(l != 0):
        raise ValueError(f"l_vec must have length n_post = {T}, be finite and not all zero")
    return l


# ------------------------------------------------------------------------------------------------------------------
# ARP conditional test (Andrews, Roth & Pakes), with nuisance parameters; adapted from HonestDiD (MIT)
# ------------------------------------------------------------------------------------------------------------------
_MAX_SUBSETS = 200_000


_SUBSET_BATCH = 20_000
_SOLVERS_RUN = set()              # "vertices" / "lp": how the eta programs of the current honest_did call were solved


def _dual_vertices(X, sd):
    """Vertices of the dual polytope {lam >= 0, sd'lam = 1, X'lam = 0} of the eta program (which does not depend on
    y): basic solutions on k+1 rows. Returns an array (n_vertices, M), or None when there are too many subsets to
    enumerate (then each eta is solved as a linear program).

    v2.11.3: the subsets are solved in batches (stacked determinants and linear systems) instead of one by one in a
    Python loop; the arithmetic of each subset is the same (the same LAPACK routines on the same matrix), so the
    vertices are the same. 184,756 subsets (4 pre and 10 post periods) took 2.4 s each time and now take about 0.4 s."""
    from itertools import combinations, islice
    from math import comb
    Mr, k = X.shape
    if comb(Mr, k + 1) > _MAX_SUBSETS:
        return None
    W = np.column_stack([sd, X])                       # M x (k+1)
    e1 = np.r_[1.0, np.zeros(k)]
    out = []
    subsets = combinations(range(Mr), k + 1)
    while True:
        S = np.array(list(islice(subsets, _SUBSET_BATCH)), dtype=np.intp).reshape(-1, k + 1)
        if not len(S):
            break
        WS = np.transpose(W[S], (0, 2, 1))             # (batch, k+1, k+1): rows sd', X' of each subset
        ok = np.abs(np.linalg.det(WS)) >= 1e-12 * np.prod(np.linalg.norm(WS, axis=1), axis=1)
        if not ok.any():
            continue
        lam = np.linalg.solve(WS[ok], e1[None, :, None])[:, :, 0]
        keep = np.all(lam >= -1e-12, axis=1)
        if keep.any():
            v = np.zeros((int(keep.sum()), Mr))
            np.put_along_axis(v, S[ok][keep], np.clip(lam[keep], 0, None), axis=1)
            out.append(v)
    if not out:
        return None
    V = np.unique(np.round(np.vstack(out), 14), axis=0)
    return V


def _eta_solver(K: int, T: int, restriction: str):
    """How the conditional test under relative magnitudes is expected to find eta, from the count of subsets:
    "vertices" (the dual vertices are enumerated once per (s, sign, Mbar) and each eta is a matrix product) or "lp"
    (too many subsets, comb(2T, T) > 200,000, that is 11 post periods or more: one linear program per grid point
    and per draw of the LF critical value, minutes per Mbar). None under smoothness (a fixed-length interval, no
    eta) and with one post period. honest_did reports what ran in used["eta_solver"]: an enumeration that finds no
    vertex (standard errors many orders of magnitude apart) also falls back to linear programs."""
    from math import comb
    if restriction != "relative_magnitude" or T == 1:
        return None
    A = _A_rm(K, T, 1.0, 0, True)
    rows = int((A[:, K:] != 0).any(axis=1).sum())
    return "lp" if comb(rows, T) > _MAX_SUBSETS else "vertices"


def _eta_lp(y, X, sd, V=None):
    """min eta s.t. y - X delta <= eta * sd = max over the dual vertices of v'y. Returns (eta, lambda (dual, >= 0),
    ok). With V (the vertices) it is a matrix product; otherwise a linear program (HiGHS)."""
    if V is not None:
        vals = V @ y
        j = int(np.argmax(vals))
        return float(vals[j]), V[j], True
    k = X.shape[1]
    c = np.r_[1.0, np.zeros(k)]
    A = -np.column_stack([sd, X])
    r = _lp(c, A, -y)
    if r.status != 0:
        return np.nan, None, False
    lam = -np.asarray(r.ineqlin.marginals, float)
    return float(r.fun), lam, True


def _lf_cv(X, sig, kappa, sims, rng, V=None):
    """Least-favorable critical value: the 1-kappa quantile of eta(xi), xi ~ N(0, sig) (ARP 2023, section 6.2)."""
    sd = np.sqrt(np.diag(sig))
    xi = rng.multivariate_normal(np.zeros(len(sd)), sig, size=sims, method="eigh")
    if X is None:
        eta = np.max(xi / sd, axis=1)
    elif V is not None:
        eta = np.max(xi @ V.T, axis=1)
    else:
        eta = np.array([_eta_lp(x, X, sd)[0] for x in xi])
    return float(np.nanquantile(eta, 1 - kappa))


def _max_program(sT, gam, sig, W, c):
    f = sT + (sig @ gam) / float(gam @ sig @ gam) * c
    Aeq = W.T
    beq = np.r_[1.0, np.zeros(Aeq.shape[0] - 1)]
    r = _lp(-f, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * len(f))
    return r


def _is_solution(c, tol, sT, gam, sig, W):
    r = _max_program(sT, gam, sig, W, c)
    ok = r.status == 0 and abs(c - (-r.fun)) <= tol
    return ok, r


def _vlo_vup_dual(eta, sT, gam, sig, W):
    """Truncation points by bisection over the dual vertex (ARP, Appendix D, Algorithm 1)."""
    tol_c, tol_eq = 1e-6, 1e-6
    sB = float(np.sqrt(gam @ sig @ gam))
    low0, high0 = min(-100.0, eta - 20 * sB), max(100.0, eta + 20 * sB)
    maxit, switch = 10000, 10
    ok, _ = _is_solution(eta, tol_eq, sT, gam, sig, W)
    if not ok:
        return eta, np.inf
    b = (sig @ gam) / float(gam @ sig @ gam)

    def shortcut(r):
        x = r.x
        num = float(x @ sT)
        num = 0.0 if abs(num) < np.finfo(float).eps ** 0.75 else num
        return num / (1 - float(x @ b))

    ok, r = _is_solution(high0, tol_eq, sT, gam, sig, W)
    if ok:
        vup = np.inf
    else:
        dif, it = 0.0, 1
        mid = shortcut(r)
        while True:
            ok, r = _is_solution(mid, tol_eq, sT, gam, sig, W)
            if ok or it >= maxit:
                break
            it += 1
            if it >= switch:
                dif = tol_c + 1
                break
            mid = shortcut(r)
        lo, hi = eta, mid
        while dif > tol_c and it < maxit:
            it += 1
            mid = (hi + lo) / 2
            if _is_solution(mid, tol_eq, sT, gam, sig, W)[0]:
                lo = mid
            else:
                hi = mid
            dif = hi - lo
        vup = mid
    ok, r = _is_solution(low0, tol_eq, sT, gam, sig, W)
    if ok:
        vlo = -np.inf
    else:
        dif, it = 0.0, 1
        mid = shortcut(r)
        while True:
            ok, r = _is_solution(mid, tol_eq, sT, gam, sig, W)
            if ok or it >= maxit:
                break
            it += 1
            if it >= switch:
                dif = tol_c + 1
                break
            mid = shortcut(r)
        lo, hi = mid, eta
        while dif > tol_c and it < maxit:
            mid = (lo + hi) / 2
            it += 1
            if _is_solution(mid, tol_eq, sT, gam, sig, W)[0]:
                hi = mid
            else:
                lo = mid
            dif = hi - lo
        vlo = mid
    return vlo, vup


def _vlo_vup_vertices(y, g, sig, V):
    """Truncation points of the dual approach in closed form over the dual vertices: with b_v = v'Sigma g / g'Sigma g
    and a_v = v'(y - b g'y) (= v's_T), the value max_v (a_v + b_v c) equals c exactly on [vlo, vup],
    vlo = max_{b_v < 1} a_v / (1 - b_v), vup = min_{b_v > 1} a_v / (1 - b_v). (The package finds the same points
    by bisection, with +-100 in the units of y standing for infinity.)"""
    sg = sig @ g
    gsg = float(g @ sg)
    bvec = V @ sg / gsg
    sT = y - sg / gsg * float(g @ y)
    avec = V @ sT
    tol = 1e-10
    lo = bvec < 1 - tol
    hi = bvec > 1 + tol
    vlo = float(np.max(avec[lo] / (1 - bvec[lo]))) if lo.any() else -np.inf
    vup = float(np.min(avec[hi] / (1 - bvec[hi]))) if hi.any() else np.inf
    return vlo, vup


def _cond_test(y, X, sig, alpha, hybrid, kappa, lf_cv, V=None):
    """ARP conditional test of E[y - X delta] <= 0 for some delta; returns True when it rejects."""
    M_, k = sig.shape[0], X.shape[1]
    sd = np.sqrt(np.diag(sig))
    eta, lam, ok = _eta_lp(y, X, sd, V)
    if not ok:
        return False
    if hybrid == "LF":
        mod = (alpha - kappa) / (1 - kappa)
        if eta > lf_cv:
            return True
    else:
        mod = alpha
    B = lam > 1e-6
    degenerate = int(B.sum()) != k + 1
    XB = X[B]
    full = XB.shape[0] > 0 and np.linalg.matrix_rank(XB) == min(XB.shape)
    if not full or degenerate:
        W = np.column_stack([sd, X])
        g = lam
        if V is not None:
            vlo, vup = _vlo_vup_vertices(y, g, sig, V)
        else:
            sT = (np.eye(len(y)) - np.outer(sig @ g, g) / float(g @ sig @ g)) @ y
            vlo, vup = _vlo_vup_dual(eta, sT, g, sig, W)
        s2 = float(g @ sig @ g)
        if abs(s2) < np.finfo(float).eps:
            return eta > 0
        sB = np.sqrt(s2)
        stat = eta / sB
        zlo = vlo / sB
        zup = (min(vup, lf_cv) if hybrid == "LF" else vup) / sB
    else:
        Bc = ~B
        sdB, sdBc = sd[B], sd[Bc]
        WB = np.column_stack([sdB, XB])
        WBinv = np.linalg.inv(WB)
        SB = np.eye(M_)[B]
        SBc = np.eye(M_)[Bc]
        GammaB = np.column_stack([sdBc, X[Bc]]) @ WBinv @ SB - SBc
        vB = (np.eye(1, B.sum())[0] @ WBinv @ SB)
        s2 = float(vB @ sig @ vB)
        sB = np.sqrt(s2)
        rho = GammaB @ sig @ vB / s2
        mm = (-GammaB @ y) / rho + float(vB @ y)
        vlo = np.max(mm[rho > 0]) if np.any(rho > 0) else -np.inf
        vup = np.min(mm[rho < 0]) if np.any(rho < 0) else np.inf
        zlo = vlo / sB
        zup = (min(vup, lf_cv) if hybrid == "LF" else vup) / sB
        stat = eta / sB
    if not (zlo <= stat <= zup):
        return False
    cval = max(0.0, _norminvp(1 - mod, zlo, zup))
    return bool(stat > cval)


def _test_nonuis(y, sig, A, d, alpha, hybrid, kappa, lf_cv):
    """One post period: conditional test with no nuisance parameter (max of the standardized moments)."""
    sAt = np.sqrt(np.diag(A @ sig @ A.T))
    At, dt = A / sAt[:, None], d / sAt
    mom = At @ y - dt
    j = int(np.argmax(mom))
    mx = mom[j]
    if hybrid == "LF":
        if mx > lf_cv:
            return True
        a = (alpha - kappa) / (1 - kappa)
    else:
        a = alpha
    gam = At[j]
    Ab = At - At[j][None, :]
    db = dt - dt[j]
    s2 = float(gam @ sig @ gam)
    sbar = np.sqrt(s2)
    c = sig @ gam / s2
    z = y - c * float(gam @ y)
    Ac = Ab @ c
    obj = np.divide(db - Ab @ z, Ac, out=np.full(len(db), np.nan), where=Ac != 0)
    vlo = np.max(obj[Ac < 0]) if np.any(Ac < 0) else -np.inf
    vup = np.min(obj[Ac > 0]) if np.any(Ac > 0) else np.inf
    mu = dt[j]
    q = mu + sbar * _norminvp(1 - a, (vlo - mu) / sbar, (vup - mu) / sbar)
    cval = max(0.0, q)
    return bool(mx + dt[j] > cval)


def _rm_grid_accept(b, sig, K, T, l, Mbar, alpha, hybrid, kappa, grid, sims, seed):
    """Acceptance over the grid for Delta^RM(Mbar): union over s and sign (each its own ARP test), as the package."""
    acc = np.zeros(len(grid), bool)
    k = 0
    for s in range(-(K - 1), 1):
        for pos in (True, False):
            k += 1
            todo = ~acc
            if not todo.any():
                return acc
            acc |= _rm_accept_s(b, sig, K, T, l, Mbar, s, pos, alpha, hybrid, kappa, grid, sims,
                                seed + 7919 * k, todo)
    return acc


def _rm_setup(sig, K, T, l, Mbar, s, pos, kappa, hybrid, sims, seed):
    A = _A_rm(K, T, Mbar, s, pos)
    d = np.zeros(len(A))
    if T == 1:
        rows = np.nonzero(A[:, -1] != 0)[0]
        A, d = A[rows], d[rows]
        lf = None
        if hybrid == "LF":
            lf = _lf_cv(None, A @ sig @ A.T, kappa, sims, np.random.default_rng(seed))
        return {"A": A, "d": d, "lf": lf}
    rows = np.nonzero((A[:, K:] != 0).any(axis=1))[0]
    G = _gamma(l)
    AGi = A[:, K:] @ np.linalg.inv(G)
    sigY = A @ sig @ A.T
    X = AGi[:, 1:]
    sR = sigY[np.ix_(rows, rows)]
    V = _dual_vertices(X[rows], np.sqrt(np.diag(sR)))
    _SOLVERS_RUN.add("lp" if V is None else "vertices")
    lf = None
    if hybrid == "LF":
        lf = _lf_cv(X[rows], sR, kappa, sims, np.random.default_rng(seed), V)
    return {"A": A, "d": d, "rows": rows, "a1": AGi[:, 0], "X": X, "sigY": sigY, "lf": lf, "V": V}


def _rm_test_theta(b, sig, K, T, l, st, theta, alpha, hybrid, kappa):
    if T == 1:
        y = b.copy()
        y[K] -= theta / l[0]
        return not _test_nonuis(y, sig, st["A"], st["d"], alpha, hybrid, kappa, st["lf"])
    Y = st["A"] @ b - st["d"]
    r = st["rows"]
    yT = (Y - st["a1"] * theta)[r]
    return not _cond_test(yT, st["X"][r], st["sigY"][np.ix_(r, r)], alpha, hybrid, kappa, st["lf"], st["V"])


def _rm_accept_s(b, sig, K, T, l, Mbar, s, pos, alpha, hybrid, kappa, grid, sims, seed, todo):
    st = _rm_setup(sig, K, T, l, Mbar, s, pos, kappa, hybrid, sims, seed)
    out = np.zeros(len(grid), bool)
    for i in np.nonzero(todo)[0]:
        out[i] = _rm_test_theta(b, sig, K, T, l, st, grid[i], alpha, hybrid, kappa)
    return out


def _rm_accepts_zero(b, sig, K, T, l, Mbar, alpha, hybrid, kappa, sims, seed, theta0=0.0):
    k = 0
    for s in range(-(K - 1), 1):
        for pos in (True, False):
            k += 1
            st = _rm_setup(sig, K, T, l, Mbar, s, pos, kappa, hybrid, sims, seed + 7919 * k)
            if _rm_test_theta(b, sig, K, T, l, st, theta0, alpha, hybrid, kappa):
                return True
    return False


# ------------------------------------------------------------------------------------------------------------------
# FLCI under Delta^SD(M)
# ------------------------------------------------------------------------------------------------------------------
def _flci(b, sig, K, T, l, M, alpha):
    """Shortest affine CI a'beta +- h with a_post = l, valid for every delta in Delta^SD(M).
    Write a = D'z with D the (K+T-1) x (K+T) second-difference matrix (delta_0 = 0 dropped): the worst-case bias over
    |D delta| <= M is M*||z||_1 (LP duality), and a'delta is bounded only if a is in the row space of D. The half-length
    s*cv(b/s), cv = folded-normal quantile, b = M||z||_1, s = sqrt(a' Sigma a), is the perspective of a convex
    function: minimized over z = z+ - z- (z+-, >= 0) with the linear constraint (D'z)_post = l."""
    sc = float(np.sqrt(l @ sig[K:, K:] @ l))       # work in units of SE(theta): scale equivariant
    sig = sig / sc ** 2
    M = M / sc
    D = _A_sd(K, T)[: K + T - 1]                    # one copy of the second differences
    Dt = D.T                                        # (K+T) x (K+T-1)
    n = Dt.shape[1]
    Ep = Dt[K:]                                      # post rows: (D'z)_post = l
    p = 1 - alpha
    # M = 0: minimum variance subject to the constraint (closed form by least squares in the null space)
    S = Dt.T @ sig @ Dt

    def halflen(x, grad=False):
        zp, zm = x[:n], x[n:]
        z = zp - zm
        Sz = S @ z
        s = float(np.sqrt(max(z @ Sz, 1e-300)))
        bias = M * float(np.sum(zp + zm))
        mu = bias / s
        c = folded_normal_quantile(p, mu)
        val = s * c
        if not grad:
            return val
        # dc/dmu from Phi(c - mu) - Phi(-c - mu) = p (implicit function); g = s*c(b/s)
        f1, f2 = stats.norm.pdf(c - mu), stats.norm.pdf(c + mu)
        dc = (f1 - f2) / (f1 + f2)
        g_b, g_s = dc, c - mu * dc
        ds_dz = Sz / s
        gz = g_s * ds_dz
        return val, np.r_[g_b * M + gz, g_b * M - gz]

    # start: minimum variance solution
    z0 = _min_var_z(S, Ep, l)
    x0 = np.r_[np.clip(z0, 0, None), np.clip(-z0, 0, None)]
    cons = [{"type": "eq", "fun": lambda x: Ep @ (x[:n] - x[n:]) - l, "jac": lambda x: np.hstack([Ep, -Ep])}]
    best = None
    if M == 0:
        best = x0
    else:
        starts = [x0]
        zb = _min_bias_z(Ep, l, n)
        if zb is not None:
            starts.append(np.r_[np.clip(zb, 0, None), np.clip(-zb, 0, None)])
            starts.append((starts[0] + starts[1]) / 2)
        vals = []
        for xs in starts:
            x = xs
            for _ in range(3):                       # restart from the last point: SLSQP can stop early
                r = optimize.minimize(lambda v: halflen(v, True), x, jac=True, method="SLSQP", constraints=cons,
                                      bounds=[(0, None)] * (2 * n), options={"maxiter": 1000, "ftol": 1e-15})
                x = r.x
            vals.append((halflen(x), x))
        best = min(vals, key=lambda t: t[0])[1]
    z = best[:n] - best[n:]
    a = Dt @ z
    a[K:] = l                                        # exact post weights
    s = float(np.sqrt(a @ sig @ a))
    bias = M * float(np.sum(np.abs(z)))
    h = s * folded_normal_quantile(p, bias / s) if s > 0 else 0.0
    h, s, bias = h * sc, s * sc, bias * sc
    est = float(a @ b)
    return {"lb": est - h, "ub": est + h, "a": a, "half_length": h, "sd": s, "max_bias": bias}


def _min_var_z(S, Ep, l):
    """argmin z'Sz s.t. Ep z = l (KKT system)."""
    n = S.shape[0]
    KKT = np.block([[2 * S, Ep.T], [Ep, np.zeros((Ep.shape[0], Ep.shape[0]))]])
    rhs = np.r_[np.zeros(n), l]
    sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
    return sol[:n]


def _min_bias_z(Ep, l, n):
    """argmin ||z||_1 s.t. Ep z = l (LP)."""
    c = np.ones(2 * n)
    r = _lp(c, A_eq=np.hstack([Ep, -Ep]), b_eq=l, bounds=[(0, None)] * (2 * n))
    if r.status != 0:
        return None
    return r.x[:n] - r.x[n:]


# ------------------------------------------------------------------------------------------------------------------
# public API
# ------------------------------------------------------------------------------------------------------------------
def honest_did(betahat, sigma, n_pre: int, n_post: int, restriction: str = "relative_magnitude", M=None,
               l_vec=None, alpha: float = 0.05, hybrid: str = "LF", grid_points: int = 1000, sims: int = 1000,
               seed: int = 0, breakdown: bool = True, n_clusters: int | None = None, pre_support: int | None = None,
               show: bool = True) -> dict:
    """Robust CIs for theta = l'tau_post when parallel trends may fail (Rambachan & Roth 2023).

    Returns a dict (v2.10.0: keys exact):
      "table"        DataFrame, one row per M, columns ["M", "lb", "ub", "excludes_zero", "id_lb", "id_ub", "method",
                     "restriction", "open_ends"]; M is Mbar for "relative_magnitude"; id_lb/id_ub = the population
                     identified set at the estimates (no sampling error); open_ends: the grid could not show where
                     the CI ends (the grid was widened, see used["grid"])
      "original"     dict, keys ["estimate", "se", "lb", "ub"]: the CI for theta under exact parallel trends
      "breakdown"    dict, keys ["value", "exists", "bracket", "note", "bound", "monotone"]: smallest M (Mbar) at
                     which the robust CI includes zero (NaN and exists False when it already includes zero at the
                     first M tried); bracket = [last M that excludes zero, first that includes it]; monotone False
                     when zero is excluded again at a larger M (possible for smoothness: the FLCI is not nested)
      "theta"        str, what is estimated ("first post period", "average of the post periods" or the weights)
      "used"         dict, keys ["restriction", "method", "hybrid", "kappa", "sims", "seed", "grid_points", "grid",
                     "grids", "alpha", "l_vec", "n_pre", "n_post", "n_clusters", "pre_support", "eta_solver",
                     "skill_version"]; "eta_solver" (Mbar): how the eta programs were solved, "vertices", or "lp"
                     when any of them was one linear program per grid point (always with 11 post periods or more:
                     minutes per Mbar), None otherwise; "grids" (Mbar):
                     per row, the grid's ends, step, and whether it was centred or widened; "pretrend_curvature" (M):
                     dict ["wald", "df", "p", "p_chi2", "reference", "n", "n_used", "support", "skipped"], Wald
                     test that the pre-period second differences are zero (F reference with n_used = min(n_clusters,
                     4 pre_support), v2.10.1; chi2 without n; p NaN and skipped when n_used <= df + 1 or support < 3)
      "warnings"     list of dicts with keys ["level", "message", "action"]
    Example (r = the result): r["breakdown"]["value"]; r["table"].loc[r["table"]["M"] == 1, ["lb", "ub"]]

    show=False: a warning returned to the script's own call is still printed (_quiet.py).

    betahat : event-study coefficients, the n_pre pre-period ones first (earliest first, the reference period left
              out) and then the n_post post-period ones; the coefficients must be relative to ONE reference period
              (a universal base, e.g. causal.att_gt(base_period="universal"); not the default short base).
    sigma   : their covariance matrix (same order).
    restriction : "relative_magnitude" (M = Mbar values; default 0, 0.25, ..., 2) or "smoothness" (M values in the
              units of the coefficients per period squared; default 10 values up to the size that makes the CI
              twice the original width).
    l_vec   : None = the first post period; "average" = the average of the post periods; or weights (length n_post).
    hybrid  : "LF" (default, conditional least-favorable, the package's C-LF) or "ARP" (conditional only);
              relative magnitudes only. The LF critical value comes from `sims` draws (seed fixed): repeated
              runs with other seeds move the CI ends by about one grid step.
    breakdown : also search the breakdown value (bisection on M; for relative magnitudes it tests theta = 0 directly).
    n_clusters : the number of clusters (or units, unclustered) sigma was estimated from; honest_did_from fills it.
              Used by the smoothness curvature test (Hotelling F reference); without it sigma is treated as known.
              Count the clusters at the level the treatment is assigned at (states for a state law).
    pre_support : the fewest treated or control clusters behind any pre-period coefficient (honest_did_from fills it
              from att_gt); the F then uses min(n_clusters, 4 pre_support), and below 3 the test is not run."""
    from reporting import _finding, _print_findings
    if restriction not in _RESTRICTIONS:
        raise ValueError(f"restriction must be one of {_RESTRICTIONS}")
    if hybrid not in ("LF", "ARP"):
        raise ValueError("hybrid must be 'LF' or 'ARP'")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    K, T = int(n_pre), int(n_post)
    if K != n_pre or T != n_post or K < 1 or T < 1:
        raise ValueError("n_pre and n_post must be integers >= 1")
    b = np.asarray(betahat, float).ravel()
    sig = np.asarray(sigma, float)
    if b.shape != (K + T,):
        raise ValueError(f"betahat must have n_pre + n_post = {K + T} entries (the reference period left out)")
    if sig.shape != (K + T, K + T):
        raise ValueError(f"sigma must be {K + T} x {K + T}")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(sig))):
        raise ValueError("betahat and sigma must be finite")
    if not np.allclose(sig, sig.T, rtol=1e-8, atol=1e-14 * np.abs(sig).max()):
        raise ValueError("sigma must be symmetric")
    sig = (sig + sig.T) / 2
    if restriction == "smoothness" and K < 1:
        raise ValueError("smoothness needs at least one pre-period coefficient")
    ev = np.linalg.eigvalsh(sig / np.sqrt(np.outer(np.diag(sig), np.diag(sig))))
    if np.any(np.diag(sig) <= 0) or ev.min() < -1e-8:
        raise ValueError("sigma must be positive semidefinite with positive variances")
    for nm_, v_, lo_ in (("n_clusters", n_clusters, 2), ("pre_support", pre_support, 0)):
        if v_ is None:
            continue
        try:
            okv = not isinstance(v_, (bool, str)) and float(v_).is_integer() and v_ >= lo_
        except (TypeError, ValueError):
            okv = False
        if not okv:
            raise ValueError(f"{nm_} must be an integer >= {lo_} (or None)")
    n_clusters = None if n_clusters is None else int(n_clusters)
    pre_support = None if pre_support is None else int(pre_support)
    l = _lvec(l_vec, T)
    kappa = alpha / 10
    warns = []
    _SOLVERS_RUN.clear()
    theta_txt = ("first post period" if l_vec is None else "average of the post periods"
                 if isinstance(l_vec, str) else f"weights {[float(f'{v:.6g}') for v in l]} on the post periods")
    est = float(l @ b[K:])
    se = float(np.sqrt(l @ sig[K:, K:] @ l))
    z = stats.norm.ppf(1 - alpha / 2)
    original = {"estimate": est, "se": se, "lb": est - z * se, "ub": est + z * se}
    if ev.min() < 1e-10:
        warns.append(_finding("warning", f"sigma is nearly singular (smallest eigenvalue of the correlation matrix "
                                         f"{ev.min():.2g})", "check that no coefficient is a linear combination of "
                                                             "others (a binned endpoint, a period dropped by the "
                                                             "fixed effects); the robust CIs can be unstable"))
    if M is None:
        if restriction == "relative_magnitude":
            M = np.arange(0, 2.0001, 0.25)
        else:
            M = None
    if M is not None:
        M_chk = np.atleast_1d(np.asarray(M, float))
        if M_chk.size == 0 or not np.all(np.isfinite(M_chk)):
            raise ValueError("M must be a non-empty list of finite values >= 0")
    method = "FLCI" if restriction == "smoothness" else ("C-LF" if hybrid == "LF" else "Conditional")
    rows = []
    grid_used = None
    grids = []
    if restriction == "smoothness":
        if M is None:
            # up to the M at which the FLCI is twice as wide as the original CI
            hi = _sd_scale(b, sig, K, T, l, alpha, 2.0 * (original["ub"] - original["lb"]))
            M = np.linspace(0, hi, 10)
        for m in np.atleast_1d(np.asarray(M, float)):
            if m < 0:
                raise ValueError("M must be >= 0")
            f = _flci(b, sig, K, T, l, float(m), alpha)
            ilb, iub = identified_set(b, K, T, "smoothness", m, l)
            rows.append({"M": float(m), "lb": f["lb"], "ub": f["ub"], "id_lb": ilb, "id_ub": iub, "open_ends": False,
                         "widened": 0, "step": np.nan})
    else:
        Ms = np.atleast_1d(np.asarray(M, float))
        if np.any(Ms < 0):
            raise ValueError("Mbar must be >= 0")
        sdt = se
        lo, hi = -20 * sdt, 20 * sdt
        recentred = []
        for m in Ms:
            ilb, iub = identified_set(b, K, T, "relative_magnitude", float(m), l)
            # The package's grid is +-20 SE around 0. When the identified set at the estimates does not sit well
            # inside it (an effect of many SEs), centre the grid on that set instead (v2.10.0, reviews r1 and r2).
            g_lo, g_hi = lo, hi
            if np.isfinite(ilb) and np.isfinite(iub) and (ilb - 5 * sdt < lo or iub + 5 * sdt > hi):
                c0, h0 = (ilb + iub) / 2, (iub - ilb) / 2 + 20 * sdt
                g_lo, g_hi = c0 - h0, c0 + h0
                recentred.append(float(m))
            widened = 0
            while True:
                grid = np.linspace(g_lo, g_hi, int(grid_points))
                acc = _rm_grid_accept(b, sig, K, T, l, float(m), alpha, hybrid, kappa, grid, sims, seed)
                if not acc.any():
                    lbv = ubv = np.nan
                    break
                if (acc[0] or acc[-1]) and widened < 3:
                    widened += 1
                    w = g_hi - g_lo
                    g_lo, g_hi = g_lo - w / 2, g_hi + w / 2
                    continue
                lbv, ubv = float(grid[acc].min()), float(grid[acc].max())
                break
            grid_used = (g_lo, g_hi) if grid_used is None else (min(grid_used[0], g_lo), max(grid_used[1], g_hi))
            grids.append({"M": float(m), "lo": float(g_lo), "hi": float(g_hi),
                          "step": float((g_hi - g_lo) / (int(grid_points) - 1)), "centred": float(m) in recentred,
                          "widened": widened})
            rows.append({"M": float(m), "lb": lbv, "ub": ubv, "id_lb": ilb, "id_ub": iub,
                         "open_ends": bool(widened and (acc[0] or acc[-1])), "widened": widened,
                         "step": (g_hi - g_lo) / (int(grid_points) - 1)})
    table = pd.DataFrame(rows)
    widen_info = table[["M", "widened", "step"]]
    table["excludes_zero"] = (table["lb"] > 0) | (table["ub"] < 0)
    table["method"] = method
    table["restriction"] = restriction
    table = table[["M", "lb", "ub", "excludes_zero", "id_lb", "id_ub", "method", "restriction", "open_ends"]]
    if table["lb"].isna().any():
        bad = table.loc[table["lb"].isna(), "M"].tolist()
        # Under relative magnitudes the restriction never rules out the pre-period coefficients (the identified set
        # is never empty), so an empty CI is a grid failure, not a rejection of the restriction.
        warns.append(_finding("warning", f"no grid point is accepted at Mbar = {bad} (the grid used is in "
                                         "used['grids'])", "pass a larger grid_points; do not read the empty row as "
                                                           "a rejection of the restriction, which never fails under "
                                                           "relative magnitudes"))
    if restriction == "relative_magnitude" and recentred:
        warns.append(_finding("notice", f"the grid was centred on the identified set at Mbar = {sorted(set(recentred))} "
                                        "(the default grid of +-20 SE around 0 did not contain it with room to spare)",
                              "report the CI ends with no more digits than the step of that grid allows "
                              "(used['grids'])"))
    coarse = widen_info.loc[widen_info["widened"] > 0]
    if len(coarse):
        warns.append(_finding("notice", "the grid was widened at Mbar = " + str(coarse["M"].tolist()) + "; its step "
                              "there is " + ", ".join(f"{v:.3g}" for v in coarse["step"]) + " (the CI ends are known "
                              "to that precision)", "report the CI ends with no more digits than the step allows"))
    if table["open_ends"].any():
        warns.append(_finding("warning", "the robust CI still reaches the end of the widened grid at M = "
                              f"{table.loc[table['open_ends'], 'M'].tolist()}",
                              "the CI is at least as wide as reported: say so, or pass a larger grid_points"))
    curv = None
    if restriction == "smoothness":
        empty = table.loc[table["id_lb"].isna(), "M"].tolist()
        curv = _curvature_test(b, sig, K, n_clusters, pre_support)
        if empty:
            # v2.10.1 (decision after review r2): the empty identified set is always a notice. The curvature test is
            # reported as indicative only: with a covariance clustered below the level of treatment it still
            # rejects far too often (55% to 76.5% at 5%; up to 76% before the support cut), and
            # with few clusters it has little power, so it never turns the empty set into a finding.
            where = f"the identified set at the point estimates is empty at M = {[float(f'{v:.4g}') for v in empty]}"
            msg = (where + ": computed without sampling error, it is empty whenever the estimated pre-period "
                   "coefficients are not exactly on a line, which noise alone causes")
            if curv is not None:
                if curv["skipped"]:
                    why = (f"n = {curv['n']} clusters (or units) cannot support {curv['df']} restrictions"
                           if curv["skipped"] == "rank" else
                           f"a pre-period coefficient rests on only {curv['support']} treated or control clusters "
                           "(or units)")
                    msg += f". The Wald test of their second differences is not computed ({why})"
                else:
                    ref = (f"chi2({curv['df']}), sigma treated as known" if curv["n"] is None else
                           f"{curv['reference']} reference, n = {curv['n_used']} clusters (or units){_nu_txt(curv)}")
                    msg += (f". The Wald test of their second differences (W = {curv['wald']:.3g}, {ref}, p = "
                            f"{curv['p']:.3g}) is indicative only: it over-rejects with a covariance clustered below "
                            "the level the treatment is assigned at (55% to 76.5% at 5% in the skill's "
                            "simulations) or, without n_clusters, with few clusters, and it has little power with "
                            "few clusters")
            warns.append(_finding("notice", msg, "say nothing about the shape of the pre-trend from this (neither "
                                                 "curved nor linear); read the robust CIs, valid at every M"))
        ez = table.sort_values("M")["excludes_zero"].to_numpy()
        if len(ez) > 1 and np.any(ez[1:] & ~ez[:-1]):
            warns.append(_finding("warning", "whether the robust CI excludes zero is not monotone in M (it includes "
                                             "zero at some M and excludes it again at a larger one)",
                                  "read the whole table, not only the breakdown value; the FLCI is not nested in M"))
    # breakdown
    bd = {"value": np.nan, "exists": False, "bracket": [np.nan, np.nan], "note": "", "bound": False, "monotone": True}
    if breakdown:
        bd = _breakdown(b, sig, K, T, l, restriction, table, alpha, hybrid, kappa, sims, seed, original)
        if bd["note"]:
            if not bd.get("monotone", True):
                warns.append(_finding("warning", bd["note"], "report the whole table: where zero is excluded, where "
                                                             "it is not, and that the sets are not nested"))
            else:
                warns.append(_finding("notice", bd["note"],
                                      "report the breakdown as a bound, not a point" if bd.get("bound") else
                                      "say that the effect is not robust even to the smallest violation tried"))
    if K == 1 and restriction == "relative_magnitude":
        warns.append(_finding("notice", "one pre-period coefficient: Mbar is anchored on a single change (from that "
                                        "period to the reference)", "say that the benchmark for Mbar rests on one "
                                                                    "period, which may be noise"))
    used = {"restriction": restriction, "method": method, "hybrid": hybrid if restriction != "smoothness" else None,
            "kappa": kappa if restriction != "smoothness" else None,
            "sims": sims if restriction != "smoothness" else None, "seed": seed,
            "grid_points": grid_points if restriction != "smoothness" else None,
            "grid": list(grid_used) if grid_used else None, "grids": grids or None, "alpha": alpha, "l_vec": list(map(float, l)),
            "n_pre": K, "n_post": T, "n_clusters": n_clusters, "pre_support": pre_support,
            "eta_solver": None, "skill_version": _sv()}
    planned = _eta_solver(K, T, restriction)
    if planned is not None:
        used["eta_solver"] = "lp" if planned == "lp" or "lp" in _SOLVERS_RUN else "vertices"
    if used["eta_solver"] == "lp":
        why = ("the dual vertices are too many to enumerate from 11 post periods on" if planned == "lp" else
               "the enumeration of the dual vertices found none for some of the programs, which happens when the "
               "standard errors of the coefficients are many orders of magnitude apart")
        warns.append(_finding("notice", f"with {T} post periods the test solved a linear program for every grid point "
                                        f"({why}): each Mbar takes minutes",
                              "if time matters, restrict the post window to at most 10 periods or pass fewer Mbar "
                              "values; the results do not depend on the solver"))
    if restriction == "smoothness":
        used["pretrend_curvature"] = curv
    out = {"table": table, "original": original, "breakdown": bd, "theta": theta_txt, "used": used,
           "warnings": warns}
    if show:
        lab = "Mbar" if restriction == "relative_magnitude" else "M"
        print(f"\nHonestDiD sensitivity ({restriction.replace('_', ' ')}, {method}; theta = {theta_txt}; "
              f"{n_pre} pre, {n_post} post)")
        print(f"Under exact parallel trends: {est:.4g} (SE {se:.3g}), {100 * (1 - alpha):g}% CI "
              f"[{original['lb']:.4g}, {original['ub']:.4g}]")
        tt = table.rename(columns={"M": lab})[[lab, "lb", "ub", "excludes_zero", "id_lb", "id_ub"]]
        print(tt.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        if breakdown:
            if bd["exists"]:
                print(f"Breakdown value: {lab} = {bd['value']:.3g} (the robust CI includes zero from there on; "
                      f"bracket [{bd['bracket'][0]:.3g}, {bd['bracket'][1]:.3g}])")
            else:
                print(f"Breakdown value: none - {bd['note']}")
        if restriction == "relative_magnitude":
            print("Mbar = 1: the post-period violation is no larger than the largest change between consecutive "
                  "pre-period coefficients.")
        else:
            print("M = 0: the violation is the linear extrapolation of the pre-trend; M bounds the change in its slope "
                  "per period.")
        _print_findings(warns)
    return _quiet.tell(out, show, "did_sensitivity.honest_did")


def _sd_scale(b, sig, K, T, l, alpha, target_width):
    """Smallest M (by doubling then bisection) at which the FLCI width reaches target_width."""
    w = lambda m: (lambda f: f["ub"] - f["lb"])(_flci(b, sig, K, T, l, m, alpha))
    se = float(np.sqrt(l @ sig[K:, K:] @ l))
    m = se / 10
    for _ in range(40):
        if w(m) >= target_width:
            break
        m *= 2
    lo, hi = 0.0, m
    for _ in range(20):
        mid = (lo + hi) / 2
        if w(mid) >= target_width:
            hi = mid
        else:
            lo = mid
    return hi


def _curvature_test(b, sig, K, n=None, support=None):
    """Wald test that the second differences of the pre-period coefficients (with the reference period at 0, last)
    are zero, reported as indicative only (v2.10.1). None with fewer than two pre periods.
    Reference (v2.10.1): with n, the number of clusters (or units) sigma was estimated from, Hotelling's
    W(n − q)/(q(n − 1)) ~ F(q, n − q), q = K − 1, as the pre-trend test of causal.att_gt (v2.5.0); the χ²(q) rejected
    52% of the time at 5% with 12 clusters and a linear pre-trend (Hotelling 4.3%). No test (p NaN, "skipped") with
    n <= q + 1 ("rank"), or when a pre-period coefficient rests on fewer than _MIN_SUPPORT treated or control clusters
    ("support": the F with all 20 clusters rejected 47% with one treated cluster behind the earliest coefficients).
    With support s the F uses n_used = min(n, 4 s) (measured; see _SUPPORT_MULT).
    Without n, χ²(q): sigma treated as known."""
    if K < 2:
        return None
    pre = np.r_[np.asarray(b, float)[:K], 0.0]
    Sp = np.zeros((K + 1, K + 1))
    Sp[:K, :K] = np.asarray(sig, float)[:K, :K]
    D = np.zeros((K - 1, K + 1))
    for i in range(K - 1):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    d = D @ pre
    q = K - 1
    w = float(d @ np.linalg.solve(D @ Sp @ D.T, d))
    p_chi2 = float(stats.chi2.sf(w, q))
    out = {"wald": w, "df": q, "p": p_chi2, "p_chi2": p_chi2, "reference": f"chi2({q})", "n": None, "n_used": None,
           "support": None if support is None else int(support), "skipped": None}
    if n is None:
        return out
    n = int(n)
    nu = n if support is None else min(n, _SUPPORT_MULT * int(support))
    out.update(n=n, n_used=nu)
    if support is not None and support < _MIN_SUPPORT:
        out.update(p=np.nan, reference=None, skipped="support")
    elif nu <= q + 1:
        out.update(p=np.nan, reference=None, skipped="rank" if nu == n else "support")
    else:
        out.update(p=float(stats.f.sf(w * (nu - q) / (q * (nu - 1)), q, nu - q)), reference=f"F({q}, {nu - q})")
    return out


# v2.10.1, measured on att_gt panels of 12 to 25 clusters with a linear pre-trend (claude/scripts/v2101/limiar2 in the
# development repository): with s treated or control clusters behind the earliest pre-period coefficients, the F
# with all n clusters rejected 76%, 32% and 13% at 5% for s = 1, 2, 3 (controls) and 47%, 18%, 10% (treated); with
# n_used = min(n, 4 s) every design stayed at or below 6%. Below 3 the test is not run.
_MIN_SUPPORT = 3
_SUPPORT_MULT = 4


def _nu_txt(curv):
    """' (of N; ...)' when the support cut n down."""
    if curv["n_used"] is not None and curv["n_used"] < curv["n"]:
        return (f" of {curv['n']}, cut to 4 times the {curv['support']} treated or control clusters behind the "
                "earliest pre-period coefficients")
    return ""


_SD_LADDER = np.unique(np.r_[np.arange(0.0, 2.0, 0.025), 2.0 * 1.1 ** np.arange(0, 33)])   # M / SE(theta), 0 to ~46


def _breakdown_sd(b, sig, K, T, l, alpha, original):
    """Smoothness breakdown. The FLCI is not nested in M, so the answer must not depend on the user's M grid: scan a
    fixed ladder of M / SE(theta) (step 0.025 up to 2, then x1.1 up to ~46), take the first M that includes zero,
    bisect between it and the previous rung to 0.001 SE, and report any rung above it (or above 0 when zero is
    already included at M = 0) that excludes zero again. An inclusion window narrower than the ladder's step can
    still be missed; the table is the full answer."""
    se = float(original["se"])
    ex = lambda m: not (lambda f: f["lb"] <= 0 <= f["ub"])(_flci(b, sig, K, T, l, m, alpha))
    rungs = _SD_LADDER * se
    excl = np.array([ex(float(m)) for m in rungs])
    top = float(rungs[-1])
    fmt = lambda v: [float(f"{x / se:.3g}") for x in v]
    if not excl[0]:
        again = rungs[excl]
        note = "the robust CI already includes zero at M = 0: no breakdown value (the effect is not significant)"
        if len(again):
            note += (f"; but it excludes zero again at larger M (M / SE = {fmt(again[:6])}): the FLCI is not nested "
                     "in M; read the table")
        return {"value": np.nan, "exists": False, "bracket": [np.nan, 0.0], "note": note, "bound": False,
                "monotone": not len(again)}
    if excl.all():
        return {"value": np.nan, "exists": False, "bracket": [top, np.nan], "bound": True, "monotone": True,
                "note": f"the robust CI excludes zero up to M = {top:.4g} ({top / se:.3g} SE): the breakdown value "
                        "is above that"}
    j = int(np.argmin(excl))
    lo, hi = float(rungs[j - 1]), float(rungs[j])
    while hi - lo > 1e-3 * se:
        mid = (lo + hi) / 2
        if ex(mid):
            lo = mid
        else:
            hi = mid
    again = rungs[(rungs > hi) & excl]
    out = {"value": float(hi), "exists": True, "bracket": [lo, hi], "note": "", "bound": False,
           "monotone": not len(again)}
    if len(again):
        out["note"] = (f"the robust CI includes zero at M = {hi:.3g} but excludes it again at larger M (M / SE = "
                       f"{fmt(again[:6])}): the FLCI is not nested in M, and the breakdown value alone misdescribes "
                       "the table")
    return out


def _breakdown(b, sig, K, T, l, restriction, table, alpha, hybrid, kappa, sims, seed, original):
    """Smallest Mbar with zero inside the robust CI. Relative magnitudes: test theta = 0 directly (the CI on the
    grid may miss it between two points) and bisect (the C-LF sets are nested in Mbar; a table row that excludes
    zero above the value is still reported). Smoothness: _breakdown_sd."""
    if restriction == "smoothness":
        return _breakdown_sd(b, sig, K, T, l, alpha, original)

    def includes(m):
        return _rm_accepts_zero(b, sig, K, T, l, m, alpha, hybrid, kappa, sims, seed)

    lab = "Mbar"
    tab = table.sort_values("M")
    Ms = tab["M"].to_numpy(float)
    m0 = float(Ms.min())
    later_excl = tab.loc[(tab["M"] > m0) & tab["excludes_zero"], "M"].tolist()
    if includes(m0):
        note = (f"the robust CI already includes zero at the smallest value tried ({m0:g}): no breakdown value (the "
                "effect is not significant at this restriction size)")
        if later_excl:
            note += (f"; but it excludes zero again at larger {lab} = {[float(f'{v:.4g}') for v in later_excl]} "
                     "(not nested in M): read the table")
        return {"value": np.nan, "exists": False, "bracket": [np.nan, m0], "note": note, "bound": False,
                "monotone": not later_excl}
    lo = m0
    hi = None
    for m in Ms[Ms > m0]:
        if includes(m):
            hi = float(m)
            break
        lo = float(m)
    if hi is None:
        hi = max(lo * 2, lo + 1e-12) if lo > 0 else 1.0
        for _ in range(12):
            if includes(hi):
                break
            lo, hi = hi, hi * 2
        else:
            return {"value": np.nan, "exists": False, "bracket": [hi, np.nan], "bound": True, "monotone": True,
                    "note": f"the robust CI excludes zero up to {hi:g}: the breakdown value is above that"}
    tol = 0.01   # each test is costly
    for _ in range(60):
        if hi - lo <= tol:
            break
        mid = (lo + hi) / 2
        if includes(mid):
            hi = mid
        else:
            lo = mid
    out = {"value": float(hi), "exists": True, "bracket": [float(lo), float(hi)], "note": "", "bound": False,
           "monotone": True}
    re_excl = [v for v in later_excl if v > hi]
    if re_excl:
        out["monotone"] = False
        out["note"] = (f"the robust CI includes zero at {lab} = {hi:.3g} but excludes it again at larger {lab} = "
                       f"{[float(f'{v:.4g}') for v in re_excl[:6]]} (the sets are not nested in {lab}): the breakdown "
                       "value alone misdescribes the table")
    return out


def honest_did_from(res: dict, restriction: str = "relative_magnitude", e=0, M=None, alpha: float | None = None,
                    **kwargs) -> dict:
    """honest_did on the output of causal.att_gt (base_period="universal") or causal.event_study
    (bin_endpoints=False): takes the coefficients by event time and their covariance, drops the reference period
    and checks that the periods are consecutive.

    Returns a dict (v2.10.0): the keys of honest_did ("table", "original", "breakdown", "theta", "used",
    "warnings"); used also holds "event_times", a dict with keys ["pre", "post", "reference"], and (v2.10.1)
    "n_clusters_from", where the n_clusters passed to honest_did came from.
    Example (r = the result): r["breakdown"]["value"]; r["used"]["event_times"]["post"]

    e : the post event time to study (0 = the first period of exposure, default) or "average" (the post periods
        e >= 0; with anticipation, the periods between the reference and e = 0 are not averaged).
    Refuses: att_gt with the default short ("varying") base, whose pre-period cells are one-period changes and
    cannot be compared with the post effects; event_study with binned endpoints (a binned coefficient mixes several
    periods) or with a window (leads, lags) that does not cover every event time of the treated units (those
    periods would be pooled with the reference); non-consecutive event times. Other keyword arguments go to honest_did;
    with show=False among them, this function prints the warnings it returns (v2.12.28, _quiet.py).
    n_clusters (v2.10.1): att_gt -> min(resampled clusters, or units, and the draws of dynamic_vcov); event_study ->
    the number of units (its covariance is clustered by unit); an n_clusters you pass wins.
    pre_support (v2.10.1, att_gt only): the fewest treated or control clusters behind a pre-period effect
    (res["dynamic_support"])."""
    if "dynamic_vcov" in res:                                   # att_gt
        if res.get("base_period") != "universal":
            raise ValueError("honest_did_from: att_gt was run with the short (varying) base; re-run it with "
                             "base_period='universal' (pre-period cells relative to the period before treatment)")
        dyn = res["dynamic"]
        V = res["dynamic_vcov"]
        nd = int(res.get("dynamic_vcov_draws") or 0)
        if nd < 2:
            raise ValueError(f"honest_did_from: att_gt's dynamic_vcov rests on {nd} bootstrap draws; re-run att_gt "
                             "with n_boot > 0 (199 or more for a stable covariance): the covariance of the "
                             "event-time effects comes from the draws")
        if not np.all(np.isfinite(np.asarray(V, float))):
            raise ValueError("honest_did_from: att_gt's dynamic_vcov is not finite (an event time without variance "
                             "across the bootstrap draws); check res['dynamic'] for event times with few cohorts")
        ref = -int(res["overall"].get("anticipation", 0) or 0) - 1
        coef = dyn["att"]
        n_res = (res.get("pretrend") or {}).get("n_resampled")
        n_cl = min(int(n_res), nd) if n_res else None
        n_from = ("att_gt: min(resampled clusters or units, bootstrap draws)" if n_cl is not None else
                  "att_gt: no count of resampled clusters (n_clusters left out)")
        sup = res.get("dynamic_support")
        alpha = res.get("alpha", 0.05) if alpha is None else alpha
    elif "coefs" in res and "result" in res:                   # event_study
        if res.get("bin_endpoints", True):
            raise ValueError("honest_did_from: event_study was run with bin_endpoints=True (the default); a binned "
                             "endpoint mixes several periods. Re-run with bin_endpoints=False")
        ref = int(res.get("ref", -1))
        rng = res.get("event_time_range")
        if rng is None or "leads" not in res:
            raise ValueError("honest_did_from: this event_study output has no event_time_range (made before "
                             "v2.10.0); re-run causal.event_study")
        if rng[0] is not None and (rng[0] < -res["leads"] or rng[1] > res["lags"]):
            raise ValueError(f"honest_did_from: the event-study window [-{res['leads']}, {res['lags']}] does not cover "
                             f"the event times in the data [{rng[0]}, {rng[1]}]; without binned endpoints the "
                             "periods outside the window are pooled with the reference period, so the coefficients "
                             "are not relative to one period. Re-run with "
                             f"leads={-rng[0]}, lags={rng[1]}, bin_endpoints=False (or trim the sample to the window); with no "
                             "never-treated units that window is collinear with the fixed effects: use "
                             "causal.att_gt(..., base_period=\"universal\", control=\"notyet\") instead")
        inside = [k for k in (res.get("empty_k") or []) if rng[0] is not None and rng[0] <= k <= rng[1]]
        if inside:
            # a gap in the middle of the data: the window that fits the data has it too (review r1-B, S2-1)
            raise ValueError(f"honest_did_from: no treated observation at k = {inside}, inside the event times the "
                             f"data have ({rng[0]} to {rng[1]}): that coefficient does not exist, and the restriction "
                             "is written on consecutive periods. Use a window that ends before the gap (trim the "
                             "sample to it), or fill the gap in the data")
        if res.get("empty_k"):
            raise ValueError(f"honest_did_from: the event-study window [-{res['leads']}, {res['lags']}] is wider than "
                             f"the data: no treated observation at k = {list(res['empty_k'])}, so those coefficients "
                             "do not exist and the restriction cannot be written on them. Re-run causal.event_study "
                             f"with leads={max(0, -rng[0])}, lags={max(0, rng[1])}, bin_endpoints=False")
        tab = res["coefs"]
        coef = tab["coef"]
        r = res["result"]
        names = {k: f"rel_{'m' if k < 0 else 'p'}{abs(k)}" for k in tab.index if k != ref}
        if any(nm not in r.params.index for nm in names.values()):
            raise ValueError("honest_did_from: some event-time coefficients were dropped by the fixed effects (with "
                             "no never-treated units, a window that covers every event time is collinear with the "
                             "unit and time effects); use causal.att_gt(..., base_period=\"universal\", "
                             "control=\"notyet\") and honest_did_from on its result")
        cov = r.cov
        n_cl = int(r.entity_info["total"])                     # event_study clusters by unit
        n_from = "event_study: units (the TWFE covariance is clustered by unit)"
        sup = None
        V = pd.DataFrame(cov.loc[list(names.values()), list(names.values())].to_numpy(), index=list(names),
                         columns=list(names))
        alpha = 0.05 if alpha is None else alpha
    else:
        raise ValueError("honest_did_from takes the output of causal.att_gt or causal.event_study")
    ks = sorted(k for k in coef.index if k != ref and np.isfinite(coef.loc[k]))
    pre = [k for k in ks if k < ref]
    post = [k for k in ks if k > ref]
    if not pre or not post:
        raise ValueError("honest_did_from: needs at least one pre-period and one post-period coefficient")
    if pre != list(range(pre[0], ref)) or post != list(range(ref + 1, post[-1] + 1)):
        raise ValueError("honest_did_from: the event times must be consecutive around the reference period")
    order = pre + post
    b = coef.loc[order].to_numpy(float)
    S = V.loc[order, order].to_numpy(float)
    T = len(post)
    if e == "average":
        # with anticipation the periods e = -delta..-1 come after the reference and enter the restriction as post
        # periods, but the average effect is over e >= 0 only (v2.10.0, review r1)
        ex = [k for k in post if k >= 0]
        if len(ex) == len(post):
            l_vec = "average"
        else:
            l_vec = np.array([1.0 / len(ex) if k >= 0 else 0.0 for k in post])
    else:
        e = int(e)
        if e not in post:
            raise ValueError(f"e must be one of the post event times {post} or 'average'")
        l_vec = np.zeros(T)
        l_vec[post.index(e)] = 1.0
        if post.index(e) == 0:
            l_vec = None
    if "n_clusters" in kwargs:
        n_from = "passed by the user"
    else:
        kwargs["n_clusters"] = n_cl
    if "pre_support" not in kwargs and sup is not None and len(pre):
        s_ = sup.reindex(pre)
        if s_.notna().all().all():
            kwargs["pre_support"] = int(s_[["treated", "control"]].min(axis=1).min())
    out = honest_did(b, S, len(pre), T, restriction=restriction, M=M, l_vec=l_vec, alpha=alpha, **kwargs)
    out["used"]["event_times"] = {"pre": pre, "post": post, "reference": ref}
    out["used"]["n_clusters_from"] = n_from
    # v2.12.28: `show` reaches honest_did through kwargs, and that call is one made inside the skill, which prints no
    # warning with show=False; this function is the one the script called, so it is the one that prints them
    return _quiet.tell(out, kwargs.get("show", True), "did_sensitivity.honest_did_from")
