"""
estimation.py: results that do not depend on the units of the parameters (v2.11.3).

Until v2.11.2 every numerical derivative of mle, nls, delta_method and trinity_test used the step
eps^(1/3) max(|theta|, 1). Its floor is absolute: a parameter of 1e-4 got a step of 6% of itself, and the Hessian
ten times that. Measured on the v2.11.2 code: the standard error of an exponential rate of 1e-4 was 22% too small
with converged = True; at 5e-5 the estimate stayed at the starting value with a standard error of 0, still
"converged"; the standard error of the variance of daily returns in decimals was 0.59 of the right one (0.35 with
the sandwich) and right for the same returns in percent; nls gave a decay rate per second a standard error 59% too
small; delta_method was 10% off at theta = 2e-5. From v2.11.3 the steps are chosen per parameter by stability
(estimation._stable_steps, the rule gmm has had since v2.8.0), and convergence is judged by the next Newton step
in standard errors ("step_se").

References, none of them the implementation: closed forms (exponential, normal, the three covariances of the
exponential, the LR, Wald and LM statistics of a simple null), a Newton iteration with the analytic score and
Hessian of the Poisson regression written here, analytic Jacobians, and the same data in other units.

  1. the old step was wrong where these tests look (so they pass through the defect);
  2. mle on an exponential sample in units from 1e-6 to 1e6: closed forms and equivariance, 4 covariances x 2 methods;
  3. mle on a normal sample (mean, variance): returns in decimals and in percent;
  4. the limit cases of the v2.8.0 reviews of gmm's steps: a start far from the estimate, an estimate that is 0 by
     construction, offsets, mixed scales, a parameter at the edge of its domain, a parameter the likelihood ignores;
  5. convergence: step_se, the warning on both sides of its threshold, a search that cannot improve;
  6. the cost in evaluations and the rule that chooses the steps again (_moved), both sides;
  7. delta_method; 8. nls; 9. trinity_test, with a null that fixes every parameter (a crash until v2.11.2);
 10. gmm: its part of the source is the v2.11.2 text but for the two documented edits.

Run from the repository root:  python3 tests/test_estimation_units.py
Needs: numpy, pandas, scipy.
"""
import hashlib
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import numpy as np
from scipy import special

import estimation as est

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


def fit(*a, **kw):
    """mle with its warnings recorded: (result, sorted warning texts)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = est.mle(*a, **kw)
    return r, sorted({str(i.message) for i in w if issubclass(i.category, UserWarning)})


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a / b - 1)))


def ll_exp(th, x):
    return np.log(th[0]) - th[0] * x if th[0] > 0 else np.full(len(x), -np.inf)


TOL_EST = 1e-7      # relative, estimates against closed forms (fixed before the runs; worst seen 3e-9)
TOL_SE = 1e-5       # relative, standard errors against closed forms (worst seen 5e-7, at a rate of 1e-6)

rng = np.random.default_rng(20261205)
x1 = rng.exponential(1.0, 500)
n = len(x1)
groups = np.repeat(np.arange(25), n // 25)

# ----------------------------------------------------------------------------------- 1. the defect region
x4 = x1 * 1e4                                          # a rate of about 1e-4
lam4 = 1 / x4.mean()
old_h = est._steps(np.array([lam4]))
H_old = est._hessian(lambda t: est._obs_scores(ll_exp, t, (x4,)).sum(0), np.array([lam4]))
se_old = float(np.sqrt(-1 / H_old[0, 0]))
check("the old fixed step at a rate of 1e-4 is more than 5% of the rate, and the standard error it gives is more "
      "than 10% away from lambda / sqrt(n): these tests look where the defect was",
      old_h[0] / lam4 > 0.05 and abs(se_old / (lam4 / np.sqrt(n)) - 1) > 0.10, (old_h[0] / lam4, se_old))

# ----------------------------------------------------------------------------------- 2. exponential, units
def closed_forms(x, g):
    """lambda-hat and its four standard errors, from the sample alone."""
    m = len(x)
    lam = 1 / x.mean()
    dev = x.mean() - x                                  # the score of observation i at lambda-hat
    by_g = np.bincount(g, weights=dev)
    ng = len(by_g)
    return lam, {"hessian": lam / np.sqrt(m), "opg": 1 / np.sqrt(np.sum(dev ** 2)),
                 "sandwich": lam ** 2 * np.sqrt(np.sum(dev ** 2)) / m,
                 "cluster": lam ** 2 / m * np.sqrt(np.sum(by_g ** 2) * ng / (ng - 1))}


base = {}
worst = {"est": 0.0, "se": 0.0}
bad, warn_sets, not_conv, far = [], set(), [], []
for c in (1e-6, 1e-3, 1.0, 1e2, 1e4, 2e4, 1e6):
    x = x1 * c
    lam, ses = closed_forms(x, groups)
    for meth in ("newton", "bfgs"):
        for cov in ("hessian", "opg", "sandwich", "cluster"):
            r, w = fit(ll_exp, [1.3 * lam], args=(x,), method=meth, cov_type=cov,
                       cluster=groups if cov == "cluster" else None)
            e, s = r["params"].iloc[0], r["table"]["se"].iloc[0]
            worst["est"], worst["se"] = max(worst["est"], abs(e / lam - 1)), max(worst["se"], abs(s / ses[cov] - 1))
            if abs(e / lam - 1) > TOL_EST or abs(s / ses[cov] - 1) > TOL_SE:
                bad.append((c, meth, cov, e / lam - 1, s / ses[cov] - 1))
            warn_sets.add((cov, tuple(w)))
            if not r["converged"]:
                not_conv.append((c, meth, cov))
            far.append(r["step_se"])
            base.setdefault((meth, cov), []).append((e * c, s * c))
check(f"mle, exponential, rates from 1e6 to 1e-6, 2 methods x 4 covariances (56 fits): every estimate within "
      f"{TOL_EST:g} of 1/mean and every standard error within {TOL_SE:g} of its closed form", not bad,
      (bad[:3], worst))
check("  ... every fit converged, in every unit (until v2.11.2: not below 1e-5, and 'converged' at the start "
      "value at 5e-5)", not not_conv, not_conv[:5])
check("  ... the warnings are the same in every unit: none but the few-clusters one of cov_type='cluster'",
      warn_sets == {("hessian", ()), ("opg", ()), ("sandwich", ()),
                    ("cluster", ("only 25 clusters: clustered SEs are fragile (see wild_cluster_bootstrap)",))},
      warn_sets)
check("  ... step_se is finite and below the 1e-4 that ends the search", all(np.isfinite(f) and f < 1e-4 for f in far),
      max(far))
spread = max(rel([v[0] for v in vals], vals[0][0]) for vals in base.values())
spread_se = max(rel([v[1] for v in vals], vals[0][1]) for vals in base.values())
check("  ... equivariance: rescaled back, the estimates agree across the 7 units to 1e-7 and the standard errors to "
      "1e-5", spread < 1e-7 and spread_se < 1e-5, (spread, spread_se))

# ----------------------------------------------------------------------------------- 3. normal: returns
def ll_norm(th, y):
    mu, v = th
    if v <= 0:
        return np.full(len(y), -np.inf)
    return -0.5 * np.log(2 * np.pi * v) - 0.5 * (y - mu) ** 2 / v


ret = 0.0004 + 0.011 * np.random.default_rng(7).standard_normal(750)
out = {}
for scale in (1.0, 100.0, 1e4):                         # decimals, percent, basis points
    yv = ret * scale
    v_hat = yv.var()
    for cov in ("hessian", "opg", "sandwich"):
        r, w = fit(ll_norm, [yv.mean() + 0.3 * yv.std(), 1.2 * v_hat], args=(yv,), names=["mu", "v"], cov_type=cov)
        t = r["table"]
        out[(scale, cov)] = (t.loc["mu", "estimate"] / scale, t.loc["v", "estimate"] / scale ** 2,
                             t.loc["mu", "se"] / scale, t.loc["v", "se"] / scale ** 2, r["converged"], tuple(w))
dec = out[(1.0, "hessian")]
m_ret = len(ret)
check("mle, normal(mean, variance), daily returns in DECIMALS (variance 1.1e-4): mean, variance and the Hessian "
      "standard errors sqrt(v/n) and v sqrt(2/n), converged, no warning (v2.11.2: SE of the variance 0.59 of this)",
      abs(dec[0] / ret.mean() - 1) < 1e-6 and abs(dec[1] / ret.var() - 1) < TOL_EST
      and abs(dec[2] / np.sqrt(ret.var() / m_ret) - 1) < TOL_SE
      and abs(dec[3] / (ret.var() * np.sqrt(2 / m_ret)) - 1) < TOL_SE and dec[4] and dec[5] == (), dec)
check("  ... decimals, percent and basis points give the same numbers for the three covariances (1e-5), all "
      "converged, none with a warning",
      all(rel(out[(s, c)][:4], out[(1.0, c)][:4]) < 1e-5 and out[(s, c)][4] and out[(s, c)][5] == ()
          for s in (100.0, 1e4) for c in ("hessian", "opg", "sandwich")),
      {k: v[3] for k, v in out.items()})
# the sandwich of the variance: (v^2 2/n)^2 sum(s_i^2) with s_i = -1/(2v) + (y_i - mean)^2 / (2 v^2), written here
vr = ret.var()
s_v = -1 / (2 * vr) + (ret - ret.mean()) ** 2 / (2 * vr ** 2)
check("  ... the sandwich SE of the variance equals (2 v^2 / n) sqrt(sum of squared scores), in decimals "
      "(v2.11.2: 0.35 of it)",
      abs(out[(1.0, "sandwich")][3] / ((2 * vr ** 2 / m_ret) * np.sqrt(np.sum(s_v ** 2))) - 1) < TOL_SE,
      out[(1.0, "sandwich")][3])

# ----------------------------------------------------------------------------------- 4. limit cases
x5 = rng.exponential(1.0, 500) * 5e3                    # a rate of about 2e-4
lam5 = 1 / x5.mean()
se5 = lam5 / np.sqrt(len(x5))
res = {}
for start in (1.0, 1e-2, 1.3 * lam5, 1e-8):
    for meth in ("newton", "bfgs"):
        r, w = fit(ll_exp, [start], args=(x5,), method=meth)
        res[(start, meth)] = (abs(r["params"].iloc[0] - lam5) / se5, abs(r["table"]["se"].iloc[0] / se5 - 1),
                              r["converged"], w)
check("start far from the estimate (a rate of 2e-4 from 1, 1e-2, 1.3 times it and 1e-8, both methods): the "
      "estimate within 1e-6 SE and the SE within 1e-5 of lambda/sqrt(n), converged, no warning (with steps kept "
      "from where the search started, the Hessian was 10% off: measurement M3)",
      all(v[0] < 1e-6 and v[1] < TOL_SE and v[2] and v[3] == [] for v in res.values()), res)

m3 = 300
xx = rng.normal(size=m3)
xx -= xx.mean()
ee = rng.normal(size=m3)
ee -= ee.mean()
ee -= xx * (xx @ ee) / (xx @ xx)                        # exactly orthogonal to x: the ML slope is 0
v3 = np.mean(ee ** 2)
se3 = np.array([np.sqrt(v3 / m3), np.sqrt(v3 / (xx @ xx)), v3 * np.sqrt(2 / m3)])


def ll_lin(th, x, y):
    a, b, v = th
    if v <= 0:
        return np.full(len(y), -np.inf)
    return -0.5 * np.log(2 * np.pi * v) - 0.5 * (y - a - b * x) ** 2 / v


for off, lab in ((0.0, "no offset"), (1e4, "offset 1e4"), (1e6, "offset 1e6")):
    r, w = fit(ll_lin, [off + 2.0, 0.0, 1.0], args=(xx, 2.0 + off + ee))
    est_, se_ = r["params"].to_numpy(), r["table"]["se"].to_numpy()
    check(f"an estimate that is 0 by construction (the slope), {lab}: |slope| < 1e-6 SE, intercept and variance "
          "at their closed forms, the three SEs within 1e-5, converged",
          abs(est_[1]) / se3[1] < 1e-6 and abs(est_[0] - (2.0 + off)) / se3[0] < 1e-6 and abs(est_[2] / v3 - 1) < 1e-6
          and rel(se_, se3) < TOL_SE and r["converged"], (est_, se_ / se3 - 1, w))

n4 = 400
z1, z2 = rng.normal(size=n4), rng.normal(size=n4)
Xp = np.column_stack([np.ones(n4), z1, z2])
yp = rng.poisson(np.exp(0.3 + 0.5 * z1 - 0.4 * z2)).astype(float)
b_ref = np.r_[np.log(yp.mean()), 0.0, 0.0]
for _ in range(60):                                     # the reference: Newton with the analytic score and Hessian
    mu_ = np.exp(Xp @ b_ref)
    b_ref = b_ref + np.linalg.solve((Xp * mu_[:, None]).T @ Xp, Xp.T @ (yp - mu_))
se_ref = np.sqrt(np.diag(np.linalg.inv((Xp * np.exp(Xp @ b_ref)[:, None]).T @ Xp)))


def ll_pois(b, X, y):
    eta = X @ b
    return y * eta - np.exp(eta)


def sc_pois(b, X, y):
    return (y - np.exp(X @ b))[:, None] * X


mixed = {}
for lab, sc in (("order 1", np.ones(3)), ("mixed", np.array([1.0, 1e4, 1e-4])), ("all 1e-5", np.full(3, 1e5))):
    for meth in ("newton", "bfgs"):
        for score in (None, sc_pois):
            r, w = fit(ll_pois, np.r_[np.log(yp.mean()) / sc[0], 0, 0], args=(Xp * sc, yp), method=meth, score=score)
            mixed[(lab, meth, score is not None)] = (
                float(np.max(np.abs(r["params"].to_numpy() * sc - b_ref) / se_ref)),
                rel(r["table"]["se"].to_numpy() * sc, se_ref), r["converged"], w)
check("Poisson regression with regressors in mixed units (coefficients of order 1, 1e-4 and 1e4; all of 1e-5), "
      "both methods, with and without the analytic score (12 fits): estimates within 1e-6 SE of the reference "
      "Newton and SEs within 1e-5, converged, no warning (v2.11.2, mixed units: SE 12% off; BFGS 14 SE away)",
      all(v[0] < 1e-6 and v[1] < TOL_SE and v[2] and v[3] == [] for v in mixed.values()),
      {k: v[:2] for k, v in mixed.items() if not (v[0] < 1e-6 and v[1] < TOL_SE and v[2] and v[3] == [])})
sc_order1 = [v[1] for k, v in mixed.items() if k[2]]
check("  ... with the analytic score the SEs are within 2e-10 of the reference in every unit (the Hessian then "
      "differences an exact gradient with the chosen step; ten times that step, as without a score, gives 1e-9)",
      max(sc_order1) < 2e-10, sc_order1)

small = rng.normal(0, 1e-4, 400)                        # a variance of 1e-8, next to the edge of its domain
vs = small.var()
r, w = fit(lambda th, y: (-0.5 * np.log(2 * np.pi * th[0]) - 0.5 * (y - small.mean()) ** 2 / th[0])
           if th[0] > 0 else np.full(len(y), -np.inf), [2 * vs], args=(small,))
check("a variance of 1e-8 started at twice its value: estimate, SE v sqrt(2/n), converged (v2.11.2: NaN after "
      "200 iterations)", abs(r["params"].iloc[0] / vs - 1) < 1e-6
      and abs(r["table"]["se"].iloc[0] / (vs * np.sqrt(2 / len(small))) - 1) < TOL_SE and r["converged"],
      (r["params"].iloc[0], vs, w))
r, w = fit(lambda th, x: ll_exp(th[:1], x), [1.3 * lam5, 0.7], args=(x5,))
check("a parameter the likelihood ignores: no exception, the identified one at 1/mean, and the warnings say the "
      "Hessian is not negative definite at the solution and the information is singular",
      abs(r["params"].iloc[0] / lam5 - 1) < 1e-6 and r["params"].iloc[1] == 0.7
      and any("Hessian not negative definite at the solution" in m for m in w)
      and any("singular information matrix" in m for m in w) and np.isnan(r["step_se"]), (r["params"].to_numpy(), w))
check("  ... and, with no standard errors to measure a Newton step in, no gradient warning there: the gradient is 0 "
      "in units of each parameter's own scale", not any("gradient at the solution" in m for m in w), w)
r, w = fit(lambda th, x: (th[0] - 1.0) ** 2 + 0 * x, [0.5], args=(x5,), maxiter=0,
           score=lambda th, x: np.full((len(x), 1), 2 * (th[0] - 1.0)))
check("  ... the other side: a point that is not a maximum (a convex 'likelihood', no iteration) with a gradient "
      "far from 0 gets the gradient warning and the not-negative-definite one, and is not converged",
      any("gradient at the solution is not ~0 (max |g|" in m for m in w)
      and any("Hessian not negative definite at the solution" in m for m in w) and not r["converged"], w)

# ----------------------------------------------------------------------------------- 5. convergence
seen = {"warn": [], "quiet": []}
for iters in range(1, 8):
    r, w = fit(ll_pois, np.r_[np.log(yp.mean()), 0, 0], args=(Xp, yp), maxiter=iters)
    grad_warn = any("gradient at the solution is not ~0" in m for m in w)
    seen["warn" if r["step_se"] > 1e-3 else "quiet"].append((iters, r["step_se"], grad_warn, r["converged"]))
check("the gradient warning is there exactly when step_se is above 1e-3, with fits on both sides (maxiter 1 to 7), "
      "one of them between 1e-3 and 0.1 and one between 1e-12 and 1e-3",
      seen["warn"] and seen["quiet"] and all(v[2] for v in seen["warn"]) and not any(v[2] for v in seen["quiet"])
      and any(1e-3 < v[1] < 0.1 for v in seen["warn"]) and any(1e-12 < v[1] < 1e-3 for v in seen["quiet"]), seen)
check("  ... 'converged' is the same rule: False for every fit with step_se above 1e-4, True for every one below, "
      "the one stopped by maxiter = 4 right at the solution included; the old 'grad_max' key is still there",
      all(not v[3] for v in seen["warn"]) and all(v[3] for v in seen["quiet"]) and seen["quiet"][0][0] == 4
      and "grad_max" in r and "step_se" in r, seen)
r1, _ = fit(ll_pois, np.r_[np.log(yp.mean()), 0, 0], args=(Xp, yp), maxiter=1)
check("  ... maxiter is respected: with maxiter = 1 the fit reports 1 iteration", r1["iterations"] == 1, r1["iterations"])
check("  ... the warning says how far, in standard errors",
      "one more Newton step would move a parameter by" in
      next(m for m in fit(ll_pois, np.r_[np.log(yp.mean()), 0, 0], args=(Xp, yp), maxiter=1)[1] if "gradient" in m))
xs_ = np.random.default_rng(1).normal(1.0, 1.0, 200)


def ll_wall(th, x):                                     # concave, with a drop of 10 per observation right after 0.1
    return -(th[0] - 1.0) ** 2 - np.where(th[0] > 0.1, 10.0, 0.0) + 0 * x


r, w = fit(ll_wall, [0.1], args=(xs_,), score=lambda th, x: np.full((len(x), 1), 2 * (1.0 - th[0])))
check("a search that cannot improve away from the maximum (a wall next to the start, the score pointing into "
      "it): not converged, the estimate left at the start, and a warning that names step halving (v2.11.2 called "
      "this converged)", (not r["converged"]) and r["params"].iloc[0] == 0.1
      and any("step halving found no higher log-likelihood" in m for m in w)
      and any("optimizer did not report convergence" in m for m in w), (r["converged"], r["params"].iloc[0], w))

# ----------------------------------------------------------------------------------- 6. cost and _moved
calls = {"n": 0}


def counted(b, X, y):
    calls["n"] += 1
    return ll_pois(b, X, y)


fit(counted, np.r_[np.log(yp.mean()), 0, 0], args=(Xp, yp))
check("cost: the 3-parameter Poisson fit takes fewer than 700 evaluations of the log-likelihood (444 measured; "
      "259 with the fixed step of v2.11.2; choosing the steps at every evaluation would take thousands)",
      calls["n"] < 700, calls["n"])
h1 = np.array([est._EPS3])                              # a step of scale 1
check("_moved: a rate that went from 0.01 to 2e-4 has moved, although its step had scale 1 (the M3 case)",
      est._moved(np.array([2e-4]), np.array([1e-2]), h1))
check("_moved, the other side: from 0.01 to 0.006 it has not (less than half its size)",
      not est._moved(np.array([6e-3]), np.array([1e-2]), h1))
check("_moved: a parameter chosen at 0 with scale 1 has not moved while it grows inside that scale (0.3, 1.9) and "
      "has past twice the scale (2.1) (review r1-A: BFGS chose its steps again at every 50% of growth)",
      not est._moved(np.array([0.3]), np.array([0.0]), h1) and not est._moved(np.array([1.9]), np.array([0.0]), h1)
      and est._moved(np.array([2.1]), np.array([0.0]), h1))
check("_moved: growth past twice the size counts when the size is the larger scale (step of scale 1e-3: from 0.5, "
      "0.9 has not moved and 1.1 has), and shrinking from about 0 does not (from 1e-6 to 1e-9 with a step of scale 1)",
      not est._moved(np.array([0.9]), np.array([0.5]), 1e-3 * h1) and est._moved(np.array([1.1]), np.array([0.5]), 1e-3 * h1)
      and not est._moved(np.array([1e-9]), np.array([1e-6]), h1))

# ----------------------------------------------------------------------------------- 7. delta_method
errs = []
for th in (2.0, 1e-2, 1e-4, 2e-5, 6e-6, 1e-6, -3e-7):
    se = 0.05 * abs(th)
    errs.append(abs(est.delta_method(lambda t: 1 / t[0], [th], [[se ** 2]])["se"].iloc[0] / (se / th ** 2) - 1))
check("delta_method, g = 1/theta, theta from 2 to 1e-6 and a negative one: SE = se/theta^2 to 1e-8 everywhere "
      "(v2.11.2: 0.4% off at 1e-4, 10% at 2e-5, 54 times too large at 6e-6)", max(errs) < 1e-8, errs)
d0 = est.delta_method(lambda t: 1e-6 * np.sin(t[0] / 1e-6), [0.0], [[1e-12]])
check("delta_method at theta = 0 with a standard error of 1e-6, g = 1e-6 sin(theta / 1e-6) (derivative 1): the "
      "standard error is one of the scales tried, so the SE of g is 1e-6 to 1e-6 (a step of scale 1 gives nonsense)",
      abs(d0["se"].iloc[0] / 1e-6 - 1) < 1e-6, d0["se"].iloc[0])
thr = np.array([3e-5, 7e3])
Vr = np.array([[1e-12, 2e-6], [2e-6, 9e2]])
dr = est.delta_method(lambda t: np.array([t[0] / t[1], t[0] * t[1]]), thr, Vr)
Jr = np.array([[1 / thr[1], -thr[0] / thr[1] ** 2], [thr[1], thr[0]]])
check("delta_method, two functions of two parameters of sizes 3e-5 and 7e3: the joint covariance equals J V J' "
      "with the analytic J (1e-7)", np.allclose(dr.attrs["cov"], Jr @ Vr @ Jr.T, rtol=1e-7, atol=0), dr.attrs["cov"])

# ----------------------------------------------------------------------------------- 8. nls
tt = np.linspace(0, 8, 200)
yd = 3.0 * np.exp(-0.5 * tt) + 0.05 * np.random.default_rng(11).standard_normal(len(tt))
fits = {}
for c in (1.0, 24.0, 86400.0, 1e-3):
    for start in (0.3, 30.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = est.nls(lambda th, t: th[0] * np.exp(-th[1] * t), [2.0, start / c], yd, args=(tt * c,), names=["a", "b"])
        fits[(c, start)] = (r["params"]["a"], r["params"]["b"] * c, r["table"].loc["a", "se"],
                            r["table"].loc["b", "se"] * c, r["jacobian_cond"], r["converged"], r["warnings"])
ref_fit = fits[(1.0, 0.3)]
a_hat, b_hat = ref_fit[0], ref_fit[1]
Ja = np.column_stack([np.exp(-b_hat * tt), -a_hat * tt * np.exp(-b_hat * tt)])     # analytic Jacobian, days
res_ = yd - a_hat * np.exp(-b_hat * tt)
JJ = np.linalg.inv(Ja.T @ Ja)
V_hc1 = JJ @ (Ja.T * res_ ** 2) @ Ja @ JJ * len(tt) / (len(tt) - 2)
check("nls, y = a exp(-b t), t in days: the HC1 standard errors equal those from the analytic Jacobian (1e-6), "
      "and the normal equations hold at the estimate", rel(ref_fit[2:4], np.sqrt(np.diag(V_hc1))) < 1e-6
      and np.max(np.abs(Ja.T @ res_)) < 1e-6, (ref_fit, np.sqrt(np.diag(V_hc1))))
check("  ... t in hours, in seconds and in thousands of days, from a start near and one 60 times too high: the "
      "same a, b (rescaled) and standard errors to 1e-6, converged, no warning (v2.11.2, seconds: SE of b 59% "
      "too small and b off in the 6th digit)",
      all(rel(v[:4], ref_fit[:4]) < 1e-6 and v[5] and v[6] == [] for v in fits.values()),
      {k: rel(v[:4], ref_fit[:4]) for k, v in fits.items()})
check("  ... the reported condition number is that of the Jacobian with unit columns: the same in every unit "
      "(1e-6) and small here (v2.11.2: 6 in days, 8e5 in seconds)",
      all(abs(v[4] / ref_fit[4] - 1) < 1e-6 for v in fits.values()) and ref_fit[4] < 10, [v[4] for v in fits.values()])
real_steps, n_calls = est._stable_steps, {"n": 0}


def stale_first(G, th, th0):
    # the first steps of the search are far too large (a step of scale 1 for a rate of 6e-6), as if they had been
    # chosen where the search passed; the later ones are the real ones
    n_calls["n"] += 1
    return est._steps(np.asarray(th, float)) * 50 if n_calls["n"] == 1 else real_steps(G, th, th0)


est._stable_steps = stale_first
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_stale = est.nls(lambda th, t: th[0] * np.exp(-th[1] * t), [3.2, 0.52 / 86400], yd, args=(tt * 86400,))
finally:
    est._stable_steps = real_steps
check("nls whose search used steps chosen for another scale (forced here on its first choice): the solution is "
      "checked with steps chosen at the solution and the search starts again, so a, b and the SEs are the same (1e-6)",
      rel([r_stale["params"].iloc[0], r_stale["params"].iloc[1] * 86400, r_stale["table"]["se"].iloc[0],
           r_stale["table"]["se"].iloc[1] * 86400], ref_fit[:4]) < 1e-6 and n_calls["n"] >= 3, (n_calls, r_stale["params"]))

# ----------------------------------------------------------------------------------- 9. trinity_test
def trinity(*a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est.trinity_test(*a, **kw)


stats_ = {}
for c in (1.0, 1e4):
    xc = x1 * c
    lam_hat, lam0 = 1 / xc.mean(), 1.1 / c
    t1 = trinity(ll_exp, [lam_hat], R=[[1.0]], r=[lam0], args=(xc,))
    closed = [2 * n * (np.log(lam_hat / lam0) - 1 + lam0 * xc.mean()),          # LR
              n * (lam_hat - lam0) ** 2 / lam_hat ** 2,                         # Wald, observed information
              n * (1 - lam0 * xc.mean()) ** 2]                                  # LM
    stats_[c] = (t1["statistic"].to_numpy(), closed, t1["df"].tolist(), t1.attrs["restricted_params"])
check("trinity_test with a null that fixes the only parameter (H0: rate = 1.1 / c), k = q = 1: LR, Wald and LM "
      "equal their closed forms (1e-5), df 1, and the restricted parameter is the null's (v2.11.2: ValueError "
      "'need at least one array to concatenate')",
      all(rel(v[0], v[1]) < 1e-5 and v[2] == [1, 1, 1] for v in stats_.values())
      and abs(stats_[1e4][3][0] / 1.1e-4 - 1) < 1e-12, stats_)
check("  ... the three statistics are the same for the sample in units of 1 and of 1e4 (1e-5)",
      rel(stats_[1e4][0], stats_[1.0][0]) < 1e-5, (stats_[1.0][0], stats_[1e4][0]))
yn = np.random.default_rng(3).normal(0.1, 1.2, 300)
t2 = trinity(ll_norm, [0.0, 1.0], R=np.eye(2), r=[0.0, 1.0], args=(yn,))
nn, sy, syy = len(yn), yn.sum(), np.sum(yn ** 2)
ll_u = -nn / 2 * (np.log(2 * np.pi * yn.var()) + 1)
ll_r = -nn / 2 * np.log(2 * np.pi) - syy / 2
score_r = np.array([sy, -nn / 2 + syy / 2])
info_r = np.array([[nn, sy], [sy, syy - nn / 2]])       # minus the Hessian at (0, 1)
d2 = np.array([yn.mean(), yn.var() - 1.0])
info_u = np.array([[nn / yn.var(), 0.0], [0.0, nn / (2 * yn.var() ** 2)]])
closed2 = [2 * (ll_u - ll_r), d2 @ info_u @ d2, score_r @ np.linalg.solve(info_r, score_r)]
check("trinity_test, normal, H0: mean = 0 and variance = 1 (k = q = 2): LR, Wald and LM equal their closed forms "
      "(1e-5), df 2", rel(t2["statistic"].to_numpy(), closed2) < 1e-5 and t2["df"].tolist() == [2, 2, 2],
      (t2["statistic"].to_numpy(), closed2))
t3 = trinity(ll_norm, [0.0, 1.0], R=[[1.0, 0.0]], r=[0.0], args=(yn,))
check("trinity_test with q < k (H0: mean = 0) is as before: LR = n log(v_r / v_u) (1e-6), df 1",
      abs(t3.loc["LR", "statistic"] / (nn * np.log(np.mean(yn ** 2) / yn.var())) - 1) < 1e-6 and t3["df"].tolist() == [1, 1, 1],
      t3)
try:
    trinity(ll_exp, [1 / x1.mean()], R=[[1.0]], r=[-1.0], args=(x1,))
    msg = "no error"
except ValueError as e:
    msg = str(e)
check("trinity_test with a null outside the model's domain (rate = -1): a ValueError that says so",
      "not finite at the parameters H0 fixes" in msg, msg)

# ----------------------------------------------------------------------------------- 9b. review r1-A
# S1-1: starting values of 1e-10 on parameters of scale 1. Reference: OLS.
rgA = np.random.default_rng(1)
xA = rgA.normal(size=400)
yA = 1.0 + 2.0 * xA + rgA.normal(size=400) * 1.5


def ll_reg(th, x, y):
    return -0.5 * np.log(2 * np.pi) - th[2] - 0.5 * ((y - th[0] - th[1] * x) / np.exp(th[2])) ** 2


XA = np.column_stack([np.ones(400), xA])
bA = np.linalg.lstsq(XA, yA, rcond=None)[0]
refA = np.r_[bA, 0.5 * np.log(np.mean((yA - XA @ bA) ** 2))]
tiny = {}
for th0 in ([1e-10, 1e-10, 0.0], [1e-12, 1e-12, 1e-12], [0.0, 1e-10, 0.0]):
    for meth in ("newton", "bfgs"):
        r, _ = fit(ll_reg, th0, args=(xA, yA), method=meth)
        tiny[(tuple(th0), meth)] = (float(np.max(np.abs(r["params"].to_numpy() - refA))), r["converged"])
check("starting values of 1e-10 and 1e-12 on parameters that belong at 1 and 2 (normal regression; Newton, which "
      "falls back to BFGS there, and BFGS): the OLS estimates to 1e-6, converged (review r1-A: BFGS in units of the "
      "starting value stopped where it started, 2.1 away, with converged = True)",
      all(e < 1e-6 and c for e, c in tiny.values()), tiny)

# S1-2: a slope estimated at about 0, counts of 1e4, a regressor in units of 1000, the Poisson log-likelihood written
# without its constant (as ll_pois above). Reference: Newton on the analytic score, and the analytic information.
worstA = {}
for const in (False, True):
    for seed in range(5):
        rg = np.random.default_rng(seed)
        xs_ = rg.normal(size=400) * 1000
        yq = rg.poisson(np.exp(9.2 + 0.0 * xs_)).astype(float)
        Xq = np.column_stack([np.ones(400), xs_])
        th = np.array([np.log(yq.mean()), 0.0])
        for _ in range(50):
            mu = np.exp(Xq @ th)
            th = th + np.linalg.solve(Xq.T @ (Xq * mu[:, None]), Xq.T @ (yq - mu))
        mu = np.exp(Xq @ th)
        Vh = np.linalg.inv(Xq.T @ (Xq * mu[:, None]))
        Vs = Vh @ (Xq.T @ (Xq * ((yq - mu) ** 2)[:, None])) @ Vh
        cq = special.gammaln(yq + 1) if const else 0.0
        for cov, V in (("hessian", Vh), ("sandwich", Vs)):
            r, w = fit(lambda b, X, y: y * (X @ b) - np.exp(X @ b) - cq, [9.0, 0.0], args=(Xq, yq), cov_type=cov)
            e = float(np.max(np.abs(r["table"]["se"].to_numpy() / np.sqrt(np.diag(V)) - 1))) if r["converged"] else np.inf
            worstA[(const, cov)] = max(worstA.get((const, cov), 0.0), e)
check("a slope estimated at about 0 with a regressor in units of 1000 and counts of 1e4, Poisson without and with "
      "its constant, 5 samples: Hessian standard errors within 1e-5 of the analytic information and sandwich ones "
      "within 1e-4 (review r1-A: 10 times the step of the scores gave a Hessian that was noise there, standard "
      "errors up to 60% off or 0; v2.11.2 was 1e-3 off)",
      all(v < (1e-5 if c == "hessian" else 1e-4) for (_, c), v in worstA.items()), worstA)

# the same design on 16 more samples (seeds 60 to 75), without the constant. Two of them showed, after the first
# correction, what one CI machine had shown on another sample: a step far too small whose two second differences were
# exactly equal (standard error 42% off, converged), and a gradient that was noise of 2e-4 standard errors (not
# converged, with the right estimate).
more = {}
for seed in list(range(60, 76)) + [13, 35, 36]:      # 13, 35, 36: three of the 12 that an intermediate state of
                                                       # the correction left as not converged (r1fix/rep_ci_2.log)
    rg = np.random.default_rng(seed)
    xs_ = rg.normal(size=400) * 1000
    yq = rg.poisson(np.exp(9.2 + 0.0 * xs_)).astype(float)
    Xq = np.column_stack([np.ones(400), xs_])
    th = np.array([np.log(yq.mean()), 0.0])
    for _ in range(50):
        mu = np.exp(Xq @ th)
        th = th + np.linalg.solve(Xq.T @ (Xq * mu[:, None]), Xq.T @ (yq - mu))
    seq = np.sqrt(np.diag(np.linalg.inv(Xq.T @ (Xq * np.exp(Xq @ th)[:, None]))))
    r, w = fit(lambda b, X, y: y * (X @ b) - np.exp(X @ b), [9.0, 0.0], args=(Xq, yq))
    more[seed] = (r["converged"], float(np.max(np.abs(r["table"]["se"].to_numpy() / seq - 1))),
                  float(np.max(np.abs(r["params"].to_numpy() - th) / seq)), len(w))
check("19 more samples of that design: every fit converged without a warning, estimates within 1e-4 standard errors "
      "of the Newton solution on the analytic score and standard errors within 1e-5 of the analytic information "
      "(agreement of two second differences is not enough to accept a step: the rounding the sum can carry counts)",
      all(c and e < 1e-5 and d < 1e-4 and nw == 0 for c, e, d, nw in more.values()),
      {k_: v for k_, v in more.items() if not (v[0] and v[1] < 1e-5 and v[2] < 1e-4 and v[3] == 0)})
flat = lambda t, c=10.0: np.full(50, c) - 0.5 * (t[0] - 1.0) ** 2 * np.ones(50)
Hn, qn = est._curvature_steps(flat, np.array([1.0]), [np.array([1e-9]), np.array([1.0])])
check("_curvature_steps: a candidate whose second difference is below the rounding of the sum is not taken "
      "(contributions of 10 - (theta-1)^2/2; the step of scale 1e-9 changes them by 1e-27): the step of scale 1 is "
      "kept, its error is reported below 1e-5, and the Hessian is -50 (1e-5)",
      abs(Hn[0] / (10 * est._EPS3) - 1) < 1e-12 and qn[0] < 1e-5
      and abs(est._hessian_values(flat, np.array([1.0]), Hn)[0, 0] / -50 - 1) < 1e-5, (Hn, qn))
big = lambda t: flat(t, 1e8)
Hb, qb = est._curvature_steps(big, np.array([1.0]), [np.array([1e-9]), np.array([1.0])])
rb_, wb_ = fit(lambda t: big(t), [0.5])
check("  ... and when a constant of 1e8 in every contribution leaves no candidate above the rounding, the error is NaN "
      "and mle does not report the fit as converged (no standard error is made up)",
      np.isnan(qb[0]) and not rb_["converged"], (Hb, qb, rb_["converged"], wb_))

# the second-difference steps, on closed forms
xq = np.random.default_rng(8).normal(size=200) * 1e6
yq2 = 3e-7 * xq + np.random.default_rng(9).normal(size=200)
quad = lambda t: -0.5 * (yq2 - t[0] * xq) ** 2
Hs, qs_ = est._curvature_steps(quad, np.array([0.0]), [np.array([0.0]), np.array([1.0]), np.array([1e-6])])
check("_curvature_steps and _hessian_values on a quadratic in a slope whose regressor is in units of 1e6: the Hessian "
      "is -sum(x^2) to 1e-9, the disagreement reported is below 1e-9, and the candidate of scale 0 is skipped",
      abs(est._hessian_values(quad, np.array([0.0]), Hs)[0, 0] / -np.sum(xq ** 2) - 1) < 1e-9 and qs_[0] < 1e-9, (Hs, qs_))
lg_ = lambda t: np.log(t[0]) * np.ones(50) - t[0] * np.linspace(0.5, 1.5, 50)          # d2 = -50 / t^2
for t0, scales in ((2e-4, [np.array([2e-4]), np.array([1.0])]), (3.0, [np.array([3.0]), np.array([1.0])])):
    Hc, qc = est._curvature_steps(lg_, np.array([t0]), scales)
    check(f"_curvature_steps at theta = {t0:g} on n log(theta) - theta sum(x): the Hessian from the chosen step is "
          "-n / theta^2 to 1e-6 (the candidate of scale 1 leaves the domain at 2e-4 and is skipped; at 3 the two "
          "candidates are close and either serves)",
          abs(est._hessian_values(lg_, np.array([t0]), Hc)[0, 0] / (-50 / t0 ** 2) - 1) < 1e-6, (Hc, qc))
two = lambda t: -0.5 * (t[0] - 1) ** 2 * np.ones(10) - 0.5 * (t[1] + 2) ** 2 * np.ones(10) - 0.3 * t[0] * t[1] * np.ones(10)
check("_hessian_values, off-diagonal: for -5 (a-1)^2 - 5 (b+2)^2 - 3 a b the matrix is [[-10, -3], [-3, -10]] (1e-8)",
      np.allclose(est._hessian_values(two, np.array([0.4, -1.0]), np.array([1e-3, 2e-3])), [[-10, -3], [-3, -10]], atol=1e-8))
Hse, _ = est._curvature_steps(lg_, np.array([3.0]), [np.array([0.0])], se=np.array([0.4]))
check("_curvature_steps with se: when no scale gives a candidate, the step is 0.1 or 1 standard error",
      bool(np.isclose(Hse[0], 0.04) or np.isclose(Hse[0], 0.4)), Hse)

# S2-1: no Hessian to check convergence with
r, w = fit(lambda t, y: -0.5 * (y - t[0] - t[1]) ** 2, [0.1, 0.2], args=(yA,))
check("a model whose two parameters enter only as their sum: not reported as converged, the warning says that "
      "convergence could not be verified, step_se is NaN and no standard error is 0 (review r1-A: converged = True "
      "and SE = 0, p = 0)",
      not r["converged"] and np.isnan(r["step_se"]) and any("could not be verified" in m for m in w)
      and not np.any(r["table"]["se"].to_numpy() == 0), (r["converged"], r["step_se"], r["table"]["se"].tolist(), w))
yb_ = np.ones(10 ** 5)
yb_[:2] = 0
r, w = fit(lambda t, y: y * np.log(t[0]) + (1 - y) * np.log(1 - t[0]), [0.9999], args=(yb_,))
ref_se = np.sqrt(2e-5 * (1 - 2e-5) / 1e5)
check("a probability 2e-5 from the border of its domain: either the standard error is right (1e-4) and the fit is "
      "converged, or it is NaN and the fit is not converged; never converged without a standard error",
      (r["converged"] and abs(r["table"]["se"].iloc[0] / ref_se - 1) < 1e-4)
      or (not r["converged"] and np.isnan(r["table"]["se"].iloc[0])), (r["converged"], r["table"]["se"].iloc[0], ref_se, w))

# the warning of an unstable numerical Hessian, both sides
yk = np.random.default_rng(4).normal(2.0, 1.0, 300)
rk, wk = fit(lambda t, y: -0.5 * (y - t[0]) ** 2 - 0.3 * abs(t[0] - 2.0), [1.5], args=(yk,), names=["mu"])
rs_, ws_ = fit(lambda t, y: -0.5 * (y - t[0]) ** 2, [1.5], args=(yk,), names=["mu"])
check("a log-likelihood with a kink at its maximum (a term -0.3 |mu - 2| per observation): a warning says the "
      "numerical Hessian is not stable for mu and that the Hessian-based standard errors are approximate; the same "
      "likelihood without the kink has no such warning and the standard error 1/sqrt(n) (1e-8)",
      any("numerical Hessian is not stable for mu" in m for m in wk)
      and not any("not stable" in m for m in ws_) and abs(rs_["table"]["se"].iloc[0] * np.sqrt(300) - 1) < 1e-8, (wk, ws_))

# S2-6: maxiter and BFGS
r0, _ = fit(ll_pois, np.r_[np.log(yp.mean()), 0, 0], args=(Xp, yp), method="bfgs", maxiter=0)
rb, _ = fit(ll_pois, np.r_[np.log(yp.mean()), 0, 0], args=(Xp, yp), method="bfgs")
check("method='bfgs' with maxiter = 0 does not fit (0 iterations, not converged: the Newton steps after BFGS obey "
      "maxiter), and a full fit counts them in 'iterations'",
      r0["iterations"] == 0 and not r0["converged"] and rb["converged"] and rb["iterations"] >= 1, (r0["iterations"], rb["iterations"]))

# S2-2: redundant and contradictory restrictions
th3 = [0.0, 0.0, 0.0]
I3 = trinity(ll_reg, th3, R=np.eye(3), r=[0.9, 1.9, 0.4], args=(xA, yA))
A4 = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [1.0, 1.0, 1.0]])
red = trinity(ll_reg, th3, R=A4, r=[0.9, 1.9, 0.4, 3.2], args=(xA, yA))
check("trinity_test with a redundant row that agrees with the others (4 rows of rank 3): the three statistics of "
      "the 3 independent rows (1e-8), df 3 (v2.11.2 and the first v2.11.3: LinAlgError or a Wald of 1e15)",
      rel(red["statistic"].to_numpy(), I3["statistic"].to_numpy()) < 1e-8 and red["df"].tolist() == [3, 3, 3], (red, I3))
one_ = trinity(ll_reg, th3, R=[[0.0, 1.0, 0.0]], r=[1.9], args=(xA, yA))
tri = trinity(ll_reg, th3, R=[[0.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, -3.0, 0.0]], r=[1.9, 3.8, -5.7], args=(xA, yA))
check("  ... and three multiples of one row: the statistics of the single row (1e-8), df 1",
      rel(tri["statistic"].to_numpy(), one_["statistic"].to_numpy()) < 1e-8 and tri["df"].tolist() == [1, 1, 1], (tri, one_))
try:
    trinity(ll_reg, th3, R=A4, r=[0.9, 1.9, 0.4, 3.5], args=(xA, yA))
    msg = "no error"
except ValueError as e:
    msg = str(e)
check("trinity_test with rows that contradict each other: a ValueError that says the restrictions have no solution, "
      "with the rank and the size of the miss (it returned LR and LM at a point outside H0)",
      "have no solution" in msg and "rank 3 out of 4" in msg, msg)

# the LM statistic on the design of S1-2 (H0: slope = 0; the restricted slope is exactly 0, the unrestricted about 0).
# Closed form: s' I^-1 s at the restricted estimate, with s = X'(y - ybar) and I = ybar X'X.
rgL = np.random.default_rng(2)
xL = rgL.normal(size=400) * 1000
yL = rgL.poisson(np.exp(9.2 + 0.0 * xL)).astype(float)
XL = np.column_stack([np.ones(400), xL])
sL = XL.T @ (yL - yL.mean())
lm_closed = float(sL @ np.linalg.solve(yL.mean() * XL.T @ XL, sL))
tL = trinity(lambda b, X, y: y * (X @ b) - np.exp(X @ b), [9.0, 0.0], R=[[0.0, 1.0]], r=[0.0], args=(XL, yL))
check("trinity_test, LM of H0: slope = 0 on the Poisson without its constant, counts of 1e4, regressor in units of "
      "1000: the closed form s' I^-1 s to 1e-5 (the Hessian at the restricted estimate from second differences "
      "with their own steps, not 10 times the step of the scores)",
      abs(tL.loc["LM (score)", "statistic"] / lm_closed - 1) < 1e-5, (tL.loc["LM (score)", "statistic"], lm_closed))
nit = {}
real_min = est.optimize.minimize


def spy(*a, **k):
    res = real_min(*a, **k)
    nit["n"] = int(res.nit)
    return res


est.optimize.minimize = spy
try:
    rs, _ = fit(ll_pois, np.r_[np.log(yp.mean()), 0, 0], args=(Xp, yp), method="bfgs")
finally:
    est.optimize.minimize = real_min
check("method='bfgs': 'iterations' is BFGS's own count plus the Newton steps that follow it (more than BFGS's)",
      rs["iterations"] > nit["n"] >= 1, (rs["iterations"], nit))

# ----------------------------------------------------------------------------------- 9c. review r2
# S2-1: after the refinement at the solution the search goes on; if a parameter then "moved", the steps were chosen
# again WITHOUT the refinement's scales, the search went back to a biased point and judged itself there (converged,
# 0.16 standard errors off). Counts of e^11.5, the slope started at exactly 0, the reviewer's three samples.
offs = {}
for seed, xu in ((24, 1e3), (65, 1e3), (22, 1e-6)):
    rg = np.random.default_rng(seed)
    xs_ = rg.normal(size=400) * xu
    yq = rg.poisson(np.exp(11.5 + 0.0 * xs_)).astype(float)
    Xq = np.column_stack([np.ones(400), xs_])
    r, w = fit(lambda b, X, y: y * (X @ b) - np.exp(X @ b), [11.500954834238954, 0.0], args=(Xq, yq), cov_type="sandwich")
    th = r["params"].to_numpy().copy()
    for _ in range(40):
        mu = np.exp(Xq @ th)
        th = th + np.linalg.solve(Xq.T @ (Xq * mu[:, None]), Xq.T @ (yq - mu))
    seq = np.sqrt(np.diag(np.linalg.inv(Xq.T @ (Xq * np.exp(Xq @ th)[:, None]))))
    offs[(seed, xu)] = (r["converged"], float(np.max(np.abs(r["params"].to_numpy() - th) / seq)))
check("three samples in which the search continued at the solution and a parameter left its scale: a fit reported as "
      "converged is within 1e-3 standard errors of the Newton solution on the analytic score (review r2: 0.16, "
      "0.017 and 0.10 standard errors off, converged)",
      all((not c) or d < 1e-3 for c, d in offs.values()) and offs[(24, 1e3)][0] and offs[(65, 1e3)][0], offs)

# S3-1: without a negative definite Hessian no cov_type has standard errors
rn, _ = fit(lambda t, y: -0.5 * (y - t[0] - t[1]) ** 2, [0.1, 0.2], args=(yA,), cov_type="sandwich")
check("the model whose parameters enter only as their sum, cov_type='sandwich': every standard error is NaN (the "
      "sandwich of a Hessian that is not negative definite is positive and was shown)",
      not rn["converged"] and bool(np.all(np.isnan(rn["table"]["se"].to_numpy()))), rn["table"]["se"].tolist())

dev = yA - yA.mean()
for cov in ("sandwich", "opg", "hessian"):
    rsd, wsd = fit(lambda t, y: -0.5 * (y - t[0]) ** 2 + 0.5 * t[1] ** 2 + t[1] * dev, [yA.mean(), 0.0], args=(yA,), cov_type=cov)
    check(f"a saddle (a maximum in one parameter, a minimum in the other, scores that are not 0 by observation), "
          f"cov_type='{cov}': not converged and BOTH standard errors NaN (the sandwich there is a positive number)",
          not rsd["converged"] and bool(np.all(np.isnan(rsd["table"]["se"].to_numpy()))), (rsd["table"]["se"].tolist(), wsd))

# S1-1: trinity_test and a fit that did not converge
def trinity_w(*a, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = est.trinity_test(*a, **kw)
    return t, [str(i.message) for i in w]


good_u, _ = fit(ll_reg, [0.0, 0.0, 0.0], args=(xA, yA))
tg_, wg_ = trinity_w(ll_reg, [0.0, 0.0, 0.0], R=[[0.0, 1.0, 0.0]], r=[1.9], args=(xA, yA), unrestricted=good_u)
check("trinity_test with fits that converged: no warning, three finite statistics equal to those of a call that "
      "fits the unrestricted model itself (1e-9), attrs say both converged",
      wg_ == [] and bool(np.all(np.isfinite(tg_["statistic"]))) and rel(tg_["statistic"].to_numpy(), one_["statistic"].to_numpy()) < 1e-9
      and tg_.attrs["unrestricted_converged"] and tg_.attrs["restricted_converged"] and tg_.attrs["warnings"] == [], (tg_, wg_))
bad_u = dict(good_u, converged=False, warnings=["the reason the fit gave"])
tb_, wb2 = trinity_w(ll_reg, [0.0, 0.0, 0.0], R=[[0.0, 1.0, 0.0]], r=[1.9], args=(xA, yA), unrestricted=bad_u)
check("trinity_test given an unrestricted fit that did not converge: the three statistics and p-values are NaN, one "
      "warning names the unrestricted fit and repeats its reason, and attrs record it (review r2: the numbers came "
      "out with no warning)",
      bool(np.all(np.isnan(tb_["statistic"])) and np.all(np.isnan(tb_["p"]))) and len(wb2) == 1
      and "unrestricted fit did not converge" in wb2[0] and "the reason the fit gave" in wb2[0]
      and tb_.attrs["unrestricted_converged"] is False and tb_.attrs["restricted_converged"] is True, (tb_, wb2))
# a negative LR as it happens: a local maximum. Cauchy location, 30 observations around 0 and 12 around 10, started
# at 10. Closed forms at the global maximum (Newton on the analytic score from 0) and at mu = 0.
rgC = np.random.default_rng(1)
yC = np.r_[rgC.normal(0, 1, 30), rgC.normal(10, 1, 12)]
ll_c = lambda m, y: -np.log(np.pi) - np.log1p((y - m[0]) ** 2)
sc_c = lambda m: float(np.sum(2 * (yC - m) / (1 + (yC - m) ** 2)))
in_c = lambda m: float(np.sum(2 * (1 - (yC - m) ** 2) / (1 + (yC - m) ** 2) ** 2))
mC = 0.0
for _ in range(50):
    mC += sc_c(mC) / in_c(mC)
closedC = np.array([2 * (ll_c([mC], yC).sum() - ll_c([0.0], yC).sum()), mC ** 2 * in_c(mC), sc_c(0.0) ** 2 / in_c(0.0)])
tl_, wl_ = trinity_w(ll_c, [10.0], R=[[1.0]], r=[0.0], args=(yC,))
tg0, wg0 = trinity_w(ll_c, [0.0], R=[[1.0]], r=[0.0], args=(yC,))
check("trinity_test when the unrestricted search stops at a local maximum (the restricted fit has the higher "
      "log-likelihood): LR AND Wald are NaN, with one warning that says so; the LM, which does not use that fit's "
      "estimate, is the closed form (1e-5). Review r3: the Wald was 763, p = 7e-168, next to the warning",
      bool(np.isnan(tl_.loc["LR", "statistic"]) and np.isnan(tl_.loc["Wald", "statistic"])) and len(wl_) == 1
      and "higher log-likelihood" in wl_[0] and "LR and Wald" in wl_[0]
      and abs(tl_.loc["LM (score)", "statistic"] / closedC[2] - 1) < 1e-5, (tl_, wl_, closedC))
check("  ... and started at 0 the three statistics are the closed forms at the global maximum (1e-5), no warning",
      wg0 == [] and rel(tg0["statistic"].to_numpy(), closedC) < 1e-5, (tg0, closedC))

# review r3, S1-1: a likelihood that is not concave and a null far from the estimates. Weibull in (log shape,
# log scale), H0 on the log scale.
rgW = np.random.default_rng(3)
tW = rgW.weibull(1.5, 200) * 2.0


def ll_wb(th, t):
    return th[0] - np.exp(th[0]) * th[1] + (np.exp(th[0]) - 1) * np.log(t) - (t / np.exp(th[1])) ** np.exp(th[0])


def info_wb(th):
    """Minus the analytic Hessian of the Weibull log-likelihood in (a = log shape, b = log scale)."""
    k_, z = np.exp(th[0]), np.log(tW) - th[1]
    u = np.exp(k_ * z)                                     # (t / scale)^shape
    daa = np.sum(k_ * z - k_ * z * u - (k_ * z) ** 2 * u)
    dab = np.sum(-k_ + k_ * u + k_ ** 2 * z * u)
    dbb = np.sum(-k_ ** 2 * u)
    return -np.array([[daa, dab], [dab, dbb]])


near_, wn_ = trinity_w(ll_wb, [0.3, 0.6], R=[[0.0, 1.0]], r=[np.log(2.0) + 0.05], args=(tW,))
far_, wf_ = trinity_w(ll_wb, [0.3, 0.6], R=[[0.0, 1.0]], r=[np.log(2.0) + 1.0], args=(tW,))
eig_far = np.linalg.eigvalsh(info_wb(far_.attrs["restricted_params"]))
eig_near = np.linalg.eigvalsh(info_wb(near_.attrs["restricted_params"]))
check("Weibull, H0 one unit of log scale away: the analytic information at the restricted estimates has a negative "
      "eigenvalue, and the LM is NaN with a warning that says the observed information is not positive definite; LR "
      "and Wald are reported, finite and large (it returned a negative LM with p = 1 and no warning, next to an LR "
      "that rejects)",
      eig_far.min() < 0 and np.isnan(far_.loc["LM (score)", "statistic"]) and len(wf_) == 1
      and "not positive definite" in wf_[0] and far_.loc["LR", "statistic"] > 50 and far_.loc["Wald", "statistic"] > 50,
      (far_, wf_, eig_far))
check("  ... and with H0 0.05 away the information is positive definite, the three statistics are finite and within "
      "5% of each other, and there is no warning",
      eig_near.min() > 0 and wn_ == [] and bool(np.all(np.isfinite(near_["statistic"])))
      and near_["statistic"].max() / near_["statistic"].min() < 1.05, (near_, wn_, eig_near))
for flag in (np.False_, 0):
    tf_, wf2 = trinity_w(ll_reg, [0.0, 0.0, 0.0], R=[[0.0, 1.0, 0.0]], r=[1.9], args=(xA, yA),
                         unrestricted=dict(good_u, converged=flag, warnings=["why"]))
    check(f"an unrestricted fit whose 'converged' is {flag!r} (not Python's False: read from JSON or from numpy) is "
          "treated as not converged: three NaN and a warning",
          bool(np.all(np.isnan(tf_["statistic"]))) and len(wf2) == 1 and tf_.attrs["unrestricted_converged"] is False, (tf_, wf2))
check("the covariance returned follows the table: all NaN at the saddle (delta_method on it gave a standard error "
      "of 2.5e-9), and finite in a fit that did not converge but has a negative definite Hessian (maxiter = 0), "
      "whose standard errors are kept",
      bool(np.all(np.isnan(rsd["cov"].to_numpy()))) and not r0["converged"] and np.isfinite(r0["step_se"])
      and bool(np.all(np.isfinite(r0["cov"].to_numpy())) and np.all(np.isfinite(r0["table"]["se"].to_numpy()))),
      (rsd["cov"], r0["step_se"], r0["table"]["se"].tolist()))
real_mle = est.mle


def stubborn(*a, **k):                                   # the restricted fit (the one with fewer parameters) fails
    out = real_mle(*a, **k)
    return dict(out, converged=False, warnings=["restricted reason"]) if out["k"] < 3 else out


est.mle = stubborn
try:
    tr_, wr_ = trinity_w(ll_reg, [0.0, 0.0, 0.0], R=[[0.0, 1.0, 0.0]], r=[1.9], args=(xA, yA))
finally:
    est.mle = real_mle
check("trinity_test when the restricted fit did not converge: LR and LM are NaN, the Wald (which does not use it) "
      "is reported, and the warning names the restricted fit",
      bool(np.isnan(tr_.loc["LR", "statistic"]) and np.isnan(tr_.loc["LM (score)", "statistic"]))
      and rel([tr_.loc["Wald", "statistic"]], [one_.loc["Wald", "statistic"]]) < 1e-9 and len(wr_) == 1
      and "restricted fit did not converge" in wr_[0] and "restricted reason" in wr_[0]
      and tr_.attrs["restricted_converged"] is False, (tr_, wr_))
rgS = np.random.default_rng(0)
xS = rgS.normal(size=400) * 1e6
yS = rgS.poisson(np.exp(9.2 + 0.0 * xS)).astype(float)
XS = np.column_stack([np.ones(400), xS])
sS = XS.T @ (yS - yS.mean())
lmS = float(sS @ np.linalg.solve(yS.mean() * XS.T @ XS, sS))
tS, wS = trinity_w(lambda b, X, y: y * (X @ b) - np.exp(X @ b), [9.0, 0.0], R=[[0.0, 1.0]], r=[0.0], args=(XS, yS))
shown = tS["statistic"].to_numpy()
check("the reviewer's design (Poisson, a regressor in units of 1e6, the slope started at 0): no statistic is reported "
      "wrong in silence: either the unrestricted fit converged and the LM is the closed form (1%), or there is a "
      "warning and what could not be computed is NaN (it returned LR = -6e4, Wald = -7e161, p = 1, no warning)",
      (len(wS) >= 1 and bool(np.all(np.isnan(shown)))) or (wS == [] and abs(shown[2] / lmS - 1) < 0.01), (tS, wS))

# ----------------------------------------------------------------------------------- 10. gmm untouched
src = (ROOT / "econometrics" / "scripts" / "estimation.py").read_text(encoding="utf-8").replace("\r\n", "\n")
part = src[src.index("\ndef _gmm_S("):]
UNDO = [('''def _stable_steps(G, th, th0):
    """Central-difference steps chosen per parameter by stability (v2.8.0 review r3, S2-2, for gmm; from v2.11.3
    also for mle, nls, delta_method and trinity_test, with G the contributions each of them differentiates: the
    log-likelihood contributions as one column, or the scores when given; the fitted values; g as one row. th0 is
    a second scale for each parameter: the starting values, or the standard errors in delta_method).
''', '''def _gmm_steps(G, th, th0):
    """Central-difference steps for gmm's derivatives, chosen per parameter by stability (v2.8.0 review r3, S2-2).
'''), ('''

_gmm_steps = _stable_steps      # the name gmm uses; one function, so gmm's numbers did not change in v2.11.3
''', "")]
# v2.12.0: three more documented edits. The Parzen kernel (one line of _gmm_S now calls _hac_weight, defined above
# it, and three lines of gmm's docstring name the kernel), and the functions appended after lr_test (_as_starts to
# indirect_inference), which gmm does not call. The appended block is cut at its banner.
TAIL = '''

# =============================================================================
# Estimation by simulation (v2.12.0): score matching (EMM) and indirect inference
# =============================================================================
'''
tail_once = part.count(TAIL) == 1
part = part[:part.index(TAIL)] if tail_once else part          # ends with the newline that ends lr_test
UNDO += [('''        w = _hac_weight(kernel, j, lags)
''', '''        w = 1.0 - j / (lags + 1.0) if kernel == "bartlett" else 1.0
'''), ('''             an integer L: HAC with L lags, `kernel` "bartlett" (Newey-West 1987, always positive
             semidefinite), "parzen" (v2.12.0; smoother weights, also positive semidefinite) or "truncated"
             (equal weights, Hansen-Singleton 1982 with a known MA(L) error; may be indefinite).''',
         '''             an integer L: HAC with L lags, `kernel` "bartlett" (Newey-West 1987, always positive
             semidefinite) or "truncated" (equal weights, Hansen-Singleton 1982 with a known MA(L) error;
             may be indefinite).''')]
# v2.12.8: four documented edits: a paragraph at the end of gmm's docstring (simulated moments, R2 of the D/C
# triage) and lr_test's boundary paragraph, notice and warning (item 42; numbers revised in review r1, S3-2).
# Undone here new -> old.
UNDO += [
    ('    2000), not by a cut on this statistic. Try several starting values: GMM criteria of\n    nonlinear models have flat valleys (gamma and beta of an Euler equation trade off).\n    Never pass moments computed on simulated rows (simulated method of moments, score matching): gmm takes the\n    N simulated rows for the sample, so its standard errors ignore the n data rows and come out about\n    sqrt(1 + N/n) times too small (4.6 with N = 20n), and its J is not a test of the model (v2.12.8). Use emm or\n    indirect_inference, which count the data and the simulation."""',
     '    2000), not by a cut on this statistic. Try several starting values: GMM criteria of\n    nonlinear models have flat valleys (gamma and beta of an Euler equation trade off)."""'),
    ('    boundary : True when the null puts a parameter on the edge of its space (a variance of 0, an ARCH\n    coefficient of 0): with one such parameter and every other parameter identified under the null (ARCH(1)\n    against constant variance, one variance component) the reference is the 50:50 mixture (Self and Liang 1987);\n    with more, the mixture weights depend on the model and the chi2 p-value is conservative. Neither holds when\n    another parameter is not identified under the null (v2.12.8): GARCH(1,1) against constant variance, where\n    beta means nothing once alpha = 0, or a mixture weight of 0. The reference is then a supremum (Andrews and\n    Ploberger 1994; Andrews 2001). Measured with iid normal returns, n 500 and 2000, 1000 or 2000 samples per cell,\n    two sets of seeds, arch\'s default start or five starts (Monte Carlo SE about 1 point): the mixture p rejected\n    20.2% to 23.4% at 5%, chi2(1) 10.6% to 12.3%, chi2(2) 3.8% to 4.6%; the ARCH(1) with the mixture 4.7% and\n    4.0% (default start). There, bootstrap the LR from the restricted fit or use a\n    sup-type test, and say that the chi2 p-value is approximate."""',
     '    boundary : True when the null puts a parameter on the edge of its space (a variance of 0, an ARCH\n    coefficient of 0): with one such parameter the reference is the 50:50 mixture (Self and Liang 1987);\n    with more, the mixture weights depend on the model and the chi2 p-value is conservative."""'),
    ('        warns.append(_finding("notice", "boundary null with one restriction: p from the 50:50 mixture of chi2(0) "\n                              "and chi2(1) (Self and Liang 1987), half the chi2(1) p-value. It holds only when every "\n                              "other parameter is identified under the null (ARCH(1) against constant variance), not "\n                              "when one is not (GARCH(1,1) against constant variance: beta means nothing once alpha = "\n                              "0; with iid normal returns this p rejected about 20% to 23% at 5%)",\n                              "say that the null is on the boundary when you report the test; if another parameter is "\n                              "not identified under the null, bootstrap the LR from the restricted fit instead of "\n                              "using this p"))',
     '        warns.append(_finding("notice", "boundary null with one restriction: p from the 50:50 mixture of chi2(0) "\n                              "and chi2(1) (Self and Liang 1987), half the chi2(1) p-value",\n                              "say that the null is on the boundary when you report the test"))'),
    ('            warns.append(_finding("warning", f"boundary null with {df} restrictions: the chi2({df}) p-value is "\n                                  "approximate. It is conservative when every parameter is identified under the null "\n                                  "(the reference is a mixture whose weights depend on the model); when one is not "\n                                  "(GARCH\'s beta once alpha = 0, a mixture\'s component) the reference is a supremum",\n                                  "report it as approximate (an upper bound only in the identified case), or "\n                                  "bootstrap the LR under the null from the restricted fit"))',
     '            warns.append(_finding("warning", f"boundary null with {df} restrictions: the chi2({df}) p-value is "\n                                  "conservative (the true reference is a mixture whose weights depend on the model)",\n                                  "report it as an upper bound on the p-value, or bootstrap the LR under the null"))'),
]
# v2.12.15: one documented edit in gmm: the finding for a variance that is zero or negative and the kind of
# standard error recorded in the table, right after the table is made. Undone here (the lines are removed).
UNDO += [('''    tab = _table(th, V, names, alpha)
    if tab.attrs["no_se"]:                                   # v2.12.15
        warns.append(_finding("warning", *_no_se_text(tab.attrs["no_se"])))
    tab.attrs["se_type"] = ("GMM sandwich, " + (f"HAC ({int(hac_lags)} lags, {kernel} kernel)" if hac_lags
                                                else "heteroskedasticity-robust moments"))
''', '''    tab = _table(th, V, names, alpha)
''')]
# v2.12.15, review r1 (F3): a second documented edit in gmm. Its bound test reads a missing standard error as "at the
# bound" (through _near_bound, as emm and indirect_inference do), because a zero variance is NaN since this version
# and the old test skipped it. With a finite standard error the condition is the same. Undone here new -> old.
UNDO += [('''            if _near_bound(th[j], se[j], b):       # review r1 (F3): also with no standard error (NaN since v2.12.15)
                where = f"is within one SE ({se[j]:.3g}) of" if np.isfinite(se[j]) else "is at"
                warns.append(_finding(
                    "warning", f"{names[j]} = {th[j]:.6g} {where} its {side} bound {b:g}",''',
          '''            if np.isfinite(b) and np.isfinite(se[j]) and abs(th[j] - b) <= max(se[j], 1e-8 * (1 + abs(b))):
                warns.append(_finding(
                    "warning", f"{names[j]} = {th[j]:.6g} is within one SE ({se[j]:.3g}) of its {side} bound {b:g}",''')]
# v2.12.18: four documented edits in gmm. The check of hac_lags (a name such as "andrews" ended in Python's
# "invalid literal for int()", and 2.0 in a TypeError inside range(): the skill's message, and int()), the
# notice for an interval that passes a bound (the helper of emm and indirect_inference), and two sentences of
# the docstring. Undone here new -> old.
UNDO += [('    if hac_lags is not None:\n        # v2.12.18: a rule by name ("andrews", "auto") ended in Python\'s "invalid literal for int()"\n        try:\n            bad = int(hac_lags) != hac_lags or hac_lags < 0          # int("4") != "4": a name is never a number here\n        except Exception:  # noqa: BLE001  (NaN, inf, a list: whatever is not a whole number of lags)\n            bad = True\n        if bad:\n            raise ValueError(\n                f"hac_lags must be None or a non-negative integer (a number of lags), not {hac_lags!r}"\n                + (": the rules \'auto\' and \'andrews\' exist in emm and indirect_inference only" if isinstance(hac_lags, str)\n                   else "")\n                + ". In gmm, take the lags from the problem (an Euler equation over h periods has MA(h - 1) errors: "\n                "hac_lags >= h - 1); without such a number, keep them few relative to n (a usual rule with the Bartlett "\n                "kernel is 4 (n / 100)^(2/9), diagnostics.newey_west_lags(n)): with many lags the HAC variance is noise and too small. Report the number used and "\n                "why")\n        # a whole number written as a float (2.0) passed the check and then failed in range() with Python\'s TypeError\n        hac_lags = int(hac_lags)\n',
          '    if hac_lags is not None and (int(hac_lags) != hac_lags or hac_lags < 0):\n        raise ValueError("hac_lags must be None or a non-negative integer")\n'),
         ('    # v2.12.18: as in emm and indirect_inference since v2.12.1, a notice when the interval passes a bound the estimate\n    # is not within one SE of\n    warns += _ci_bound_findings(names, tab, lo, hi, _finding, how="a bootstrap")\n', ''),
         ('Andrews 1999); an interval that passes a bound the estimate is not near (a notice, v2.12.18: the normal interval\n    does not know the bound); a Jacobian',
          'Andrews 1999); a Jacobian'),
         ('\n             A number only (v2.12.18): the rules "auto" and "andrews" of emm and indirect_inference do not exist\n             here, and a name is refused with a message that says so.', '')]
# v2.12.28: four documented edits in gmm and lr_test: the sentence on show=False in each docstring and the result
# handed to _quiet.tell at each return (with show=False a returned warning is printed). Undone here new -> old.
UNDO += [('\n    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)\n    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).\n\n    moments(theta, *args) returns the n x m matrix of moment contributions g_i(theta), one row per',
          '\n    moments(theta, *args) returns the n x m matrix of moment contributions g_i(theta), one row per'),
         ('        _print_findings(warns)\n    return _quiet.tell(out, show, "estimation.gmm")\n',
          '        _print_findings(warns)\n    return out\n'),
         ('      "warnings"  list of dicts with keys ["level", "message", "action"]\n\n    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)\n    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).\n',
          '      "warnings"  list of dicts with keys ["level", "message", "action"]\n'),
         ('        _print_findings(warns)\n    return _quiet.tell(out, show, "estimation.lr_test")\n',
          '        _print_findings(warns)\n    return out\n')]
once = tail_once and all(part.count(a) == 1 for a, _ in UNDO)
for a, b in UNDO:
    part = part.replace(a, b)
check("gmm: from _gmm_S to the end of estimation.py the source is the v2.11.2 text once the documented edits are "
      "undone (v2.11.3: the function's new name and first docstring lines, the alias; v2.12.0: the Parzen weight "
      "line, three docstring lines, the block appended after lr_test; v2.12.8: gmm's last paragraph and lr_test's "
      "boundary texts; v2.12.15: the finding and the se type after gmm's table, and the bound test through "
      "_near_bound; v2.12.18: the check of hac_lags, the notice for an interval past a bound and two docstring "
      "sentences; v2.12.28: the sentence on show=False in the docstrings of gmm and lr_test and their results handed "
      "to _quiet.tell) (SHA-256 of that text)",
      once and hashlib.sha256(part.encode()).hexdigest()
      == "a8d15105c1cbbe6d1d624fc1d44b018e8e15328eb74d12f1d6f3bbe1a02d527c", once)
check("gmm: _gmm_steps is _stable_steps (one function), and the fixed step is the same number as before",
      est._gmm_steps is est._stable_steps
      and est._steps(np.array([0.5, 4.0])).tolist() == (np.finfo(float).eps ** (1 / 3) * np.array([1.0, 4.0])).tolist())

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
