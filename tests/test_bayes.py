"""Tests for bayes.py (v2.11.0): beta_binomial and normal_mean.

References, all by another route than the function (none copies the conjugate update formulas):
- numerical integration written here: prior density x likelihood on a grid or by scipy.integrate.quad, normalized
  numerically, for the posterior mean, SD, CDF at the reported bounds, P(parameter > c) and the predictive; for the
  normal-inverse-gamma, a 2-D grid over (mu, sigma) with the prior written from its definition;
- Bayesian calibration (known parameter): parameters drawn from the prior itself, data drawn given them; the
  credible interval must cover the drawn parameter in about cred of the draws, and the mean of P(theta > c | data)
  must match the share of draws above c;
- another module: state_space.kalman_filter with a constant state (A = 1, C = 0) filters n observations into the
  known-sigma posterior; inference.one_sample gives the t interval that the reference prior must reproduce;
- closed forms written here: the uniform-prior upper bound with no successes, 1 - (1 - cred)^(1/(n+1)); the Wilson
  interval.
Run from the repository root:  python3 tests/test_bayes.py
"""
import contextlib
import io
import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "econometrics" / "scripts"))
warnings.filterwarnings("ignore")
import numpy as np
from scipy import integrate, special, stats

import bayes
import inference
import state_space

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def near(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def same(mine, theirs, tol):
    """Relative agreement with an external reference (tools/validation_diffs.py measures these calls)."""
    return abs(float(mine) - float(theirs)) <= tol * max(abs(float(theirs)), 1e-300)


def raises(fn, text=None):
    try:
        fn()
    except ValueError as e:
        return text is None or text in str(e)
    except Exception:
        return False
    return False


def levels(r):
    return [(w["level"], w["message"].split(":")[0][:40]) for w in r["warnings"]]


# ============================================================================================ beta_binomial
def beta_by_quad(k, n, a, b, c=None):
    """Posterior moments, CDF and tail by quadrature of prior x binomial likelihood (log scale, normalized)."""
    lp = lambda t: stats.beta(a, b).logpdf(t) + stats.binom(n, t).logpmf(k)
    grid = np.linspace(1e-9, 1 - 1e-9, 4001)
    shift = np.max(lp(grid))
    f = lambda t: math.exp(lp(t) - shift)
    pts = [g for g in (k / n,) if 0 < g < 1]
    Z = integrate.quad(f, 0, 1, points=pts, limit=400, epsabs=0, epsrel=1e-12)[0]
    m1 = integrate.quad(lambda t: t * f(t), 0, 1, points=pts, limit=400, epsabs=0, epsrel=1e-12)[0] / Z
    m2 = integrate.quad(lambda t: t * t * f(t), 0, 1, points=pts, limit=400, epsabs=0, epsrel=1e-12)[0] / Z
    cdf = lambda u: integrate.quad(f, 0, u, points=[p for p in pts if p < u], limit=400, epsabs=0,
                                   epsrel=1e-12)[0] / Z
    out = {"mean": m1, "sd": math.sqrt(max(m2 - m1 * m1, 0)), "cdf": cdf}
    if c is not None:
        out["above"] = 1 - cdf(c)
    return out


cases = [(12, 200, (2, 50)), (3, 10, (1, 1)), (0, 25, (0.5, 0.5)), (40, 40, (3, 2)), (7, 13, (10, 4))]
for k, n, (a, b) in cases:
    r = bayes.beta_binomial(k, n, prior=(a, b), threshold=0.3, show=False)
    q = beta_by_quad(k, n, a, b, c=0.3)
    check(f"beta_binomial k={k} n={n} prior=({a},{b}): mean and SD match quadrature",
          near(r["estimate"], q["mean"], 1e-8) and near(r["se"], q["sd"], 1e-7), (r["estimate"], q["mean"], r["se"], q["sd"]))
    check(f"beta_binomial k={k} n={n}: the credible bounds sit at the 2.5% and 97.5% points of the quadrature CDF",
          near(q["cdf"](r["ci_low"]), 0.025, 1e-7) and near(q["cdf"](r["ci_high"]), 0.975, 1e-7),
          (q["cdf"](r["ci_low"]), q["cdf"](r["ci_high"])))
    check(f"beta_binomial k={k} n={n}: P(theta > 0.3) matches quadrature",
          near(r["prob_above"], q["above"], 1e-7), (r["prob_above"], q["above"]))
    check(f"beta_binomial k={k} n={n}: the posterior median sits at the 50% point of the quadrature CDF "
          "(review r1-A, S2-4)", near(q["cdf"](r["posterior"]["median"]), 0.5, 1e-7), q["cdf"](r["posterior"]["median"]))
    check(f"beta_binomial k={k} n={n}: posterior parameters are prior + counts",
          r["posterior"]["a"] == a + k and r["posterior"]["b"] == b + n - k)

# other cred
r = bayes.beta_binomial(5, 30, prior=(2, 2), cred=0.8, show=False)
q = beta_by_quad(5, 30, 2, 2)
check("beta_binomial cred=0.8: bounds at the 10% and 90% points",
      near(q["cdf"](r["ci_low"]), 0.1, 1e-7) and near(q["cdf"](r["ci_high"]), 0.9, 1e-7))

# closed form: uniform prior, no successes -> P(theta <= u) = 1 - (1 - u)^(n+1)
for n in (5, 30, 300):
    r = bayes.beta_binomial(0, n, prior="uniform", show=False)
    u_closed = 1 - (1 - 0.95) ** (1 / (n + 1))
    check(f"beta_binomial k=0 n={n} uniform: one-sided upper bound equals 1 - 0.05^(1/(n+1))",
          r["one_sided"]["side"] == "upper" and near(r["one_sided"]["bound"], u_closed, 1e-10),
          (r["one_sided"], u_closed))
r = bayes.beta_binomial(30, 30, prior="uniform", show=False)
check("beta_binomial k=n uniform: one-sided lower bound equals 0.05^(1/(n+1))",
      r["one_sided"]["side"] == "lower" and near(r["one_sided"]["bound"], 0.05 ** (1 / 31), 1e-10))
r1 = bayes.beta_binomial(1, 30, prior="uniform", show=False)
r29 = bayes.beta_binomial(29, 30, prior="uniform", show=False)
check("beta_binomial k=1 and k=n-1: no one-sided bound and no tail notice (boundary of the notice)",
      r1["one_sided"] is None and r29["one_sided"] is None
      and not any("trials: the posterior leans" in w["message"] for w in r1["warnings"] + r29["warnings"]))
r0 = bayes.beta_binomial(0, 30, prior="uniform", show=False)
NI = "lies outside the credible interval"
ni_in = bayes.beta_binomial(0, 30, prior=(0.005, 1), show=False)
ni_out = bayes.beta_binomial(0, 30, prior=(0.006, 1), show=False)
ni_side = bayes.beta_binomial(0, 30, prior=(1, 0.005), show=False)        # tiny b, but no successes: b is not the issue
ni_n = bayes.beta_binomial(30, 30, prior=(1, 0.005), show=False)
check("beta_binomial: a notice when the posterior mean falls outside the credible interval (a = 0.005, k = 0; b = 0.005, "
      "k = n); none at a = 0.006 (the boundary is about 0.0054 with b = 1, n = 30) nor for a tiny parameter on the side "
      "the data do not push toward (review r2, S2-2)",
      any(NI in w["message"] for w in ni_in["warnings"]) and any(NI in w["message"] for w in ni_n["warnings"])
      and not any(NI in w["message"] for w in ni_out["warnings"] + ni_side["warnings"])
      and not ni_in["ci_low"] <= ni_in["estimate"] <= ni_in["ci_high"]
      and ni_out["ci_low"] <= ni_out["estimate"] <= ni_out["ci_high"], (ni_in["ci_high"], ni_in["estimate"]))
check("beta_binomial accepts a numpy float cred (review r1-A, S3-5)",
      near(bayes.beta_binomial(3, 10, cred=np.float32(0.9), show=False)["ci_low"],
           bayes.beta_binomial(3, 10, cred=0.9, show=False)["ci_low"], 1e-7))
check("beta_binomial k=0: a notice (not a warning) with the one-sided bound in its action",
      [w["level"] for w in r0["warnings"]] == ["notice"] and "one-sided 95% bound (upper" in r0["warnings"][0]["action"])

# Wilson side by side: closed form written here
k, n = 12, 200
z = stats.norm.ppf(0.975)
ph = k / n
cen = (ph + z * z / (2 * n)) / (1 + z * z / n)
half = z / (1 + z * z / n) * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
r = bayes.beta_binomial(k, n, prior=(2, 50), show=False)
z8 = stats.norm.ppf(0.9)
cen8 = (ph + z8 * z8 / (2 * n)) / (1 + z8 * z8 / n)
half8 = z8 / (1 + z8 * z8 / n) * math.sqrt(ph * (1 - ph) / n + z8 * z8 / (4 * n * n))
r8 = bayes.beta_binomial(k, n, prior=(2, 50), cred=0.8, show=False)
check("beta_binomial cred=0.8: the Wilson interval is at the same level (closed form with z_0.9)",
      near(r8["confidence"]["ci_low"], cen8 - half8, 1e-10) and near(r8["confidence"]["ci_high"], cen8 + half8, 1e-10)
      and r8["confidence"]["level"] == 0.8)
check("beta_binomial: the confidence interval reported is Wilson's (closed form)",
      r["confidence"]["method"] == "Wilson" and near(r["confidence"]["ci_low"], cen - half, 1e-10)
      and near(r["confidence"]["ci_high"], cen + half, 1e-10))
# large n: credible (uniform prior) and Wilson nearly agree; small n with a strong prior: they differ
rL = bayes.beta_binomial(3000, 10000, prior="uniform", show=False)
check("beta_binomial n=10000: uniform-prior credible interval within 2e-4 of Wilson",
      near(rL["ci_low"], rL["confidence"]["ci_low"], 2e-4) and near(rL["ci_high"], rL["confidence"]["ci_high"], 2e-4),
      (rL["ci_low"], rL["confidence"]["ci_low"], rL["ci_high"], rL["confidence"]["ci_high"]))

# predictive by quadrature
r = bayes.beta_binomial(12, 200, prior=(2, 50), n_new=40, show=False)
pr = r["predictive"]
f_post = stats.beta(14, 238)
for j in (0, 2, 7):
    pq = integrate.quad(lambda t: stats.binom(40, t).pmf(j) * f_post.pdf(t), 0, 1, limit=400, epsabs=0,
                        epsrel=1e-11)[0]
    check(f"beta_binomial predictive P(k_new = {j} of 40) matches quadrature",
          near(pr.loc[pr.k_new == j, "prob"].iloc[0], pq, 1e-9), (pr.loc[pr.k_new == j, "prob"].iloc[0], pq))
check("beta_binomial predictive sums to 1 and its mean is n_new times the posterior mean",
      near(pr.prob.sum(), 1, 1e-12) and near((pr.k_new * pr.prob).sum(), r["predictive_mean"], 1e-9)
      and near(r["predictive_mean"], 40 * r["estimate"], 1e-12))

# calibration with a known parameter drawn from the prior
rng = np.random.default_rng(2026)
a, b, n, R = 2.0, 5.0, 20, 4000
cov, above_true, above_post = 0, 0, 0.0
for _ in range(R):
    th = rng.beta(a, b)
    kk = int(rng.binomial(n, th))
    rr = bayes.beta_binomial(kk, n, prior=(a, b), threshold=0.4, show=False)
    cov += rr["ci_low"] <= th <= rr["ci_high"]
    above_true += th > 0.4
    above_post += rr["prob_above"]
check("beta_binomial calibration: theta drawn from the prior is covered by the 95% interval in 0.95 +/- 0.012 of "
      "4000 draws", abs(cov / R - 0.95) <= 0.012, cov / R)
check("beta_binomial calibration: mean P(theta > 0.4 | data) matches the share of drawn theta above 0.4 (+/- 0.02)",
      abs(above_post / R - above_true / R) <= 0.02, (above_post / R, above_true / R))

# findings and their boundaries
rw = bayes.beta_binomial(2, 5, prior=(2, 3), show=False)
rn = bayes.beta_binomial(2, 5, prior=(2, 2.5), show=False)
check("beta_binomial: a + b = n is a warning (prior weighs as much as the data)",
      ("warning" in [w["level"] for w in rw["warnings"]]) and "weighs as much as 5 trials" in rw["warnings"][0]["message"])
check("beta_binomial: a + b = n - 0.5 gives no prior-weight warning", not any(w["level"] == "warning" for w in rn["warnings"]))
rm = bayes.beta_binomial(12, 200, prior=[(2, 50), "uniform", {"a": 1, "b": 9, "label": "skeptic"}], threshold=0.05,
                         show=False)
check("beta_binomial several priors: table with one row per prior, first prior is the main analysis",
      list(rm["table"].index) == ["Beta(2, 50)", "uniform", "skeptic"] and rm["prior"]["label"] == "Beta(2, 50)"
      and near(rm["estimate"], rm["table"].loc["Beta(2, 50)", "posterior_mean"], 0))
check("beta_binomial several priors: a notice with the range of P(theta > c), the range matching the table",
      any(w["level"] == "notice" and f"{rm['table'].prob_above.min():.4g}" in w["message"]
          and f"{rm['table'].prob_above.max():.4g}" in w["message"] for w in rm["warnings"]))
check("beta_binomial one prior: no sensitivity notice",
      not any("across the" in w["message"] for w in bayes.beta_binomial(12, 200, show=False)["warnings"]))
check("beta_binomial names: 'jeffreys' is Beta(0.5, 0.5), 'uniform' Beta(1, 1)",
      bayes.beta_binomial(3, 10, prior="jeffreys", show=False)["posterior"] == {
          "a": 3.5, "b": 7.5, "median": bayes.beta_binomial(3, 10, prior=(0.5, 0.5), show=False)["posterior"]["median"]}
      and bayes.beta_binomial(3, 10, prior="Uniform", show=False)["prior"]["weight"] == 2)

# input errors
for name, fn, txt in [
        ("k > n", lambda: bayes.beta_binomial(5, 4, show=False), "0 <= k <= n"),
        ("k < 0", lambda: bayes.beta_binomial(-1, 4, show=False), "0 <= k <= n"),
        ("n = 0", lambda: bayes.beta_binomial(0, 0, show=False), "n >= 1"),
        ("k float", lambda: bayes.beta_binomial(1.0, 4, show=False), "integer"),
        ("k bool", lambda: bayes.beta_binomial(True, 4, show=False), "integer"),
        ("a = 0", lambda: bayes.beta_binomial(1, 4, prior=(0, 1), show=False), "positive"),
        ("prior name", lambda: bayes.beta_binomial(1, 4, prior="flat", show=False), "unknown prior"),
        ("cred = 1", lambda: bayes.beta_binomial(1, 4, cred=1, show=False), "cred"),
        ("threshold = 1", lambda: bayes.beta_binomial(1, 4, threshold=1.0, show=False), "threshold"),
        ("threshold = 0", lambda: bayes.beta_binomial(1, 4, threshold=0, show=False), "threshold"),
        ("n_new = 0", lambda: bayes.beta_binomial(1, 4, n_new=0, show=False), "n_new"),
        ("empty list", lambda: bayes.beta_binomial(1, 4, prior=[], show=False), "empty"),
        ("same labels", lambda: bayes.beta_binomial(1, 4, prior=[(1, 1), (1, 1)], show=False), "same label")]:
    check(f"beta_binomial refuses {name} with a ValueError", raises(fn, txt))

# stdout
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    bayes.beta_binomial(0, 40, prior=[(30, 10), "uniform"], threshold=0.05, n_new=10)
s = buf.getvalue()
check("beta_binomial show: prints the posterior, both intervals with what each says, the one-sided bound, "
      "P(theta > c) labelled not a p-value, the predictive, the sensitivity table, and level + action of findings",
      all(t in s for t in ["Posterior Beta(30, 50)", "credible interval (equal tails)", "Wilson confidence interval",
                           "with probability 95%", "covers the true theta", "One-sided 95% credible bound: theta <=",
                           "not a p-value", "Predictive for 10 new trials", "Sensitivity to the prior:",
                           "WARNING:", "NOTICE:", "action:"]), s)

# R 4.6.2 reference (tools/r_reference/bayes_v2110_reference.R, run on notebook 1 on 2026-12-03, script SHA-256
# 73552222..., output in tools/r_reference/output/bayes_v2110_reference.out): qbeta/pbeta of Rmath, the beta-binomial
# predictive written with choose() and beta(), and R's t.test.
R_BETA = {  # (k, n, a, b): (q025, q975, P(theta > 0.3), mean)
    (12, 200, 2, 50): (0.030825738269306596, 0.086938968818140228, 4.5535917371929441e-23, 0.055555555555555552),
    (3, 10, 1, 1): (0.1092634438190981, 0.60974255957242118, 0.56956233880000029, 0.33333333333333331),
    (0, 25, 0.5, 0.5): (1.9445770898158759e-05, 0.094682764109583428, 2.1879625433658099e-05, 0.019230769230769232),
    (40, 40, 3, 2): (0.8797584177936526, 0.99444704800462946, 1.0, 0.9555555555555556),
    (7, 13, 10, 4): (0.4433280739576097, 0.79773975634497973, 0.99979491082093641, 0.62962962962962965),
}
for (k, n, a, b), (q1, q2, sf, mn) in R_BETA.items():
    r = bayes.beta_binomial(k, n, prior=(a, b), threshold=0.3, show=False)
    check(f"beta_binomial k={k} n={n} prior=({a},{b}) against R qbeta/pbeta (relative 1e-9; tail 1e-6)",
          same(r["ci_low"], q1, 1e-9) and same(r["ci_high"], q2, 1e-9) and same(r["prob_above"], sf, 1e-6)
          and same(r["estimate"], mn, 1e-12), (r["ci_low"], q1, r["ci_high"], q2, r["prob_above"], sf))
rp = bayes.beta_binomial(12, 200, prior=(2, 50), n_new=40, show=False)["predictive"].set_index("k_new")["prob"]
check("beta_binomial predictive against R (choose x beta), relative 1e-9",
      same(rp[0], 0.11982189104713194, 1e-9) and same(rp[2], 0.2567208935478475, 1e-9)
      and same(rp[7], 0.0075289838388960268, 1e-9), (rp[0], rp[2], rp[7]))
check("beta_binomial one-sided bound (k = 0, n = 30, uniform) against R qbeta(0.95, 1, 31)",
      same(bayes.beta_binomial(0, 30, show=False)["one_sided"]["bound"], 0.09211405994732369, 1e-9))
xr = np.random.default_rng(8).lognormal(1, 0.6, 17)
rr_ = bayes.normal_mean(xr, show=False)
check("normal_mean reference prior against R t.test on the same 17 values (relative 1e-9)",
      same(rr_["ci_low"], 2.1301696109702637, 1e-9) and same(rr_["ci_high"], 4.0539794980378234, 1e-9)
      and same(rr_["estimate"], 3.0920745545040433, 1e-12), (rr_["ci_low"], rr_["ci_high"]))

# ============================================================================================ normal_mean
# known sigma, by quadrature
def normal_known_by_quad(xbar, n, sigma, m0, t0, c):
    f = lambda m: stats.norm(m0, t0).pdf(m) * stats.norm(m, sigma / math.sqrt(n)).pdf(xbar)
    lo, hi = min(m0, xbar) - 12 * max(t0, sigma), max(m0, xbar) + 12 * max(t0, sigma)
    Z = integrate.quad(f, lo, hi, points=[m0, xbar], limit=400, epsabs=0, epsrel=1e-12)[0]
    m1 = integrate.quad(lambda m: m * f(m), lo, hi, points=[m0, xbar], limit=400, epsabs=0, epsrel=1e-12)[0] / Z
    m2 = integrate.quad(lambda m: m * m * f(m), lo, hi, points=[m0, xbar], limit=400, epsabs=0, epsrel=1e-12)[0] / Z
    cdf = lambda u: integrate.quad(f, lo, u, limit=400, epsabs=0, epsrel=1e-12)[0] / Z
    return m1, math.sqrt(m2 - m1 * m1), cdf, 1 - cdf(c)


for xbar, n, sigma, m0, t0 in [(10.3, 15, 2.0, 8.0, 1.0), (-0.4, 200, 5.0, 0.0, 0.2), (3.0, 3, 1.0, 3.5, 10.0)]:
    r = bayes.normal_mean(mean=xbar, n=n, sigma=sigma, prior={"mean": m0, "sd": t0}, threshold=xbar - 0.1, show=False)
    m1, sd1, cdf, ab = normal_known_by_quad(xbar, n, sigma, m0, t0, xbar - 0.1)
    check(f"normal_mean known sigma (n={n}): mean, SD, credible bounds and P(mu > c) match quadrature",
          near(r["estimate"], m1, 1e-8 * max(1, abs(m1))) and near(r["se"], sd1, 1e-8) and near(cdf(r["ci_low"]), 0.025, 1e-7)
          and near(cdf(r["ci_high"]), 0.975, 1e-7) and near(r["prob_above"], ab, 1e-7),
          (r["estimate"], m1, r["se"], sd1, cdf(r["ci_low"]), r["prob_above"], ab))

# Kalman oracle: constant state, n observations
rng = np.random.default_rng(11)
y = rng.normal(4.0, 1.5, 12)
kf = state_space.kalman_filter(y, A=[[1.0]], C=[[0.0]], G=[[1.0]], H=[[1.5]], x0=[2.0], P0=[[0.8 ** 2]], show=False)
r = bayes.normal_mean(y, sigma=1.5, prior={"mean": 2.0, "sd": 0.8}, show=False)
check("normal_mean known sigma equals the Kalman filter of a constant state after the same 12 observations "
      "(state_space.kalman_filter)", near(r["estimate"], kf["filtered"].iloc[-1, 0], 1e-10)
      and near(r["se"], kf["filtered_se"].iloc[-1, 0], 1e-10),
      (r["estimate"], kf["filtered"].iloc[-1, 0], r["se"], kf["filtered_se"].iloc[-1, 0]))
rflat = bayes.normal_mean(y, sigma=1.5, prior="flat", show=False)
check("normal_mean known sigma, flat prior: posterior N(xbar, sigma^2/n), credible = z confidence interval",
      near(rflat["estimate"], y.mean(), 1e-12) and near(rflat["se"], 1.5 / math.sqrt(12), 1e-12)
      and near(rflat["ci_low"], rflat["confidence"]["ci_low"], 1e-12) and rflat["prior"]["label"] == "flat")


# unknown sigma, normal-inverse-gamma prior, by a 2-D grid with the prior written from its definition
def nig_by_grid(x, m0, n0, df0, s0, c):
    x = np.asarray(x, float)
    xb, sx = x.mean(), x.std(ddof=1)
    mus = np.linspace(xb - 12 * sx, xb + 12 * sx, 2001)
    sig = np.exp(np.linspace(math.log(sx) - 4, math.log(sx) + 4, 2001))
    M, S = np.meshgrid(mus, sig, indexing="ij")
    # sigma^2 ~ scaled-inv-chi2(df0, s0^2): density in sigma^2, times |d sigma^2 / d log sigma| = 2 sigma^2
    if df0 > 0:
        v = df0 / 2
        lp_s2 = (v * math.log(v * s0 ** 2) - special.gammaln(v) - (v + 1) * np.log(S ** 2) - v * s0 ** 2 / S ** 2)
    else:
        lp_s2 = -np.log(S ** 2)                       # p(sigma^2) proportional to 1/sigma^2
    lp = (lp_s2 + np.log(2 * S ** 2)                  # change of variable to log sigma
          + stats.norm.logpdf(M, m0, S / math.sqrt(n0))
          # likelihood of the raw data, summed through sum((x - mu)^2) = (n - 1) s^2 + n (xbar - mu)^2
          - len(x) * np.log(S) - (((len(x) - 1) * sx ** 2 + len(x) * (xb - M) ** 2) / (2 * S ** 2)))
    w = np.exp(lp - lp.max())
    pm = w.sum(1)
    pm /= pm.sum()
    cdf = np.cumsum(pm) - pm / 2              # mass up to each grid point, half of the point's own cell
    ps = w.sum(0)
    ps /= ps.sum()
    mean = float((mus * pm).sum())
    wj = w / w.sum()                                   # joint posterior weights on the (mu, sigma) grid
    pred_mean = float((wj * M).sum())                  # E[new] = E[mu]
    pred_var = float((wj * (S ** 2 + M ** 2)).sum()) - pred_mean ** 2   # E[sigma^2] + Var(mu)
    # CDF of a new observation: E[Phi((c - mu) / sigma)] over the joint posterior
    pred_cdf = lambda c_: float((wj * stats.norm.cdf((c_ - M) / S)).sum())  # noqa: E731
    return {"mean": mean, "sd": math.sqrt(float(((mus - mean) ** 2 * pm).sum())),
            "cdf": lambda u: float(np.interp(u, mus, cdf)), "above": 1 - float(np.interp(c, mus, cdf)),
            "sig_median": float(np.interp(0.5, np.cumsum(ps) - ps / 2, sig)),
            "pred_mean": pred_mean, "pred_sd": math.sqrt(pred_var), "pred_cdf": pred_cdf}


rng = np.random.default_rng(5)
for x, pr_ in [(rng.normal(9, 2, 15), {"mean": 8, "n0": 5, "df": 4, "scale": 2}),
               (rng.normal(-1, 0.5, 40), {"mean": 0, "n0": 2, "df": 0, "scale": 0})]:
    r = bayes.normal_mean(x, prior=pr_, threshold=float(np.mean(x)), show=False)
    g = nig_by_grid(x, pr_["mean"], pr_["n0"], pr_["df"], pr_["scale"], float(np.mean(x)))
    # tolerances from the grid's own accuracy (v2.11.0 review r1-A, S3-9): sums of a smooth, fast-decaying density on an
    # even grid give the moments to ~1e-15; the CDF of mu is linearly interpolated (errors 5e-5 to 9e-5 measured), the
    # median of sigma to 1e-6 to 4e-6, the predictive CDF is a sum of normal CDFs (~1e-16)
    check(f"normal_mean NIG df0={pr_['df']}: mean, SD, credible bounds, P(mu > c) and the median of sigma match a "
          "2-D grid", near(r["estimate"], g["mean"], 1e-8 * g["sd"]) and near(r["se"], g["sd"], 1e-8 * g["sd"])
          and near(g["cdf"](r["ci_low"]), 0.025, 3e-4) and near(g["cdf"](r["ci_high"]), 0.975, 3e-4)
          and near(r["prob_above"], g["above"], 3e-4) and near(r["sigma_posterior"]["median"], g["sig_median"],
                                                               2e-5 * g["sig_median"]),
          (r["estimate"], g["mean"], r["se"], g["sd"], g["cdf"](r["ci_low"]), r["prob_above"], g["above"],
           r["sigma_posterior"]["median"], g["sig_median"]))
    pp = r["predictive"]
    check(f"normal_mean NIG df0={pr_['df']}: the predictive mean, SD and both predictive bounds match the 2-D grid "
          "(E[mu], E[sigma^2] + Var(mu), E[Phi((c - mu)/sigma)]) (review r1-A, S2-4)",
          near(pp["mean"], g["pred_mean"], 1e-8 * g["pred_sd"]) and near(pp["sd"], g["pred_sd"], 1e-8 * g["pred_sd"])
          and near(g["pred_cdf"](pp["ci_low"]), 0.025, 1e-8) and near(g["pred_cdf"](pp["ci_high"]), 0.975, 1e-8),
          (pp, g["pred_mean"], g["pred_sd"], g["pred_cdf"](pp["ci_low"]), g["pred_cdf"](pp["ci_high"])))

# reference prior reproduces the t interval of inference.one_sample
x = np.random.default_rng(8).lognormal(1, 0.6, 17)
r = bayes.normal_mean(x, show=False)
os_ = inference.one_sample(x, show=False)
lo_t, hi_t = (os_["ci_low"], os_["ci_high"]) if "ci_low" in os_ else os_["ci"]
check("normal_mean reference prior: credible interval has the numbers of the t confidence interval "
      "(inference.one_sample)", near(r["ci_low"], lo_t, 1e-10) and near(r["ci_high"], hi_t, 1e-10)
      and r["posterior"]["df"] == 16 and r["prior"]["label"] == "reference", (r["ci_low"], lo_t, r["ci_high"], hi_t))
check("normal_mean: summaries give the same answer as raw data",
      near(bayes.normal_mean(mean=float(x.mean()), sd=float(x.std(ddof=1)), n=17, show=False)["ci_high"], r["ci_high"],
           1e-12) and bayes.normal_mean(mean=1.0, sd=1.0, n=17, show=False)["used"]["data"] == "summaries")

# calibration: parameters drawn from the prior
rng = np.random.default_rng(77)
m0, n0, df0, s0, n, R = 5.0, 3.0, 6.0, 2.0, 8, 3000
cov_mu = cov_sig = cov_pred = 0
for _ in range(R):
    s2 = df0 * s0 ** 2 / rng.chisquare(df0)
    mu = rng.normal(m0, math.sqrt(s2 / n0))
    xx = rng.normal(mu, math.sqrt(s2), n)
    new = rng.normal(mu, math.sqrt(s2))
    rr = bayes.normal_mean(xx, prior={"mean": m0, "n0": n0, "df": df0, "scale": s0}, show=False)
    cov_mu += rr["ci_low"] <= mu <= rr["ci_high"]
    sp = rr["sigma_posterior"]
    cov_sig += sp["ci_low"] <= math.sqrt(s2) <= sp["ci_high"]
    cov_pred += rr["predictive"]["ci_low"] <= new <= rr["predictive"]["ci_high"]
for name, cv in (("mu", cov_mu), ("sigma", cov_sig), ("a new observation", cov_pred)):
    check(f"normal_mean NIG calibration: the 95% interval for {name} covers draws from the prior in 0.95 +/- 0.014 "
          "of 3000", abs(cv / R - 0.95) <= 0.014, cv / R)
cov = 0
for _ in range(R):
    mu = rng.normal(1.0, 0.5)
    xx = rng.normal(mu, 2.0, 6)
    rr = bayes.normal_mean(xx, sigma=2.0, prior={"mean": 1.0, "sd": 0.5}, show=False)
    cov += rr["ci_low"] <= mu <= rr["ci_high"]
check("normal_mean known-sigma calibration: 0.95 +/- 0.014 of 3000", abs(cov / R - 0.95) <= 0.014, cov / R)
# predictive: a design where the posterior variance matters (n = 2, prior SD = sigma): a predictive that leaves it out
# would cover about 0.91 (v2.11.0 mutation; with n = 6 and prior SD 0.5 it covered 0.943 and survived the band)
cov_new = 0
for _ in range(R):
    mu = rng.normal(1.0, 2.0)
    xx = rng.normal(mu, 2.0, 2)
    new = rng.normal(mu, 2.0)
    rr = bayes.normal_mean(xx, sigma=2.0, prior={"mean": 1.0, "sd": 2.0}, show=False)
    cov_new += rr["predictive"]["ci_low"] <= new <= rr["predictive"]["ci_high"]
check("normal_mean known-sigma calibration: the predictive 95% interval covers a new observation drawn with the "
      "same mu in 0.95 +/- 0.014 of 3000 (n = 2, prior SD = sigma)", abs(cov_new / R - 0.95) <= 0.014, cov_new / R)

# equivariance to units
x = np.random.default_rng(3).normal(50, 7, 20)
base = bayes.normal_mean(x, prior=[{"mean": 45, "n0": 4, "df": 3, "scale": 6}, "reference"], threshold=52, show=False)
for f_ in (1e6, 1e-6):
    sc = bayes.normal_mean(x * f_, prior=[{"mean": 45 * f_, "n0": 4, "df": 3, "scale": 6 * f_}, "reference"],
                           threshold=52 * f_, show=False)
    check(f"normal_mean equivariance (x{f_:g}): estimate, interval and sigma scale; P(mu > c) and findings unchanged",
          near(sc["estimate"] / f_, base["estimate"], 1e-9 * abs(base["estimate"]))
          and near(sc["ci_high"] / f_, base["ci_high"], 1e-9 * abs(base["ci_high"]))
          and near(sc["sigma_posterior"]["median"] / f_, base["sigma_posterior"]["median"], 1e-9 * base["sigma_posterior"]["median"])
          and near(sc["prob_above"], base["prob_above"], 1e-9) and levels(sc)[0][0] == levels(base)[0][0]
          and len(sc["warnings"]) == len(base["warnings"]))
kb = bayes.normal_mean(x, sigma=7.0, prior={"mean": 45, "sd": 2}, show=False)
ks = bayes.normal_mean(x * 1e-6, sigma=7e-6, prior={"mean": 45e-6, "sd": 2e-6}, show=False)
check("normal_mean known sigma equivariance (x1e-6)", near(ks["estimate"] / 1e-6, kb["estimate"], 1e-8 * kb["estimate"])
      and near(ks["se"] / 1e-6, kb["se"], 1e-8 * kb["se"]) and levels(ks) == levels(kb))

# findings and boundaries
w_eq = bayes.normal_mean(mean=1.0, n=4, sigma=2.0, prior={"mean": 0, "sd": 1.0}, show=False)      # weight 4 = n
w_lt = bayes.normal_mean(mean=1.0, n=4, sigma=2.0, prior={"mean": 0, "sd": 1.01}, show=False)     # weight 3.92
check("normal_mean known sigma: prior worth n observations (sigma^2/t0^2 = n) is a warning; 3.92 is not",
      any("worth 4 observations" in w["message"] for w in w_eq["warnings"]) and not w_lt["warnings"])
n_eq = bayes.normal_mean(mean=1.0, sd=1.0, n=6, prior={"mean": 0, "n0": 6, "df": 0, "scale": 0}, show=False)
n_lt = bayes.normal_mean(mean=1.0, sd=1.0, n=6, prior={"mean": 0, "n0": 5.5, "df": 0, "scale": 0}, show=False)
check("normal_mean NIG: n0 = n is a warning; n0 = n - 0.5 is not",
      [w["level"] for w in n_eq["warnings"]] == ["warning"] and not n_lt["warnings"])
x29 = np.random.default_rng(4).normal(0, 1, 29)
x30 = np.random.default_rng(4).normal(0, 1, 30)
s29 = bayes.normal_mean(x29, sigma=float(x29.std(ddof=1)), prior="flat", show=False)
s30 = bayes.normal_mean(x30, sigma=float(x30.std(ddof=1)), prior="flat", show=False)
SD_MSG = "of the sample SD of these"
sdx = float(x29.std(ddof=1))
s29in = bayes.normal_mean(x29, sigma=sdx * (1 + 0.004), prior="flat", show=False)
s29out = bayes.normal_mean(x29, sigma=sdx * (1 + 0.006), prior="flat", show=False)
s29np = bayes.normal_mean(x29, sigma=float(np.std(x29)), prior="flat", show=False)         # numpy's divisor n
s29rd = bayes.normal_mean(x29, sigma=round(sdx, 2), prior="flat", show=False)
check("normal_mean: sigma equal to the sample SD with n = 29 is a warning; with n = 30 it is not",
      any(SD_MSG in w["message"] for w in s29["warnings"]) and not s30["warnings"])
check("normal_mean: sigma within 0.5% of the SD warns (0.4% away, numpy's np.std with divisor n, rounded to 3 "
      "significant digits); "
      "0.6% away does not (review r1-A, S2-1)",
      all(any(SD_MSG in w["message"] for w in r_["warnings"]) for r_ in (s29in, s29np, s29rd))
      and not s29out["warnings"], (sdx, float(np.std(x29)), round(sdx, 2)))
s29s = bayes.normal_mean(mean=0.0, sd=1.3, n=29, sigma=1.3, prior="flat", show=False)
s29s0 = bayes.normal_mean(mean=0.0, sd=1.3, n=29, sigma=1.3 * math.sqrt(28 / 29), prior="flat", show=False)
check("normal_mean: the same warning when sigma equals the sd given with the summaries, or its divisor-n version",
      any(SD_MSG in w["message"] for w in s29s["warnings"]) and any(SD_MSG in w["message"] for w in s29s0["warnings"]))
# a prior worth n observations about sigma (review r1-A, S2-2)
xd = np.random.default_rng(2).normal(0, 2.66, 12)
d_eq = bayes.normal_mean(xd, prior={"mean": 0, "n0": 0.01, "df": 12, "scale": 0.5}, show=False)
d_lt = bayes.normal_mean(xd, prior={"mean": 0, "n0": 0.01, "df": 11.5, "scale": 0.5}, show=False)
check("normal_mean NIG: df0 = n is a warning about sigma; df0 = n - 0.5 is not",
      any("observations about sigma" in w["message"] for w in d_eq["warnings"]) and not d_lt["warnings"],
      (d_eq["warnings"], d_lt["warnings"]))
# one observation with a proper prior on sigma (review r1-A, S3-2)
one = bayes.normal_mean([3.0], prior={"mean": 0, "n0": 1, "df": 4, "scale": 2}, show=False)
one_s = bayes.normal_mean(mean=3.0, n=1, prior={"mean": 0, "n0": 1, "df": 4, "scale": 2}, show=False)
check("normal_mean: one observation with a proper NIG prior gives a posterior t with df0 + 1 df, the same from x and "
      "from the summaries", one["posterior"]["df"] == 5 and near(one["ci_low"], one_s["ci_low"], 1e-12)
      and math.isfinite(one["ci_high"]))
mm = bayes.normal_mean(x, prior=["reference", {"mean": 40, "n0": 10, "df": 2, "scale": 5, "label": "skeptic"}],
                       show=False)
check("normal_mean several priors: table with one row per prior and a range notice",
      list(mm["table"].index) == ["reference", "skeptic"] and any(w["level"] == "notice" for w in mm["warnings"])
      and "sigma_ci_high" in mm["table"].columns and "_scale" not in mm["table"].columns)
check("normal_mean output: shared keys of the contract, p None, se the posterior SD",
      all(k_ in base for k_ in ["estimand", "estimate", "se", "ci_low", "ci_high", "p", "n", "method", "warnings", "used"])
      and base["p"] is None and base["used"]["skill_version"])
check("normal_mean NIG: the posterior scale times the t quantile gives the credible half-width",
      near(base["posterior"]["scale"] * stats.t.ppf(0.975, base["posterior"]["df"]),
           base["ci_high"] - base["estimate"], 1e-10))
check("normal_mean predictive: SD of a new observation exceeds the posterior SD of mu, and its t scale is "
      "sqrt(s_n^2 (1 + 1/n_post))", base["predictive"]["sd"] > base["se"]
      and near(base["predictive"]["scale"] ** 2, base["posterior"]["scale"] ** 2 * (base["posterior"]["n_post"] + 1),
               1e-10 * base["predictive"]["scale"] ** 2))

for name, fn, txt in [
        ("x and summaries", lambda: bayes.normal_mean([1, 2, 3], mean=2, n=3, show=False), "not both"),
        ("no data", lambda: bayes.normal_mean(show=False), "pass x"),
        ("NaN in x", lambda: bayes.normal_mean([1, np.nan, 3], show=False), "finite"),
        ("one value, reference", lambda: bayes.normal_mean([1.0], show=False), "needs a prior on sigma"),
        ("constant x, reference", lambda: bayes.normal_mean([2.0, 2.0, 2.0], show=False), "improper"),
        ("sigma = 0", lambda: bayes.normal_mean([1, 2], sigma=0, show=False), "sigma"),
        ("flat with unknown sigma", lambda: bayes.normal_mean([1, 2, 3], prior="flat", show=False), "reference"),
        ("known-sigma keys with unknown sigma", lambda: bayes.normal_mean([1, 2, 3], prior={"mean": 0, "sd": 1},
                                                                          show=False), "'n0'"),
        ("NIG keys with known sigma", lambda: bayes.normal_mean([1, 2, 3], sigma=1, prior={"mean": 0, "n0": 1, "df": 0,
                                                                                            "scale": 0}, show=False), "'sd'"),
        ("df > 0 with scale 0", lambda: bayes.normal_mean([1, 2, 3], prior={"mean": 0, "n0": 1, "df": 2, "scale": 0},
                                                          show=False), "scale > 0"),
        ("n0 = 0", lambda: bayes.normal_mean([1, 2, 3], prior={"mean": 0, "n0": 0, "df": 2, "scale": 1}, show=False),
         "positive"),
        ("n float", lambda: bayes.normal_mean(mean=1, n=3.0, sd=1, show=False), "integer"),
        ("constant x at m0 with df = 0", lambda: bayes.normal_mean([2.0, 2.0], prior={"mean": 2, "n0": 1, "df": 0,
                                                                                    "scale": 0}, show=False), "df > 0"),
        ("a scale with df = 0", lambda: bayes.normal_mean([1, 2, 3], prior={"mean": 0, "n0": 1, "df": 0, "scale": 5},
                                                          show=False), "df = 0"),
        ("sd with n = 1", lambda: bayes.normal_mean(mean=3, n=1, sd=1.0, show=False), "single observation"),
        ("one observation, df = 0 (review r2, S3-2)", lambda: bayes.normal_mean(mean=1.0, n=1, prior={
            "mean": 0, "n0": 1, "df": 0, "scale": 0}, show=False), "needs a prior on sigma"),
        ("one observation by summaries, reference", lambda: bayes.normal_mean(mean=3.0, n=1, show=False),
         "needs a prior on sigma"),
        ("mean as a string", lambda: bayes.normal_mean(mean="3", n=4, sd=1.0, show=False), "mean"),
        ("sd as a bool", lambda: bayes.normal_mean(mean=3, n=4, sd=True, show=False), "sd"),
        ("an empty label", lambda: bayes.normal_mean([1, 2, 3], prior={"mean": 0, "n0": 1, "df": 0, "scale": 0,
                                                                        "label": ""}, show=False), "label"),
        ("a label that is not a string", lambda: bayes.beta_binomial(1, 4, prior={"a": 1, "b": 1, "label": 3},
                                                                     show=False), "label")]:
    check(f"normal_mean refuses {name} with a ValueError", raises(fn, txt))

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    bayes.normal_mean(x29, sigma=float(x29.std(ddof=1)), prior=[{"mean": 0, "sd": 1}, "flat"], threshold=0.1)
    bayes.normal_mean(x, prior={"mean": 45, "n0": 4, "df": 3, "scale": 6}, threshold=52)
s = buf.getvalue()
check("normal_mean show: prints posterior of mu (normal and t), of sigma, both intervals with what each says, the "
      "predictive, P(mu > c) labelled not a p-value, the sensitivity table, and level + action of findings",
      all(t in s for t in ["Posterior of mu: normal", "Posterior of mu: t with", "Posterior of sigma: median",
                           "credible interval for mu", "z (known sigma) confidence interval", "t confidence interval",
                           "covers the true mu", "Predictive 95% interval for a new observation", "not a p-value",
                           "Sensitivity to the prior:", "WARNING:", "NOTICE:", "action:"]), s)

# ============================================================================================ demo_credible_coverage
import simulation
dc = simulation.demo_credible_coverage()
rng = np.random.default_rng(31)
for th, lab in ((0.5, "informative Beta(8, 32)"), (0.2, "informative Beta(8, 32)"), (0.3, "flat Beta(1, 1)")):
    a_, b_ = (8, 32) if lab.startswith("informative") else (1, 1)
    hits = 0
    for kk in rng.binomial(30, th, 3000):
        rr = bayes.beta_binomial(int(kk), 30, prior=(a_, b_), show=False)
        hits += rr["ci_low"] <= th <= rr["ci_high"]
    check(f"demo_credible_coverage: exact coverage at theta={th} ({lab}) matches 3000 simulated samples through "
          "bayes.beta_binomial (+/- 0.02)", abs(dc["table"].loc[th, lab] - hits / 3000) <= 0.02,
          (dc["table"].loc[th, lab], hits / 3000))
check("demo_credible_coverage: the informative prior covers almost always near its centre (theta 0.2 > 0.99) and "
      "rarely far from it (theta 0.5 < 0.2), while the flat prior stays within 0.92-0.98 from theta 0.05 to 0.8",
      dc["table"].loc[0.2, "informative Beta(8, 32)"] > 0.99 and dc["table"].loc[0.5, "informative Beta(8, 32)"] < 0.2
      and dc["table"].loc[0.05:, "flat Beta(1, 1)"].between(0.92, 0.98).all())
fl = dc["table"]["flat Beta(1, 1)"]
check("demo_credible_coverage: near 0 the flat prior fails (0.788 at theta 0.0079, 0 at 0.0005) where Wilson covers "
      "0.977 and 0.985 (review r1-B, S2-3)", f"{fl.loc[0.0079]:.3f}" == "0.788" and fl.loc[0.0005] == 0
      and f"{dc['table'].loc[0.0079, 'Wilson']:.3f}" == "0.977" and f"{dc['table'].loc[0.0005, 'Wilson']:.3f}" == "0.985")
hits = 0
for kk in rng.binomial(30, 0.0079, 3000):
    rr = bayes.beta_binomial(int(kk), 30, prior=(1, 1), show=False)
    hits += rr["ci_low"] <= 0.0079 <= rr["ci_high"]
check("demo_credible_coverage: the 0.788 at theta 0.0079 matches 3000 samples through bayes.beta_binomial (+/- 0.02)",
      abs(fl.loc[0.0079] - hits / 3000) <= 0.02, hits / 3000)
dj = simulation.demo_credible_coverage(n=5, priors={"jeffreys": (0.5, 0.5), "skewed": (0.5, 5)})
check("demo_credible_coverage: the average under a U-shaped or skewed prior is still cred (Jeffreys and Beta(0.5, 5) "
      "with n = 5; the old grid gave 0.9615 and 0.9661; review r1-A, S2-3)",
      all(abs(v - 0.95) <= 1e-9 for v in dj["average_under_prior"].values()), dj["average_under_prior"])
# the average under the prior, by simulation (theta drawn from Jeffreys, an interval from bayes.beta_binomial)
hits = 0
for th in rng.beta(0.5, 0.5, 4000):
    kk = int(rng.binomial(5, th))
    rr = bayes.beta_binomial(kk, 5, prior="jeffreys", show=False)
    hits += rr["ci_low"] <= th <= rr["ci_high"]
check("demo_credible_coverage: Jeffreys n = 5 average matches 4000 draws from the prior (0.95 +/- 0.012)",
      abs(hits / 4000 - 0.95) <= 0.012, hits / 4000)
check("demo_credible_coverage: averaged over theta drawn from each prior, coverage is 0.95 (+/- 0.002)",
      all(abs(v - 0.95) <= 0.002 for v in dc["average_under_prior"].values()), dc["average_under_prior"])
wcol = dc["table"]["Wilson"]
k_ = np.arange(31)
wil_closed = []
for th in dc["table"].index:
    ph = k_ / 30
    zz = stats.norm.ppf(0.975)
    cen = (ph + zz * zz / 60) / (1 + zz * zz / 30)
    hw = zz / (1 + zz * zz / 30) * np.sqrt(ph * (1 - ph) / 30 + zz * zz / 3600)
    wil_closed.append(stats.binom.pmf(k_, 30, th)[(cen - hw <= th) & (th <= cen + hw)].sum())
check("demo_credible_coverage: the Wilson column equals the exact coverage of the closed-form Wilson interval",
      np.allclose(wcol.to_numpy(), wil_closed, atol=1e-12))
dc2 = simulation.demo_credible_coverage(n=10, thetas=(0.5,), priors={"p": (2, 2)}, cred=0.8)
check("demo_credible_coverage: custom n, thetas, priors and cred are used",
      list(dc2["table"].columns) == ["p", "Wilson"] and dc2["n"] == 10 and dc2["cred"] == 0.8
      and abs(dc2["average_under_prior"]["p"] - 0.8) <= 0.002)
check("demo_credible_coverage refuses cred = 1", raises(lambda: simulation.demo_credible_coverage(cred=1.0), "cred"))
hard = simulation.demo_credible_coverage(n=30, thetas=(0.0, 1.0),
                                       priors={"a": (0.1, 0.1), "b": (1, 0.1), "c": (0.1, 1), "d": (0.01, 0.01)})
hard200 = simulation.demo_credible_coverage(n=200, thetas=(0.5,), priors={"a": (0.1, 0.1), "d": (0.01, 0.01)})
check("demo_credible_coverage: priors with mass near 0 or 1 still average cred (the upper end handled as the lower end "
      "of 1 - theta; before, (0.1, 0.1) gave 0.9586 and (1, 0.1) 0.9669; review r2, S2-1), and coverage is symmetric at "
      "theta 0 and 1", all(abs(v - 0.95) <= 1e-9 for v in list(hard["average_under_prior"].values())
                           + list(hard200["average_under_prior"].values()))
      and (hard["table"].drop(columns="Wilson") == 0).all().all(), (hard["average_under_prior"], hard["table"]))
check("demo_credible_coverage refuses a or b below 0.01, thetas outside [0, 1] and n = 0 (review r1-A, S3-8; r2)",
      raises(lambda: simulation.demo_credible_coverage(priors={"h": (0.009, 1)}), "0.01")
      and raises(lambda: simulation.demo_credible_coverage(thetas=(1.2,)), "thetas")
      and raises(lambda: simulation.demo_credible_coverage(n=0), "n"))

check("both functions: 'used' carries the skill version and warnings are dicts with level, message and action",
      all(r_["used"]["skill_version"] for r_ in (rm, base, kb))
      and all(set(w) == {"level", "message", "action"} for r_ in (rm, rw, r0, base, s29, d_eq, ni_in) for w in r_["warnings"]))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
