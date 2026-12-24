"""Bayesian updating with conjugate priors (v2.11.0). Reference: statistics-foundations.md section 15;
rules in interpretation-rules.md ("Rules added in v2.11.0").

Use as a module:
    import sys; sys.path.insert(0, "<skill folder>/scripts")
    import bayes

Functions
    beta_binomial(k, n, prior)       a probability from k successes in n trials with a Beta(a, b) prior: posterior,
                                     credible interval, P(theta > threshold), predictive for new trials, the Wilson
                                     confidence interval side by side, and a table over several priors
    normal_mean(x or summaries, sigma, prior)
                                     a mean with a normal prior and known sigma, or with a normal-inverse-gamma prior
                                     and unknown sigma (the "reference" prior reproduces the t interval's numbers):
                                     posterior, credible interval, P(mu > threshold), predictive for a new
                                     observation, the confidence interval side by side, and a table over several priors

A credible interval is a statement about the parameter given the prior and the data; a confidence interval is a
statement about the procedure over repeated samples. They can share numbers and still say different things
(interpretation-rules.md, v2.11.0). Both functions assume observations independent given the parameter: with
clustered or repeated measurements the posterior is too narrow, like a naive standard error.

Functions follow the v2.7.0 output rules: `warnings` is a list of dicts with level, message and action, and `used`
records the choices applied. The dict keeps the shared keys of SKILL.md section 5 so results can be tabulated:
"se" is the posterior standard deviation and "p" is None (there is no p-value; P(parameter > threshold | data) is in
"prob_above" and is not a p-value).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats
import _console  # noqa: F401  (Windows-safe console output, see _console.py)
import _quiet

CRED = 0.95
_SMALL_N_KNOWN_SIGMA = 30      # normal_mean: below this n, sigma equal to the sample SD is flagged
_SIGMA_MATCH = 5e-3            # ... "equal" up to 0.5% (rounded to 3 significant digits, or numpy's divisor n)


def _sv():
    from reporting import SKILL_VERSION
    return SKILL_VERSION


def _num_ok(v):
    return not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.integer, np.floating))


def _check_label(label):
    if label is not None and not (isinstance(label, str) and label.strip()):
        raise ValueError("a prior's 'label' must be a non-empty string")
    return label


def _check_cred(cred):
    # v2.11.2: 1 - cred is the alpha of the Wilson interval shown beside; a cred so close to 0 or 1 that 1 - cred is 0, 1
    # or below about 2e-16 in double precision has no finite critical value (review r2 of v2.11.2, S3-2)
    if not (_num_ok(cred) and 0 < cred < 1 and 0 < 1 - cred < 1 and 1 - (1 - cred) / 2 < 1):
        raise ValueError("cred must be a number in (0, 1), e.g. 0.95, at least 1e-15 away from 0 and from 1")


def _check_threshold(threshold, lo=-math.inf, hi=math.inf, what="threshold"):
    if threshold is None:
        return None
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.integer, np.floating)):
        raise ValueError(f"{what} must be a number")
    t = float(threshold)
    if not (lo < t < hi) or not math.isfinite(t):
        raise ValueError(f"{what} must lie in ({lo:g}, {hi:g})")
    return t


# =============================================================================
# Beta-binomial
# =============================================================================
_BETA_NAMED = {"uniform": (1.0, 1.0), "jeffreys": (0.5, 0.5)}


def _beta_prior(p):
    """(label, a, b) from a tuple (a, b), a dict {"a":, "b":} or a name."""
    if isinstance(p, str):
        key = p.strip().lower()
        if key not in _BETA_NAMED:
            raise ValueError(f"unknown prior name {p!r}; use 'uniform', 'jeffreys' or a pair (a, b)")
        a, b = _BETA_NAMED[key]
        return key, a, b
    if isinstance(p, dict):
        if set(p) - {"a", "b", "label"} or not {"a", "b"} <= set(p):
            raise ValueError("a Beta prior as a dict needs the keys 'a' and 'b' (and optionally 'label')")
        a, b = p["a"], p["b"]
        label = _check_label(p.get("label"))
    else:
        try:
            a, b = p
        except (TypeError, ValueError):
            raise ValueError("a Beta prior is a pair (a, b), a dict {'a': .., 'b': ..} or 'uniform'/'jeffreys'") from None
        label = None
    for v in (a, b):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not (
                math.isfinite(float(v)) and float(v) > 0):
            raise ValueError("the Beta prior's a and b must be positive finite numbers")
    a, b = float(a), float(b)
    return (label or f"Beta({a:g}, {b:g})"), a, b


def _beta_priors(prior):
    if isinstance(prior, list):
        if not prior:
            raise ValueError("prior is an empty list")
        out = [_beta_prior(p) for p in prior]
    else:
        out = [_beta_prior(prior)]
    labels = [o[0] for o in out]
    if len(set(labels)) != len(labels):
        raise ValueError("two priors have the same label; give each a distinct 'label'")
    return out


def _beta_row(a, b, k, n, cred, threshold):
    ap, bp = a + k, b + n - k
    post = stats.beta(ap, bp)
    lo, hi = post.ppf((1 - cred) / 2), post.ppf((1 + cred) / 2)
    row = {"prior_a": a, "prior_b": b, "prior_weight": a + b, "posterior_a": ap, "posterior_b": bp,
           "posterior_mean": ap / (ap + bp), "posterior_median": float(post.median()), "posterior_sd": float(post.std()),
           "ci_low": float(lo), "ci_high": float(hi)}
    if threshold is not None:
        row["prob_above"] = float(post.sf(threshold))
    return row


def beta_binomial(k: int, n: int, prior=(1, 1), cred: float = CRED, threshold: float | None = None,
                  n_new: int | None = None, show: bool = True) -> dict:
    """A probability theta from k successes in n independent trials with a Beta(a, b) prior.

    prior: a pair (a, b), a dict {"a": .., "b": .., "label": ..}, "uniform" (1, 1) or "jeffreys" (0.5, 0.5); or a
    list of these, in which case the first is the main analysis and "table" compares all of them. A Beta(a, b) prior
    counts like a + b earlier trials with a successes (its "prior_weight").

    Returns a dict (v2.11.0: keys exact):
      "estimand"          str, "theta (probability of success)"
      "estimate"          float, posterior mean (a + k) / (a + b + n)
      "se"                float, posterior standard deviation (not a standard error over samples)
      "ci_low", "ci_high" floats, equal-tailed credible interval at level cred
      "p"                 None (no p-value; see "prob_above")
      "n", "k"            ints
      "cred"              float
      "posterior"         dict, keys ["a", "b", "median"]; the posterior is Beta(a + k, b + n - k)
      "prior"             dict, keys ["label", "a", "b", "weight"] (weight = a + b)
      "one_sided"         dict or None: with k = 0, {"side": "upper", "bound": u} with P(theta <= u) = cred; with
                          k = n, {"side": "lower", "bound": l} with P(theta >= l) = cred; else None
      "prob_above"        float or None, P(theta > threshold | data); only with threshold
      "predictive"        DataFrame or None, columns ["k_new", "prob"]: beta-binomial probabilities of k_new
                          successes in n_new new trials; only with n_new
      "predictive_mean"   float or None, n_new times the posterior mean; only with n_new
      "confidence"        dict, keys ["method", "ci_low", "ci_high", "level"]: the Wilson interval at level cred
                          (inference.proportion_ci), a statement about the procedure, not about theta
      "table"             DataFrame, one row per prior (index: label), columns ["prior_a", "prior_b",
                          "prior_weight", "posterior_a", "posterior_b", "posterior_mean", "posterior_median",
                          "posterior_sd", "ci_low", "ci_high"] plus "prob_above" with threshold
      "method"            str
      "used"              dict, keys ["prior", "cred", "threshold", "n_new", "n_priors", "skill_version"]
      "warnings"          list of dicts with keys ["level", "message", "action"]

    show=False: a warning returned to the script's own call is still printed (_quiet.py).

    Findings: a prior that weighs at least as much as the data (a + b >= n) is a warning; k = 0 or k = n is a
    notice (the posterior then leans on the prior's tail: report the one-sided bound and the sensitivity), with a
    second notice when the posterior mean falls outside the credible interval (a nearly improper prior); with several priors, a notice with the range of the posterior mean (and of P(theta > threshold)) across them.
    Assumes the trials are independent given theta; clustered trials make the posterior too narrow."""
    from reporting import _finding, _print_findings
    from inference import proportion_ci
    for name, v in (("k", k), ("n", n)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer")
    k, n = int(k), int(n)
    if n < 1 or not 0 <= k <= n:
        raise ValueError("need n >= 1 and 0 <= k <= n")
    _check_cred(cred)
    threshold = _check_threshold(threshold, 0.0, 1.0)
    if n_new is not None:
        if isinstance(n_new, bool) or not isinstance(n_new, (int, np.integer)) or n_new < 1:
            raise ValueError("n_new must be a positive integer")
        n_new = int(n_new)
    priors = _beta_priors(prior)
    rows = {lab: _beta_row(a, b, k, n, cred, threshold) for lab, a, b in priors}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "prior"
    lab, a, b = priors[0]
    main = rows[lab]
    ap, bp = main["posterior_a"], main["posterior_b"]
    post = stats.beta(ap, bp)

    one_sided = None
    if k == 0:
        one_sided = {"side": "upper", "bound": float(post.ppf(cred))}
    elif k == n:
        one_sided = {"side": "lower", "bound": float(post.ppf(1 - cred))}

    predictive = pred_mean = None
    if n_new is not None:
        kk = np.arange(n_new + 1)
        predictive = pd.DataFrame({"k_new": kk, "prob": stats.betabinom(n_new, ap, bp).pmf(kk)})
        pred_mean = float(n_new * ap / (ap + bp))

    wil = proportion_ci(k, n, method="wilson", alpha=1 - cred, show=False)
    conf = {"method": "Wilson", "ci_low": float(wil["ci_low"]), "ci_high": float(wil["ci_high"]), "level": cred}

    warns = []
    if a + b >= n:
        warns.append(_finding("warning", f"the prior {lab} weighs as much as {a + b:g} trials, at least the {n} observed: "
                              "the posterior is driven by the prior",
                              "report the sensitivity to a weaker prior (e.g. prior=[..., 'uniform']) and say where "
                              "the prior comes from"))
    if one_sided is not None:
        word = "no successes" if k == 0 else "only successes"
        warns.append(_finding("notice", f"{word} in {n} trials: the posterior leans on the prior's tail near "
                              f"{0 if k == 0 else 1}",
                              f"report the one-sided {cred:.0%} bound ({one_sided['side']} "
                              f"{one_sided['bound']:.4g}) and how it moves with the prior"))
    if not main["ci_low"] <= main["posterior_mean"] <= main["ci_high"]:
        # v2.11.0 review r2: the pathology itself, not a threshold on a or b (a nearly improper prior with data all
        # on one side piles the posterior at 0 or 1, and the equal-tailed interval collapses away from its mean)
        warns.append(_finding("notice", f"the posterior mean {main['posterior_mean']:.3g} lies outside the credible "
                              f"interval [{main['ci_low']:.3g}, {main['ci_high']:.3g}]: the prior {lab} is nearly "
                              "improper and the posterior piles up at an end",
                              "report the result with a proper prior (e.g. 'jeffreys' or 'uniform') next to it"))
    if len(priors) > 1:
        msg = (f"across the {len(priors)} priors the posterior mean ranges from {table['posterior_mean'].min():.4g} "
               f"to {table['posterior_mean'].max():.4g}")
        if threshold is not None:
            msg += (f" and P(theta > {threshold:g}) from {table['prob_above'].min():.4g} to "
                    f"{table['prob_above'].max():.4g}")
        warns.append(_finding("notice", msg, "report the range, not only the main prior's numbers"))

    out = {"estimand": "theta (probability of success)", "estimate": float(main["posterior_mean"]),
           "se": float(main["posterior_sd"]), "ci_low": float(main["ci_low"]), "ci_high": float(main["ci_high"]),
           "p": None, "n": n, "k": k, "cred": cred,
           "posterior": {"a": ap, "b": bp, "median": float(main["posterior_median"])},
           "prior": {"label": lab, "a": a, "b": b, "weight": a + b}, "one_sided": one_sided,
           "prob_above": main.get("prob_above"), "predictive": predictive, "predictive_mean": pred_mean,
           "confidence": conf, "table": table, "method": "conjugate Beta-binomial update",
           "used": {"prior": lab, "cred": cred, "threshold": threshold, "n_new": n_new, "n_priors": len(priors),
                    "skill_version": _sv()},
           "warnings": warns}
    if show:
        print(f"\nBeta-binomial: k = {k} successes in n = {n} trials; prior {lab} (worth {a + b:g} trials)")
        print(f"Posterior Beta({ap:g}, {bp:g}): mean {out['estimate']:.4f}, median {main['posterior_median']:.4f}, "
              f"SD {out['se']:.4f}")
        print(f"{cred:.0%} credible interval (equal tails): [{out['ci_low']:.4f}, {out['ci_high']:.4f}]  "
              f"-- given this prior and the data, theta lies here with probability {cred:.0%}")
        print(f"{cred:.0%} Wilson confidence interval:        [{conf['ci_low']:.4f}, {conf['ci_high']:.4f}]  "
              f"-- a procedure that covers the true theta in about {cred:.0%} of samples")
        if one_sided is not None:
            print(f"One-sided {cred:.0%} credible bound: theta {'<=' if k == 0 else '>='} {one_sided['bound']:.4f}")
        if threshold is not None:
            print(f"P(theta > {threshold:g} | data) = {out['prob_above']:.4f}  (a posterior probability, not a p-value)")
        if n_new is not None:
            print(f"Predictive for {n_new} new trials: expected successes {pred_mean:.3f}")
        if len(priors) > 1:
            cols = ["prior_weight", "posterior_mean", "ci_low", "ci_high"] + (["prob_above"] if threshold is not None
                                                                              else [])
            print("Sensitivity to the prior:")
            print(table[cols].round(4).to_string())
        _print_findings(warns)
    return _quiet.tell(out, show, "bayes.beta_binomial")


# =============================================================================
# Normal mean
# =============================================================================
def _normal_prior(p, known):
    """Parse one prior. Known sigma: ("flat"|"reference") or {"mean", "sd"}. Unknown sigma: "reference" or
    {"mean", "n0", "df", "scale"} (normal-inverse-gamma: mu | sigma^2 ~ N(mean, sigma^2 / n0),
    sigma^2 ~ scaled-inverse-chi-square(df, scale^2))."""
    if isinstance(p, str):
        key = p.strip().lower()
        if key in ("flat", "reference"):
            if known:
                return {"label": key, "kind": "flat", "mean": None, "sd": math.inf}
            if key == "flat":
                raise ValueError("with unknown sigma use prior='reference' (p(mu, sigma^2) proportional to 1/sigma^2)")
            return {"label": "reference", "kind": "reference", "mean": 0.0, "n0": 0.0, "df": -1.0, "scale": 0.0}
        raise ValueError(f"unknown prior name {p!r}; use 'reference' ('flat' with known sigma) or a dict")
    if not isinstance(p, dict):
        raise ValueError("a normal prior is a dict or the name 'reference'")
    p = dict(p)
    label = _check_label(p.pop("label", None))

    def num(name, positive=False, nonneg=False):
        v = p.get(name)
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
            raise ValueError(f"the prior's {name!r} must be a finite number")
        v = float(v)
        if positive and v <= 0:
            raise ValueError(f"the prior's {name!r} must be positive")
        if nonneg and v < 0:
            raise ValueError(f"the prior's {name!r} must be non-negative")
        return v

    if known:
        if set(p) != {"mean", "sd"}:
            raise ValueError("with known sigma the prior dict has the keys 'mean' and 'sd' (the prior SD of mu)")
        m, s = num("mean"), num("sd", positive=True)
        return {"label": label or f"N({m:g}, {s:g}^2)", "kind": "normal", "mean": m, "sd": s}
    if set(p) != {"mean", "n0", "df", "scale"}:
        raise ValueError("with unknown sigma the prior dict has the keys 'mean', 'n0' (prior observations behind the "
                         "mean), 'df' (prior degrees of freedom for sigma; 0 for none) and 'scale' (prior guess of "
                         "sigma)")
    m, n0, df, sc = num("mean"), num("n0", positive=True), num("df", nonneg=True), num("scale", nonneg=True)
    if df > 0 and sc <= 0:
        raise ValueError("a prior with df > 0 needs scale > 0")
    if df == 0 and sc != 0:
        raise ValueError("a prior with df = 0 carries no information on sigma, so its scale is unused: give scale 0, "
                         "or df > 0 for a prior guess of sigma")
    return {"label": label or f"NIG(mean={m:g}, n0={n0:g}, df={df:g}, scale={sc:g})", "kind": "nig", "mean": m,
            "n0": n0, "df": df, "scale": sc}


def _normal_known_row(pr, xbar, n, sigma, cred, threshold):
    se2 = sigma ** 2 / n
    if pr["kind"] == "flat":
        pm, pv = xbar, se2
    else:
        w0, w1 = 1 / pr["sd"] ** 2, 1 / se2
        pm, pv = (w0 * pr["mean"] + w1 * xbar) / (w0 + w1), 1 / (w0 + w1)
    post = stats.norm(pm, math.sqrt(pv))
    row = {"posterior_mean": pm, "posterior_sd": math.sqrt(pv), "ci_low": float(post.ppf((1 - cred) / 2)),
           "ci_high": float(post.ppf((1 + cred) / 2)),
           "prior_weight": 0.0 if pr["kind"] == "flat" else sigma ** 2 / pr["sd"] ** 2,
           "pred_mean": pm, "pred_sd": math.sqrt(pv + sigma ** 2), "pred_df": math.inf}
    if threshold is not None:
        row["prob_above"] = float(post.sf(threshold))
    return row


def _normal_nig_row(pr, xbar, s2, n, cred, threshold):
    k0, nu0, m0, sc = pr["n0"], pr["df"], pr["mean"], pr["scale"]
    kn, nun = k0 + n, nu0 + n
    ss = nu0 * sc ** 2 + (n - 1) * s2 + (k0 * n / kn) * (xbar - m0) ** 2
    if nun <= 0 or ss <= 0:
        if pr["kind"] == "reference":
            raise ValueError("the posterior of sigma is improper: with the 'reference' prior give at least 2 "
                             "observations that are not all equal")
        raise ValueError(f"the posterior of sigma is improper under the prior {pr['label']}: the data show no spread "
                         "and the prior gives none (df = 0); give df > 0 with a scale, or data that vary")
    mn = (k0 * m0 + n * xbar) / kn
    sn2 = ss / nun
    scale_mu = math.sqrt(sn2 / kn)
    post = stats.t(nun, loc=mn, scale=scale_mu)
    sd_mu = scale_mu * math.sqrt(nun / (nun - 2)) if nun > 2 else math.inf
    sig2 = stats.invgamma(nun / 2, scale=ss / 2)
    row = {"posterior_mean": mn, "posterior_sd": sd_mu, "ci_low": float(post.ppf((1 - cred) / 2)),
           "ci_high": float(post.ppf((1 + cred) / 2)), "prior_weight": k0, "df_post": nun,
           "sigma_post_median": math.sqrt(float(sig2.median())),
           "sigma_ci_low": math.sqrt(float(sig2.ppf((1 - cred) / 2))),
           "sigma_ci_high": math.sqrt(float(sig2.ppf((1 + cred) / 2))),
           "pred_mean": mn, "pred_df": nun, "_scale": scale_mu, "_pred_scale": math.sqrt(sn2 * (1 + 1 / kn))}
    row["pred_sd"] = row["_pred_scale"] * math.sqrt(nun / (nun - 2)) if nun > 2 else math.inf
    if threshold is not None:
        row["prob_above"] = float(post.sf(threshold))
    return row


def normal_mean(x=None, *, mean: float | None = None, sd: float | None = None, n: int | None = None,
                sigma: float | None = None, prior="reference", cred: float = CRED, threshold: float | None = None,
                show: bool = True) -> dict:
    """The mean mu of a normal population with a conjugate prior, from data `x` or summaries (`mean`, `n`, `sd`).

    Returns a dict (v2.11.0: keys exact):
      "estimand"          str, "mu (population mean)"
      "estimate", "se"    floats, posterior mean and posterior SD of mu (inf when the t has 2 or fewer df)
      "ci_low", "ci_high" floats, equal-tailed credible interval at level cred
      "p"                 None (no p-value; see "prob_above")
      "n", "cred", "sigma_known"
      "posterior"         dict: known sigma ["dist", "mean", "sd"] (dist "normal"); unknown sigma ["dist", "mean",
                          "scale", "df", "n_post"] (dist "t": mu ~ mean + scale * t(df); n_post = n0 + n)
      "sigma_posterior"   dict ["median", "ci_low", "ci_high"] (unknown sigma), else None
      "prior"             dict, the parsed main prior (key "label" plus its parameters)
      "prob_above"        float, P(mu > threshold | data); None without threshold
      "predictive"        dict ["mean", "sd", "df", "ci_low", "ci_high"] (+ "scale" with unknown sigma): a new
                          observation (df inf: normal)
      "confidence"        dict ["method", "ci_low", "ci_high", "level"]: z (known sigma) or t interval
      "table"             DataFrame, one row per prior (index: label): ["prior_weight", "posterior_mean",
                          "posterior_sd", "ci_low", "ci_high", "pred_mean", "pred_df", "pred_sd"] (+ "prob_above";
                          unknown sigma: + ["df_post", "sigma_post_median", "sigma_ci_low", "sigma_ci_high"])
      "method"            str
      "used"              dict ["prior", "sigma_known", "data", "cred", "threshold", "n_priors", "skill_version"]
      "warnings"          list of dicts with keys ["level", "message", "action"]

    show=False does not silence a warning (v2.12.28): a call from the script (not from a function handed to the skill)
    prints each returned warning whose text was not yet printed in the process, up to five texts of a kind (_quiet.py).

    Known sigma (`sigma=`): prior "flat" or {"mean": m0, "sd": t0} (mu ~ N(m0, t0^2)); prior_weight sigma^2/t0^2.
    Unknown sigma (`sigma=None`): prior "reference" (p(mu, sigma^2) proportional to 1/sigma^2: its interval has the
    numbers of the t confidence interval, inference.one_sample; the two say different things) or a
    normal-inverse-gamma {"mean": m0, "n0": n0, "df": df0, "scale": s0}: mu | sigma^2 ~ N(m0, sigma^2/n0) (the prior
    mean is worth n0 observations) and sigma^2 ~ scaled-inverse-chi-square(df0, s0^2) (df0 = 0: no guess of sigma,
    scale 0).
    A list of priors makes the first the main analysis and "table" compares them all.
    df0 = 0 with n0 tiny is not a vague prior: the vague limit is "reference" (df0 = -1, n0 = 0), whose posterior
    has n - 1 df; df0 = 0 gives n df and a shorter interval. With one observation, unknown sigma needs df0 > 0.
    Findings: a prior worth at least n observations about mu (n0, or sigma^2/t0^2) or about sigma (df0) (warning);
    `sigma` within 0.5% of the sample SD of the data passed (divisor n - 1 or n) with n < 30 (warning: use
    sigma=None, unless sigma comes from another source; with sigma truly known it also fires by chance, in about
    2% of samples at n = 5 and 6% at n = 29); several priors (notice with the range)."""
    from reporting import _finding, _print_findings
    data = "raw" if x is not None else "summaries"
    if x is not None:
        if mean is not None or sd is not None or n is not None:
            raise ValueError("pass either x or the summaries (mean, n, sd), not both")
        arr = np.asarray(x, dtype=float).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError("x must be a non-empty array of finite numbers (drop missing values first)")
        n_, xbar = int(arr.size), float(arr.mean())
        s = float(arr.std(ddof=1)) if n_ > 1 else None
    else:
        if mean is None or n is None:
            raise ValueError("pass x, or the summaries mean and n (and sd when sigma is unknown)")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError("n must be a positive integer")
        if not _num_ok(mean) or not math.isfinite(float(mean)):
            raise ValueError("mean must be a finite number")
        n_, xbar = int(n), float(mean)
        s = None
        if sd is not None:
            if not (_num_ok(sd) and math.isfinite(sd) and sd >= 0):
                raise ValueError("sd must be a finite non-negative number")
            if n_ == 1:
                raise ValueError("the sd of a single observation is undefined: leave sd out with n = 1")
            s = float(sd)
    _check_cred(cred)
    threshold = _check_threshold(threshold)
    known = sigma is not None
    if known:
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float, np.integer, np.floating)) or not (
                math.isfinite(sigma) and sigma > 0):
            raise ValueError("sigma must be a positive finite number (or None when unknown)")
        sigma = float(sigma)
    else:
        if s is None and n_ > 1:
            raise ValueError("with unknown sigma give the sample sd with the summaries")
    plist = prior if isinstance(prior, list) else [prior]
    if not plist:
        raise ValueError("prior is an empty list")
    parsed = [_normal_prior(p, known) for p in plist]
    labels = [p["label"] for p in parsed]
    if len(set(labels)) != len(labels):
        raise ValueError("two priors have the same label; give each a distinct 'label'")
    if known:
        rows = {p["label"]: _normal_known_row(p, xbar, n_, sigma, cred, threshold) for p in parsed}
    else:
        if n_ == 1 and any(p["kind"] == "reference" or p["df"] == 0 for p in parsed):
            raise ValueError("a single observation with unknown sigma needs a prior on sigma (df > 0 and a scale); "
                             "with the 'reference' prior or df = 0 give at least 2 observations")
        rows = {p["label"]: _normal_nig_row(p, xbar, 0.0 if s is None else s ** 2, n_, cred, threshold)
                for p in parsed}
    table = pd.DataFrame.from_dict(rows, orient="index").drop(columns=["_scale", "_pred_scale"], errors="ignore")
    table.index.name = "prior"
    pr = parsed[0]
    main = rows[pr["label"]]

    if known:
        posterior = {"dist": "normal", "mean": main["posterior_mean"], "sd": main["posterior_sd"]}
        sig_post = None
        z = stats.norm.ppf((1 + cred) / 2)
        conf = {"method": "z (known sigma)", "ci_low": xbar - z * sigma / math.sqrt(n_),
                "ci_high": xbar + z * sigma / math.sqrt(n_), "level": cred}
        pred_dist = stats.norm(main["pred_mean"], main["pred_sd"])
    else:
        posterior = {"dist": "t", "mean": main["posterior_mean"], "scale": main["_scale"], "df": main["df_post"],
                     "n_post": pr["n0"] + n_}
        sig_post = {"median": main["sigma_post_median"], "ci_low": main["sigma_ci_low"],
                    "ci_high": main["sigma_ci_high"]}
        if n_ >= 2:
            tq = stats.t.ppf((1 + cred) / 2, n_ - 1)
            conf = {"method": "t", "ci_low": xbar - tq * s / math.sqrt(n_), "ci_high": xbar + tq * s / math.sqrt(n_),
                    "level": cred}
        else:
            conf = {"method": "t", "ci_low": math.nan, "ci_high": math.nan, "level": cred}
        pred_dist = stats.t(main["pred_df"], loc=main["pred_mean"], scale=main["_pred_scale"])
    predictive = {"mean": main["pred_mean"], "sd": main["pred_sd"], "df": main["pred_df"],
                  "ci_low": float(pred_dist.ppf((1 - cred) / 2)), "ci_high": float(pred_dist.ppf((1 + cred) / 2))}
    if not known:
        predictive["scale"] = main["_pred_scale"]

    warns = []
    pw = main["prior_weight"]
    if pw >= n_:
        warns.append(_finding("warning", f"the prior {pr['label']} is worth {pw:.4g} observations, at least the {n_} "
                              "observed: the posterior is driven by the prior",
                              "report the sensitivity to a weaker prior (add 'reference' to the list) and say where "
                              "the prior comes from"))
    if not known and pr["kind"] == "nig" and pr["df"] >= n_:
        warns.append(_finding("warning", f"the prior {pr['label']} is worth {pr['df']:.4g} observations about sigma "
                              f"(df), at least the {n_} observed: the posterior of sigma, and with it the interval for "
                              "mu, is driven by the prior",
                              "report the sensitivity to the 'reference' prior and say where the prior guess of sigma "
                              "comes from"))
    if known and s is not None and s > 0 and n_ < _SMALL_N_KNOWN_SIGMA:
        s0 = s * math.sqrt((n_ - 1) / n_)          # the same SD with divisor n (numpy's default)
        if min(abs(sigma - s), abs(sigma - s0)) <= _SIGMA_MATCH * s:
            warns.append(_finding("warning", f"sigma is within {_SIGMA_MATCH:.1%} of the sample SD of these {n_} "
                                  "observations (divisor n - 1 or n): if it was computed from them, it is estimated, "
                                  "not known, and the interval ignores its uncertainty (too short)",
                                  "use sigma=None (the 'reference' prior gives the t interval's numbers); ignore this "
                                  "warning if sigma comes from another source"))
    if len(parsed) > 1:
        msg = (f"across the {len(parsed)} priors the posterior mean ranges from {table['posterior_mean'].min():.4g} "
               f"to {table['posterior_mean'].max():.4g}")
        if threshold is not None:
            msg += (f" and P(mu > {threshold:g}) from {table['prob_above'].min():.4g} to "
                    f"{table['prob_above'].max():.4g}")
        warns.append(_finding("notice", msg, "report the range, not only the main prior's numbers"))

    out = {"estimand": "mu (population mean)", "estimate": float(main["posterior_mean"]),
           "se": float(main["posterior_sd"]), "ci_low": float(main["ci_low"]), "ci_high": float(main["ci_high"]),
           "p": None, "n": n_, "cred": cred, "sigma_known": known, "posterior": posterior,
           "sigma_posterior": sig_post, "prior": pr, "prob_above": main.get("prob_above"), "predictive": predictive,
           "confidence": conf, "table": table,
           "method": "conjugate normal update (known sigma)" if known else "conjugate normal-inverse-gamma update",
           "used": {"prior": pr["label"], "sigma_known": known, "data": data, "cred": cred, "threshold": threshold,
                    "n_priors": len(parsed), "skill_version": _sv()},
           "warnings": warns}
    if show:
        sig_txt = f"known sigma = {sigma:g}" if known else "unknown sigma"
        print(f"\nNormal mean: n = {n_}, sample mean {xbar:.6g}, {sig_txt}; prior {pr['label']} "
              f"(worth {pw:.4g} observations)")
        if known:
            print(f"Posterior of mu: normal, mean {out['estimate']:.6g}, SD {out['se']:.6g}")
        else:
            print(f"Posterior of mu: t with {posterior['df']:g} df, center {out['estimate']:.6g}, "
                  f"scale {posterior['scale']:.6g}")
            print(f"Posterior of sigma: median {sig_post['median']:.6g}, {cred:.0%} interval "
                  f"[{sig_post['ci_low']:.6g}, {sig_post['ci_high']:.6g}]")
        print(f"{cred:.0%} credible interval for mu:   [{out['ci_low']:.6g}, {out['ci_high']:.6g}]  "
              f"-- given this prior and the data, mu lies here with probability {cred:.0%}")
        print(f"{cred:.0%} {conf['method']} confidence interval: [{conf['ci_low']:.6g}, {conf['ci_high']:.6g}]  "
              f"-- a procedure that covers the true mu in about {cred:.0%} of samples")
        print(f"Predictive {cred:.0%} interval for a new observation: [{predictive['ci_low']:.6g}, "
              f"{predictive['ci_high']:.6g}]")
        if threshold is not None:
            print(f"P(mu > {threshold:g} | data) = {out['prob_above']:.4f}  (a posterior probability, not a p-value)")
        if len(parsed) > 1:
            cols = ["prior_weight", "posterior_mean", "ci_low", "ci_high"] + (["prob_above"] if threshold is not None
                                                                              else [])
            print("Sensitivity to the prior:")
            print(table[cols].round(6).to_string())
        _print_findings(warns)
    return _quiet.tell(out, show, "bayes.normal_mean")
