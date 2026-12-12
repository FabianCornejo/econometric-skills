"""v2.12.4: garch_fit with returns far from unit scale (e.g. in decimals).

arch's optimiser with t errors failed on returns in decimals: an exception (in sign_bias_test, or a singular
covariance) or, more often, a wrong fit reported as converged. garch_fit now fits c·r, with c a power of ten when
the SD of r is outside [1, 10), and reports every number in the units of r; sign_bias_test does not raise on a z of
a single sign; a singular covariance gives NaN with a warning; risk.var_garch chooses its scale the same way; the
persistence warnings say that strong clustering with no break gives the same sign.

References (none copies the implementation's map): arch itself, fitting the series in percent and evaluating the
returned parameters on the original series with arch's .fix(); quantities that do not depend on the unit (the
persistence and its SE, t-ratios, the variance of the EGARCH mean log-variance ω/(1 - β), which only shifts);
least squares by numpy for the sign-bias regression; simulated series with known parameters. Limits were fixed
from the development notes (claude/scripts/v2124) before this file was run.

Run from the repository root:  python3 tests/test_v2124.py
"""
import contextlib
import io
import json
import re
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from arch import arch_model  # noqa: E402

import risk  # noqa: E402
import volatility as vol  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def shown(f, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = f(*a, **kw)
    return out, buf.getvalue()


def quiet(f, *a, **kw):
    return shown(f, *a, **kw)[0]


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def safe(f, *a, **kw):
    """the call's result, or the exception's type name (a check that calls outside a wrapper would be 'killed' by
    an exception, which does not count)"""
    try:
        return quiet(f, *a, **kw)
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


def garch(rng, n, a=0.15, b=0.83, g=0.0, w=0.05, nu=6.0, burn=500):
    """GARCH(1,1) / GJR with t(nu) innovations of variance 1; no autocorrelation in the level."""
    z = rng.standard_t(nu, n + burn) / np.sqrt(nu / (nu - 2))
    h = w / (1 - a - g / 2 - b)
    e = np.empty(n + burn)
    for t in range(n + burn):
        e[t] = np.sqrt(h) * z[t]
        h = w + (a + g * (e[t] < 0)) * e[t] ** 2 + b * h
    return e[burn:]


# ================================================================ 1. the scale factor
sds_out = 10.0 ** np.random.default_rng(1).uniform(-6, 6, 400)
sds_out = sds_out[(sds_out < 1) | (sds_out >= 10)]
base = np.random.default_rng(2).standard_normal(200)
base = (base - base.mean()) / base.std(ddof=1)
cs = [vol._unit_scale(base * s) for s in sds_out]
check("_unit_scale outside [1, 10): c is a power of ten and the SD of c·x is in [1, 10), over SDs from 1e-6 to "
      "1e6 drawn log-uniformly",
      len(cs) > 250 and all(abs(np.log10(c) - round(np.log10(c))) < 1e-9 and 1 <= c * s * (1 + 1e-12) and c * s < 10
                            for c, s in zip(cs, sds_out)), [(s, c) for c, s in zip(cs, sds_out) if not 1 <= c * s < 10][:3])
check("_unit_scale: one case on each side of each limit (SD 0.9999 and 1; 9.999 and 10; 0.0999 and 0.1; 0.01 and 1e4); "
      "constant, one value and NaN give 1",
      vol._unit_scale(base * 0.9999) == 10.0 and vol._unit_scale(base * 1.0) == 1.0
      and vol._unit_scale(base * 0.0999) == 100.0 and vol._unit_scale(base * 0.1) == 10.0
      and vol._unit_scale(base * 9.999) == 1.0 and vol._unit_scale(base * 10.0) == 0.1
      and vol._unit_scale(base * 0.01) == 100.0 and vol._unit_scale(base * 1e4) == 1e-4
      and vol._unit_scale(np.ones(50)) == 1.0 and vol._unit_scale([3.0]) == 1.0
      and vol._unit_scale(np.r_[base * 0.01, np.nan]) == 100.0,
      [vol._unit_scale(base * s) for s in (0.9999, 1.0, 0.0999, 0.1, 9.999, 10.0, 0.01, 1e4)])

# ================================================================ 2. the same series in other units
x0 = pd.Series(garch(np.random.default_rng(31236), 1000, a=0.03, g=0.25, b=0.80))   # seed 31236 raised in v2.12.3
check("the series of the next checks is in the range that is not rescaled (SD in [1, 10))",
      1 <= x0.std() < 10, x0.std())
FACTORS = (100.0, 1000.0, 0.01)            # x0 / k: decimals, a thousandth, and x0·100
INV = ("alpha[1]", "gamma[1]", "beta[1]", "nu")
rows = {}
for v in ("garch", "gjr", "egarch"):
    for d in ("t", "normal"):
        ref = quiet(vol.garch_fit, x0, v, dist=d, show=False)
        rows[(v, d)] = [ref] + [safe(vol.garch_fit, x0 / k, v, dist=d, show=False) for k in FACTORS]
n0 = len(x0)
raised = [(key, i, f) for key, fs in rows.items() for i, f in enumerate(fs) if isinstance(f, str)]
check("no exception in 24 fits (three vol, t and normal errors, the series and three rescalings); v2.12.3 raised "
      "on this series in decimals",
      not raised, raised)
eq_bad = []
for key, fs in rows.items():
    ref = fs[0]
    for k, f in zip(FACTORS, fs[1:]):
        if isinstance(f, str):
            continue
        pi, pr = f["params"]["coef"], ref["params"]["coef"]
        # tolerance 1e-4: x0/k·k is not x0 bit for bit, and arch's optimiser then ends ~1e-6 to 1e-5 apart (relative);
        # the defect of v2.12.3 was a log-likelihood ~1000 below and persistences 0.01 to 0.97 apart
        good = (abs(f["persistence"] - ref["persistence"]) < 1e-4
                and abs(f["llf"] - (ref["llf"] + n0 * np.log(k))) < 1e-3
                and all(abs(pi[nm] - pr[nm]) < 1e-4 * max(1.0, abs(pr[nm])) for nm in INV if nm in pr.index)
                and abs(pi["mu"] * k / pr["mu"] - 1) < 1e-3
                and np.allclose(f["std_resid"].to_numpy(), ref["std_resid"].to_numpy(), rtol=0, atol=1e-4)
                and np.allclose(f["conditional_variance"].to_numpy() * k ** 2, ref["conditional_variance"].to_numpy(),
                                rtol=1e-4, atol=0)
                and f["scale"] == k and ref["scale"] == 1.0
                and abs(f["bic"] - (ref["bic"] - 2 * n0 * np.log(k))) < 2e-3)
        if key[0] != "egarch":
            good = good and abs(pi["omega"] * k ** 2 / pr["omega"] - 1) < 1e-4
        # the warnings, apart from the rescaling notice and the digits, and the verdict of the asymmetry LR
        norm = lambda ws: sorted(re.sub(r"[-+]?\d[\d.,e+-]*", "#", w) for w in ws if "multiplied by" not in w)  # noqa: E731
        good = good and norm(f["warnings"]) == norm(ref["warnings"])
        if ref["asymmetry_lr"] is not None:
            good = good and (f["asymmetry_lr"]["p"] < 0.05) == (ref["asymmetry_lr"]["p"] < 0.05)
        if not good:
            eq_bad.append((key, k))
check("equivariance: x0/k for k = 100, 1000 and 1/100 gives the fit of x0 — the same persistence, α, γ, β, ν and "
      "standardized residuals; μ·k, ω·k² (GARCH, GJR) and the conditional variance·k² equal to x0's; llf(x0/k) = "
      "llf(x0) + n·ln k (the density of r/k is k times that of r); BIC shifted by -2n·ln k; 'scale' = k; the same "
      "warnings (but the rescaling notice) and the same verdict of the asymmetry LR",
      not eq_bad and not raised, eq_bad)

# arch's .fix() on the ORIGINAL series evaluates the returned parameters: the likelihood and the conditional
# variance it gives must be those garch_fit reports. This checks μ, ω (including the EGARCH shift) and the sign of
# the log-likelihood correction without using the implementation's formulas
fix_bad = []
SPEC = {"garch": dict(vol="GARCH", p=1, o=0, q=1), "gjr": dict(vol="GARCH", p=1, o=1, q=1),
        "egarch": dict(vol="EGARCH", p=1, o=1, q=1)}
for (v, d), fs in rows.items():
    for k, f in zip(FACTORS, fs[1:]):
        if isinstance(f, str):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rf = arch_model(x0 / k, mean="Constant", dist=d, **SPEC[v]).fix(f["params"]["coef"].to_numpy())
        if not (abs(float(rf.loglikelihood) - f["llf"]) < 1e-6 * abs(f["llf"])
                and np.allclose(rf.conditional_volatility.to_numpy() ** 2, f["conditional_variance"].to_numpy(),
                                rtol=1e-5, atol=0)):
            fix_bad.append((v, d, k, float(rf.loglikelihood), f["llf"]))
check("arch's .fix() with the returned parameters on the series in its own units (decimals, thousandths, x0·100) "
      "gives the reported log-likelihood and conditional variance, in all 18 rescaled fits (EGARCH included: its ω "
      "is not ω·k²)",
      not fix_bad and not raised, fix_bad)

cov_bad = []
for (v, d), fs in rows.items():
    ref = fs[0]
    for k, f in zip(FACTORS, fs[1:]):
        if isinstance(f, str):
            continue
        if abs(f["persistence_se"] / ref["persistence_se"] - 1) > 1e-3:
            cov_bad.append((v, d, k, "persistence_se"))
        tr, tf = ref["params"]["z"], f["params"]["z"]
        names = ["mu"] + (["omega"] if v != "egarch" else []) + [nm for nm in INV if nm in tr.index]
        if any(abs(tf[nm] / tr[nm] - 1) > 1e-3 for nm in names):
            cov_bad.append((v, d, k, "t-ratios"))
        if v == "egarch":
            # the mean log-variance m = ω / (1 - β) only shifts with the unit (by -2·ln k), so its delta-method
            # variance must not change: this is where the ω-β term of the covariance shows
            def var_m(fit):
                p, C = fit["params"]["coef"], fit["param_cov"]
                g = pd.Series(0.0, index=p.index)
                g["omega"], g["beta[1]"] = 1 / (1 - p["beta[1]"]), p["omega"] / (1 - p["beta[1]"]) ** 2
                return float(g @ C @ g)
            if abs(var_m(f) / var_m(ref) - 1) > 1e-3:
                cov_bad.append((v, d, k, "var of omega/(1-beta)", var_m(f), var_m(ref)))
check("covariance in the units of r: the persistence SE and the t-ratios of μ, ω, α, γ, β and ν do not change with "
      "the unit, nor (EGARCH) the variance of the mean log-variance ω/(1 - β), which only shifts",
      not cov_bad and not raised, cov_bad)

asym_bad = []
for d in ("t", "normal"):
    ref, *others = rows[("garch", d)]
    for k, f in zip(FACTORS, others):
        if isinstance(f, str) or ref["asymmetry_lr"] is None:
            continue
        a_r, a_f = ref["asymmetry_lr"], f["asymmetry_lr"]
        if not (abs(a_f["lr"] - a_r["lr"]) < 2e-3 and abs(a_f["gamma"] - a_r["gamma"]) < 1e-4
                and abs(a_f["gjr_bic"] - (a_r["gjr_bic"] - 2 * n0 * np.log(k))) < 2e-3):
            asym_bad.append((d, k, a_f, a_r))
check("asymmetry LR and γ do not change with the unit, and the GJR's BIC moves like the GARCH's (-2n·ln k)",
      not asym_bad and not raised, asym_bad)

wl_rows = []
x_big = x0.copy()
x_big.iloc[400] = -12 * float(x0.std())                      # one large fall, so the LR rejects and is recomputed
for k in (1.0, 100.0):
    f = quiet(vol.garch_fit, x_big / k, "garch", show=False)
    wl_rows.append((k, f["asymmetry_lr"].get("without_largest")))
check("the observation set aside by the one-observation check is reported in the units of r (its value ÷ 100 in "
      "decimals) with the same LR",
      all(w is not None for _, w in wl_rows) and wl_rows[0][1]["label"] == wl_rows[1][1]["label"]
      and abs(wl_rows[1][1]["value"] * 100 - wl_rows[0][1]["value"]) < 1e-9 * abs(wl_rows[0][1]["value"])
      and abs(wl_rows[1][1]["lr"] - wl_rows[0][1]["lr"]) < 2e-3, wl_rows)

D = pd.DataFrame({"mon": (np.arange(n0) % 5 == 0).astype(float)}, index=x0.index)
f_d1 = quiet(vol.garch_fit, x0, "garch", variance_dummies=D, show=False)
f_d2 = quiet(vol.garch_fit, x0 / 100, "garch", variance_dummies=D, show=False)
check("variance_dummies (own QML): in decimals, δ·100², ω·100² and the conditional variance·100² equal the fit in "
      "percent, the same persistence and standardized residuals, llf + n·ln 100, and the δ t-ratio unchanged",
      abs(f_d2["persistence"] - f_d1["persistence"]) < 1e-6
      and abs(f_d2["variance_dummies"]["coef"]["delta[mon]"] * 1e4 / f_d1["variance_dummies"]["coef"]["delta[mon]"] - 1) < 1e-5
      and abs(f_d2["params"]["coef"]["omega"] * 1e4 / f_d1["params"]["coef"]["omega"] - 1) < 1e-5
      and abs(f_d2["llf"] - (f_d1["llf"] + n0 * np.log(100))) < 1e-5
      and abs(f_d2["variance_dummies"]["z"]["delta[mon]"] / f_d1["variance_dummies"]["z"]["delta[mon]"] - 1) < 1e-4
      and np.allclose(f_d2["std_resid"].to_numpy(), f_d1["std_resid"].to_numpy(), rtol=0, atol=1e-4)
      and np.allclose(f_d2["conditional_variance"].to_numpy() * 1e4, f_d1["conditional_variance"].to_numpy(), rtol=1e-4),
      (f_d1["persistence"], f_d2["persistence"], f_d1["llf"], f_d2["llf"]))

f_ni1, f_ni2 = rows[("gjr", "t")][0], rows[("gjr", "t")][1]
ni1 = safe(vol.news_impact, f_ni1, show=False)
ni2 = safe(vol.news_impact, f_ni2, show=False)
ni_ok = isinstance(ni1, dict) and isinstance(ni2, dict)
check("news_impact on a fit in decimals: the same ratios, standard errors and intervals as in percent (the SE was "
      "NaN: a derivative step of 1e-5 took ω ~ 1e-5 out of the parameter space), and the starting variance and the "
      "variances after a fall and after a rise ÷ 100²",
      ni_ok and np.allclose(ni1["table"][["estimate", "ci_low", "ci_high"]].to_numpy(),
                            ni2["table"][["estimate", "ci_low", "ci_high"]].to_numpy(), rtol=1e-4)
      and ni2["table"]["se_log"].notna().all()
      and abs(ni2["start_variance"] * 1e4 / ni1["start_variance"] - 1) < 1e-4
      and np.allclose(ni2["table"][["var_fall", "var_rise"]].to_numpy() * 1e4,
                      ni1["table"][["var_fall", "var_rise"]].to_numpy(), rtol=1e-4),
      (ni1, ni2))
ni3 = safe(vol.news_impact, f_ni1, at=2.0, show=False)
ni4 = safe(vol.news_impact, f_ni2, at=2.0e-4, show=False)
check("news_impact with a starting variance given as a number, in the units of r (2 in percent, 2e-4 in decimals): "
      "the same ratios, and variances ÷ 100²",
      isinstance(ni3, dict) and isinstance(ni4, dict)
      and abs(ni4["start_variance"] * 1e4 / ni3["start_variance"] - 1) < 1e-9
      and np.allclose(ni4["table"]["estimate"].to_numpy(), ni3["table"]["estimate"].to_numpy(), rtol=1e-4)
      and np.allclose(ni4["table"][["var_fall", "var_rise"]].to_numpy() * 1e4,
                      ni3["table"][["var_fall", "var_rise"]].to_numpy(), rtol=1e-4), (ni3, ni4))

# the second start of the GJR (from the GARCH's estimates, in the unit of the fit): on these series of the design of
# test_volatility.py (symmetric GARCH, NORMAL innovations, n = 2000) arch's default start stops below the GARCH's
# likelihood (seeds from claude/scripts/v2124/procura_gjr_partida.log), so only that start gives the LR


def garch_n(n, rng, w=0.05, al=0.10, be=0.85):
    e_ = rng.standard_normal(n + 300)
    xx = np.empty(n + 300)
    s2_ = w / (1 - al - be)
    for t in range(n + 300):
        xx[t] = np.sqrt(s2_) * e_[t]
        s2_ = w + al * xx[t] ** 2 + be * s2_
    return pd.Series(xx[300:])


st_bad = []
for seed in (31265, 31283, 31297):
    xg = garch_n(2000, np.random.default_rng(seed))
    gp, gd = safe(vol.garch_fit, xg, "garch", show=False), safe(vol.garch_fit, xg / 100, "garch", show=False)
    # only availability: the LR's value is not compared. With normal innovations fitted with t errors the likelihood is
    # flat in ν and arch stops where its tolerance lets it; x and (x/100)·100, one bit apart, gave GARCH
    # log-likelihoods 0.03 to 0.2 apart and LRs from 0.07 to 0.70 (arch 7.2.0 and 9.0.0, in percent too;
    # claude/scripts/v2124/diag_ci_min_*.log). The unit of the second start is checked by the recorded call above
    if not (isinstance(gp, dict) and isinstance(gd, dict) and np.isfinite(gd["asymmetry_lr"]["lr"])
            and np.isfinite(gp["asymmetry_lr"]["lr"])
            and not any("not available" in w for w in gd["warnings"])):
        st_bad.append((seed, gp if isinstance(gp, str) else gp["asymmetry_lr"],
                       gd if isinstance(gd, str) else gd["asymmetry_lr"]))
starts = []
import arch.univariate.base as _abm  # noqa: E402
_ab_fit = _abm.ARCHModel.fit


def _rec_fit(self, *a, **k):
    if k.get("starting_values") is not None:
        starts.append((list(self.volatility.parameter_names()) if hasattr(self.volatility, "parameter_names") else None,
                       np.asarray(k["starting_values"], float).copy()))
    return _ab_fit(self, *a, **k)


_abm.ARCHModel.fit = _rec_fit
try:
    g_rec = safe(vol.garch_fit, garch_n(2000, np.random.default_rng(31265)) / 100, "garch", show=False)
finally:
    _abm.ARCHModel.fit = _ab_fit
pr_ = g_rec["params"]["coef"] if isinstance(g_rec, dict) else None
# v2.12.7: garch_fit now also calls arch with starting values for the GARCH itself (several starts, H2), so the call
# checked here is picked by its parameters: the one of the GJR (gamma[1] among the volatility's names)
starts = [s_ for s_ in starts if s_[0] is not None and "gamma[1]" in s_[0]]
check("the second start of the GJR is in the unit of the fit (c·r): its μ and ω are the GARCH's μ·100 and ω·100², "
      "with γ = 0 (recorded from the call to arch)",
      pr_ is not None and len(starts) >= 1
      and abs(starts[0][1][0] / (pr_["mu"] * 100) - 1) < 1e-9 and abs(starts[0][1][1] / (pr_["omega"] * 1e4) - 1) < 1e-9
      and starts[0][1][3] == 0.0, (starts[:1], pr_))
check("asymmetry LR in decimals where arch's default start of the GJR fails (three series): available, as in percent "
      "(no 'not available' warning)",
      not st_bad, st_bad)

# ================================================================ 3. the failure rate of v2.12.3, measured again
seen_bad, seen_diff = [], []
for seed in range(31210, 31230):                 # 31210, 31218 and 31225 raised in v2.12.3 (claude/scripts/v2124)
    xs = pd.Series(garch(np.random.default_rng(seed), 1000, a=0.03, g=0.25, b=0.80))
    fp = safe(vol.garch_fit, xs, "garch", show=False)
    fd = safe(vol.garch_fit, xs / 100, "garch", show=False)
    if isinstance(fp, str) or isinstance(fd, str):
        seen_bad.append((seed, fp if isinstance(fp, str) else "", fd if isinstance(fd, str) else ""))
        continue
    z = fd["std_resid"].to_numpy()
    if not (abs(fd["persistence"] - fp["persistence"]) < 1e-4 and 0.3 < np.mean(z < 0) < 0.7 and fd["converged"]):
        seen_diff.append(seed)
check("returns in decimals, 20 series of the scale check of v2.12.3 (three of which raised): no exception, and every "
      "fit is the fit in percent (persistence to 1e-4, standardized residuals centred, converged)",
      not seen_bad and not seen_diff, (seen_bad, seen_diff))

rng_k = np.random.default_rng(31244)
f_k = quiet(vol.garch_fit, pd.Series(garch(rng_k, 3000, a=0.08, b=0.90)) / 100, "garch", show=False)
pk = f_k["params"]["coef"]
check("known parameters, returns in decimals (GARCH-t(6), α = 0.08, β = 0.90, n = 3000): α in [0.05, 0.12], β in "
      "[0.85, 0.94], persistence in [0.95, 0.995], ν in [4, 10], ω·100² in [0.02, 0.12] (true 0.05), converged",
      0.05 <= pk["alpha[1]"] <= 0.12 and 0.85 <= pk["beta[1]"] <= 0.94 and 0.95 <= f_k["persistence"] <= 0.995
      and 4 <= pk["nu"] <= 10 and 0.02 <= pk["omega"] * 1e4 <= 0.12 and f_k["converged"], pk.to_dict())

f_show, txt = shown(vol.garch_fit, x0 / 100, "garch")
check("the rescaling is said, in the warnings and on screen; the old 'look like decimals ... multiply by 100' is gone",
      any("multiplied by 100 for the optimiser" in w and "units of r" in w for w in f_show["warnings"])
      and "Warning: the returns were multiplied by 100" in txt
      and not any("look like decimals" in w for w in f_show["warnings"]) and "look like decimals" not in txt,
      f_show["warnings"])
check("no rescaling notice when the SD is already in [1, 10)",
      not any("multiplied by" in w for w in rows[("garch", "t")][0]["warnings"]))

# ================================================================ 4. sign_bias_test with a z of a single sign
z_ok = np.random.default_rng(5).standard_normal(400)
sb_neg = safe(vol.sign_bias_test, -np.abs(z_ok) - 0.1, show=False)
sb_pos = safe(vol.sign_bias_test, np.abs(z_ok) + 0.1, show=False)
check("sign_bias_test with every z below 0 (and every z above 0): no exception (v2.12.3 raised a ValueError on the "
      "first), NaN statistics, a warning that z has a single sign, and the verdict says it was not computed",
      all(isinstance(s_, dict) and np.isnan(s_["joint_p"]) and s_["table"]["p"].isna().all()
          and s_["verdict"].startswith("not computed")
          and any("single sign" in w["message"] for w in s_["warnings"]) for s_ in (sb_neg, sb_pos)),
      (sb_neg if isinstance(sb_neg, str) else sb_neg["warnings"], sb_pos if isinstance(sb_pos, str) else ""))
sb_txt = shown(vol.sign_bias_test, -np.abs(z_ok) - 0.1)[1]
check("its show prints that the test was not computed and the warning",
      "not computed" in sb_txt and "single sign" in sb_txt, sb_txt)
sb = quiet(vol.sign_bias_test, z_ok, show=False)
y_, zl_ = z_ok[1:] ** 2, z_ok[:-1]
Xn = np.column_stack([np.ones(len(zl_)), zl_ < 0, np.where(zl_ < 0, zl_, 0.0), np.where(zl_ >= 0, zl_, 0.0)])
bn = np.linalg.lstsq(Xn, y_, rcond=None)[0]
r2 = 1 - np.sum((y_ - Xn @ bn) ** 2) / np.sum((y_ - y_.mean()) ** 2)
check("sign_bias_test on ordinary z: coefficients and n·R² equal numpy's least squares (unchanged by the fix)",
      np.allclose(sb["table"]["coef"].to_numpy(), bn[1:], rtol=1e-9) and abs(sb["joint_stat"] - len(y_) * r2) < 1e-9,
      (sb["table"]["coef"].to_numpy(), bn[1:]))

# ================================================================ 5. a singular covariance from arch
import arch.univariate.base as _ab  # noqa: E402
_orig_pc = _ab.ARCHModelResult.param_cov


def _raise_singular(self):
    raise np.linalg.LinAlgError("Singular matrix")


_ab.ARCHModelResult.param_cov = property(_raise_singular)
try:
    f_sing = safe(vol.garch_fit, x0, "garch", show=False)
finally:
    _ab.ARCHModelResult.param_cov = _orig_pc
check("arch's covariance raising LinAlgError (v2.12.3: it went through garch_fit): no exception, the parameters "
      "kept, NaN standard errors and persistence SE, a warning not to report the fit",
      isinstance(f_sing, dict) and f_sing["params"]["se"].isna().all() and f_sing["params"]["coef"].notna().all()
      and np.isnan(f_sing["persistence_se"])
      and any("covariance could not be computed" in w for w in f_sing["warnings"]), f_sing)
check("after the mock, arch's covariance works again (the next fits are not affected)",
      np.isfinite(quiet(vol.garch_fit, x0, "garch", show=False)["persistence_se"]))

# ================================================================ 6. persistence warnings
_orig_pers = vol._persistence
txt_p = {}
for val in (0.995, 1.0005):
    vol._persistence = lambda *a, _v=val, **k: _v
    try:
        txt_p[val] = " ".join(quiet(vol.garch_fit, x0, "garch", show=False)["warnings"])
    finally:
        vol._persistence = _orig_pers
check("persistence above 0.99 and at or above 1: both warnings say that clustering with no break gives this too (with "
      "the measured rates), that the skill has no tested test for a break in the variance, and not to say there is a "
      "break from this number",
      all("no break gives this too" in t and "11% to 34%" in t and "up to 3%" in t
          and "no tested test for a break in the variance" in t and "do not say there is a break" in t
          for t in txt_p.values())
      and "≥ 1: integrated" in txt_p[1.0005] and "shocks last for months" in txt_p[0.995]
      and "Check for breaks, which inflate" not in " ".join(txt_p.values()), txt_p)

# ================================================================ 7. risk.var_garch
xv = pd.Series(garch(np.random.default_rng(31250), 1150, a=0.08, b=0.90))
vg_p = quiet(risk.var_garch, xv, 0.01, window=1000, refit_every=50)
vg_d = quiet(risk.var_garch, xv / 100, 0.01, window=1000, refit_every=50)
vg_s = quiet(risk.var_garch, xv / 100, 0.01, window=1000, refit_every=50, scale=100.0)
check("var_garch with the default scale (None): returns in decimals give the VaR, ES and sigma of the returns in "
      "percent ÷ 100; an explicit scale is still used (scale=100 on decimals is the same fit)",
      np.allclose((vg_d[["VaR", "ES", "sigma"]] * 100).dropna().to_numpy(), vg_p[["VaR", "ES", "sigma"]].dropna().to_numpy(),
                  rtol=1e-4)
      and np.allclose(vg_s["VaR"].dropna().to_numpy(), vg_d["VaR"].dropna().to_numpy(), rtol=1e-9)
      and vg_p["VaR"].notna().sum() == 150, (vg_p["VaR"].dropna().head(), vg_d["VaR"].dropna().head()))

# ================================================================ 7b. after the first review
f_g1, f_g2 = rows[("gjr", "t")][0], rows[("gjr", "t")][1]
ni5, ni6 = safe(vol.news_impact, f_g1, at="last", show=False), safe(vol.news_impact, f_g2, at="last", show=False)
check("news_impact with at='last' on a fit in decimals: the same ratios and standard errors as in percent (the "
      "starting variance and the parameter covariance both go to the fitted unit: with at='last' ω matters)",
      isinstance(ni5, dict) and isinstance(ni6, dict)
      and np.allclose(ni6["table"][["estimate", "se_log"]].to_numpy(), ni5["table"][["estimate", "se_log"]].to_numpy(),
                      rtol=1e-3)
      and abs(ni6["start_variance"] * 1e4 / ni5["start_variance"] - 1) < 1e-4, (ni5, ni6))
uv_bad = [(key, k) for key, fs in rows.items() if key[0] != "egarch" for k, f in zip(FACTORS, fs[1:])
          if not isinstance(f, str) and not abs(f["unconditional_variance"] * k ** 2 / fs[0]["unconditional_variance"] - 1) < 1e-4]
check("unconditional variance in the units of r: ÷ k² for x0/k (GARCH, GJR, t and normal), and in the QML path with "
      "variance regressors",
      not uv_bad and abs(f_d2["unconditional_variance"] * 1e4 / f_d1["unconditional_variance"] - 1) < 1e-4,
      (uv_bad, f_d1["unconditional_variance"], f_d2["unconditional_variance"]))
f_ar1, f_ar2 = safe(vol.garch_fit, x0, "garch", mean="AR", show=False), safe(vol.garch_fit, x0 / 100, "garch", mean="AR", show=False)
f_ha1, f_ha2 = safe(vol.garch_fit, x0, "garch", mean="HAR", show=False), safe(vol.garch_fit, x0 / 100, "garch", mean="HAR", show=False)
check("the intercept of mean='AR' and 'HAR' (named 'Const' by arch) is divided by the scale like μ",
      all(isinstance(f, dict) for f in (f_ar1, f_ar2, f_ha1, f_ha2))
      and abs(f_ar2["params"]["coef"]["Const"] * 100 / f_ar1["params"]["coef"]["Const"] - 1) < 1e-3
      and abs(f_ha2["params"]["coef"]["Const"] * 100 / f_ha1["params"]["coef"]["Const"] - 1) < 1e-3,
      [f if isinstance(f, str) else f["params"]["coef"].get("Const") for f in (f_ar1, f_ar2, f_ha1, f_ha2)])

from arch.utility.exceptions import ConvergenceWarning  # noqa: E402
_fit0 = _abm.ARCHModel.fit


def _warn_fit(self, *a, **k):
    warnings.warn("forced by the test", ConvergenceWarning)
    return _fit0(self, *a, **k)


_abm.ARCHModel.fit = _warn_fit
try:
    with warnings.catch_warnings(record=True) as rec_cw:
        warnings.resetwarnings()
        warnings.simplefilter("default")
        f_cw = vol.garch_fit(x_big / 100, "garch", show=False)         # main fit, the GJR and the one-observation check
finally:
    _abm.ARCHModel.fit = _fit0
check("a ConvergenceWarning raised inside every arch fit (main, the GJR of the LR, the one-observation check) does "
      "not leak out of garch_fit (the decimal returns no longer make arch warn, so the check of test_v2472 alone "
      "would not see a leak)",
      not [w_ for w_ in rec_cw if issubclass(w_.category, ConvergenceWarning)]
      and f_cw["asymmetry_lr"].get("without_largest") is not None, [str(w_.message) for w_ in rec_cw][:3])

_, txt_dec = shown(vol.garch_fit, x0 / 100, "garch")
om_line = [ln for ln in txt_dec.splitlines() if ln.strip().startswith("omega")]
check("printed in decimals: ω and its SE in significant figures (were 0.0000), and the unconditional variance too",
      len(om_line) == 1 and "0.0000 " not in om_line[0] + " " and "e-0" in om_line[0]
      and (m_uv := re.search(r"unconditional variance ([0-9.e-]+)", txt_dec)) is not None
      and abs(float(m_uv.group(1).rstrip(".")) / quiet(vol.garch_fit, x0 / 100, "garch", show=False)["unconditional_variance"] - 1) < 1e-3,
      (om_line, txt_dec[:600]))
txt_ni = (lambda r_: r_[1] if isinstance(r_, tuple) else "")(safe(shown, vol.news_impact, f_g2))
check("printed by news_impact in decimals: the starting variance and the variances in significant figures",
      (m_sv := re.search(r"start variance ([0-9.e-]+)\)", txt_ni)) is not None
      and abs(float(m_sv.group(1)) / quiet(vol.news_impact, f_g2, show=False)["start_variance"] - 1) < 1e-3
      and re.search(r"\n1\.0\s+0\.000\d\s", txt_ni) is None, txt_ni[:500])

# no look-ahead in var_garch: the scale comes from the window, so the first block does not change when later returns
# change (the review's constructed case: SD of the first window 0.089, of the whole series 0.215)
x_la = pd.Series(np.r_[garch(np.random.default_rng(31251), 1000, a=0.08, b=0.90) * 0.089 / 1.0,
                       garch(np.random.default_rng(31252), 100, a=0.08, b=0.90) * 1.5])
x_la.iloc[:1000] *= 0.089 / x_la.iloc[:1000].std()
vg_full = safe(risk.var_garch, x_la, 0.01, window=1000, refit_every=50)
vg_cut = safe(risk.var_garch, x_la.iloc[:1050], 0.01, window=1000, refit_every=50)
import arch as _arch_pkg  # noqa: E402
seen_sd, _am0 = [], risk.__dict__.get("arch_model")
_orig_am_pkg = _arch_pkg.arch_model


def _rec_am(y, *a, **k):
    seen_sd.append(float(np.std(np.asarray(y, float), ddof=1)))
    return _orig_am_pkg(y, *a, **k)


_arch_pkg.arch_model = _rec_am
try:
    safe(risk.var_garch, x_la, 0.01, window=1000, refit_every=50)
finally:
    _arch_pkg.arch_model = _orig_am_pkg
check("var_garch: the first refit gets the first window multiplied by the scale of that window (SD 0.089 → ×100, "
      "SD ~8.9), not by the scale of the whole series (SD over 0.3 → ×1): recorded from the call to arch",
      len(seen_sd) > 0 and abs(seen_sd[0] / (x_la.iloc[:1000].std() * 100) - 1) < 1e-9, seen_sd[:2])
check("var_garch: the VaR of the first 50 days after the window is the same with or without the later returns "
      "(the scale is chosen from each window), on a series whose SD crosses the limit later",
      isinstance(vg_full, pd.DataFrame) and isinstance(vg_cut, pd.DataFrame)
      and x_la.std() >= 0.3 > x_la.iloc[:1000].std()
      and np.allclose(vg_full["VaR"].iloc[1000:1050].to_numpy(), vg_cut["VaR"].iloc[1000:1050].to_numpy(), rtol=1e-12),
      (x_la.std(), x_la.iloc[:1000].std()))

z_last = np.abs(z_ok) + 0.1
z_last[-1] = -1.0                       # the only negative value is the last one, which is not a lagged value
sb_last = safe(vol.sign_bias_test, z_last, show=False)
sb_few = safe(vol.sign_bias_test, np.array([0.5, -0.7, 1.1, -0.3]), show=False)   # mixed signs, too few
sb_col = safe(vol.sign_bias_test, np.where(z_ok < 0, -1.0, 1.0), show=False)
sb_five = safe(vol.sign_bias_test, np.array([0.5, -0.7, 1.1, -0.3, 0.9]), show=False)   # 4 rows for 4 columns
z_r3 = np.where(z_ok < 0, -1.0, np.abs(z_ok) + 0.1)                 # rank 3: the negative size term is -1 × the dummy
sb_r3 = safe(vol.sign_bias_test, z_r3, show=False)
msgs = lambda s_: " ".join(w["message"] for w in s_["warnings"]) if isinstance(s_, dict) else s_   # noqa: E731
check("sign_bias_test: the count of the single-sign message is over the lagged z used ('0 of 399 below 0' when the "
      "only negative is the last value); four and five values (too few rows: an exact fit), z of ±1 (rank 2) and z "
      "whose negative values are all -1 (rank 3 of 4) give NaN with 'collinear or too few'",
      "(0 of 399 below 0)" in msgs(sb_last)
      and all(isinstance(s_, dict) and np.isnan(s_["joint_p"]) and "collinear or too few" in msgs(s_)
              for s_ in (sb_few, sb_col, sb_five, sb_r3)),
      (msgs(sb_last), msgs(sb_few), msgs(sb_col), msgs(sb_five), msgs(sb_r3)))

# ================================================================ 7c. after the second review
# var_garch between refits: every day uses the scale of its own refit. A series whose SD crosses 1 between windows
# (the first windows ~0.5, the later ones ~3), so the scale changes from 10 to 1; each day must equal the VaR from
# a call with that refit's scale given explicitly
x_c = pd.Series(np.r_[garch(np.random.default_rng(31253), 1000, a=0.08, b=0.90),
                      garch(np.random.default_rng(31254), 300, a=0.08, b=0.90)])
x_c.iloc[:1000] *= 0.5 / x_c.iloc[:1000].std()
x_c.iloc[1000:] *= 6.0 / x_c.iloc[1000:].std()
vg_auto = safe(risk.var_garch, x_c, 0.01, window=1000, refit_every=100)
blk = {}
for t0_ in range(1000, 1300, 100):
    c_ = vol._unit_scale(x_c.iloc[t0_ - 1000:t0_].dropna())
    blk[t0_] = (c_, safe(risk.var_garch, x_c, 0.01, window=1000, refit_every=100, scale=c_))
cs_seen = sorted({c_ for c_, _ in blk.values()})
check("var_garch between refits uses the scale of the last refit: on a series whose window SD crosses 1, each block of "
      "100 days equals the VaR computed with that block's scale given explicitly (the scale takes more than one value)",
      isinstance(vg_auto, pd.DataFrame) and len(cs_seen) > 1
      and all(isinstance(v_, pd.DataFrame)
              and np.allclose(vg_auto["VaR"].iloc[t0_:t0_ + 100].to_numpy(), v_["VaR"].iloc[t0_:t0_ + 100].to_numpy(), rtol=1e-12)
              for t0_, (c_, v_) in blk.items()), cs_seen)
seen_sd2 = []
_arch_pkg.arch_model = lambda y, *a, **k: (seen_sd2.append(float(np.std(np.asarray(y, float), ddof=1))), _orig_am_pkg(y, *a, **k))[1]
try:
    safe(risk.var_garch, x_la, 0.01, window=1000, refit_every=50, scale=1.0)
finally:
    _arch_pkg.arch_model = _orig_am_pkg
check("var_garch with an explicit scale=1 fits every window as it is (SD under 1 in all the arch calls, the first "
      "SD 0.089), not rescaled at any refit",
      len(seen_sd2) > 50 and max(seen_sd2) < 1 and abs(seen_sd2[0] / x_la.iloc[:1000].std() - 1) < 1e-9,
      (len(seen_sd2), max(seen_sd2) if seen_sd2 else None))
_, txt_dum = shown(vol.garch_fit, x0 / 100, "garch", variance_dummies=D)
dum_line = [ln for ln in txt_dum.splitlines() if ln.strip().startswith("delta[mon]")]
check("printed in decimals with variance regressors: the δ rows (parameter table and regressor table) in significant "
      "figures (not 0.0000)",
      len(dum_line) == 2 and all("0.0000 " not in ln + " " and "e-0" in ln for ln in dum_line), dum_line)
sb_0, sb_1 = safe(vol.sign_bias_test, np.array([]), show=False), safe(vol.sign_bias_test, np.array([0.3]), show=False)
check("sign_bias_test with 0 or 1 value: NaN with the warning, no exception (add_constant raised before the guard)",
      all(isinstance(s_, dict) and np.isnan(s_["joint_p"]) and "collinear or too few" in msgs(s_) for s_ in (sb_0, sb_1)),
      (sb_0 if isinstance(sb_0, str) else "", sb_1 if isinstance(sb_1, str) else ""))
vsrc = read("econometrics/scripts/volatility.py")
irules, vmd = read("econometrics/references/interpretation-rules.md"), read("econometrics/references/volatility.md")
check("texts of the fixes: no message tells to rescale to percent; the unavailable LR and news_impact point at the "
      "extreme returns and the convergence; the break note says a difference between subsamples is not a test",
      "rescale the returns" not in vsrc and "returns in percent, another" not in vsrc
      and "(look at the extreme returns and the convergence of the fit)" in vsrc
      and "(check its convergence and the extreme returns)" in vsrc
      and "refit (another distribution; check the extreme returns)" in vsrc
      and "a difference between them is not a \"\n               \"test of a break either" in vsrc)
check("rules and references: the range [1, 10) in both; the older rules on persistence no longer ask for a 'break "
      "check' or to 'test subsamples'; a difference between subsample estimates is not a test of a break",
      "When the SD of r is outside [1, 10)" in irules and "when the SD of r is outside [1, 10)" in vmd
      and "deserves a break check" not in irules and "test subsamples." not in vmd
      and "without reading a difference between them as a test of a break" in irules
      and "a difference between them is not a test of a break" in vmd
      and "a break was not tested" in irules and "inflate the estimated persistence" not in vmd
      and all("[0.3, 10)" not in t_ for t_ in (vsrc, read("econometrics/scripts/risk.py"), read("VALIDATION.md"), irules, vmd)))

# ================================================================ 8. documentation and version
cl = read("CHANGELOG.md")
m = re.search(r"^## v2\.12\.4 — .*?(?=^## v)", cl, flags=re.S | re.M)
e = m.group(0) if m else ""
check("CHANGELOG: an entry v2.12.4 that gives the measured failure, the rule, the units of the output, the tests "
      "rewritten, what was not fixed, SKILL.md unchanged and the levels line",
      "Hence [1, 10)." in e and "the power of ten that puts the SD in [1, 10)" in e and "[0.3, 10)" not in e
      and all(t in e for t in ("2% to 42%", "Second, focused review", "Third, focused review", "469 series", "a difference between subsample", "data error", "units of r", "test_v2472", "test_v2123", "k largest |z|",
                           "**`SKILL.md`** unchanged", "Levels in `VALIDATION.md` after this release")), e[:300])
import reporting  # noqa: E402
mk = json.loads(read(".claude-plugin/marketplace.json"))
vt = lambda v: tuple(int(x_) for x_ in v.split("."))  # noqa: E731
# v2.12.5: this check pinned 2.12.4 and the top entry of the CHANGELOG; it now reads "2.12.4 or later", as test_v2123
check("version 2.12.4 or later in SKILL_VERSION, equal to the marketplace's; the v2.12.4 entry comes before v2.12.3",
      vt(reporting.SKILL_VERSION) >= (2, 12, 4) and mk["plugins"][0]["version"] == reporting.SKILL_VERSION
      and cl.lstrip().startswith("# ") and 0 < cl.find("## v2.12.4 — ") < cl.find("## v2.12.3 — "))
ir = read("econometrics/references/interpretation-rules.md")
m2 = re.search(r"^## Rules added in v2\.12\.4.*?(?=^## |\Z)", ir, flags=re.S | re.M)
sec = m2.group(0) if m2 else ""
check("interpretation-rules.md: a section 'Rules added in v2.12.4' with the scale rule and 'a break in the variance "
      "only with a test', after the v2.12.3 section",
      "units of r" in sec and "break in the variance" in sec and "only with a test" in sec
      and ir.find("## Rules added in v2.12.3") < ir.find("## Rules added in v2.12.4"), sec[:200])
check("volatility.md says garch_fit rescales and reports in the units of r, and var_garch's scale=None",
      all(t in read("econometrics/references/volatility.md") for t in ("units of r", "scale=None")))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
