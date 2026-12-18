"""Module tests of ts_univariate (rule T4, since v2.12.17; the older checks of this module stay in their version files).

v2.12.17 (RESP-03): when the robust Ljung-Box does not reject, ts_identify prints the smallest AR(1) coefficient that
the t test of that coefficient would detect with about 80% power, (z_{1-alpha/2} + z_0.80) × the HC3 SE of the slope
of x_t on (1, x_{t-1}), and returns it in "ar1_mde". Replication: the SE and the coefficient against statsmodels OLS
with cov_type="HC3" (another library, not the function's numpy); known parameter: with the true coefficient at the
median printed value, the rejection rate of statsmodels' HC3 t test is near 80% (band fixed before running, from the
M1 measurement of claude/scripts/v21217/m1_mde_ar1.log: 78.6% with n 500 and normal errors).
"""
import contextlib
import io
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import numpy as np  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

import ts_univariate as tu  # noqa: E402
import volatility as vol  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  {info}"))


def shown(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = f(*a, **k)
    return r, buf.getvalue()


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def ar1(rng, n, phi, burn=200):
    e = rng.standard_normal(n + burn)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, len(e)):
        x[t] = phi * x[t - 1] + e[t]
    return x[burn:]


def sm_hc3(x):
    """The reference: statsmodels OLS of x_t on a constant and x_{t-1}, HC3 covariance."""
    r = sm.OLS(x[1:], sm.add_constant(x[:-1])).fit(cov_type="HC3")
    return float(r.params[1]), float(r.bse[1]), float(r.pvalues[1])


# ================================================================ v2.12.17: the detectable AR(1) coefficient
rng = np.random.default_rng(2121705)              # robust p 0.767, 0.479, 0.812 (seed search, v2.12.17)
x0 = ar1(rng, 800, 0.0)
o0, txt0 = shown(tu.ts_identify, x0, max_pq=0)
m0 = o0.get("ar1_mde") or {"coef": np.nan, "se": np.nan, "mde": np.nan, "power": None, "alpha": None}
b_ref, se_ref, _ = sm_hc3(x0)
ZSUM = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
check("v2.12.17 ts_identify: the robust Ljung-Box does not reject on white noise and 'ar1_mde' has the documented keys",
      not (o0["ljung_box_robust"]["pvalue"] < 0.05).any() and isinstance(m0, dict)
      and set(m0) == {"coef", "se", "mde", "power", "alpha", "test"}, (o0["ljung_box_robust"], m0))
check("v2.12.17 replication: coefficient and HC3 SE equal statsmodels OLS HC3 of x_t on (1, x_{t-1}) to 1e-10 "
      "(the function is numpy by hand); mde = (z_0.975 + z_0.80) x SE",
      abs(m0["coef"] - b_ref) < 1e-10 and abs(m0["se"] / se_ref - 1) < 1e-10
      and abs(m0["mde"] - ZSUM * se_ref) < 1e-10 * ZSUM * se_ref and m0["power"] == 0.80 and m0["alpha"] == 0.05,
      (m0, b_ref, se_ref))
z = stats.norm.ppf(0.975)
check("v2.12.17 the SE is the robust PACF band at lag 1 divided by z (one SE, not two computations)",
      abs(o0["table"]["pacf_band_robust"].iloc[0] / z - m0["se"]) < 1e-12 * m0["se"])
check("v2.12.17 printed: the reading gives the number as printed (3 significant digits), says about 80% power, which "
      "test it is, the measured 73% to 81%, and that it says nothing about the power of the Ljung-Box",
      f"= {m0['mde']:.3g} (" in o0["reading"] and f"SE (HC3) {m0['se']:.3g}" in o0["reading"]
      and "about 80% power at level 0.05" in o0["reading"] and "the t test of that coefficient" in o0["reading"]
      and "73% to 81%" in o0["reading"] and "66% to 77% with n 20 to 200" in o0["reading"]
      and "at the typical printed value" in o0["reading"] and " ;" not in o0["reading"]
      and o0["reading"].endswith("it says nothing about the power of the Ljung-Box")
      and o0["reading"] in txt0, o0["reading"][-400:])

# alpha changes the number: the same series at level 0.01
o1 = quiet(tu.ts_identify, x0, max_pq=0, alpha=0.01, show=False)
ratio = (stats.norm.ppf(0.995) + stats.norm.ppf(0.80)) / ZSUM
check("v2.12.17 alpha = 0.01: the detectable coefficient grows by (z_0.995 + z_0.80) / (z_0.975 + z_0.80) and the "
      "reading says level 0.01",
      o1.get("ar1_mde") is not None and abs((o1.get("ar1_mde") or {}).get("mde", np.nan) / m0["mde"] - ratio) < 1e-10
      and "at level 0.01 is" in o1["reading"], (o1.get("ar1_mde"), ratio))

# rejects: no number
x_ar = ar1(np.random.default_rng(2121706), 800, 0.4)
o_ar = quiet(tu.ts_identify, x_ar, max_pq=0, show=False)
check("v2.12.17 when the robust Ljung-Box rejects (AR(1) 0.4, n 800): 'ar1_mde' is None and the reading has no "
      "detectable coefficient",
      (o_ar["ljung_box_robust"]["pvalue"] < 0.05).any() and "ar1_mde" in o_ar and o_ar["ar1_mde"] is None
      and "smallest coefficient" not in o_ar["reading"], o_ar["reading"][:200])

# known parameter: power at the printed value (band fixed before running: 0.70 to 0.87; M1 gave 0.786 with n 500)
R0, R1, n = 300, 1000, 500
rngp = np.random.default_rng(zlib.crc32(b"v21217:ts:power"))
med = float(np.median([tu._ar1_mde(ar1(rngp, n, 0.0), 0.05)["mde"] for _ in range(R0)]))
rej = 0
for _ in range(R1):
    _, _, p = sm_hc3(ar1(rngp, n, med))
    rej += p < 0.05
rate = rej / R1
check("v2.12.17 known parameter: with the true AR(1) coefficient at the median printed value (n 500, normal errors), "
      "statsmodels' HC3 t test rejects in 70% to 87% of 1000 samples (about 80%)",
      0.70 <= rate <= 0.87, (med, rate))
rej0 = sum(sm_hc3(ar1(rngp, n, 0.0))[2] < 0.05 for _ in range(400)) / 400
check("v2.12.17 ... and at coefficient 0 the same test rejects at its level (2% to 8.5% of 400 samples), so the "
      "rate above is power, not size", 0.02 <= rej0 <= 0.085, rej0)

# too short a series: no number, said so
m_short = tu._ar1_mde(np.array([1.0, 2.0, 0.5]), 0.05)
note_short, _ = vol._power_note(np.array([1.0, 2.0, 0.5]), 0.05)
check("v2.12.17 a series too short for the regression: se and mde are NaN, and the note says no detectable "
      "coefficient is given",
      np.isnan(m_short["se"]) and np.isnan(m_short["mde"]) and "no detectable coefficient is given" in note_short
      and note_short.endswith("it says nothing about the power of the Ljung-Box"), (m_short, note_short))
# review r1, S3-1: (z + z_0.80) x SE of 1 or more is not quoted as a detectable coefficient
x_deg = np.zeros(300); x_deg[-1] = 1.0
m_deg = tu._ar1_mde(x_deg, 0.05)
note_deg, _ = vol._power_note(x_deg, 0.05)
rng_s = np.random.default_rng(zlib.crc32(b"v21217:ts:small"))
x_ok = rng_s.standard_normal(500)
note_ok, m_ok = vol._power_note(x_ok, 0.05)
check("v2.12.17 (review r1, S3-1) with (z + z_0.80) x SE of 1 or more (a degenerate series), the note says that no "
      "stationary AR(1) coefficient would be detected and does not call the number the smallest detectable "
      "coefficient; with a usual series (n 500) it does",
      m_deg["mde"] >= 1 and "no stationary AR(1) coefficient" in note_deg and "smallest coefficient" not in note_deg
      and note_deg.endswith("it says nothing about the power of the Ljung-Box")
      and m_ok["mde"] < 1 and "smallest coefficient" in note_ok and "no stationary" not in note_ok, (m_deg, note_deg))
# review r2: the threshold of the branch is 1 (a short normal series with (z + z_0.80) x SE between 1.05 and 1.9 takes
# it, one between 0.85 and 0.99 does not), and the branch prints the level, the SE and the estimate
rng_g = np.random.default_rng(zlib.crc32(b"v21217:ts:ge1"))
x_hi = x_lo = None
for _ in range(5000):
    xx = rng_g.standard_normal(10)
    mm = tu._ar1_mde(xx, 0.05)["mde"]
    if x_hi is None and 1.05 < mm < 1.9:
        x_hi = xx
    if x_lo is None and 0.85 < mm < 0.99:
        x_lo = xx
    if x_hi is not None and x_lo is not None:
        break
n_hi, m_hi = vol._power_note(x_hi, 0.10)
n_lo, _ = vol._power_note(x_lo, 0.05)
check("v2.12.17 (review r2) the branch of 1 or more: taken at 1.05 to 1.9 with the level, the SE and the estimate "
      "printed and the cause put on the series, not taken at 0.85 to 0.99",
      "no stationary AR(1) coefficient" in n_hi and "at level 0.1:" in n_hi
      and f"(HC3) {m_hi['se']:.3g}; estimate {m_hi['coef']:.3g})" in n_hi and "with this series" in n_hi
      and "sample size" not in n_hi
      and "no stationary" not in n_lo and "smallest coefficient" in n_lo, (n_hi[-300:], n_lo[-200:]))
# review r2, N4: when the t test of the AR(1) coefficient rejects on the sample, the note says so; when not, it does not
rng_t = np.random.default_rng(zlib.crc32(b"v21217:ts:trej"))
x_rej = x_ok2 = None
for _ in range(400):
    xx = ar1(rng_t, 100, 0.3)
    if sm_hc3(xx)[2] < 0.05 and x_rej is None and not (vol._robust_q(xx - xx.mean(), 10)[1] < 0.05):
        x_rej = xx
    if x_rej is not None:
        break
for _ in range(400):
    xx = ar1(rng_t, 300, 0.0)
    if sm_hc3(xx)[2] >= 0.05:
        x_ok2 = xx
        break
n_rej, m_rej = vol._power_note(x_rej, 0.05)
n_ok2, _ = vol._power_note(x_ok2, 0.05)
t_rej = m_rej["coef"] / m_rej["se"]
check("v2.12.17 (review r2) a series whose AR(1) t test rejects (statsmodels HC3 p < 0.05) gets the sentence with t and "
      "the pointer to lag 1; one whose t test does not reject does not",
      f"rejects on this sample (t = {t_rej:.3g}, two-sided at level 0.05)" in n_rej and "look at lag 1" in n_rej
      and "rejects on this sample" not in n_ok2, n_rej[-300:])
# review r3, R3-2/R3-5: the caution sentence follows the share of exact zeros only (there the HC3 SE was measured too
# small); a continuous skewed series (also under the caution of the robust test) does not get it
x_sp = np.zeros(300); x_sp[150] = 1.0
o_sp = quiet(tu.ts_identify, x_sp, show=False)
sf_sp = quiet(vol.stylized_facts, x_sp, show=False)
rng_ln = np.random.default_rng(zlib.crc32(b"v21217:ts:lognormal"))
for _ in range(200):                     # a lognormal series on which both functions print the note (review r3)
    x_ln = rng_ln.lognormal(0, 1.5, 300)
    o_ln = quiet(tu.ts_identify, x_ln, show=False)
    sf_ln = quiet(vol.stylized_facts, x_ln, show=False)
    if o_ln["ar1_mde"] is not None and sf_ln["ljung_box_robust"]["ar1_mde"] is not None:
        break
check("v2.12.17 (reviews r2 and r3) a series mostly of exact zeros (299 zeros and one 1) gets, in ts_identify and "
      "stylized_facts, the sentence that the number and the t test can both be off; a continuous lognormal series "
      "under the caution of the robust test (zero share 0) and a usual series do not",
      o_sp["robust"]["zero_share"] > 0.75 and "can both be off" in o_sp["reading"]
      and "can both be off" in sf_sp["ljung_box_robust"]["power_note"]
      and o_ln["robust"]["caution"] and o_ln["robust"]["zero_share"] == 0 and sf_ln["ljung_box_robust"]["caution"]
      and o_ln["ar1_mde"] is not None and sf_ln["ljung_box_robust"]["ar1_mde"] is not None
      and "can both be off" not in o_ln["reading"] and "can both be off" not in sf_ln["ljung_box_robust"]["power_note"]
      and "can both be off" not in o0["reading"],
      (o_sp["reading"][-200:], o_ln["robust"], o_ln["reading"][-200:]))
# review r3, R3-1: the t sentence is two-sided at the level asked: a series whose HC3 t lies between z_0.975 and
# z_0.995 gets it at 0.05 and not at 0.01, and a negative significant t gets it too
rng_l = np.random.default_rng(zlib.crc32(b"v21217:ts:tlevel"))
x_mid = x_neg = x_one = None
for _ in range(4000):
    xx = rng_l.standard_normal(200)
    mm = tu._ar1_mde(xx, 0.05)
    tt = mm["coef"] / mm["se"]
    if x_mid is None and 2.05 < abs(tt) < 2.5:
        x_mid = xx
    if x_neg is None and tt < -2.7:
        x_neg = xx
    if x_one is None and 1.70 < abs(tt) < 1.90:
        x_one = xx
    if x_mid is not None and x_neg is not None and x_one is not None:
        break
n_mid05, _ = vol._power_note(x_mid, 0.05)
n_mid01, _ = vol._power_note(x_mid, 0.01)
n_neg, m_neg = vol._power_note(x_neg, 0.05)
n_one, _ = vol._power_note(x_one, 0.05)
check("v2.12.17 (review r3) the t sentence is two-sided at the level asked: |t| between 2.05 and 2.5 gets it at 0.05 "
      "and not at 0.01, |t| between 1.70 and 1.90 does not get it at 0.05; a t below -2.7 gets it with its negative value",
      "rejects on this sample" in n_mid05 and "rejects on this sample" not in n_mid01
      and "rejects on this sample" not in n_one   # |t| 1.70 to 1.90: a one-sided test at 0.05 would reject
      and f"(t = {m_neg['coef'] / m_neg['se']:.3g}, two-sided at level 0.05)" in n_neg
      and m_neg["coef"] / m_neg["se"] < 0, (n_mid05[-200:], n_mid01[-200:]))
# review r3, R3-8: when the t test of lag 1 rejects, the reading lines do not say only "no autocorrelation detected"
o_rej = quiet(tu.ts_identify, x_rej, show=False)
sf_rej = quiet(vol.stylized_facts, x_rej, show=False)
row_rej = sf_rej["facts"].set_index("fact")["reading"]
check("v2.12.17 (review r3) when the t test of lag 1 rejects, ts_identify's reading opens with it and the suggestion "
      "points to lag 1, and the row of the robust test in stylized_facts says so",
      "rejects on this sample" in o_rej["reading"]
      and o_rej["reading"].startswith("the robust Ljung-Box detects no autocorrelation, but the t test of lag 1 rejects")
      and any("lag 1" in s for s in o_rej["suggestion"])
      and any(v.startswith("the robust Ljung-Box detects no autocorrelation in returns, but the t test of lag 1")
              for k, v in row_rej.items() if k.startswith("robust Ljung-Box on r ")), o_rej["reading"][:200])
doc = " ".join(tu.ts_identify.__doc__.split())
check("v2.12.17 the docstring names 'ar1_mde', the measured 73% to 81% (66% to 77% with small n) and the case of 1 or more",
      '"ar1_mde"' in doc and "73% to 81%" in doc and "about 80% power" in doc and "66% to 77%" in doc
      and "no stationary AR(1) coefficient is detectable" in doc)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
