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

# ------------------------------------------------------------------ v2.12.19 (TS-01): the rate of the cutoff rule
# The suggestion of an AR or MA order carries, since v2.12.19, the share of series without autocorrelation in
# which the rule still gives one. Known truth: white noise, where every candidate is a false alarm. Band fixed
# before running, from claude/scripts/v21219/m2_agregado.txt in the development repository (1000 other series of
# this cell, iid normal with n = 200: 14.2%): 9% to 20%. The first run had 400 series and gave 39, against the
# lower limit of 36; 2000 series of the same seeds gave 11.9% (confere_banda_ts.log there), so the check runs 1000
# series with the same band (102 of them).
_o_ar19, _txt_ar19 = shown(tu.ts_identify, ar1(np.random.default_rng(2121919), 400, 0.6), max_pq=0)
_cand19 = [t for t in _o_ar19["suggestion"] if "candidate" in t and "→" in t]
check("v2.12.19 TS-01: an AR(1) of 0.6 gets its AR(1) candidate and, right after the candidate lines, one line "
      "with the false-alarm rate of the rule (11% to 17% with n of 200 to 2000, 5% to 13% with n of 20 to 100), "
      "printed as a bullet",
      _o_ar19["pacf_cutoff"] == 1 and len(_cand19) >= 1
      and _o_ar19["suggestion"][len(_cand19):len(_cand19) + 1] == [tu._ORDER_RATE]
      and _o_ar19["suggestion"].count(tu._ORDER_RATE) == 1
      and "this cutoff rule, at level 0.05, still gave an AR or MA candidate in 11% to 17% of simulated series with "
          "n of 200 to 2000 (5% to 13% with n of 20 to 100" in tu._ORDER_RATE
      and "on series with no autocorrelation" in tu._ORDER_RATE and "the residuals of the fitted model decide"
      in tu._ORDER_RATE and _txt_ar19.count("• " + tu._ORDER_RATE) == 1, _o_ar19["suggestion"])
_n19 = _with19 = _rate_line19 = _mism19 = 0
for _i in range(1000):
    _o = tu.ts_identify(np.random.default_rng(zlib.crc32(f"v21219-wn-{_i}".encode())).standard_normal(200),
                        max_pq=0, show=False)
    _has_c = any("candidate" in t and "→" in t for t in _o["suggestion"])
    _has_r = tu._ORDER_RATE in _o["suggestion"]
    _n19 += 1
    _with19 += _has_c
    _rate_line19 += _has_r
    _mism19 += _has_c != _has_r
check("v2.12.19 TS-01, 1000 white-noise series (n = 200): the rule gives a candidate in 9% to 20% of them (90 to "
      "200), the rate line comes with every candidate and never without one",
      _n19 == 1000 and 90 <= _with19 <= 200 and _mism19 == 0 and _rate_line19 == _with19, (_n19, _with19, _rate_line19, _mism19))
print(f"     (white-noise series {_n19}, with a candidate {_with19}, with the rate line {_rate_line19})")
# review r1 (F2): alpha sets the two bands, so the share of false candidates moves with it, and the line printed
# "11% to 17%" at any level. It now has the share measured at the level in use (0.01, 0.05, 0.10) and says so at
# another level. Known truth again: white noise. The first band (20% to 33% of 500 series) came from one run of
# 1000 series of this cell (26.1%); review r2 repeated the cell with other seeds and got 21.4%, and the 500 series
# of this check gave 113. The cell was then measured again (claude/scripts/v21219/tri2/t10_alpha_celula.log in the
# development repository): 26.7% of 4000 other series with alpha = 0.10 and 12.6% of 4000 with 0.05. Pooled over
# every run with 0.10 (261, 214 and 1069 candidates in 1000, 1000 and 4000 series, and the 113 of 500): 25.5%. The
# check now runs 1500 series and its band is 3 standard errors of 1500 series each side of 25.5%: 22.1% to 28.9%
# (332 to 433), which the rate at 0.05 does not reach (12.6% plus 3 standard errors: 15.2%, 228)
_o10, _txt10 = shown(tu.ts_identify, ar1(np.random.default_rng(2121919), 400, 0.6), max_pq=0, alpha=0.10)
_o20, _ = shown(tu.ts_identify, ar1(np.random.default_rng(2121919), 400, 0.6), max_pq=0, alpha=0.20)
_o01, _ = shown(tu.ts_identify, ar1(np.random.default_rng(2121919), 400, 0.6), max_pq=0, alpha=0.01)
_line = lambda o: [t for t in o["suggestion"] if t.startswith("a candidate, not a finding")]  # noqa: E731
check("v2.12.19 TS-01 (review r1, F2): with alpha = 0.10 the line after the candidates has the share measured at "
      "that level (21% to 31%, n of 50 to 1000) and not the one of 0.05; with alpha = 0.01, 2% to 4%; with alpha = "
      "0.20 it gives the three measured levels and says that 0.2 was not measured; with 0.05 it is the line of before",
      _line(_o10) == [tu._order_rate(0.10)] and "at level 0.1, still gave an AR or MA candidate in 21% to 31% of "
      "simulated series with n of 50 to 1000" in _line(_o10)[0] and "11% to 17%" not in _line(_o10)[0]
      and _txt10.count("• " + _line(_o10)[0]) == 1
      and len(_line(_o01)) == 1 and "at level 0.01, still gave an AR or MA candidate in 2% to 4% of" in _line(_o01)[0]
      and len(_line(_o20)) == 1 and "in a share of simulated series that grows with the level (2% to 4% at 0.01, 11% "
      "to 17% at 0.05, 21% to 31% at 0.10); at level 0.2 it was not measured" in _line(_o20)[0]
      and tu._order_rate(0.05) == tu._ORDER_RATE and _line(_o_ar19) == [tu._ORDER_RATE]
      and all(_l[0].endswith("the residuals of the fitted model decide") for _l in (_line(_o10), _line(_o01), _line(_o20))),
      (_line(_o10), _line(_o01), _line(_o20)))
# review r2 (F4): a level that is not a measured one, however close, gets the three levels and its own digits
check("v2.12.19 TS-01 (review r2, F4): at alpha = 0.0995, 0.05000001 and 0.049999999999 the line says that the level, "
      "written with all its digits, was not measured; 0.1 computed as 1 - 0.9 and as numpy float32 is the level 0.10",
      all(f"at level {_a!r} it was not measured" in tu._order_rate(_a) and "still gave" not in tu._order_rate(_a)
          for _a in (0.0995, 0.05000001, 0.049999999999))
      and "at level 0.05 it was not measured" not in tu._order_rate(0.05000001)
      and tu._order_rate(1 - 0.9) == tu._order_rate(0.10) == tu._order_rate(np.float32(0.1))
      and "at level 0.1, still gave" in tu._order_rate(0.10), [tu._order_rate(_a)[-90:] for _a in (0.0995, 0.05000001)])
_with10 = _line10 = 0
for _i in range(1500):
    _o = tu.ts_identify(np.random.default_rng(zlib.crc32(f"v21219-wn10-{_i}".encode())).standard_normal(200),
                        max_pq=0, alpha=0.10, show=False)
    _c = any("candidate" in t and "→" in t for t in _o["suggestion"])
    _with10 += _c
    _line10 += _c and _line(_o) == [tu._order_rate(0.10)] or (not _c and _line(_o) == [])
check("v2.12.19 TS-01 (review r1, F2), 1500 white-noise series (n = 200) with alpha = 0.10: the rule gives a "
      "candidate in 22.1% to 28.9% of them (332 to 433), more than the 17% that the line of 0.05 states, and each "
      "candidate has the line of 0.10", 332 <= _with10 <= 433 and _line10 == 1500, (_with10, _line10))
print(f"     (white-noise series 1500, with a candidate at alpha = 0.10: {_with10})")

# ------------------------------------------------------------------ v2.12.19 (TS-03): the notice of the two orders
# Until v2.12.18 the notice "the classical bands alone give another order" said that the classical order is the valid
# one with a constant variance and the two-band order with a changing one. Measured on series with a known order
# (m2_agregado.txt, as above) that is false in both directions, and the sentence now gives what was measured.
# Known truth here, with other seeds and the bands fixed before running from that measurement:
# - MA(2) 0.6 and 0.3 with GARCH errors, n = 200 (measured: the two ACF cutoffs differ in 20.8% of 500 series; among
#   those the classical order is 2 in 56.7% and the two-band order in 13.5%): of 500 series at least 60 differ; among
#   them the classical order is right in at least 40% and the two-band one in at most 30%;
# - AR(1) 0.5 with GARCH errors, n = 500 (17.2% differ on the PACF; the two-band order is 1 in 87.2% of them, the
#   classical one in none): of 300 series at least 25 differ; two-band right in at least 65%, classical in at most 15%.
def _garch19(rng, n, a=0.10, b=0.85):
    z = rng.standard_t(6, n + 200) / np.sqrt(1.5)
    h, e = 1.0, np.empty(n + 200)
    for t in range(n + 200):
        if t:
            h = (1 - a - b) + a * e[t - 1] ** 2 + b * h
        e[t] = np.sqrt(h) * z[t]
    return e[200:]


def _arma19(seed, n, ar=(), ma=()):
    e = _garch19(np.random.default_rng(seed), n + 100)
    u = e.copy()
    for j, th in enumerate(ma, 1):
        u[j:] += th * e[:-j]
    y = u.copy()
    for t in range(len(ar), len(y)):
        for j, ph in enumerate(ar, 1):
            y[t] += ph * y[t - j]
    return y[100:]


def _tally19(tag, reps, n, side, true_k, **dyn):
    dif = right_cl = right_both = larger = no_notice = 0
    first = None
    for i in range(reps):
        o = tu.ts_identify(_arma19(zlib.crc32(f"v21219-{tag}-{i}".encode()), n, **dyn), max_pq=0, show=False)
        for sd in ("pacf", "acf"):
            b, c = o[f"{sd}_cutoff"], o[f"{sd}_cutoff_classical"]
            # "never the larger one": a two-band cutoff above the classical one, or one where the classical has none
            larger += (b is None and c is not None) or (b is not None and c is not None and b > c)
        b, c = o[f"{side}_cutoff"], o[f"{side}_cutoff_classical"]
        if b != c:
            dif += 1
            right_cl += c == true_k
            right_both += b == true_k
            notes = [w for w in o["warnings"] if "classical bands alone give another order" in w["message"]]
            no_notice += len(notes) != 1
            first = first or (o, notes[0] if notes else None)
    return dif, right_cl, right_both, larger, no_notice, first


_ma2 = _tally19("ma2", 500, 200, "acf", 2, ma=(0.6, 0.3))
_ar1 = _tally19("ar1", 300, 500, "pacf", 1, ar=(0.5,))
check("v2.12.19 TS-03, MA(2) with GARCH errors, n = 200, 500 series: where the two ACF cutoffs differ (at least 60 "
      "series) the classical order is the true one in at least 40% and the two-band order in at most 30%: with a "
      "changing variance the classical order can be the right one",
      _ma2[0] >= 60 and _ma2[1] >= 0.40 * _ma2[0] and _ma2[2] <= 0.30 * _ma2[0], _ma2[:5])
check("v2.12.19 TS-03, AR(1) with GARCH errors, n = 500, 300 series: where the two PACF cutoffs differ (at least 25) "
      "the two-band order is the true one in at least 65% and the classical one in at most 15%",
      _ar1[0] >= 25 and _ar1[2] >= 0.65 * _ar1[0] and _ar1[1] <= 0.15 * _ar1[0], _ar1[:5])
print(f"     (MA(2): differ {_ma2[0]}, classical right {_ma2[1]}, two-band right {_ma2[2]}; AR(1): differ {_ar1[0]}, "
      f"classical right {_ar1[1]}, two-band right {_ar1[2]})")
check("v2.12.19 TS-03: in those 800 series the two-band cutoff is never the larger one (PACF and ACF), and every "
      "series whose cutoffs differ has the notice exactly once",
      _ma2[3] == 0 and _ar1[3] == 0 and _ma2[4] == 0 and _ar1[4] == 0 and _ma2[0] + _ar1[0] > 0,
      (_ma2[3:5], _ar1[3:5]))
_o19, _w19 = _ma2[5]
_msg19 = _w19["message"]
check("v2.12.19 TS-03, the sentence: the notice says that the two-band order is never the larger one and that the "
      "kind of variance alone does not say which is right, then the measured shares, which are those of the samples "
      "whose cutoffs differ on the side of the true order (65% to 91% and 0% to 18% with a true order of 1; 49% to "
      "83% for an MA(2) with n up to 200; 44% to 92% for an MA with very skewed or heavy-tailed errors with n up "
      "to 500), and that 60% of the notices came from the other side alone (review r1, F7); the old rule by the kind "
      "of variance is gone; the action is the same",
      _w19["level"] == "notice" and "so the two-band order is never the larger one" in _msg19
      and "The kind of variance alone does not say which is right (" + tu._BANDS_MEASURED + ")" in _msg19
      and "(the two-band order was the right one in 65% to 91%, the classical one in 0% to 18%)" in tu._BANDS_MEASURED
      and "among the samples whose two cutoffs differed on the side of the true order (the PACF for an AR, the ACF "
          "for an MA)" in tu._BANDS_MEASURED
      and "for an MA(2) with n up to 200 the classical order was the right one in 49% to 83%, whatever the errors"
      in tu._BANDS_MEASURED and "in 44% to 92% with n up to 500" in tu._BANDS_MEASURED
      and "On the other side (the ACF of an AR, the PACF of an MA) neither cutoff is an order, and 60% of these "
          "notices came from that side alone" in tu._BANDS_MEASURED and "50% to 100%" not in tu._BANDS_MEASURED
      and "true order of 1 and errors that were normal, GARCH or a stochastic volatility" in tu._BANDS_MEASURED
      and "is the valid one" not in _msg19 and "when the variance changes over time" not in _msg19
      and _w19["action"].startswith("treat both orders as candidates: compare them with the BIC grid below"), _msg19)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
