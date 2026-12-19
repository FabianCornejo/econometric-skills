"""v2.12.3: the correlogram and the residual check read with statistics that do not assume a constant variance.

ts_univariate.ts_identify: robust bands of the ACF (the standard error of Dalla, Giraitis and Phillips 2022 times
Bartlett's factor) and of the PACF (HC3 of the last AR(k) coefficient), a robust Ljung-Box next to the classical
one, cutoffs and suggestion from the lags outside both bands (the flags). forecasting.auto_arima: the residual check by the robust
Ljung-Box with the ARMA parameters discounted. volatility.garch_fit: the asymmetry LR computed again without the
observation of the largest |z|. volatility.stylized_facts: what a robust test that does not reject leaves open.

References: R testcorr 0.4.0 (numbers stored in v2.12.2), statsmodels OLS with cov_type="HC3", a hand-computed
series of six points, simulated series with known parameters. Size limits were fixed from the measurements in the
development notes (claude/scripts/v2123) before this file was run.

Run from the repository root:  python3 tests/test_v2123.py
"""
import contextlib
import io
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

import forecasting as fc  # noqa: E402
import ts_univariate as tu  # noqa: E402
import volatility as vol  # noqa: E402

ok = []
Z = 1.959963984540054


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


def garch(rng, n, a=0.15, b=0.83, g=0.0, w=0.05, nu=6.0, burn=500):
    """GARCH(1,1) / GJR with t(nu) innovations of variance 1 (nu = None: normal); no autocorrelation in the level."""
    z = rng.normal(size=n + burn) if nu is None else rng.standard_t(nu, n + burn) / np.sqrt(nu / (nu - 2))
    h = w / (1 - a - g / 2 - b)
    e = np.empty(n + burn)
    for t in range(n + burn):
        e[t] = np.sqrt(h) * z[t]
        h = w + (a + g * (e[t] < 0)) * e[t] ** 2 + b * h
    return e[burn:]


def arma(e, phi=0.0, theta=0.0):
    y = np.empty(len(e))
    y[0] = e[0]
    for t in range(1, len(e)):
        y[t] = phi * y[t - 1] + e[t] + theta * e[t - 1]
    return y[50:]


# ================================================================ 1. the robust standard errors
# six points with mean 0, by hand: x = (2, -1, 0, 3, -2, -2); sum x² = 22
# lag 1 products: -2, 0, 0, -6, 4  -> sum of squares 56;  lag 2 products: 0, -3, 0, -6 -> 45
x6 = np.array([2.0, -1.0, 0.0, 3.0, -2.0, -2.0])
se6 = tu._robust_acf_se(x6, 2)
check("robust SE of the autocorrelations, six points by hand: sqrt(56)/22 at lag 1 and sqrt(45)/22 at lag 2",
      np.allclose(se6, [np.sqrt(56) / 22, np.sqrt(45) / 22], rtol=1e-14, atol=0), se6)
check("a lag whose products are all zero has no SE (NaN), and so has a constant series",
      np.isnan(tu._robust_acf_se(np.array([1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0]), 1)[0])
      and np.all(np.isnan(tu._robust_acf_se(np.zeros(8), 3))))

x_r = np.loadtxt(ROOT / "tests" / "data" / "v2122_testcorr_x.csv")
# R 4.6.2, testcorr 0.4.0, ac.test(x, max.lag = 6, lambda = 1e6), run on 2026-12-08 (stored in v2.12.2): ttilde
T_R = [-0.582868039960473, 0.348830476128844, 0.642163629746467, -0.41236275082596, 0.137988708195299,
       -1.01600274725513]
id_r = quiet(tu.ts_identify, x_r, nlags=6, max_pq=0, show=False)
tab_r = id_r["table"]
r_sm = sm.tsa.acf(x_r, nlags=6, fft=False)[1:]
bart = np.sqrt(1 + 2 * np.concatenate([[0.0], np.cumsum(r_sm[:-1] ** 2)]))
check("ts_identify against R testcorr on the stored series: the autocorrelation over its robust SE (the robust "
      "band without z and without Bartlett's factor) is the package's ttilde at the six lags, to 1e-10",
      np.allclose(tab_r["acf"].to_numpy() / (tab_r["acf_band_robust"].to_numpy() / (Z * bart)), T_R, rtol=1e-10, atol=0),
      tab_r["acf"].to_numpy() / (tab_r["acf_band_robust"].to_numpy() / (Z * bart)))
check("the classical columns did not change: Bartlett band z·sqrt((1 + 2 Σ r²)/n), PACF band z/sqrt(n), ACF of "
      "statsmodels",
      np.allclose(tab_r["acf_band"], Z * bart / np.sqrt(300), rtol=1e-12, atol=0)
      and np.allclose(tab_r["pacf_band"], Z / np.sqrt(300), rtol=1e-12, atol=0) and np.allclose(tab_r["acf"], r_sm))

rng = np.random.default_rng(2123)
xg = garch(rng, 400)
xc = xg - xg.mean()
se_p = tu._pacf_hc3_se(xc, 5)
ref_p = []
for k in range(1, 6):
    X = sm.add_constant(np.column_stack([xc[k - j:len(xc) - j] for j in range(1, k + 1)]))
    ref_p.append(float(sm.OLS(xc[k:], X).fit(cov_type="HC3").bse[-1]))
check("robust SE of the partial autocorrelations = statsmodels' HC3 SE of the last coefficient of the OLS AR(k), "
      "k = 1 to 5, to 1e-9", np.allclose(se_p, ref_p, rtol=1e-9, atol=0), (se_p, ref_p))
id_g = quiet(tu.ts_identify, xg, nlags=5, max_pq=0, show=False)
x_nan = np.tile([1.0, 0.0, -1.0, 0.0], 10)            # every lag-1 (and lag-3) product is zero: no robust SE there
id_nan = quiet(tu.ts_identify, x_nan, nlags=4, max_pq=0, show=False)
check("ts_identify: pacf_band_robust = z × that SE; a lag whose robust ACF band cannot be computed (all its "
      "products zero) has a NaN band and counts as not significant",
      np.allclose(id_g["table"]["pacf_band_robust"], Z * np.array(ref_p), rtol=1e-9, atol=0)
      and np.isnan(id_nan["table"]["acf_band_robust"].iloc[0]) and not id_nan["table"]["acf_flag"].iloc[0]
      and np.isfinite(id_nan["table"]["acf_band_robust"].iloc[1]) and bool(id_nan["table"]["acf_flag"].iloc[1]),
      id_nan["table"])
q12 = [vol._robust_q(xg, k)[:2] for k in (6, 12, 24)]
id_g2 = quiet(tu.ts_identify, xg, max_pq=0, show=False)
check("ts_identify: ljung_box_robust at 6, 12 and 24 lags is volatility._robust_q (replicated against R in "
      "test_volatility.py), and the classical ljung_box is statsmodels'",
      np.allclose(id_g2["ljung_box_robust"]["stat"], [q for q, _ in q12], rtol=1e-12, atol=0)
      and np.allclose(id_g2["ljung_box_robust"]["pvalue"], [p for _, p in q12], rtol=1e-12, atol=0)
      and list(id_g2["ljung_box_robust"].index) == [6, 12, 24]
      and np.allclose(id_g2["ljung_box"]["lb_pvalue"],
                      sm.stats.acorr_ljungbox(xg, lags=[6, 12, 24], return_df=True)["lb_pvalue"], rtol=1e-12, atol=0))
sc = quiet(tu.ts_identify, 1e4 + 250.0 * xg, max_pq=0, show=False)
check("equivariance: with y replaced by 1e4 + 250 y the significance flags, the cutoffs and the robust p-values are "
      "the same, and the robust bands of the ACF (a ratio) too",
      sc["table"][["acf_flag", "pacf_flag"]].equals(id_g2["table"][["acf_flag", "pacf_flag"]])
      and (sc["pacf_cutoff"], sc["acf_cutoff"]) == (id_g2["pacf_cutoff"], id_g2["acf_cutoff"])
      and np.allclose(sc["ljung_box_robust"]["pvalue"], id_g2["ljung_box_robust"]["pvalue"], rtol=1e-6, atol=0)
      and np.allclose(sc["table"]["acf_band_robust"], id_g2["table"]["acf_band_robust"], rtol=1e-6, atol=0))

# ================================================================ 2. size and power of the rule that is delivered
# limits fixed before running (measured with 1000 samples: robust suggestion 15% to 18%, classical 45% to 62%;
# robust Ljung-Box at some of the three lags about 12%, classical 60% to 85%)
R_MC = 200
cnt = dict(sug_r=0, sug_c=0, lb_r=0, lb_c=0, notice=0, quiet_cl=0, band_notice=0, band_differs=0)
rng = np.random.default_rng(21231)
for _ in range(R_MC):
    o = quiet(tu.ts_identify, garch(rng, 500), max_pq=0, show=False)
    cnt["sug_r"] += (o["pacf_cutoff"] or 0) > 0 or (o["acf_cutoff"] or 0) > 0
    cnt["sug_c"] += (o["pacf_cutoff_classical"] or 0) > 0 or (o["acf_cutoff_classical"] or 0) > 0
    rr, rc = (o["ljung_box_robust"]["pvalue"] < 0.05).any(), (o["ljung_box"]["lb_pvalue"] < 0.05).any()
    cnt["lb_r"] += rr
    cnt["lb_c"] += rc
    cnt["notice"] += any("classical Ljung-Box rejects" in w["message"] for w in o["warnings"])
    cnt["quiet_cl"] += bool(rc and not rr)
    cnt["band_notice"] += any("classical bands alone give another order" in w["message"] for w in o["warnings"])
    cnt["band_differs"] += o["pacf_cutoff_classical"] != o["pacf_cutoff"] or o["acf_cutoff_classical"] != o["acf_cutoff"]
check(f"GARCH(1,1) without autocorrelation, n = 500, {R_MC} samples: the robust bands suggest an AR or MA order in "
      "under 28% of them and the classical ones in over 33%", cnt["sug_r"] < 0.28 * R_MC and cnt["sug_c"] > 0.33 * R_MC, cnt)
check("same samples: the robust Ljung-Box rejects at some of the three lags in under 21% and the classical one in "
      "over 45%; every sample where only the classical one rejects carries the notice, and no other sample does",
      cnt["lb_r"] < 0.21 * R_MC and cnt["lb_c"] > 0.45 * R_MC and cnt["notice"] == cnt["quiet_cl"] > 0, cnt)
check("same samples: the notice 'the classical bands alone give another order' comes in every sample where a cutoff "
      "of the classical bands alone differs from the delivered one, in no other, and in over 20% of them",
      cnt["band_notice"] == cnt["band_differs"] > 0.20 * R_MC, cnt)
cnt_i = dict(sug_r=0, lb_r6=0)
rng = np.random.default_rng(21232)
for _ in range(R_MC):
    o = quiet(tu.ts_identify, rng.normal(size=500), max_pq=0, show=False)
    cnt_i["sug_r"] += (o["pacf_cutoff"] or 0) > 0 or (o["acf_cutoff"] or 0) > 0
    cnt_i["lb_r6"] += o["ljung_box_robust"].loc[6, "pvalue"] < 0.05
check(f"independent normal data, n = 500, {R_MC} samples: the robust Ljung-Box at 6 lags rejects in under 10% and the "
      "robust bands suggest an order in under 28% (the cutoff rule looks at every lag: about 15% was measured)",
      cnt_i["lb_r6"] < 0.10 * R_MC and cnt_i["sug_r"] < 0.28 * R_MC, cnt_i)
pw = dict(ar=0, ma_cut=0, ar_cut=0)
rng = np.random.default_rng(21233)
for _ in range(100):
    o = quiet(tu.ts_identify, arma(garch(rng, 550), phi=0.2), max_pq=0, show=False)
    pw["ar"] += o["ljung_box_robust"].loc[6, "pvalue"] < 0.05
    o = quiet(tu.ts_identify, arma(garch(rng, 550), theta=0.6), max_pq=0, show=False)
    pw["ma_cut"] += o["acf_cutoff"] == 1
    o = quiet(tu.ts_identify, arma(garch(rng, 550), phi=0.6), max_pq=0, show=False)
    pw["ar_cut"] += o["pacf_cutoff"] == 1
check("power under GARCH errors, n = 500, 100 samples each: the robust Ljung-Box (6 lags) rejects an AR(1) of 0.2 in "
      "over 45% (62% measured with 500 samples); the robust ACF band cuts an MA(1) of 0.6 at lag 1 in over 72% and "
      "the robust PACF band cuts an AR(1) of 0.6 at lag 1 in over 72% (87% measured for both)",
      pw["ar"] > 45 and pw["ma_cut"] > 72 and pw["ar_cut"] > 72, pw)
short = dict(pacf=np.zeros(9), sug=0)
rng = np.random.default_rng(21234)
for _ in range(300):
    o = quiet(tu.ts_identify, rng.normal(size=20), max_pq=0, show=False)
    short["pacf"] += o["table"]["pacf_flag"].to_numpy()
    short["sug"] += (o["pacf_cutoff"] or 0) > 0 or (o["acf_cutoff"] or 0) > 0
check("the shortest series the function takes (n = 20, 9 lags), 300 samples of white noise: no lag of the PACF "
      "falls outside its robust band in more than 11% of them (HC3; HC0 gave up to 21%) and an order is suggested "
      "in under 27%", short["pacf"].max() < 0.11 * 300 and short["sug"] < 0.27 * 300, short)

# ================================================================ 3. what the function prints and returns
rng = np.random.default_rng(5)
x_cl = garch(rng, 1000)
for _ in range(200):                                # a sample where only the classical test rejects
    o = quiet(tu.ts_identify, x_cl, max_pq=0, show=False)
    if (o["ljung_box"]["lb_pvalue"] < 0.05).any() and not (o["ljung_box_robust"]["pvalue"] < 0.05).any():
        break
    x_cl = garch(rng, 1000)
o_cl, txt = shown(tu.ts_identify, x_cl, max_pq=0)
check("printed, classical rejects and robust does not: both Ljung-Box tables, the reading 'no autocorrelation "
      "detected ... not evidence of no autocorrelation ... nothing about the power of the Ljung-Box', and a NOTICE "
      "with its action",
      "robust stat" in txt and "classical p" in txt and "→ no autocorrelation detected" in txt
      and "This is not evidence of no autocorrelation" in txt and "robust (HC) SE" in txt
      and "it says nothing about the power of the Ljung-Box" in txt
      and "NOTICE: the classical Ljung-Box rejects at" in txt and "action: read the robust rows" in txt
      and "valid only with a constant variance" in txt and o_cl["reading"] in txt
      and [w["level"] for w in o_cl["warnings"] if "classical Ljung-Box" in w["message"]] == ["notice"], txt[-900:])
rng = np.random.default_rng(11)
for _ in range(300):                                # a sample where the classical bands suggest another order
    o_b, txt_b = shown(tu.ts_identify, garch(rng, 800), max_pq=0)
    w_b = [w for w in o_b["warnings"] if "classical bands alone give another order" in w["message"]]
    if w_b and None not in (o_b["pacf_cutoff_classical"], o_b["pacf_cutoff"]) \
            and o_b["pacf_cutoff_classical"] != o_b["pacf_cutoff"] and o_b["acf_cutoff_classical"] == o_b["acf_cutoff"]:
        break
# v2.12.19 (TS-03) changed the sentence of this notice on purpose: "the classical order is the valid one when the
# variance is constant ... the two-band order when the variance changes over time" was false in measured cells;
# the new sentence and its numbers are checked in tests/test_ts_univariate.py
check("printed, classical bands alone giving another PACF order: a NOTICE with both PACF cutoffs, without the ACF "
      "(its two cutoffs agree); since v2.12.19 it says that the kind of variance alone does not decide, and the "
      "action treats both as candidates",
      len(w_b) == 1 and w_b[0]["level"] == "notice"
      and f"(PACF: cutoff {o_b['pacf_cutoff_classical']} with the classical band alone, cutoff {o_b['pacf_cutoff']} "
          "with both)" in w_b[0]["message"] and "ACF:" not in w_b[0]["message"].replace("PACF:", "")
      and "NOTICE: the classical bands alone give another order" in txt_b
      and "The kind of variance alone does not say which is right" in w_b[0]["message"]
      and "The classical order is the valid one" not in w_b[0]["message"]
      and "action: treat both orders as candidates: compare them with the BIC grid below" in txt_b
      and "use the orders from both bands" not in txt_b, (w_b, o_b["pacf_cutoff_classical"], o_b["pacf_cutoff"]))
check("the printed correlogram has the robust bands and flags and names what each band assumes",
      all(c in txt for c in ("acf_band_robust", "acf_flag", "pacf_band_robust", "pacf_flag"))
      and "robust bands: ACF robust SE × Bartlett factor, PACF HC3" in txt and "assume a constant variance" in txt)
y_ar = arma(garch(np.random.default_rng(8), 1050), phi=0.5)
o_ar, txt_ar = shown(tu.ts_identify, y_ar, max_pq=1)
check("an AR(1) of 0.5: the reading says 'autocorrelation detected: the robust Ljung-Box rejects at [6, 12, 24] "
      "lags', with no caution and no power sentence; PACF cutoff 1 and the suggestion printed",
      o_ar["reading"].startswith("autocorrelation detected: the robust Ljung-Box rejects at [6, 12, 24] lags")
      and "caution" not in o_ar["reading"] and "not evidence" not in o_ar["reading"] and o_ar["pacf_cutoff"] == 1
      and "PACF cuts off after lag 1 → AR(1) candidate" in txt_ar and o_ar["robust"]["caution"] is False,
      (o_ar["reading"], o_ar["pacf_cutoff"]))
rng = np.random.default_rng(31)
sp = np.where(rng.random(600) < 0.92, 0.0, rng.exponential(1.0, 600))
for _ in range(400):                                # a sparse, skewed series on which the robust test rejects
    o_sp = quiet(tu.ts_identify, sp, max_pq=0, show=False)
    if (o_sp["ljung_box_robust"]["pvalue"] < 0.05).any():
        break
    sp = np.where(rng.random(600) < 0.92, 0.0, rng.exponential(1.0, 600))
check("a series that is 92% zeros and skewed, robust test rejecting: 'caution' True with both reasons in the "
      "reading ('very skewed', '% of the values are exactly zero', 'needs confirmation')",
      o_sp["robust"]["caution"] is True and o_sp["robust"]["zero_share"] > 0.75 and o_sp["robust"]["skew_ratio"] > 0.15
      and all(t in o_sp["reading"] for t in ("caution:", "a very skewed series", "of the values are exactly zero",
                                             "needs confirmation")), o_sp["reading"])
o_ns = quiet(tu.ts_identify, np.where(np.random.default_rng(1).random(600) < 0.92, 0.0, 1.0)
             * np.random.default_rng(2).exponential(1.0, 600), max_pq=0, show=False)
check("the caution qualifies a rejection only: a reading that does not reject never has it",
      "caution" not in o_cl["reading"] and (("caution" in o_ns["reading"]) == o_ns["reading"].startswith("autocorrelation")))
# v2.12.17 added "ar1_mde" (the detectable AR(1) coefficient, printed by the function since then)
keys = {"table", "ljung_box", "ljung_box_robust", "robust", "reading", "ar1_mde", "pacf_cutoff", "acf_cutoff",
        "pacf_cutoff_classical", "acf_cutoff_classical", "bic_grid", "bic_best", "suggestion", "warnings", "n"}
doc = " ".join(tu.ts_identify.__doc__.split())
check("the result has the documented keys, every key is named in the docstring, and the docstring gives the "
      "measured rates and the limits of the robust test",
      set(o_cl) == keys and all(f'"{k_}"' in doc for k_ in keys)
      and all(t in doc for t in ("21% to 80%", "28% to 61%", "14% to 17%", "18% to 80%", "0% to 12%", "7% to 12%",
                                 "10% to 39%", "not a published formula", "skewness²/sqrt(n) > 0.15", "> 75%",
                                 "nothing about the power of the Ljung-Box", "about 12% of samples",
                                 "about 15% of samples", "outside BOTH", "raises ValueError")), set(o_cl) ^ keys)


# ---------------------------------------------------------------- 2b. after the independent review
# independent skewed and sparse series: the robust band alone is too narrow there (limits fixed from the measurement
# with 400 samples: delivered 0.5% and 0.8%, classical alone 10% and 12.5%, robust alone 33% and 43%)
sk = dict(ln=0, ln_rob=0, z90=0, z90_rob=0)
rng = np.random.default_rng(21240)
for _ in range(150):
    for key, xs in (("ln", rng.lognormal(0, 1.5, 500)), ("z90", np.where(rng.random(500) < 0.90, 0.0, rng.normal(1.0, 1.0, 500)))):
        o = quiet(tu.ts_identify, xs, max_pq=0, show=False)
        t_ = o["table"]
        sk[key] += (o["pacf_cutoff"] or 0) > 0 or (o["acf_cutoff"] or 0) > 0
        alone = [(np.abs(t_[c]) > t_[c + "_band_robust"]).to_numpy() for c in ("pacf", "acf")]
        sk[key + "_rob"] += any(a[:3].any() for a in alone)
check("independent lognormal(0, 1.5) and 90%-zero series, n = 500, 150 samples each: an order is suggested in under 8% "
      "of them (0.5% and 0.8% measured), while a robust band alone flags one of the first three lags in over 15%",
      sk["ln"] < 12 and sk["z90"] < 12 and sk["ln_rob"] > 22 and sk["z90_rob"] > 22, sk)
t_g = id_g2["table"]
t_ar = o_ar["table"]                                # an AR(1): the ACF and the PACF flag different lags
e_m1 = np.random.default_rng(31206).normal(size=1501)
t_m1 = quiet(tu.ts_identify, e_m1[1:] - 0.8 * e_m1[:-1], max_pq=0, show=False)["table"]   # an MA(1): the reverse
check("the three columns of each correlogram: *_sig is the classical band alone, *_sig_robust the robust band alone, "
      "*_flag both; in a GARCH sample, in a 90%-zero one (where the two bands disagree) and in an AR(1), where the "
      "flags of the PACF are not those of the ACF, and in an MA(1), where the PACF is flagged at lags at which the "
      "ACF is inside its classical band",
      all((tt[c + "_sig"] == (tt[c].abs() > tt[c + "_band"])).all()
          and (tt[c + "_sig_robust"] == (tt[c].abs() > tt[c + "_band_robust"])).all()
          and (tt[c + "_flag"] == (tt[c + "_sig"] & tt[c + "_sig_robust"])).all()
          for tt in (t_g, t_, t_ar, t_m1) for c in ("acf", "pacf"))
      and (t_["acf_sig_robust"] != t_["acf_sig"]).any()
      and (t_m1["pacf_flag"] != (t_m1["pacf_sig_robust"] & t_m1["acf_sig"])).any()
      and (t_ar["pacf_flag"] != t_ar["acf_sig"]).any() and (t_ar["pacf_flag"] != t_ar["acf_flag"]).any())
o_a = quiet(tu.ts_identify, xg, max_pq=0, alpha=0.01, show=False)
z01 = stats.norm.isf(0.005)
check("alpha = 0.01: every band is the alpha = 0.05 band times z(0.005)/z(0.025), the flags use them, and the "
      "reading names the level",
      all(np.allclose(o_a["table"][c], id_g2["table"][c] * z01 / Z, rtol=1e-12, atol=0)
          for c in ("acf_band", "acf_band_robust", "pacf_band", "pacf_band_robust"))
      and (o_a["table"]["acf_flag"] == ((o_a["table"]["acf"].abs() > o_a["table"]["acf_band_robust"])
                                              & (o_a["table"]["acf"].abs() > o_a["table"]["acf_band"]))).all()
      and "level 0.01 each" in o_a["reading"])
try:
    tu.ts_identify(np.full(30, 0.3), show=False)
    const_err = ""
except ValueError as ex:
    const_err = str(ex)
check("a constant series raises ValueError saying so (thirty copies of 0.3 used to get an MA order from rounding "
      "residue)", "the series is constant" in const_err, const_err)
rng = np.random.default_rng(21241)
for _ in range(200):                                # a seasonal AR(12) whose first three lags are quiet
    e_s = rng.normal(size=700)
    y_s12 = e_s.copy()
    for t in range(12, 700):
        y_s12[t] = 0.6 * y_s12[t - 12] + e_s[t]
    o_s12 = quiet(tu.ts_identify, y_s12[100:], max_pq=0, show=False)
    if (o_s12["pacf_cutoff"], o_s12["acf_cutoff"]) == (0, 0) \
            and list(o_s12["table"]["acf_flag"]) != list(o_s12["table"]["pacf_flag"]):
        break
check("a seasonal AR(12) of 0.6: both cutoffs are 0, the suggestion does not say white noise, it lists lag 12 among "
      "the flagged lags of the ACF and of the PACF, and the reading says 'autocorrelation detected'",
      (o_s12["pacf_cutoff"], o_s12["acf_cutoff"]) == (0, 0) and len(o_s12["suggestion"]) == 1
      and "white noise" not in o_s12["suggestion"][0] and "no AR or MA order from the first lags" in o_s12["suggestion"][0]
      and f"the ACF is outside its bands at lags {[int(k) for k in o_s12['table'].index[o_s12['table']['acf_flag']]]}"
      in o_s12["suggestion"][0]
      and f"the PACF is outside its bands at lags {[int(k) for k in o_s12['table'].index[o_s12['table']['pacf_flag']]]}"
      in o_s12["suggestion"][0] and bool(o_s12["table"].loc[12, "acf_flag"])
      and o_s12["suggestion"][0].endswith("and the robust Ljung-Box rejects: a seasonal or higher-order term?")
      and list(o_s12["table"].index[o_s12["table"]["acf_flag"]]) != list(o_s12["table"].index[o_s12["table"]["pacf_flag"]])
      and o_s12["reading"].startswith("autocorrelation detected"), o_s12["suggestion"])
rng = np.random.default_rng(21242)
for _ in range(300):                                # white noise with no lag flagged and no rejection
    o_w = quiet(tu.ts_identify, rng.normal(size=300), max_pq=0, show=False)
    if not o_w["table"][["acf_flag", "pacf_flag"]].to_numpy().any() \
            and o_w["reading"].startswith("no autocorrelation"):
        break
check("white noise with no lag flagged: the suggestion says 'no lag outside its bands and the robust Ljung-Box does "
      "not reject: no autocorrelation detected (not evidence of none)', never 'white noise'; and the sparse skewed "
      "sample whose rejection is under caution gets no order from it",
      o_w["suggestion"] == ["no lag outside its bands and the robust Ljung-Box does not reject: no autocorrelation "
                            "detected (not evidence of none)"]
      and (not ((o_sp["pacf_cutoff"], o_sp["acf_cutoff"]) == (0, 0)
                and not o_sp["table"][["acf_flag", "pacf_flag"]].to_numpy().any())
           or "under the caution of the reading above" in o_sp["suggestion"][0]), (o_w["suggestion"], o_sp["suggestion"]))
blk = np.concatenate([np.tile([1.0, -1.0], 4), np.zeros(32)])           # 8 values, then 32 zeros: no products at lags 8 to 31
o_m = quiet(tu.ts_identify, np.tile(blk, 6), max_pq=0, show=False)
check("lags 8 to 24 without any product (blocks of 8 values 32 zeros apart): the robust Ljung-Box at 6 lags is read, "
      "the reading says that 12 and 24 were not computed, and those lags are not flagged",
      np.isfinite(o_m["ljung_box_robust"].loc[6, "pvalue"]) and o_m["ljung_box_robust"]["pvalue"].iloc[1:].isna().all()
      and "rejects at [6] lags" in o_m["reading"] and "(not computed at [12, 24] lags" in o_m["reading"]
      and not o_m["table"]["acf_flag"].iloc[7:].any() and o_m["table"]["acf_band_robust"].iloc[7:].isna().all(),
      (o_m["reading"], o_m["ljung_box_robust"]))
t_p3 = quiet(tu.ts_identify, np.tile([1.0, 0.0, -1.0], 12), max_pq=0, show=False)["table"]
check("a period-3 series (the AR(k) regression is singular from k = 2): the robust PACF band is NaN at lags 2 and 3, "
      "the classical band alone flags them, and they are not flagged",
      t_p3["pacf_band_robust"].iloc[1:3].isna().all() and t_p3["pacf_sig"].iloc[1:3].all()
      and not t_p3["pacf_flag"].iloc[1:3].any(), t_p3[["pacf", "pacf_band", "pacf_band_robust"]].head(4))
o_n = quiet(tu.ts_identify, np.tile([1.0, 0.0, -1.0, 0.0], 10), nlags=1, max_pq=0, show=False)
check("no robust Ljung-Box at all (every lag-1 product is zero, one lag asked): the reading is 'robust Ljung-Box not "
      "computed ...'", o_n["reading"].startswith("robust Ljung-Box not computed"), o_n["reading"])
rng = np.random.default_rng(21243)
for _ in range(400):                                # the two classical cutoffs differ from each other
    o_c = quiet(tu.ts_identify, garch(rng, 600), max_pq=0, show=False)
    if o_c["pacf_cutoff_classical"] != o_c["acf_cutoff_classical"] and None not in (o_c["pacf_cutoff_classical"],
                                                                                 o_c["acf_cutoff_classical"]):
        break


def first_quiet(sig):
    sig = list(sig)
    return next((k for k in range(len(sig)) if not any(sig[k:k + 3])), None)


check("pacf_cutoff_classical and acf_cutoff_classical are the cutoffs of pacf_sig and of acf_sig (a sample where the "
      "two differ), and pacf_cutoff and acf_cutoff those of the two flags",
      o_c["pacf_cutoff_classical"] != o_c["acf_cutoff_classical"]
      and o_c["pacf_cutoff_classical"] == first_quiet(o_c["table"]["pacf_sig"])
      and o_c["acf_cutoff_classical"] == first_quiet(o_c["table"]["acf_sig"])
      and o_c["pacf_cutoff"] == first_quiet(o_c["table"]["pacf_flag"])
      and o_c["acf_cutoff"] == first_quiet(o_c["table"]["acf_flag"]),
      (o_c["pacf_cutoff_classical"], o_c["acf_cutoff_classical"]))

# ---------------------------------------------------------------- 2c. after the second review
rng = np.random.default_rng(31201)
for _ in range(400):                                # white noise, no order, some later lag flagged, no rejection
    x_w2 = rng.normal(size=300)
    o_w2 = quiet(tu.ts_identify, x_w2, max_pq=0, show=False)
    k_w2 = int(o_w2["table"][["acf_flag", "pacf_flag"]].to_numpy().sum())
    if (o_w2["pacf_cutoff"], o_w2["acf_cutoff"]) == (0, 0) and o_w2["reading"].startswith("no autocorr") \
            and o_w2["table"]["acf_flag"].any() and o_w2["table"]["pacf_flag"].any():
        break
check("white noise with a later lag flagged and no rejection: the suggestion gives the count ('k of the 48 lag tests "
      "... with no autocorrelation up to about 2.4 are flagged by chance (level 0.05 each) ... not a basis for a "
      "term'; k counts the flagged lags of the ACF and of the PACF, both present here), names the robust Ljung-Box, "
      "and does not ask about a seasonal term",
      (o_w2["pacf_cutoff"], o_w2["acf_cutoff"]) == (0, 0) and len(o_w2["suggestion"]) == 1
      and o_w2["table"]["acf_flag"].any() and o_w2["table"]["pacf_flag"].any() and k_w2 >= 2
      and o_w2["suggestion"][0].startswith(f"no AR or MA order from the first lags; {k_w2} of the 48 lag tests "
                                           + ("is" if k_w2 == 1 else "are") + " flagged (the ")
      and o_w2["suggestion"][0].endswith(", and the robust Ljung-Box does not reject: with no autocorrelation up to "
                                         "about 2.4 are flagged by chance (level 0.05 each), so these lags alone "
                                         "are not a basis for a term")
      and "seasonal" not in o_w2["suggestion"][0], o_w2["suggestion"])
for _ in range(400):                                # the same at alpha = 0.10: the count follows alpha
    o_w3 = quiet(tu.ts_identify, rng.normal(size=300), max_pq=0, alpha=0.10, show=False)
    if (o_w3["pacf_cutoff"], o_w3["acf_cutoff"]) == (0, 0) and o_w3["reading"].startswith("no autocorr") \
            and o_w3["table"][["acf_flag", "pacf_flag"]].to_numpy().any():
        break
check("the same line at alpha = 0.10 says 'up to about 4.8 are flagged by chance (level 0.1 each)'",
      (o_w3["pacf_cutoff"], o_w3["acf_cutoff"]) == (0, 0)
      and "up to about 4.8 are flagged by chance (level 0.1 each)" in o_w3["suggestion"][0], o_w3["suggestion"])
for _ in range(600):                                # weak autocorrelation at eight lags: no lag flagged, the test rejects
    e_sp = rng.normal(size=160)
    y_sp = e_sp[8:] + 0.13 * sum(e_sp[8 - j:160 - j] for j in range(1, 9))
    o_spr = quiet(tu.ts_identify, y_sp, max_pq=0, show=False)
    if not o_spr["table"][["acf_flag", "pacf_flag"]].to_numpy().any() and not o_spr["robust"]["caution"] \
            and o_spr["reading"].startswith("autocorrelation detected"):
        break
check("no lag flagged, no caution and a robust Ljung-Box that rejects: the suggestion is 'no lag outside its bands, "
      "but the robust Ljung-Box rejects: autocorrelation spread over several lags'",
      o_spr["reading"].startswith("autocorrelation detected") and not o_spr["robust"]["caution"]
      and o_spr["suggestion"] == ["no lag outside its bands, but the robust Ljung-Box rejects: autocorrelation "
                                  "spread over several lags"], (o_spr["suggestion"], o_spr["reading"]))
for _ in range(600):                                # two lags asked: the classical band flags the last one, the pair does not
    o_nc = quiet(tu.ts_identify, arma(garch(rng, 350), phi=0.45), nlags=2, max_pq=0, show=False)
    if o_nc["acf_cutoff_classical"] is None and o_nc["acf_cutoff"] is not None:
        break
w_nc = [w["message"] for w in o_nc["warnings"] if "classical bands alone give another order" in w["message"]]
check("a classical cutoff that does not exist (the last lag asked is outside the classical band): the notice says "
      "'ACF: no cutoff with the classical band alone, cutoff k with both', never 'cutoff None'",
      o_nc["acf_cutoff_classical"] is None and o_nc["acf_cutoff"] is not None and len(w_nc) == 1
      and f"ACF: no cutoff with the classical band alone, cutoff {o_nc['acf_cutoff']} with both" in w_nc[0]
      and "None" not in w_nc[0], (w_nc, o_nc["acf_cutoff_classical"], o_nc["acf_cutoff"]))
for _ in range(100):                                # blocks of four 1 and four -1 in random order, 32 zeros apart (mean 0)
    x_pb = np.concatenate([np.concatenate([rng.permutation([1.0] * 4 + [-1.0] * 4), np.zeros(32)]) for _ in range(8)])
    o_pb = quiet(tu.ts_identify, x_pb, max_pq=0, show=False)
    if o_pb["reading"].startswith("no autocorrelation detected"):
        break
check("a robust Ljung-Box computed at 6 lags only and not rejecting: the reading lists [6] as read, says that 12 and "
      "24 were not computed before the sentence on power, and the later-lags line or the no-lag line names the test",
      o_pb["reading"].startswith("no autocorrelation detected: the robust Ljung-Box does not reject at [6] lags "
                                 "(level 0.05 each) (not computed at [12, 24] lags: a lag there has no variation in "
                                 "its products). This is not evidence of no autocorrelation")
      and "it says nothing about the power of the Ljung-Box" in o_pb["reading"]
      # v2.12.17 (reviews r2 and r3): this series is mostly zeros, so the note ends on the HC3 SE measured too small
      and (o_pb["reading"].endswith("it says nothing about the power of the Ljung-Box")
           or (o_pb["robust"]["zero_share"] > 0.75 and o_pb["reading"].endswith("confirm by looking at the series"))),
      o_pb["reading"])
check("no robust Ljung-Box at all: the suggestion says 'no lag outside its bands (the robust Ljung-Box was not "
      "computed)', not that it does not reject",
      o_n["reading"].startswith("robust Ljung-Box not computed")
      and o_n["suggestion"] == ["no lag outside its bands (the robust Ljung-Box was not computed)"], o_n["suggestion"])
x_lv = rng.normal(size=300)
o_lv0 = quiet(tu.ts_identify, 0.05 * x_lv, max_pq=0, show=False)
try:
    o_lv1 = quiet(tu.ts_identify, 1000.0 + 0.05 * x_lv, max_pq=0, show=False)
except ValueError:                                  # taken for a constant: the check below fails
    o_lv1 = quiet(tu.ts_identify, rng.normal(size=300), max_pq=0, show=False)
check("a series of level 1000 that varies by 0.05 is not 'constant': the same flags and cutoffs as without the level",
      o_lv0["table"][["acf_flag", "pacf_flag", "acf_sig", "pacf_sig"]].equals(
          o_lv1["table"][["acf_flag", "pacf_flag", "acf_sig", "pacf_sig"]])
      and (o_lv0["pacf_cutoff"], o_lv0["acf_cutoff"]) == (o_lv1["pacf_cutoff"], o_lv1["acf_cutoff"])
      and np.allclose(o_lv0["table"]["acf"], o_lv1["table"]["acf"], atol=1e-8))
x20 = np.random.default_rng(31202).normal(size=20)
xc20 = x20 - x20.mean()
se20, ref20, lev20 = tu._pacf_hc3_se(xc20, 9), [], []
for k in range(1, 10):
    X20 = sm.add_constant(np.column_stack([xc20[k - j:len(xc20) - j] for j in range(1, k + 1)]))
    f20 = sm.OLS(xc20[k:], X20).fit(cov_type="HC3")
    ref20.append(float(f20.bse[-1]))
    lev20.append(float(f20.get_influence().hat_matrix_diag.max()))
check("the HC3 SE of the PACF in a series of 20 points, 9 lags, where some leverage is above 0.5: equal to "
      "statsmodels' HC3 to 1e-6 at every lag (a floor on 1 - h above the numerical one would change it)",
      max(lev20) > 0.5 and np.allclose(se20, ref20, rtol=1e-6, atol=0), (lev20, se20, ref20))
ma2 = {"both": 0, "classical": 0}
rng = np.random.default_rng(31203)
for _ in range(100):                                # the limit of the two-band rule (second review), pinned
    e_ln = rng.lognormal(0, 1.0, 202)
    o_ln = quiet(tu.ts_identify, e_ln[2:] + 0.5 * e_ln[1:-1] + 0.4 * e_ln[:-2], max_pq=0, show=False)
    ma2["both"] += o_ln["acf_cutoff"] == 2
    ma2["classical"] += o_ln["acf_cutoff_classical"] == 2
check("the known limit: an MA(2) with lognormal(0, 1) errors, n = 200, 100 samples: the classical band alone puts "
      "the ACF cutoff at 2 in over 78 of them and the flags in 35 to 75 (55% and 90% measured: MA lags are missed), "
      "and the docstring states this limit",
      ma2["classical"] > 78 and 35 <= ma2["both"] <= 75
      and "it misses MA lags when the errors are very skewed or heavy-tailed" in tu.ts_identify.__doc__, ma2)
rng = np.random.default_rng(31204)
for _ in range(400):                                # independent lognormal data in which an order is suggested
    o_cs = quiet(tu.ts_identify, rng.lognormal(0, 1.0, 300), max_pq=0, show=False)
    if o_cs["robust"]["caution"] and any("candidate" in t for t in o_cs["suggestion"]):
        break
check("a series under caution with an order suggested: the last line of the suggestion is the caution (the robust "
      "band can be too narrow, an MA lag can go unflagged, compare with the BIC grid); without caution no such line",
      o_cs["robust"]["caution"] and any("candidate" in t for t in o_cs["suggestion"])
      and o_cs["suggestion"][-1].startswith("caution: a very skewed series for this n")
      and "the robust band can be too narrow" in o_cs["suggestion"][-1]
      and "an MA lag can go unflagged" in o_cs["suggestion"][-1] and "BIC grid" in o_cs["suggestion"][-1]
      and not any(t.startswith("caution") for o_ in (o_ar, o_w2, o_spr) for t in o_["suggestion"])
      and not o_ar["robust"]["caution"], o_cs["suggestion"])

# ================================================================ 4. auto_arima: the residual check
rng = np.random.default_rng(21235)
ra = dict(rob=0, cl=0, n=0)
for _ in range(120):
    y = pd.Series(arma(garch(rng, 550), phi=0.6))
    best, rank = quiet(fc.auto_arima, y, d=0, max_p=1, max_q=0, show=False)
    if rank.iloc[0]["order"] != (1, 0, 0):
        continue
    ra["n"] += 1
    ra["rob"] += best.residual_check["robust_p"] <= 0.05
    ra["cl"] += best.residual_check["classical_p"] <= 0.05
check("auto_arima on an AR(1) with GARCH errors (n = 500, 120 samples, AR(1) selected): the robust residual check "
      "rejects in under 12% of them and the classical one in over 25% (measured with 400: 4.8% and 41.8%)",
      ra["n"] >= 115 and ra["rob"] < 0.12 * ra["n"] and ra["cl"] > 0.25 * ra["n"], ra)
y1 = pd.Series(arma(garch(np.random.default_rng(77), 550), phi=0.6))
(b1, rk1), txt1 = shown(fc.auto_arima, y1, d=0, max_p=1, max_q=0)
rc = b1.residual_check
res1 = np.asarray(b1.resid, float)
q_ref = vol._robust_q(res1, 10)[0]
check("residual_check: 10 lags, model_df = p + q = 1, robust_p = the right tail of a gamma(shape (10 - 1)/2, "
      "scale 2) at volatility._robust_q's Q of the residuals, classical_p = statsmodels with model_df = 1",
      rc["lags"] == 10 and rc["model_df"] == 1
      and abs(rc["robust_p"] / stats.gamma.sf(q_ref, a=4.5, scale=2.0) - 1) < 1e-10
      and abs(rc["classical_p"] / float(sm.stats.acorr_ljungbox(res1, lags=[10], model_df=1)["lb_pvalue"].iloc[0]) - 1)
      < 1e-10, rc)
check("printed: 'robust Ljung-Box(10) on residuals p = ...' decides the reading, with the classical p next to it and "
      "what it assumes",
      f"robust Ljung-Box(10) on residuals p = {rc['robust_p']:.3f} → " in txt1
      and f"(classical p = {rc['classical_p']:.3f}, valid only with a constant variance" in txt1
      and ("no residual autocorrelation detected" in txt1) == (rc["robust_p"] > 0.05)
      and ("residual autocorrelation remains" in txt1) == (rc["robust_p"] <= 0.05), txt1[-400:])
e9 = np.random.default_rng(9).normal(size=1100)
y2 = np.empty(1100)
y2[:2] = e9[:2]
for t in range(2, 1100):
    y2[t] = 0.4 * y2[t - 1] + 0.35 * y2[t - 2] + e9[t]
(b2, rk2), txt2 = shown(fc.auto_arima, pd.Series(y2[100:]), d=0, max_p=1, max_q=0)
check("an AR(2) searched only up to AR(1): both checks reject, the reading says that residual autocorrelation "
      "remains, and the hint about the variance (for a rejection by the classical check alone) is not printed", b2.residual_check["robust_p"] < 0.01 and "residual autocorrelation remains: enlarge "
      "the search or add regressors" in txt2 and b2.residual_check["classical_p"] < 0.01
      and "check the variance of the residuals" not in txt2, b2.residual_check)
rng = np.random.default_rng(21238)
for _ in range(200):                                # an AR(1) with GARCH errors where only the classical check rejects
    (b5, rk5), txt5 = shown(fc.auto_arima, pd.Series(arma(garch(rng, 550), phi=0.6)), d=0, max_p=1, max_q=0)
    if b5.residual_check["classical_p"] <= 0.05 < b5.residual_check["robust_p"]:
        break
check("the classical check rejects and the robust one does not: the reading is 'no residual autocorrelation "
      "detected' and the line says to check the variance of the residuals before enlarging the model",
      b5.residual_check["classical_p"] <= 0.05 < b5.residual_check["robust_p"]
      and "→ no residual autocorrelation detected (classical p = " in txt5 and "residual autocorrelation remains" not in txt5
      and "it rejects and the robust one does not: check the variance of the residuals" in txt5, txt5[-400:])
y_s = pd.Series(np.random.default_rng(4).normal(size=12))
(b3, rk3), txt3 = shown(fc.auto_arima, y_s, d=0, max_p=0, max_q=0)
e0 = np.random.default_rng(0).normal(size=64)
y0 = np.empty(64)
y0[:2] = e0[:2]
for t in range(2, 64):
    y0[t] = 0.2 * y0[t - 1] - 0.75 * y0[t - 2] + e0[t]
(b4, rk4), txt4 = shown(fc.auto_arima, pd.Series(y0[50:]), d=0, max_p=2, max_q=0)       # 14 points: 2 lags, AR(2)
check("as many ARMA parameters as lags (14 points, AR(2) selected, 2 lags): both p-values are NaN and the line says "
      "'not computed', not that autocorrelation remains (the old line read the missing p as a rejection)",
      rk4.iloc[0]["order"] == (2, 0, 0) and b4.residual_check["lags"] == 2 and b4.residual_check["model_df"] == 2
      and np.isnan(b4.residual_check["robust_p"]) and np.isnan(b4.residual_check["classical_p"])
      and "Ljung-Box(2) on residuals not computed" in txt4 and "autocorrelation remains" not in txt4, (b4.residual_check, txt4[-300:]))
check("lags above the ARMA parameters and residuals that vary: both p-values are numbers; the docstring describes "
      "residual_check and says that not rejecting is not evidence",
      np.isfinite(b3.residual_check["robust_p"]) and b3.residual_check["lags"] == 2
      and all(t in " ".join(fc.auto_arima.__doc__.split()) for t in ("best.residual_check", '"robust_p"', '"classical_p"',
                                                                     "23% to 70%", "3% to 8%", "not evidence of none")))

# ---------------------------------------------------------------- 4b. after the independent review
rng = np.random.default_rng(21244)
y_d1 = pd.Series(np.cumsum(arma(rng.normal(size=450), phi=0.5)))
(b6, rk6), _ = shown(fc.auto_arima, y_d1, d=1, max_p=1, max_q=0)
r6 = np.asarray(b6.resid, float)
k6 = sum(rk6.iloc[0]["order"][::2])
check("d = 1: the residual check leaves out the first residual (the level of the series): robust_p is the gamma "
      "tail at the Q of resid[1:], and not that of the whole vector",
      rk6.iloc[0]["order"][1] == 1 and b6.residual_check["model_df"] == k6
      and abs(b6.residual_check["robust_p"] / stats.gamma.sf(vol._robust_q(r6[1:], 10)[0], a=(10 - k6) / 2, scale=2.0) - 1) < 1e-10
      and abs(b6.residual_check["robust_p"] / stats.gamma.sf(vol._robust_q(r6, 10)[0], a=(10 - k6) / 2, scale=2.0) - 1) > 1e-6,
      (rk6.iloc[0]["order"], b6.residual_check))
e4 = rng.normal(size=460)
y_s4 = e4.copy()
for t in range(4, 460):
    y_s4[t] = 0.7 * y_s4[t - 4] + e4[t]
(b7, rk7), _ = shown(fc.auto_arima, pd.Series(y_s4[60:]), d=0, D=0, seasonal_period=4, max_p=1, max_q=0, max_P=1, max_Q=0)
(b8, rk8), _ = shown(fc.auto_arima, pd.Series(y_s4[60:]), d=0, D=0, seasonal_period=12, max_p=1, max_q=0, max_P=1, max_Q=0)
so7, so8 = rk7.iloc[0]["seasonal"], rk8.iloc[0]["seasonal"]
# v2.12.19 (TS-02) changed this check on purpose: with seasonal_period the lags are twice the period (at most n/5),
# so with period 12 and 400 observations there are 24 lags and P + Q are counted. "Fewer lags than the period" is
# now a series shorter than five periods (55 observations, period 12: 11 lags), in tests/test_forecasting.py
check("seasonal parameters in model_df: counted when the lags reach the period (period 4: 10 lags; period 12 since "
      "v2.12.19: 24 lags; p + q + P + Q in both), and robust_p uses that count",
      so7[0] == 1 and b7.residual_check["model_df"] == sum(rk7.iloc[0]["order"][::2]) + so7[0] + so7[2]
      and b7.residual_check["lags"] == 10 and b8.residual_check["lags"] == 24
      and b8.residual_check["model_df"] == sum(rk8.iloc[0]["order"][::2]) + so8[0] + so8[2]
      and abs(b7.residual_check["robust_p"] / stats.gamma.sf(vol._robust_q(np.asarray(b7.resid, float), 10)[0],
                                                              a=(10 - b7.residual_check["model_df"]) / 2, scale=2.0) - 1) < 1e-10,
      (rk7.iloc[0]["order"], so7, b7.residual_check, rk8.iloc[0]["order"], so8, b8.residual_check))
y_q4 = e4.copy()
y_q4[4:] = e4[4:] + 0.8 * e4[:-4]
(b10, rk10), _ = shown(fc.auto_arima, pd.Series(y_q4[60:]), d=0, D=0, seasonal_period=4, max_p=0, max_q=0, max_P=0, max_Q=1)
check("a seasonal MA(4) found as (0,0,0)(0,0,1,4): model_df = 1 (the seasonal Q counts when the lags reach the "
      "period)", rk10.iloc[0]["seasonal"][2] == 1 and b10.residual_check["model_df"] == 1, (rk10.iloc[0]["seasonal"], b10.residual_check))
(b9, rk9), _ = shown(fc.auto_arima, pd.Series(np.cumsum(y_s4[60:]) + 5 * np.sin(np.arange(400) * np.pi / 2)), d=0, D=1,
                     seasonal_period=4, max_p=1, max_q=0, max_P=0, max_Q=0)
r9 = np.asarray(b9.resid, float)
k9 = b9.residual_check["model_df"]
check("D = 1 with period 4: the first 4 residuals are left out of the check",
      abs(b9.residual_check["robust_p"] / stats.gamma.sf(vol._robust_q(r9[4:], 10)[0], a=(10 - k9) / 2, scale=2.0) - 1) < 1e-10
      or (b9.residual_check["robust_p"] == 0.0 and vol._robust_q(r9[4:], 10)[1] < 1e-200), b9.residual_check)
doc_ci = " ".join(fc.conformal_intervals.__doc__.split())
check("conformal_intervals keeps the classical screen and says why (a changing variance also breaks "
      "exchangeability)", "keeps the classical Ljung-Box on purpose" in doc_ci and "exchangeable" in doc_ci)

# ---------------------------------------------------------------- 4c. after the second review
rng = np.random.default_rng(31205)
e7 = rng.normal(size=95)
y7 = e7.copy()
for t in range(7, 95):
    y7[t] = 0.5 * y7[t - 7] + e7[t]
(b7, rk7), _ = shown(fc.auto_arima, pd.Series(y7[60:]), d=0, D=0, seasonal_period=7, max_p=0, max_q=0, max_P=1, max_Q=0)
check("35 points and period 7: the check uses 7 lags, equal to the period, and the seasonal AR found is discounted "
      "(model_df = 1)", b7.residual_check["lags"] == 7 and rk7.iloc[0]["seasonal"][0] == 1
      and b7.residual_check["model_df"] == 1, (rk7.iloc[0]["seasonal"], b7.residual_check))
y_al = np.cumsum(rng.normal(size=120))
y_al = pd.Series(y_al + np.tile(rng.normal(size=4), 30))
(b_al, _), _ = shown(fc.auto_arima, y_al, d=1, D=1, seasonal_period=4, max_p=0, max_q=1, max_P=0, max_Q=1)
r_al = np.asarray(b_al.resid.iloc[5:], float)       # d + D·s = 1 + 4 residuals dropped, not (d + D)·s = 8
q_al = vol._robust_q(r_al, 10)[0]
check("d = 1 and D = 1 with period 4: the residual check drops the first d + D·s = 5 residuals (robust_p is the "
      "chi-square tail of the robust Q of resid[5:], and differs from that of resid[8:])",
      np.isclose(b_al.residual_check["robust_p"],
                 stats.gamma.sf(q_al, a=(10 - b_al.residual_check["model_df"]) / 2, scale=2), rtol=1e-10)
      and not np.isclose(q_al, vol._robust_q(np.asarray(b_al.resid.iloc[8:], float), 10)[0], rtol=1e-6),
      b_al.residual_check)
(b_50, _), _ = shown(fc.auto_arima, pd.Series(np.cumsum(rng.normal(size=50))), d=1, max_p=1, max_q=0)
check("the number of lags is min(10, n // 5) with n the length of the series given, before differencing: 50 points "
      "and d = 1 give 10 lags", b_50.residual_check["lags"] == 10, b_50.residual_check)
try:                                                # 15 points, D = 1, period 12: three residuals for three lags
    (b_sh, _), txt_sh = shown(fc.auto_arima, pd.Series(rng.normal(size=15)), d=0, D=1, seasonal_period=12,
                              max_p=0, max_q=0, max_P=0, max_Q=0)
    sh = (b_sh.residual_check, txt_sh)
except Exception as ex:  # noqa: BLE001 — v2.12.2 raised ValueError inside the Ljung-Box here
    sh = ({"robust_p": 0.0, "classical_p": 0.0}, f"{type(ex).__name__}: {ex}")
check("fewer residuals than lags after the seasonal difference (15 points, D = 1, period 12): no exception; both p "
      "are NaN and the line says 'not computed ... too few are left after the differencing'",
      np.isnan(sh[0]["robust_p"]) and np.isnan(sh[0]["classical_p"])
      and "on residuals not computed" in sh[1] and "too few are left after the differencing" in sh[1], sh)

# ================================================================ 5. garch_fit: an asymmetry LR that rests on one observation
rng = np.random.default_rng(21236)
one = dict(rej=0, quiet=0, n=0)
keep = None
for _ in range(60):
    x = garch(rng, 1000, a=0.08, b=0.90, nu=5.0)
    x[500] = -15 * x.std()
    f = quiet(vol.garch_fit, pd.Series(x), "garch", dist="t", show=False)
    p = f["asymmetry_lr"]["p"]
    if not np.isfinite(p):
        continue
    one["n"] += 1
    if p < 0.05:
        flagged = any(w.startswith("the asymmetry LR rests on one observation") for w in f["warnings"])
        one["rej"] += 1
        one["quiet"] += not flagged
        if flagged and keep is None:
            keep = (x.copy(), f)
check("symmetric GARCH-t(5) with one fall of 15 SD, n = 1000, 60 samples: the asymmetry LR rejects in over 30% of "
      "them (51% measured) and rejects WITHOUT the one-observation warning in under 14% (2.6% measured)",
      one["n"] >= 55 and one["rej"] > 0.30 * one["n"] and one["quiet"] < 0.14 * one["n"], one)
# a mutant that never warns leaves `keep` empty: the check below must fail, not raise
xk, fk = keep if keep is not None else (x, f)
wl = fk["asymmetry_lr"].get("without_largest") or dict(label=None, value=np.nan, z=np.nan, p=np.nan, lr=np.nan)
x_wo = pd.Series(xk.copy())
x_wo.iloc[500] = float(xk.mean())
f_wo = quiet(vol.garch_fit, x_wo, "garch", dist="t", show=False)
msg = next((w for w in fk["warnings"] if "rests on one observation" in w), "")
check("the warning names the observation (label 500, its value and z) and the LR without it; 'without_largest' is "
      "the asymmetry LR of the same series with that return set to the sample mean (a separate garch_fit call), "
      "and the 'asymmetry omitted' warning is still there",
      keep is not None and wl["label"] == 500 and abs(wl["value"] - xk[500]) < 1e-12 and wl["z"] < -5 and wl["p"] >= 0.05
      and abs(wl["lr"] - f_wo["asymmetry_lr"]["lr"]) < 1e-4 * max(1.0, wl["lr"])
      and f"(500: {xk[500]:.4g}, z = {wl['z']:.1f})" in msg and f"LR = {wl['lr']:.2f}, p = {wl['p']:.2g}" in msg
      and "do not read the LR or γ as evidence of asymmetry" in msg
      and any(w.startswith("asymmetry omitted") for w in fk["warnings"]), (wl, msg))
rng = np.random.default_rng(21237)
tr = dict(rej=0, flagged=0)
for _ in range(40):
    f = quiet(vol.garch_fit, pd.Series(garch(rng, 2000, a=0.03, b=0.90, g=0.10, nu=5.0)), "garch", dist="t", show=False)
    if np.isfinite(f["asymmetry_lr"]["p"]) and f["asymmetry_lr"]["p"] < 0.05:
        tr["rej"] += 1
        tr["flagged"] += any("rests on one observation" in w for w in f["warnings"])
        last = f
check("a real asymmetric response (GJR, γ = 0.10, n = 2000, 40 samples): the LR rejects in over 85% and the warning "
      "comes in under 12% of the rejections (1.2% measured); 'without_largest' is filled on every rejection",
      tr["rej"] > 34 and tr["flagged"] < 0.12 * tr["rej"] and last["asymmetry_lr"]["without_largest"] is not None
      and {"label", "value", "z", "lr", "p", "gamma"} <= set(last["asymmetry_lr"]["without_largest"]), tr)

# ---------------------------------------------------------------- 5b. after the independent review
idx = pd.date_range("2015-01-01", periods=1000, freq="B").to_numpy().copy()
idx[501] = idx[500]                                  # the date of the fall appears twice
f_dup = quiet(vol.garch_fit, pd.Series(xk, index=idx), "garch", dist="t", show=False)
wl_dup = f_dup["asymmetry_lr"].get("without_largest")
check("a repeated date at the fall: the observation is replaced by position, 'without_largest' is filled with the "
      "same LR as with a plain index and the warning is given (by label the check switched itself off)",
      keep is not None and wl_dup is not None and wl_dup["label"] == pd.Timestamp(idx[500])
      and abs(wl_dup["lr"] - wl["lr"]) < 1e-6 * max(1.0, wl["lr"]) and abs(wl_dup["value"] - xk[500]) < 1e-12
      and any("rests on one observation" in w for w in f_dup["warnings"]), wl_dup)
agree = {}
for shift, kw in ((0.0, dict(dist="normal")), (0.0, dict(dist="t", mean="Zero")), (0.0, dict(dist="skewt")),
                  (2.0, dict(dist="t"))):                      # the last one: a series whose mean is not zero
    f_k = quiet(vol.garch_fit, pd.Series(xk) + shift, "garch", show=False, **kw)
    wl_k = f_k["asymmetry_lr"].get("without_largest")
    x_wo_k = pd.Series(xk) + shift
    x_wo_k.iloc[500] = float((pd.Series(xk) + shift).mean())
    f_k2 = quiet(vol.garch_fit, x_wo_k, "garch", show=False, **kw)
    kw = dict(kw, shift=shift)
    agree[str(kw)] = (f_k["asymmetry_lr"]["p"] < 0.05, None if wl_k is None else
                      abs(wl_k["lr"] - f_k2["asymmetry_lr"]["lr"]) < 1e-3 * max(1.0, wl_k["lr"]) + 1e-4)
check("the LR without the observation is computed with the same mean and distribution as the fit: with dist "
      "'normal', mean 'Zero', dist 'skewt', and on the series shifted by 2 (replaced by the sample mean, not by "
      "zero), it equals the asymmetry LR of a separate garch_fit call with the same options (in every case where "
      "the LR rejects: at least three of the four, the shifted one among them)",
      sum(r_ for r_, _ in agree.values()) >= 3 and all(a_ is True for r_, a_ in agree.values() if r_)
      and list(agree.values())[-1][0], agree)
_orig = vol._lr_without_largest
vol._lr_without_largest = lambda *a, **k: None
try:
    f_none = quiet(vol.garch_fit, pd.Series(xk), "garch", dist="t", show=False)
except Exception as ex:  # noqa: BLE001 — the check below then fails with the reason
    f_none = {"asymmetry_lr": {}, "warnings": [f"{type(ex).__name__}: {ex}"]}
finally:
    vol._lr_without_largest = _orig
check("when the one-observation check cannot be computed the warnings say that it could not be run (it used to "
      "disappear in silence)", f_none["asymmetry_lr"].get("without_largest", "absent") is None
      and any("could not be run" in w and "look at the extreme returns before reading the LR" in w
              and "decimals" not in w for w in f_none["warnings"])
      and not any(w.startswith("the asymmetry LR rests on one observation") for w in f_none["warnings"]),
      f_none["warnings"])
f_sym = quiet(vol.garch_fit, pd.Series(garch(np.random.default_rng(12), 1500, a=0.08, b=0.90, nu=None)), "garch",
              dist="normal", show=False)
check("an LR that does not reject is not computed again ('without_largest' absent)",
      f_sym["asymmetry_lr"]["p"] >= 0.05 and "without_largest" not in f_sym["asymmetry_lr"], f_sym["asymmetry_lr"])

# ---------------------------------------------------------------- 5c. after the second review
s_dx = pd.Series(xk)
check("_lr_without_largest returns None when the standardized residuals do not match the series (shorter, or all "
      "NaN) instead of replacing the wrong observation",
      vol._lr_without_largest(s_dx, pd.Series(np.ones(len(s_dx) - 3)), "Constant", "t") is None
      and vol._lr_without_largest(s_dx, pd.Series(np.full(len(s_dx), np.nan)), "Constant", "t") is None)
import arch  # noqa: E402
x_sk = pd.Series(xk + np.where(np.arange(len(xk)) % 5 == 0, 3.0, 0.0))   # mean 0.6 above the median, roughly
seen, _orig_am = [], arch.arch_model
arch.arch_model = lambda y, *a, **k: (seen.append(np.asarray(y, float).copy()), _orig_am(y, *a, **k))[1]
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wl_sk = vol._lr_without_largest(x_sk, pd.Series(np.where(np.arange(len(xk)) == 500, -9.0, 0.1)), "Constant", "t")
finally:
    arch.arch_model = _orig_am
check("the series given to the two fits of _lr_without_largest is the original with the observation of the largest "
      "|z| (position 500) set to the sample mean, not to the median (they differ by over 0.25 here), and nothing "
      "else changed",
      len(seen) == 2 and abs(float(x_sk.mean()) - float(x_sk.median())) > 0.25
      and all(abs(v[500] - float(x_sk.mean())) < 1e-12 and np.array_equal(np.delete(v, 500), np.delete(x_sk.to_numpy(), 500))
              for v in seen) and (wl_sk is None or wl_sk["value"] == float(x_sk.iloc[500])),
      (len(seen), float(x_sk.mean()), float(x_sk.median()), [float(v[500]) for v in seen]))
_orig_wl = vol._lr_without_largest
vol._lr_without_largest = lambda *a, **k: None
w_dec = []
try:
    for seed_dec in range(31210, 31250):            # fits in decimals are erratic (and some raise): the first sample
        try:                                        # whose LR rejects, so that the check of one observation is tried
            f_dec = quiet(vol.garch_fit, pd.Series(garch(np.random.default_rng(seed_dec), 1000, a=0.03, g=0.25,
                                                         b=0.80)) / 100.0, "garch", show=False)
        except Exception:  # noqa: BLE001 — garch_fit raised here with returns in decimals until v2.12.3
            continue
        w_dec = [w for w in f_dec["warnings"] if "could not be run" in w]
        if w_dec:
            break
finally:
    vol._lr_without_largest = _orig_wl
check("returns in decimals and a check that could not be run: since v2.12.4 the fit runs on the rescaled returns, so "
      "the warning points at the extreme returns and no longer at the scale (until v2.12.3 it said 'the returns look "
      "like decimals ... multiply by 100'); the rescaling is said in its own warning",
      len(w_dec) == 1 and "look at the extreme returns before reading the LR" in w_dec[0]
      and "decimals" not in w_dec[0] and any("multiplied by 100" in w for w in f_dec["warnings"]), w_dec)

# ================================================================ 6. stylized_facts: what not rejecting leaves open
sf, txt_sf = shown(vol.stylized_facts, x_cl)
sf_ar, txt_sf_ar = shown(vol.stylized_facts, y_ar)
check("stylized_facts: when the robust Ljung-Box does not reject, 'power_note' is printed ('not evidence of no "
      "autocorrelation ... robust (HC) SE ... nothing about the power of the Ljung-Box'); when it rejects it is empty "
      "and nothing is printed",
      sf["ljung_box_robust"]["p"] >= 0.05 and "Note: " + sf["ljung_box_robust"]["power_note"] in txt_sf
      and all(t in sf["ljung_box_robust"]["power_note"] for t in ("not evidence of no autocorrelation",
                                                                 # v2.12.17: the function prints the number itself, so
                                                                 # "compute it in your script and print it" is gone
                                                                 "robust (HC) SE", "the smallest coefficient that the t test",
                                                                 "nothing about the power of the Ljung-Box"))
      and sf_ar["ljung_box_robust"]["p"] < 0.05 and sf_ar["ljung_box_robust"]["power_note"] == ""
      and "Note: the robust Ljung-Box" not in txt_sf_ar and '"power_note"' in vol.stylized_facts.__doc__)

rng = np.random.default_rng(21245)
for _ in range(400):                                # a sample whose robust p is between 0.01 and 0.05
    x_p = garch(rng, 400)
    p_p = quiet(vol.stylized_facts, x_p, show=False)["ljung_box_robust"]["p"]
    if 0.012 < p_p < 0.045:
        break
check("power_note follows alpha: with a robust p between 0.01 and 0.05 it is empty at alpha = 0.05 and given at "
      "alpha = 0.01",
      0.012 < p_p < 0.045 and quiet(vol.stylized_facts, x_p, show=False)["ljung_box_robust"]["power_note"] == ""
      and quiet(vol.stylized_facts, x_p, alpha=0.01, show=False)["ljung_box_robust"]["power_note"].startswith(
          "the robust Ljung-Box does not reject. This is not evidence"), p_p)

# ================================================================ 7. version, CHANGELOG, counts, rules, references
import json  # noqa: E402
import re  # noqa: E402

import reporting  # noqa: E402

read = lambda f: (ROOT / f).read_text(encoding="utf-8")  # noqa: E731
flat = lambda t: " ".join(t.split())  # noqa: E731
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
title = "## v2.12.3 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)]
vt = lambda v: tuple(int(x_) for x_ in v.split("."))  # noqa: E731
check("version 2.12.3 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.12.3 entry comes before "
      "v2.12.2", vt(reporting.SKILL_VERSION) >= (2, 12, 3) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.12.2 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("the entry gives its count of checks and files; README and marketplace give the same number, at least it",
      bool(n_mk and n_rd and n_ch) and "PLACEHOLDER" not in e and int(n_mk.group(1)) == int(n_rd.group(1))
      and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5343
      and len(list((ROOT / "tests").glob("test_*.py"))) >= int(n_ch.group(2)) >= 99 and "`test_v2123.py`" in e,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.groups()))
rules = read("econometrics/references/interpretation-rules.md")
j = rules.index("## Rules added in v2.12.3") if "## Rules added in v2.12.3" in rules else 0
k = rules.find("\n## ", j + 4)
r23 = rules[j:k if k > 0 else len(rules)] if j else ""
doc_gf, doc_aa = flat(vol.garch_fit.__doc__), flat(fc.auto_arima.__doc__)
val = read("VALIDATION.md")
check("the entry, the docstrings, the rules and VALIDATION.md state the same measured numbers: ts_identify 21% to 80% "
      "and 28% to 61% against 4% to 7% and 14% to 17%, and 18% to 80% against 0% to 12% on skewed or sparse data; "
      "auto_arima 23% to 70% against 3% to 8%; the asymmetry LR 19% to 64%, 1.8% to 4.4% without the warning, 1% to "
      "5% and 18%, and 25% to 48% with two or three extreme returns",
      all(t in e for t in ("21% to 80%", "28% to 61%", "4% to 7%", "14% to 17%", "18% to 80%", "0% to 12%", "23% to 70%",
                           "3% to 8%", "1.8% to 4.4%", "1% to 5%", "25% to 48%", "7% to 12%", "10% to 39%", "up to 21%",
                           "62%", "17%", "92% to 94%", "9% to 15%", "measured approximation", "by position"))
      and all(t in doc for t in ("21% to 80%", "28% to 61%", "4% to 7%", "14% to 17%", "18% to 80%", "0% to 12%"))
      and all(t in doc_aa for t in ("23% to 70%", "3% to 8%"))
      and all(t in doc_gf for t in ("19% to 64%", "1.8% to 4.4%", "1% to 5%", "32% with", "25% to 48%", "ONE",
                                    'asymmetry_lr["without_largest"]'))
      and all(t in r23 for t in ("21% to 80%", "28% to 61%", "14% to 17%", "18% to 80%", "0% to 12%", "23% to 70%",
                                 "19% to 64%", "25% to 48%"))
      and all(t in val for t in ("21% to 80% and 28% to 61%", "3% to 8% with GARCH errors", "1.8% to 4.4%",
                                 "0% to 12%", "25% to 48%", "11% when they were discounted")))
check("every rule of the v2.12.3 section is also said by a function: the notice and the reading of ts_identify, "
      "power_note, the printed line of auto_arima, the one-observation warning, the docstring of conformal_intervals",
      all(t in r23 for t in ("the classical Ljung-Box rejects", "robust Ljung-Box on residuals", "outside both bands",
                             "the asymmetry LR rests on one observation", "`power_note`", "about 15% of samples",
                             "is not evidence of no autocorrelation", "meant to fire under volatility clustering"))
      and any("the classical Ljung-Box rejects" in w["message"] for w in o_cl["warnings"])
      and "robust Ljung-Box(10) on residuals" in txt1 and "the asymmetry LR rests on one observation" in msg
      and "not evidence of no autocorrelation" in sf["ljung_box_robust"]["power_note"] and "about 15% of samples" in doc
      and "intended behaviour" in doc_ci)
check("references: time-series.md describes the robust bands of ts_identify and volatility.md the one-observation "
      "check; the entry lists what was found and not fixed (white-noise suggestion rate, auto_arima's order, "
      "state_space) and says that SKILL.md is unchanged",
      all(t in read("econometrics/references/time-series.md") for t in ("HC3 for the PACF", "28% to 61%", "18% to 80%",
                                                                        "best.residual_check"))
      and "the robust Ljung-Box on the residuals" in read("econometrics/references/forecasting-backtesting.md")
      and 'asymmetry_lr["without_largest"]' in read("econometrics/references/volatility.md")
      and all(t in e for t in ("Found and not fixed here", "about 15% of samples", "41% to 47%", "`state_space`",
                               "**`SKILL.md`** unchanged", "Levels in `VALIDATION.md` after this release")))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
