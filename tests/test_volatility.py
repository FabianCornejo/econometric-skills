"""volatility.py (module tests, rule T4): the robust test of no autocorrelation in returns used by stylized_facts,
news_impact, the verdict and the guard of sign_bias_test, and the asymmetry LR of garch_fit (all v2.12.2).

References that are not the implementation:
  - sign_bias_test: R tstests 1.0.2 (signbias_test with sigma = 1, values pasted; run on 2026-12-09 on the same
    stored series, standardized) and statsmodels' studentized Breusch-Pagan LM;
  - the robust statistic: R testcorr 0.4.0 (ac.test, values pasted; run on 2026-12-08 on the series stored in
    tests/data/v2122_testcorr_x.csv); the outer-product (LM) form, (rows) x the uncentred R² of a regression of ones on the
    products e_tk, by statsmodels; a closed form on an alternating series; simulations with the truth known
    (size under volatility clustering, power against an AR(1));
  - news_impact: the variance recursion of the arch package itself, with the parameters fixed (`fix`) and the last
    observation replaced by the fall and by the rise, forecast one step ahead; the closed form exp(-2 gamma k) of an
    EGARCH and its standard error 2 k SE(gamma); the spread of the log ratio over parameters drawn from the fit's
    covariance, with the variance equations written here; simulated GJR samples with the ratio known.

Run from the repository root:  python3 tests/test_volatility.py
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
import statsmodels.api as sm  # noqa: E402
from arch import arch_model  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402

import volatility as vol  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*a, **kw)


def raises(f, *a, text=None, **kw):
    try:
        quiet(f, *a, **kw)
    except ValueError as e:
        return text is None or text in str(e)
    except Exception:  # noqa: BLE001 — any other exception is a failure of the check
        return False
    return False


def shown(f, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f(*a, **kw)
    return buf.getvalue()


def garch_paths(reps, n, rng, w=0.05, al=0.10, be=0.85, gam=0.0, phi=0.0, df=6):
    """reps x n matrix of GARCH(1,1) / GJR paths (t(df) innovations of variance 1; AR(1) coefficient phi in the mean),
    after 300 discarded periods. Each row is one sample."""
    e = rng.standard_t(df, (reps, n + 300)) / np.sqrt(df / (df - 2))
    x = np.empty((reps, n + 300))
    s2 = np.full(reps, w / (1 - al - be - gam / 2))
    m = np.zeros(reps)
    for t in range(n + 300):
        u = np.sqrt(s2) * e[:, t]
        x[:, t] = phi * m + u
        m = x[:, t]
        s2 = w + (al + gam * (u < 0)) * u ** 2 + be * s2
    return x[:, 300:]


# ================================================================ 1. the robust test of no autocorrelation
rng = np.random.default_rng(21221)
x1 = garch_paths(1, 700, rng)[0] + 0.3
L = 6
q1, p1, t1 = vol._robust_q(x1, L)
xc = x1 - x1.mean()
t_lm = []
for k in range(1, L + 1):                              # LM form: regress ones on the products; rows x uncentred R²
    e_k = xc[k:] * xc[:-k]
    r2u = sm.OLS(np.ones(len(e_k)), e_k).fit().rsquared
    t_lm.append(np.sign(e_k.sum()) * np.sqrt(len(e_k) * r2u))
check("robust test: each lag's t is the signed root of rows x uncentred R² of a regression of ones on the products "
      "(statsmodels), to 1e-10, and Q is their sum of squares with a chi2(lags) right tail",
      np.allclose(t1, t_lm, rtol=1e-10, atol=0) and abs(q1 - float(np.sum(np.square(t_lm)))) < 1e-9 * q1
      and abs(p1 - stats.chi2.sf(float(np.sum(np.square(t_lm))), L)) < 1e-12, (t1, t_lm))
x_r = np.loadtxt(ROOT / "tests" / "data" / "v2122_testcorr_x.csv")
# R 4.6.2, testcorr 0.4.0 (GPL-3: numbers only), ac.test(x, max.lag = 6, lambda = 1e6), run on 2026-12-08: ttilde
# and the cumulative qtilde; with the package's default threshold (2.576) qtilde is the same on this series
T_R = [-0.582868039960473, 0.348830476128844, 0.642163629746467, -0.41236275082596, 0.137988708195299,
       -1.01600274725513]
Q_R = [0.339735152007363, 0.461417853083639, 0.873791980452797, 1.04383501872155, 1.06287590231096, 2.09513748474094]
P_R6 = 0.910744050925093
check("robust test against R testcorr on the stored series of 300 returns: the six t (ttilde) and the cumulative "
      "Q (qtilde with no cross-lag terms) to 1e-12 relative, and the p of Q(6)",
      len(x_r) == 300 and np.allclose(vol._robust_q(x_r, 6)[2], T_R, rtol=1e-12, atol=0)
      and all(abs(vol._robust_q(x_r, m_)[0] / Q_R[m_ - 1] - 1) < 1e-12 for m_ in range(1, 7))
      and abs(vol._robust_q(x_r, 6)[1] / P_R6 - 1) < 1e-12, vol._robust_q(x_r, 6))
alt = np.tile([1.0, -1.0], 60)                         # n = 120, mean 0: products are -1 at lag 1, +1 at lag 2
qa, pa, ta = vol._robust_q(alt, 2)
check("robust test, closed form on an alternating series of n = 120: t1 = -sqrt(119), t2 = +sqrt(118), Q = 237",
      abs(ta[0] + np.sqrt(119)) < 1e-12 and abs(ta[1] - np.sqrt(118)) < 1e-12 and abs(qa - 237.0) < 1e-9, (ta, qa))
check("robust test: unchanged by a shift and by a change of units of the series (1e-10)",
      np.allclose(vol._robust_q(1e4 + 250.0 * x1, L)[2], t1, rtol=1e-8, atol=0)
      and np.allclose(vol._robust_q(1e-6 * x1, L)[2], t1, rtol=1e-10, atol=0))
check("robust test: a constant series gives NaN, not a number (1.0, and 0.3, which is not exact in floating point "
      "and gave Q = 594 before the review); lags outside 1..n-2, a fraction or a bool are refused",
      np.isnan(vol._robust_q(np.ones(200), 3)[0]) and np.isnan(vol._robust_q(np.ones(200), 3)[1])
      and np.isnan(vol._robust_q(np.full(200, 0.3), 3)[0]) and np.isnan(vol._robust_q(np.full(200, 0.3), 3)[1])
      and raises(vol._robust_q, x1, 0, text="lags must be an integer")
      and raises(vol._robust_q, x1, len(x1) - 1) and raises(vol._robust_q, x1, 2.5)
      and raises(vol._robust_q, x1, True) and np.isfinite(vol._robust_q(x1, len(x1) - 2)[0]))

# size and power with the truth known. Bands fixed before running: 600 samples, so a size of 5% has a simulation SE
# of 0.9 points and a size of 10% falls above 8% in about 95% of runs.
REPS, N_MC, L_MC = 600, 500, 10
P_null = garch_paths(REPS, N_MC, np.random.default_rng(21222))
P_iid = np.random.default_rng(21223).standard_normal((REPS, N_MC))
P_ar = garch_paths(REPS, N_MC, np.random.default_rng(21224), phi=0.15)
rej = lambda P, f: float(np.mean([f(row) < 0.05 for row in P]))                                  # noqa: E731
rob = lambda v: vol._robust_q(v, L_MC)[1]                                                        # noqa: E731
cla = lambda v: float(acorr_ljungbox(v, lags=[L_MC], return_df=True)["lb_pvalue"].iloc[0])       # noqa: E731
s_rob, s_cla = rej(P_null, rob), rej(P_null, cla)
check("robust test, size at 5% in 600 GARCH(1,1)-t(6) samples of 500 with no autocorrelation: within [0.025, 0.08], "
      "where the classical Ljung-Box rejects in more than 15%",
      0.025 <= s_rob <= 0.08 and s_cla > 0.15, (s_rob, s_cla))
i_rob, i_cla = rej(P_iid, rob), rej(P_iid, cla)
check("robust test, size at 5% in 600 iid normal samples of 500: within [0.025, 0.08], and so is the classical one",
      0.025 <= i_rob <= 0.08 and 0.025 <= i_cla <= 0.08, (i_rob, i_cla))
pw = rej(P_ar, rob)
check("robust test, power against an AR(1) of 0.15 with GARCH errors (600 samples of 500): above 0.30",
      pw > 0.30, pw)

# ---------------------------------------------------------------- stylized_facts reads the returns from the robust row
row = lambda f, name: f["facts"].set_index("fact").loc[name]                                     # noqa: E731
pick = None
for row_ in P_null:                                    # a sample with clustering where only the classical test rejects
    if cla(row_) < 0.01 and rob(row_) > 0.30:
        pick = row_
        break
f_g = quiet(vol.stylized_facts, pick, lags=L_MC) if pick is not None else None
check("stylized_facts: the table has the classical row and the robust row, and the robust row carries the statistic "
      "and p of 'ljung_box_robust' (lags, the per-lag t and the method there too)",
      f_g is not None and abs(row(f_g, "robust Ljung-Box on r (10 lags)")["value"] - vol._robust_q(pick, 10)[0]) < 1e-12
      and abs(row(f_g, "robust Ljung-Box on r (10 lags)")["p"] - f_g["ljung_box_robust"]["p"]) < 1e-15
      and abs(row(f_g, "Ljung-Box on r (10 lags)")["p"] - cla(pick)) < 1e-12
      and f_g["ljung_box_robust"]["lags"] == 10 and len(f_g["ljung_box_robust"]["t"]) == 10
      and "Dalla, Giraitis and Phillips" in f_g["ljung_box_robust"]["method"])
# v2.12.17 (review r3): when the robust test does not reject but the t test of lag 1 does (about alpha of the samples
# without autocorrelation), the row says that instead of the bare "no autocorrelation in returns detected"
NO_AUTO = ("no autocorrelation in returns detected",
           "the robust Ljung-Box detects no autocorrelation in returns, but the t test of lag 1 rejects (see the note)")
check("stylized_facts, volatility clustering without autocorrelation where the classical Ljung-Box rejects at 1% and "
      "the robust one does not (p > 0.30): the reading of the returns is the robust row's ('no autocorrelation in "
      "returns detected'), the classical row says it rejects and sends to the robust row, it never says "
      "'autocorrelation in returns', and the leverage reading has no note about autocorrelated returns",
      f_g is not None and row(f_g, "robust Ljung-Box on r (10 lags)")["reading"] in NO_AUTO
      and row(f_g, "Ljung-Box on r (10 lags)")["reading"] == ("rejects; valid only with a constant variance "
                                                               "(under volatility clustering read the robust row)")
      and not f_g["facts"]["reading"].str.contains("autocorrelation in returns (model", regex=False).any()
      and "Ljung-Box on r rejects" not in f_g["leverage_reading"], None if f_g is None else f_g["facts"])
pick_ar = next((r_ for r_ in P_ar if rob(r_) < 0.001), None)
f_a = quiet(vol.stylized_facts, pick_ar, lags=L_MC) if pick_ar is not None else None
check("stylized_facts, an AR(1) in the returns that the robust test rejects: the robust row reads 'autocorrelation in "
      "returns (model the mean: AR terms)' and the leverage reading says that its level does not hold",
      f_a is not None
      and row(f_a, "robust Ljung-Box on r (10 lags)")["reading"] == "autocorrelation in returns (model the mean: AR terms)"
      and "the robust Ljung-Box on r rejects" in f_a["leverage_reading"]
      and "model the mean and run it on the residuals" in f_a["leverage_reading"])
pick_no = next((r_ for r_ in P_iid if cla(r_) > 0.30 and rob(r_) > 0.30), None)
f_n = quiet(vol.stylized_facts, pick_no, lags=L_MC)
check("stylized_facts, neither test rejects: the classical row says 'does not reject' (not 'rejects') and the robust "
      "row does not say 'autocorrelation in returns (model'",
      row(f_n, "Ljung-Box on r (10 lags)")["reading"].startswith("does not reject; valid only")
      and row(f_n, "robust Ljung-Box on r (10 lags)")["reading"] in NO_AUTO)
out_g = shown(vol.stylized_facts, pick, lags=L_MC)
check("stylized_facts prints both rows, the robust one after the classical one",
      "robust Ljung-Box on r (10 lags)" in out_g and "read the robust row" in out_g
      and out_g.index("read the robust row") < out_g.index("no autocorrelation in returns"), out_g[:600])
check("stylized_facts: the level of the robust reading is alpha (a p between 0.01 and 0.05 reads 'autocorrelation' at "
      "5% and 'no autocorrelation ... detected' at 1%)",
      (lambda v: v is not None
       and "model the mean" in row(quiet(vol.stylized_facts, v, lags=L_MC), "robust Ljung-Box on r (10 lags)")["reading"]
       and row(quiet(vol.stylized_facts, v, lags=L_MC, alpha=0.01),
               "robust Ljung-Box on r (10 lags)")["reading"] in NO_AUTO)(
          next((r_ for r_ in P_ar if 0.012 < rob(r_) < 0.045), None)))

x_big = np.random.default_rng(21240).standard_normal(50000)
bp = float(acorr_ljungbox(x_big, lags=[10], boxpierce=True, return_df=True)["bp_stat"].iloc[0])
check("robust test on 50000 iid normal values: Q within 5% of the Box-Pierce statistic of statsmodels (with a "
      "constant variance the two standard errors agree)", abs(vol._robust_q(x_big, 10)[0] / bp - 1) < 0.05,
      (vol._robust_q(x_big, 10)[0], bp))
mid_c = next((r_ for r_ in P_ar if 0.012 < cla(r_) < 0.045), None)
check("stylized_facts, the classical row's level is alpha: a p between 0.012 and 0.045 reads 'rejects' at 5% and "
      "'does not reject' at 1%",
      mid_c is not None and row(quiet(vol.stylized_facts, mid_c, lags=L_MC), "Ljung-Box on r (10 lags)")["reading"].startswith("rejects;")
      and row(quiet(vol.stylized_facts, mid_c, lags=L_MC, alpha=0.01), "Ljung-Box on r (10 lags)")["reading"].startswith("does not reject;"))
x_nc = np.tile([1.0, 0.0, -1.0, 0.0], 30)              # the products at lag 2 are all equal... at lag 1 all zero
f_nc = quiet(vol.stylized_facts, x_nc, lags=2)
check("stylized_facts, a series whose lag-1 products are all zero (1, 0, -1, 0, ...): the robust row reads 'not "
      "computed', with NaN statistic and p, no caution, and the leverage reading has no note about autocorrelation",
      row(f_nc, "robust Ljung-Box on r (2 lags)")["reading"] == "not computed (no variation in the products of returns)"
      and np.isnan(f_nc["ljung_box_robust"]["p"]) and np.isnan(row(f_nc, "robust Ljung-Box on r (2 lags)")["value"])
      and "Ljung-Box on r rejects" not in f_nc["leverage_reading"], f_nc["facts"])
# very skewed series (review r1, S2-1): bands fixed before running, from the measurement in the development
# repository (95% of zeros with a non-zero part N(1,1), n = 500: robust 86% at 10 lags, classical 11%)
rng_s = np.random.default_rng(21241)
P_sp = np.where(rng_s.random((300, 500)) < 0.95, 0.0, rng_s.normal(1.0, 1.0, (300, 500)))
P_sp = P_sp[np.ptp(P_sp, axis=1) > 0]
f_sp = [quiet(vol.stylized_facts, v, lags=L_MC) for v in P_sp]
sh_r = float(np.mean([f_["ljung_box_robust"]["p"] < 0.05 for f_ in f_sp]))
sh_c = float(np.mean([row(f_, "Ljung-Box on r (10 lags)")["p"] < 0.05 for f_ in f_sp]))
sh_k = float(np.mean([f_["ljung_box_robust"]["caution"] for f_ in f_sp]))
check("stylized_facts, independent series with 95% of zeros and a shifted non-zero part (300 samples of 500; no "
      "autocorrelation, constant variance): the robust test rejects in more than 60% and the classical one in "
      "fewer than 20%, and the caution is on in more than 95% of them",
      sh_r > 0.60 and sh_c < 0.20 and sh_k > 0.95, (sh_r, sh_c, sh_k))
one_sp = next(f_ for f_ in f_sp if f_["ljung_box_robust"]["p"] < 0.05 and f_["ljung_box_robust"]["caution"])
rd_sp = row(one_sp, "robust Ljung-Box on r (10 lags)")["reading"]
check("stylized_facts, the caution (review r2): when the robust test rejects, its reading names the two reasons "
      "(very skewed for this n, with skewness² / √n by scipy's skewness computed here, and the share of exact "
      "zeros), says that the test can reject too often and that the rejection needs confirmation, and does not "
      "send to the classical row; 'skew_ratio' and 'zero_share' are those numbers",
      "caution: a very skewed series for this n" in rd_sp and "can reject too often" in rd_sp
      and "this rejection needs confirmation" in rd_sp and "classical row" not in rd_sp
      and f"= {one_sp['ljung_box_robust']['skew_ratio']:.2f} > 0.15" in rd_sp
      and f"and {100 * one_sp['ljung_box_robust']['zero_share']:.0f}% of the values are exactly zero" in rd_sp
      and rd_sp.startswith("autocorrelation in returns (model the mean: AR terms); caution: ")
      and all(abs(f_["ljung_box_robust"]["skew_ratio"] / (stats.skew(v) ** 2 / np.sqrt(len(v))) - 1) < 1e-10
              and f_["ljung_box_robust"]["zero_share"] == float(np.mean(v == 0))
              for f_, v in zip(f_sp[:20], P_sp[:20])), rd_sp)
keep_sp = [f_ for f_ in f_sp if f_["ljung_box_robust"]["caution"] and f_["ljung_box_robust"]["p"] >= 0.05]
check("stylized_facts, the caution qualifies a rejection only (review r2, S1-1): in the samples with 'caution' True "
      "where the robust test does not reject (at least 10 of the 300), the reading is 'no autocorrelation in "
      "returns detected' and nothing else; no reading of the robust row sends to the classical row",
      len(keep_sp) >= 10
      and all(row(f_, "robust Ljung-Box on r (10 lags)")["reading"] in NO_AUTO
              for f_ in keep_sp)
      and not any("classical row" in row(f_, "robust Ljung-Box on r (10 lags)")["reading"] for f_ in f_sp), len(keep_sp))
# one extreme fall in a GARCH (review r2, S1-1): bands fixed before running, from mede_regra_cautela in the
# development repository (GARCH-t(5), one fall of 20 SDs, n = 1500, 10 lags: caution 99%, robust 4.7%, classical 26%)
rng_c = np.random.default_rng(21245)
P_cr = garch_paths(200, 1500, rng_c, df=5)
for v in P_cr:
    v[rng_c.integers(1500)] = -20 * v.std()
f_cr = [quiet(vol.stylized_facts, v, lags=L_MC) for v in P_cr]
cr_k = float(np.mean([f_["ljung_box_robust"]["caution"] for f_ in f_cr]))
cr_r = float(np.mean([f_["ljung_box_robust"]["p"] < 0.05 for f_ in f_cr]))
cr_c = float(np.mean([row(f_, "Ljung-Box on r (10 lags)")["p"] < 0.05 for f_ in f_cr]))
check("stylized_facts, GARCH-t(5) returns with one fall of 20 SDs (200 samples of 1500, no autocorrelation): the "
      "caution is True in more than 90%, the robust test rejects in fewer than 10% and the classical one in more "
      "than 12%; where the robust test does not reject the reading is 'no autocorrelation in returns detected', "
      "and the classical row still says to read the robust row under clustering",
      cr_k > 0.90 and cr_r < 0.10 and cr_c > 0.12
      and all(row(f_, "robust Ljung-Box on r (10 lags)")["reading"] in NO_AUTO
              for f_ in f_cr if f_["ljung_box_robust"]["p"] >= 0.05)
      and all("read the robust row" in row(f_, "Ljung-Box on r (10 lags)")["reading"] for f_ in f_cr), (cr_k, cr_r, cr_c))
# sparse series whose third moment is zero (review r2, S2-1): 2% of non-zero values, +1 with probability 0.9 and
# -2.08 otherwise; bands from the same measurement (n = 2000, 10 lags: robust 87%, classical 10%, caution 100%)
rng_b = np.random.default_rng(21246)
P_bl = np.where(rng_b.random((200, 2000)) < 0.98, 0.0, np.where(rng_b.random((200, 2000)) < 0.9, 1.0, -2.08))
f_bl = [quiet(vol.stylized_facts, v, lags=L_MC) for v in P_bl]
bl_r = float(np.mean([f_["ljung_box_robust"]["p"] < 0.05 for f_ in f_bl]))
bl_s = float(np.mean([f_["ljung_box_robust"]["skew_ratio"] <= 0.15 for f_ in f_bl]))
only_zero = next((f_ for f_ in f_bl if f_["ljung_box_robust"]["skew_ratio"] <= 0.15 and f_["ljung_box_robust"]["p"] < 0.05), None)
check("stylized_facts, independent sparse series with a zero third moment (98% of zeros; 200 samples of 2000): the "
      "robust test rejects in more than 60%; skewness² / √n is at or below 0.15 in more than 20% of the samples, "
      "and 'caution' is True in every one by the share of zeros; a rejection with the zero trigger alone names "
      "the share of zeros and not the skewness",
      bl_r > 0.60 and bl_s > 0.20 and all(f_["ljung_box_robust"]["caution"] for f_ in f_bl) and only_zero is not None
      and "caution: 98% of the values are exactly zero: on such series" in row(only_zero, "robust Ljung-Box on r (10 lags)")["reading"]
      and "skewed" not in row(only_zero, "robust Ljung-Box on r (10 lags)")["reading"], (bl_r, bl_s))
z_th = np.random.default_rng(21247).standard_normal(50)
x_75 = np.concatenate([z_th, -z_th, np.zeros(300)])[np.random.default_rng(21248).permutation(400)]      # 75% of zeros
x_76 = np.concatenate([z_th[:48], -z_th[:48], np.zeros(304)])[np.random.default_rng(21248).permutation(400)]  # 76%
lb_75, lb_76 = (quiet(vol.stylized_facts, v, lags=5)["ljung_box_robust"] for v in (x_75, x_76))
check("stylized_facts, the zero trigger's threshold is 0.75: a symmetric series (skewness 0) with exactly 75% of "
      "zeros has no caution and one with 76% has it; 'caution' is 'skew_ratio > 0.15 or zero_share > 0.75'",
      lb_75["zero_share"] == 0.75 and lb_75["caution"] is False and lb_76["zero_share"] == 0.76
      and lb_76["caution"] is True and max(lb_75["skew_ratio"], lb_76["skew_ratio"]) < 1e-12, (lb_75, lb_76))
z_sc = np.random.default_rng(21249).standard_normal(400)
check("robust test, the cut for a constant series is far below any real variation: 1 + 1e-6·z gives the Q of z "
      "(to 1e-6) and a constant series gives NaN",
      abs(vol._robust_q(1 + 1e-6 * z_sc, 5)[0] / vol._robust_q(z_sc, 5)[0] - 1) < 1e-6
      and np.isnan(vol._robust_q(np.full(50, 3.0), 5)[0]))
P_gm = -(np.random.default_rng(21242).gamma(1.0, 1.0, (400, 500)) - 1.0)    # skewness -2: ratios on both sides of 0.15
f_gm = [quiet(vol.stylized_facts, v, lags=L_MC)["ljung_box_robust"] for v in P_gm]
check("stylized_facts, the caution's threshold is 0.15: among 400 samples with skewness near -2 there are ratios "
      "between 0.10 and 0.15 (no caution) and between 0.15 and 0.20 (caution), and the caution is exactly "
      "'skew_ratio > 0.15'; a reading without caution has no 'caution' in it",
      any(0.10 < f_["skew_ratio"] <= 0.15 for f_ in f_gm) and any(0.15 < f_["skew_ratio"] < 0.20 for f_ in f_gm)
      and all(f_["caution"] == (f_["skew_ratio"] > 0.15) and f_["zero_share"] == 0 for f_ in f_gm)
      and "caution" not in row(f_g, "robust Ljung-Box on r (10 lags)")["reading"]
      and f_g["ljung_box_robust"]["caution"] is False)
sh_g = float(np.mean([quiet(vol.stylized_facts, v, lags=L_MC)["ljung_box_robust"]["caution"] for v in P_null[:300]]))
check("stylized_facts, the caution on 300 symmetric GARCH-t(6) samples of 500: in at most 5% (measured 1%)",
      sh_g <= 0.05, sh_g)

# ================================================================ 2. news_impact
SPEC = {"garch": dict(vol="GARCH", p=1, o=0, q=1), "gjr": dict(vol="GARCH", p=1, o=1, q=1),
        "egarch": dict(vol="EGARCH", p=1, o=1, q=1)}
x2 = garch_paths(1, 3000, np.random.default_rng(21225), al=0.03, gam=0.12)[0]
fits = {v: quiet(vol.garch_fit, x2, v, show=False) for v in SPEC}
KS = (0.5, 1.0, 2.0, 3.0)
worst = 0.0
for v, f in fits.items():
    r = quiet(vol.news_impact, f, shocks=KS, at="last")
    par = f["params"]["coef"]
    for k in KS:
        for col, sgn in (("var_fall", -1), ("var_rise", +1)):
            y = x2.copy()
            y[-1] = par["mu"] + sgn * k * np.sqrt(r["start_variance"])
            fx = arch_model(y, mean="Constant", dist="t", **SPEC[v]).fix(par.to_numpy())
            ref = float(fx.forecast(horizon=1).variance.iloc[-1, 0])
            worst = max(worst, abs(r["table"].loc[k, col] / ref - 1))
check("news_impact, at='last': the variance after a fall and after a rise of 0.5, 1, 2 and 3 SDs is arch's own "
      "one-step forecast with the parameters fixed and the last return replaced by the shock, for GARCH, GJR and "
      "EGARCH (relative 1e-9); the start is the last fitted variance",
      worst < 1e-9 and all(abs(quiet(vol.news_impact, f, at="last")["start_variance"]
                               - float(f["conditional_variance"].iloc[-1])) < 1e-12 for f in fits.values()), worst)
fj, fe, fg = fits["gjr"], fits["egarch"], fits["garch"]
rj = quiet(vol.news_impact, fj, shocks=KS)
pj = fj["params"]["coef"]
a_unc = pj["omega"] / (1 - pj["alpha[1]"] - pj["beta[1]"] - pj["gamma[1]"] / 2)
check("news_impact, at='unconditional', GJR with symmetric errors: the start is omega / (1 - alpha - beta - gamma/2) "
      "(garch_fit's unconditional variance), and the ratio is the variance equation written here at that start",
      abs(rj["start_variance"] / a_unc - 1) < 1e-12 and abs(rj["start_variance"] / fj["unconditional_variance"] - 1) < 1e-12
      and all(abs(rj["table"].loc[k, "estimate"]
                  / ((pj["omega"] + (pj["alpha[1]"] + pj["gamma[1]"]) * k * k * a_unc + pj["beta[1]"] * a_unc)
                     / (pj["omega"] + pj["alpha[1]"] * k * k * a_unc + pj["beta[1]"] * a_unc)) - 1) < 1e-12 for k in KS))
def attempt(f, *a, **kw):
    try:
        return quiet(f, *a, **kw)
    except Exception:  # noqa: BLE001 — the check that uses the result then fails
        return None


re_ = attempt(vol.news_impact, fe, shocks=KS)
ge, se_ge = fe["params"].loc["gamma[1]", "coef"], fe["params"].loc["gamma[1]", "se"]
check("news_impact, EGARCH: the ratio is exp(-2 gamma k) and the SE of its log is 2 k SE(gamma) (closed forms, 1e-6), "
      "from the unconditional start and from the last variance alike; z and p are the same at every k",
      re_ is not None and all(abs(re_["table"].loc[k, "estimate"] / np.exp(-2 * ge * k) - 1) < 1e-10
          and abs(re_["table"].loc[k, "se_log"] / (2 * k * se_ge) - 1) < 1e-6 for k in KS)
      and np.allclose(quiet(vol.news_impact, fe, shocks=KS, at="last")["table"]["estimate"], re_["table"]["estimate"],
                      rtol=1e-10)
      and np.ptp(re_["table"]["z"].to_numpy()) < 1e-6 * abs(re_["table"]["z"].iloc[0])
      and "from the variance at the mean log-variance" in re_["method"],
      None if re_ is None else re_["table"])
from scipy import special  # noqa: E402

pe = fe["params"]["coef"]
nu_e = float(pe["nu"])
eabs_t = 2 * np.sqrt(nu_e - 2) * special.gamma((nu_e + 1) / 2) / ((nu_e - 1) * np.sqrt(np.pi) * special.gamma(nu_e / 2))
start_cf = float(np.exp((pe["omega"] + pe["alpha[1]"] * (eabs_t - np.sqrt(2 / np.pi))) / (1 - pe["beta[1]"])))
from arch.univariate import GeneralizedError, SkewStudent, StudentsT  # noqa: E402

am_e = arch_model(None, mean="Constant", dist="t", **SPEC["egarch"])
am_e.distribution = StudentsT(seed=np.random.RandomState(21244))                    # a fixed sample (review r2, S3-2)
sim_e = am_e.simulate(pe.to_numpy(), 300000, burn=2000, initial_value_vol=float(np.log(start_cf)))  # arch's recursion
mean_log = float(np.mean(np.log(sim_e["volatility"].to_numpy() ** 2)))
old_start = float(np.exp(pe["omega"] / (1 - pe["beta[1]"])))
check("news_impact, EGARCH with t errors, at='unconditional' (review r1, S2-2): the start is exp of the mean "
      "log-variance, (omega + alpha (E|z| - sqrt(2/pi))) / (1 - beta) with E|z| of the standardized t by its closed "
      "form (1e-8), and that is the mean log-variance of 300000 periods simulated by arch (within 3%); "
      "exp(omega / (1 - beta)), used before the review, is more than 5% away",
      re_ is not None and abs(re_["start_variance"] / start_cf - 1) < 1e-8
      and abs(re_["start_variance"] / np.exp(mean_log) - 1) < 0.03 and abs(old_start / np.exp(mean_log) - 1) > 0.05,
      (None if re_ is None else re_["start_variance"], start_cf, float(np.exp(mean_log)), old_start))
abs_ok = []
for d_, th_, cf_ in (("normal", {}, np.sqrt(2 / np.pi)), ("t", {"nu": 4.5}, None), ("ged", {"nu": 1.3}, None)):
    if d_ == "t":
        cf_ = 2 * np.sqrt(2.5) * special.gamma(2.75) / (3.5 * np.sqrt(np.pi) * special.gamma(2.25))
    if d_ == "ged":
        cf_ = special.gamma(2 / 1.3) / np.sqrt(special.gamma(1 / 1.3) * special.gamma(3 / 1.3))
    abs_ok.append(abs(vol._abs_moment(d_, fe["params"]["coef"].iloc[:0].reindex(list(th_)).fillna(0) + list(th_.values())
                                      if th_ else fe["params"]["coef"].iloc[:0]) / cf_ - 1))
z_sk = np.random.default_rng(21243)
sk_draws = SkewStudent(seed=np.random.RandomState(7)).simulate([6.0, -0.3])(400000)
import pandas as _pd  # noqa: E402
abs_sk = vol._abs_moment("skewt", _pd.Series({"eta": 6.0, "lambda": -0.3}))
check("E|z| used for the EGARCH start: the closed forms of the normal, the standardized t and the GED (1e-8), and "
      "the mean of |z| over 400000 draws of arch's skewed t (within 1%)",
      max(abs_ok) < 1e-8 and abs(abs_sk / float(np.mean(np.abs(sk_draws))) - 1) < 0.01, (abs_ok, abs_sk))


def hansen_abs(eta, lam):
    """E|z| of Hansen's (1994) skewed t, lam <= 0, in closed form: with y = b z + a, E y = a, so
    E|y - a| = 2 (a F(a) - integral of y f(y) up to a); for a <= 0 the left branch is a t of unit variance scaled
    by (1 - lam), whose partial first moment up to u is -c (eta-2)/(eta-1) (1 + u²/(eta-2))^(-(eta-1)/2)."""
    c = special.gamma((eta + 1) / 2) / (np.sqrt(np.pi * (eta - 2)) * special.gamma(eta / 2))
    a = 4 * lam * c * (eta - 2) / (eta - 1)
    b = np.sqrt(1 + 3 * lam ** 2 - a ** 2)
    u = a / (1 - lam)
    cdf = (1 - lam) * stats.t.cdf(u * np.sqrt(eta / (eta - 2)), eta)
    part = -(1 - lam) ** 2 * c * (eta - 2) / (eta - 1) * (1 + u * u / (eta - 2)) ** (-(eta - 1) / 2)
    return 2 * (a * cdf - part) / b


t4_abs = 2 * np.sqrt(2.0) * special.gamma(2.5) / (3 * np.sqrt(np.pi) * special.gamma(2.0))
sk_strong = vol._abs_moment("skewt", _pd.Series({"eta": 4.0, "lambda": -0.9}))
sk_draws2 = SkewStudent(seed=np.random.RandomState(8)).simulate([4.0, -0.9])(400000)
check("E|z| of the skewed t with a strong asymmetry (eta = 4, lambda = -0.9; review r2, S2-4): Hansen's closed form "
      "written here (1e-6), which the mean of |z| over 400000 draws of arch confirms (within 1%); it is more than "
      "2% below E|z| of the t(4), and lambda = +0.9 gives the same value",
      abs(sk_strong / hansen_abs(4.0, -0.9) - 1) < 1e-6 and abs(hansen_abs(4.0, -0.9) / float(np.mean(np.abs(sk_draws2))) - 1) < 0.01
      and sk_strong < 0.98 * t4_abs
      and abs(vol._abs_moment("skewt", _pd.Series({"eta": 4.0, "lambda": 0.9})) / sk_strong - 1) < 1e-8,
      (sk_strong, hansen_abs(4.0, -0.9), t4_abs))
p_nu = _pd.Series({"nu": 4.5})
t45, g13 = (2 * np.sqrt(2.5) * special.gamma(2.75) / (3.5 * np.sqrt(np.pi) * special.gamma(2.25)),
                       special.gamma(2 / 1.3) / np.sqrt(special.gamma(1 / 1.3) * special.gamma(3 / 1.3)))


def raises_value(f, *a):
    try:
        f(*a)
    except ValueError as e_:
        return str(e_)
    except Exception:  # noqa: BLE001
        return ""
    return ""


def abs_m(nm, q):
    try:
        return vol._abs_moment(nm, q)
    except Exception:  # noqa: BLE001 — the check then fails
        return np.nan


check("E|z|, the names of the distributions (review r2, S2-3 and S2-4): 'studentst' and 'StudentsT' are the t, "
      "'generalized error' and 'GED' the GED, 'gaussian' and 'Normal' the normal, 'skewstudent' and 'SkewT' the "
      "skewed t (closed forms, 1e-8; skewed t 1e-6); an unknown name is a ValueError that names it",
      all(abs(abs_m(nm, p_nu) / t45 - 1) < 1e-8 for nm in ("studentst", "StudentsT", "T"))
      and all(abs(abs_m(nm, _pd.Series({"nu": 1.3})) / g13 - 1) < 1e-8 for nm in ("generalized error", "GED"))
      and all(abs(abs_m(nm, _pd.Series(dtype=float)) / np.sqrt(2 / np.pi) - 1) < 1e-8 for nm in ("gaussian", "Normal"))
      and all(abs(abs_m(nm, _pd.Series({"eta": 4.0, "lambda": -0.9})) / hansen_abs(4.0, -0.9) - 1) < 1e-6
              for nm in ("skewstudent", "SkewT"))
      and "'cauchy'" in raises_value(vol._abs_moment, "Cauchy", p_nu))
e2e = []
for d_in, d_low in (("GED", "ged"), ("SkewT", "skewt"), ("StudentsT", "t")):
    f_d = quiet(vol.garch_fit, P_null[3], "egarch", dist=d_in, show=False)
    r_d = attempt(vol.news_impact, f_d)
    pd_ = f_d["params"]["coef"]
    ez = {"ged": lambda q: special.gamma(2 / q["nu"]) / np.sqrt(special.gamma(1 / q["nu"]) * special.gamma(3 / q["nu"])),
          "skewt": lambda q: hansen_abs(q["eta"], -abs(q["lambda"])),
          "t": lambda q: 2 * np.sqrt(q["nu"] - 2) * special.gamma((q["nu"] + 1) / 2)
                         / ((q["nu"] - 1) * np.sqrt(np.pi) * special.gamma(q["nu"] / 2))}[d_low](pd_)
    st_cf = float(np.exp((pd_["omega"] + pd_["alpha[1]"] * (ez - np.sqrt(2 / np.pi))) / (1 - pd_["beta[1]"])))
    st_norm = float(np.exp(pd_["omega"] / (1 - pd_["beta[1]"])))
    e2e.append((d_low, f_d["dist"], None if r_d is None else r_d["start_variance"] / st_cf - 1, st_norm / st_cf - 1,
                None if r_d is None else bool(r_d["table"]["se_log"].notna().all())))
check("news_impact of an EGARCH fitted with dist 'GED', 'SkewT' and 'StudentsT' (capital letters; review r2, S2-3 "
      "and S2-4): garch_fit stores the skill's name of the distribution ('ged', 'skewt', and since v2.12.14 't' for "
      "'StudentsT', which v2.12.13 stored as 'studentst'), the unconditional start is exp((omega + alpha (E|z| - "
      "sqrt(2/pi))) / (1 - beta)) with E|z| by the closed form of each distribution at the fitted shape (1e-6), "
      "more than 1% away from the start with the normal's E|z|, and every row has its SE",
      all(nm == nm_in and d1 is not None and abs(d1) < 1e-6 and abs(d2) > 0.01 and se_ok
          for nm_in, nm, d1, d2, se_ok in e2e), e2e)
draws = np.random.default_rng(21226).multivariate_normal(pj.to_numpy(), fj["param_cov"].to_numpy(), 40000)
ix = {nm: i for i, nm in enumerate(pj.index)}
om, al_, ga, be_ = (draws[:, ix[nm]] for nm in ("omega", "alpha[1]", "gamma[1]", "beta[1]"))
sd_ok = []
for k in KS:
    au = om / (1 - al_ - be_ - ga / 2)
    lr_u = np.log((om + (al_ + ga) * k * k * au + be_ * au) / (om + al_ * k * k * au + be_ * au))
    a_l = float(fj["conditional_variance"].iloc[-1])
    lr_l = np.log((om + (al_ + ga) * k * k * a_l + be_ * a_l) / (om + al_ * k * k * a_l + be_ * a_l))
    sd_ok.append(abs(np.std(lr_u[np.isfinite(lr_u)]) / rj["table"].loc[k, "se_log"] - 1))
    sd_ok.append(abs(np.std(lr_l) / quiet(vol.news_impact, fj, shocks=KS, at="last")["table"].loc[k, "se_log"] - 1))
check("news_impact, GJR: the delta-method SE of the log ratio is the spread of the log ratio over 40000 parameter "
      "vectors drawn from the fit's covariance, variance equations written here (within 5%, both starts, four sizes)",
      max(sd_ok) < 0.05, sd_ok)
Sg = fj["param_cov"].loc[["omega", "alpha[1]", "gamma[1]", "beta[1]"], ["omega", "alpha[1]", "gamma[1]", "beta[1]"]].to_numpy()
a_f = 1.7
r_f = quiet(vol.news_impact, fj, shocks=KS, at=a_f)
se_an = []
for k in KS:                                           # d log ratio / d (omega, alpha, gamma, beta) written out
    n1 = pj["omega"] + (pj["alpha[1]"] + pj["gamma[1]"]) * k * k * a_f + pj["beta[1]"] * a_f
    n2 = pj["omega"] + pj["alpha[1]"] * k * k * a_f + pj["beta[1]"] * a_f
    g_ = np.array([1 / n1 - 1 / n2, k * k * a_f * (1 / n1 - 1 / n2), k * k * a_f / n1, a_f * (1 / n1 - 1 / n2)])
    se_an.append(float(np.sqrt(g_ @ Sg @ g_)))
check("news_impact, GJR from a given variance: the SE of the log ratio is sqrt(g' S g) with the analytic gradient "
      "written here and the full covariance of (omega, alpha, gamma, beta), to 1e-6 (the covariances count: with "
      "the variances alone it differs by more than 1e-3)",
      np.allclose(r_f["table"]["se_log"], se_an, rtol=1e-6, atol=0)
      and max(abs(np.sqrt(g_ @ np.diag(np.diag(Sg)) @ g_) / se_an[-1] - 1), 0) > 1e-3, (r_f["table"]["se_log"].to_numpy(), se_an))
P_ = pj["alpha[1]"] + pj["beta[1]"] + pj["gamma[1]"] / 2
se_un = []
for k in KS:                                           # the start a = omega / (1 - P) moves with the parameters
    c1, c2 = (pj["alpha[1]"] + pj["gamma[1]"]) * k * k + pj["beta[1]"], pj["alpha[1]"] * k * k + pj["beta[1]"]
    n1, n2 = pj["omega"] + c1 * a_unc, pj["omega"] + c2 * a_unc
    da = np.array([a_unc / pj["omega"], a_unc / (1 - P_), a_unc / (2 * (1 - P_)), a_unc / (1 - P_)])
    d1 = np.array([1.0, k * k * a_unc, k * k * a_unc, a_unc]) + c1 * da
    d2 = np.array([1.0, k * k * a_unc, 0.0, a_unc]) + c2 * da
    g_u = d1 / n1 - d2 / n2
    g_fix = np.array([1.0, k * k * a_unc, k * k * a_unc, a_unc]) / n1 - np.array([1.0, k * k * a_unc, 0.0, a_unc]) / n2
    se_un.append((float(np.sqrt(g_u @ Sg @ g_u)), float(np.sqrt(g_fix @ Sg @ g_fix))))
check("news_impact, GJR from the unconditional variance (review r1, S2-3): the SE of the log ratio is sqrt(g' S g) "
      "with the analytic gradient that includes the derivative of the start omega / (1 - alpha - beta - gamma/2), "
      "to 1e-6; treating the start as a fixed number gives an SE that differs by more than 1e-3",
      np.allclose(rj["table"]["se_log"], [u for u, _ in se_un], rtol=1e-6, atol=0)
      and all(abs(fx / u - 1) > 1e-3 for u, fx in se_un), (rj["table"]["se_log"].to_numpy(), se_un))
zq = stats.norm.ppf(0.975)
tj = rj["table"]
check("news_impact: the interval is exp(log ratio ± z SE), z = log ratio / SE, p two-sided normal; alpha moves the "
      "interval and not the estimate; 'used' records the level",
      np.allclose(tj["ci_low"], np.exp(np.log(tj["estimate"]) - zq * tj["se_log"]), rtol=1e-12)
      and np.allclose(tj["ci_high"], np.exp(np.log(tj["estimate"]) + zq * tj["se_log"]), rtol=1e-12)
      and np.allclose(tj["z"], np.log(tj["estimate"]) / tj["se_log"], rtol=1e-12)
      and np.allclose(tj["p"], 2 * stats.norm.sf(np.abs(tj["z"])), rtol=1e-10, atol=0)
      and (lambda r10: np.allclose(r10["table"]["estimate"], tj["estimate"])
           and (r10["table"]["ci_low"] > tj["ci_low"]).all() and abs(r10["used"]["level"] - 0.90) < 1e-12
           and abs(rj["used"]["level"] - 0.95) < 1e-12)(quiet(vol.news_impact, fj, shocks=KS, alpha=0.10)))
rg = quiet(vol.news_impact, fg)
check("news_impact, symmetric GARCH: ratio exactly 1 at every size, SE 0, p NaN, and a notice that this is by "
      "construction, with the action naming 'gjr' and asymmetry_lr; a GJR fit has no such notice",
      (rg["table"]["estimate"] == 1.0).all() and (rg["table"]["se_log"] == 0.0).all() and rg["table"]["p"].isna().all()
      and any(w["level"] == "notice" and "by construction" in w["message"] and "gjr" in w["action"]
              and "asymmetry_lr" in w["action"] for w in rg["warnings"])
      and not any("by construction" in w["message"] for w in rj["warnings"]), rg["warnings"])
KEYS = {"table", "estimand", "start_variance", "method", "n", "used", "warnings"}
USED = ["vol", "dist", "at", "start_variance", "shocks", "level", "n", "skill_version"]
COLS = ["var_fall", "var_rise", "estimate", "se_log", "ci_low", "ci_high", "z", "p"]
doc = vol.news_impact.__doc__
check("news_impact: the result's keys, the columns of 'table', its index name and the keys of 'used' are the ones the "
      "Returns block lists, and the block ends within the first 2500 characters of the docstring",
      set(rj) == KEYS and list(tj.columns) == COLS and tj.index.name == "shock_sd" and list(rj["used"]) == USED
      and all(f'"{k_}"' in doc.split("\n\n")[1] for k_ in KEYS) and str(COLS)[1:-1].replace("'", '"').replace(" ", "")
      in doc.split("\n\n")[1].replace("\n", "").replace(" ", "")
      and str(USED)[1:-1].replace("'", '"').replace(" ", "") in doc.split("\n\n")[1].replace("\n", "").replace(" ", "")
      and doc.index("\n\n", doc.index("Returns a dict")) < 2500 and rj["n"] == 3000
      and rj["used"]["vol"] == "gjr" and rj["used"]["dist"] == "t" and rj["used"]["at"] == "unconditional"
      and rj["used"]["shocks"] == list(KS), (set(rj) ^ KEYS, list(rj["used"])))
r_last = quiet(vol.news_impact, fj, at="last")
r_num = quiet(vol.news_impact, fj, at=2.5)
check("news_impact, at: 'last' adds a notice that the ratio describes that day (the unconditional start has none, nor "
      "has an EGARCH, whose ratio does not depend on the start); a "
      "number is used as given and recorded in 'used'",
      any(w["level"] == "notice" and "describes that day" in w["message"] for w in r_last["warnings"])
      and not any("describes that day" in w["message"] for w in rj["warnings"])
      and not any("describes that day" in w["message"]
                  for w in quiet(vol.news_impact, fe, at="last")["warnings"])     # an EGARCH ratio does not depend on it
      and r_num["start_variance"] == 2.5 and r_num["used"]["at"] == 2.5 and "a variance of 2.5" in r_num["method"]
      and "the unconditional variance" in rj["method"] and "the last fitted variance" in r_last["method"])
bad_cov = dict(fj, param_cov=fj["param_cov"] * np.nan)
not_conv = dict(fj, converged=False)
r_bc, r_nc = quiet(vol.news_impact, bad_cov), quiet(vol.news_impact, not_conv)
check("news_impact: a parameter covariance that is not finite gives the ratio with NaN SE, interval and p and a "
      "warning; a fit that did not converge gives a warning not to report (a converged one has neither)",
      r_bc["table"]["se_log"].isna().all() and r_bc["table"]["ci_low"].isna().all() and r_bc["table"]["p"].isna().all()
      and np.allclose(r_bc["table"]["estimate"], quiet(vol.news_impact, fj)["table"]["estimate"])
      and any(w["level"] == "warning" and "could not be computed" in w["message"] for w in r_bc["warnings"])
      and any(w["level"] == "warning" and "did not report convergence" in w["message"] for w in r_nc["warnings"])
      and not any(w["level"] == "warning" for w in rj["warnings"]), (r_bc["warnings"], r_nc["warnings"]))
g_all = []
for k in KS:
    n1 = pj["omega"] + (pj["alpha[1]"] + pj["gamma[1]"]) * k * k * a_f + pj["beta[1]"] * a_f
    n2 = pj["omega"] + pj["alpha[1]"] * k * k * a_f + pj["beta[1]"] * a_f
    g_all.append(np.array([1 / n1 - 1 / n2, k * k * a_f * (1 / n1 - 1 / n2), k * k * a_f / n1, a_f * (1 / n1 - 1 / n2)]))
g_lo, g_hi = g_all[1], g_all[-1]                        # shocks of 1 and 3 SDs
u_ = g_hi - (g_hi @ g_lo) / (g_lo @ g_lo) * g_lo        # the part of the larger shock's gradient orthogonal to the other
cov_in = fj["param_cov"].copy()
blk = ["omega", "alpha[1]", "gamma[1]", "beta[1]"]
cov_in.loc[blk, blk] = Sg - 2 * (g_hi @ Sg @ g_hi) / (g_hi @ u_) ** 2 * np.outer(u_, u_)
r_in = quiet(vol.news_impact, dict(fj, param_cov=cov_in), shocks=(KS[1], KS[-1]), at=a_f)
check("news_impact, the SE missing in part of the rows (review r2, S3-4): with an indefinite covariance that makes "
      "g' S g negative at the shock of 3 SDs and leaves it unchanged at 1 SD, the row of 3 has NaN SE, interval and "
      "p, the row of 1 keeps the SE of the fit's covariance (1e-4), and the warning that the SE could not be "
      "computed is there",
      bool(np.isnan(r_in["table"]["se_log"].iloc[-1])) and bool(np.isnan(r_in["table"]["p"].iloc[-1]))
      and bool(np.isnan(r_in["table"]["ci_low"].iloc[-1]))
      and np.allclose(r_in["table"]["se_log"].iloc[0], se_an[1], rtol=1e-4, atol=0)
      and any(w["level"] == "warning" and "could not be computed" in w["message"] for w in r_in["warnings"]),
      (r_in["table"], r_in["warnings"]))
neg_par = fj["params"].copy()
neg_par.loc["gamma[1]", "coef"] = -(neg_par.loc["alpha[1]", "coef"] + neg_par.loc["beta[1]", "coef"] / 4 + 0.2)
r_neg = quiet(vol.news_impact, dict(fj, params=neg_par), at=1.0)
r_zc = quiet(vol.news_impact, dict(fj, param_cov=fj["param_cov"] * 0.0))
check("news_impact, edges of the review: a variance equation that turns negative (alpha + gamma < 0, forced) gets its "
      "own warning, 'not positive', and no interval in those rows; a zero covariance gets the warning that the SE "
      "could not be computed, with p NaN; the EGARCH is refused with persistence >= 1 from the unconditional start",
      any(w["level"] == "warning" and "not positive" in w["message"] for w in r_neg["warnings"])
      and bool((r_neg["table"]["var_fall"] <= 0).any()) and r_neg["table"].loc[r_neg["table"]["var_fall"] <= 0, "ci_low"].isna().all()
      and any(w["level"] == "warning" and "is zero" in w["message"] for w in r_zc["warnings"]) and r_zc["table"]["p"].isna().all()
      and not any("not positive" in w["message"] or "is zero" in w["message"] for w in rj["warnings"])
      and raises(vol.news_impact, dict(fe, persistence=1.0), text="at='last'"),
      (r_neg["warnings"], r_zc["warnings"]))
check("news_impact prints (review r2, S3-1): for a GJR, that the rows test the same hypothesis with different p "
      "and that asymmetry is decided by the asymmetry_lr of a 'garch' fit (a GJR fit has none); for an EGARCH, that "
      "every row has the same p, the Wald test of gamma = 0, with no mention of asymmetry_lr; a symmetric GARCH has "
      "neither line",
      "the rows test the same hypothesis (γ = 0) at different sizes, and their p-values differ" in shown(vol.news_impact, fj)
      and "fit vol='garch' and read its asymmetry_lr, not one row" in shown(vol.news_impact, fj)
      and fj["asymmetry_lr"] is None and "same p" not in shown(vol.news_impact, fj)
      and "every row has the same p: it is the Wald test of γ = 0" in shown(vol.news_impact, fe)
      and "asymmetry_lr" not in shown(vol.news_impact, fe) and "same hypothesis" not in shown(vol.news_impact, fe)
      and np.ptp(re_["table"]["p"].to_numpy()) < 1e-6 * re_["table"]["p"].iloc[0]
      and np.ptp(rj["table"]["p"].to_numpy()) > 1e-6 * rj["table"]["p"].iloc[0]
      and "same hypothesis" not in shown(vol.news_impact, fg) and "same p" not in shown(vol.news_impact, fg))
dm = np.zeros((len(x2), 1))
dm[::5, 0] = 1.0
f_dum = quiet(vol.garch_fit, x2[:600], "garch", variance_dummies=dm[:600], show=False)
integrated = dict(fj, persistence=1.0001)
check("news_impact refuses: something that is not a garch_fit result; a fit with variance_dummies; shocks that are "
      "zero, negative, repeated or empty; at that is another word, zero or negative; alpha outside (0, 1); and the "
      "unconditional start with persistence >= 1, naming at='last' (which then works)",
      raises(vol.news_impact, {"params": 1}, text="returned by garch_fit")
      and raises(vol.news_impact, f_dum, text="variance_dummies")
      and all(raises(vol.news_impact, fj, shocks=s_, text="shocks must be") for s_ in ((0.0,), (-1.0,), (1.0, 1.0), ()))
      and all(raises(vol.news_impact, fj, at=a_, text="at must be") for a_ in ("mean", 0.0, -2.0, True))
      and raises(vol.news_impact, fj, alpha=0.0) and raises(vol.news_impact, fj, alpha=1.0)
      and raises(vol.news_impact, integrated, text="at='last'")
      and np.isfinite(quiet(vol.news_impact, integrated, at="last")["table"]["estimate"]).all())
out_j, out_gg = shown(vol.news_impact, fj, at="last"), shown(vol.news_impact, fg)
check("news_impact prints the method, the table, what the estimate is, and each finding with its level and action; "
      "with show=False and no finding it prints nothing",
      "news impact of GJR-GARCH(1,1)" in out_j and "var_fall" in out_j and "variance after a fall / after a rise" in out_j
      and "NOTICE: the shocks start from the last fitted variance" in out_j and "action: use at='unconditional'" in out_j
      and "NOTICE: a symmetric GARCH" in out_gg and "action: fit vol='gjr'" in out_gg
      and quiet(vol.news_impact, fj, show=False)["warnings"] == [] and shown(vol.news_impact, fj, show=False) == "", out_j)
import _quiet  # noqa: E402  (v2.12.28: with show=False a returned warning is printed, each text once in a process)
_quiet._SHOWN.clear()
_quiet._CAPPED.clear()
out_q = shown(vol.news_impact, fj, at="last", show=False)
w_q = quiet(vol.news_impact, fj, at="last", show=False)["warnings"]
check("news_impact with show=False and a finding (at='last'): the line of the call and the finding with its level and "
      "action, and no table (v2.12.28; nothing until v2.12.27)",
      len(w_q) == 1 and out_q == ("  volatility.news_impact (show=False) returned 1 warning:\n    "
                                  + w_q[0]["level"].upper() + ": " + w_q[0]["message"] + "\n      action: "
                                  + w_q[0]["action"] + "\n"), out_q)
f_sk = quiet(vol.garch_fit, x2, "gjr", dist="skewt", show=False)
r_sk = quiet(vol.news_impact, f_sk)
check("news_impact with the skewed t: the unconditional start is garch_fit's unconditional variance (its kappa, not "
      "1/2), and the SE is finite",
      abs(r_sk["start_variance"] / f_sk["unconditional_variance"] - 1) < 1e-10 and np.isfinite(r_sk["table"]["se_log"]).all()
      and abs(f_sk["neg_weight"] - 0.5) > 1e-6, (r_sk["start_variance"], f_sk["unconditional_variance"]))
f_10 = quiet(vol.garch_fit, 10.0 * x2, "gjr", show=False)
r_10 = quiet(vol.news_impact, f_10, shocks=KS)
check("news_impact: returns in other units (x10) give the same ratios and SEs up to the optimiser (1%), and a start "
      "variance 100 times larger",
      np.allclose(r_10["table"]["estimate"], tj["estimate"], rtol=0.01)
      and np.allclose(r_10["table"]["se_log"], tj["se_log"], rtol=0.05)
      and abs(r_10["start_variance"] / (100 * rj["start_variance"]) - 1) < 0.02,
      (r_10["table"]["estimate"].to_numpy(), tj["estimate"].to_numpy()))
check("garch_fit carries what news_impact reads: 'vol', 'dist', 'converged' and 'param_cov' (a DataFrame indexed by "
      "the parameter names whose diagonal is the squared standard errors)",
      fj["vol"] == "gjr" and fj["dist"] == "t" and fj["converged"] is True
      and list(fj["param_cov"].index) == list(fj["params"].index)
      and np.allclose(np.sqrt(np.diag(fj["param_cov"])), fj["params"]["se"], rtol=1e-10)
      and list(f_dum["param_cov"].index) == list(f_dum["params"].index))

# known truth: GJR samples with the ratio known. Bands fixed before running: 200 samples, coverage of a 95% interval
# within [0.90, 0.99] (simulation SE 1.5 points), and the mean estimate within 5% of the truth.
W0, A0, G0, B0 = 0.05, 0.03, 0.12, 0.85
A_TRUE = W0 / (1 - A0 - B0 - G0 / 2)
TRUE2 = (W0 + (A0 + G0) * 4 * A_TRUE + B0 * A_TRUE) / (W0 + A0 * 4 * A_TRUE + B0 * A_TRUE)
P_g = garch_paths(200, 2000, np.random.default_rng(21227), w=W0, al=A0, be=B0, gam=G0)
cov_n, est_r, rej_n = 0, [], 0
for row_ in P_g:
    t_ = quiet(vol.news_impact, quiet(vol.garch_fit, row_, "gjr", show=False), shocks=(2.0,), show=False)["table"].iloc[0]
    cov_n += t_["ci_low"] <= TRUE2 <= t_["ci_high"]
    rej_n += t_["p"] < 0.05
    est_r.append(t_["estimate"])
check(f"news_impact, 200 GJR-t(6) samples of 2000 with gamma = 0.12 (true ratio at 2 SDs {TRUE2:.3f}): the 95% "
      "interval covers the truth in [0.90, 0.99] of them, the mean estimate is within 5% of it, and the ratio is "
      "found different from 1 in more than 80%",
      0.90 <= cov_n / 200 <= 0.99 and abs(np.mean(est_r) / TRUE2 - 1) < 0.05 and rej_n / 200 > 0.80,
      (cov_n / 200, float(np.mean(est_r)), TRUE2, rej_n / 200))

# ================================================================ 3. sign_bias_test (v2.12.2)
from statsmodels.stats.diagnostic import het_breuschpagan  # noqa: E402

z_iid = np.random.default_rng(21228).standard_t(8, 1500) / np.sqrt(8 / 6)
sb0 = quiet(vol.sign_bias_test, z_iid, show=False)
zl_ = z_iid[:-1]
neg_ = (zl_ < 0).astype(float)
X_sb = sm.add_constant(np.column_stack([neg_, neg_ * zl_, (1 - neg_) * zl_]))
lm_ref, lm_p_ref = het_breuschpagan(z_iid[1:], X_sb, robust=True)[:2]     # Koenker's n R² of resid² on X: the same LM
check("sign_bias_test: the joint statistic and its right-tail p are statsmodels' studentized Breusch-Pagan LM "
      "(n R² of z_t² on the three Engle-Ng terms) on regressors built here (1e-10)",
      abs(sb0["joint_stat"] / lm_ref - 1) < 1e-10 and abs(sb0["joint_p"] - lm_p_ref) < 1e-12
      and list(sb0["table"].index) == ["sign bias", "negative size bias", "positive size bias"],
      (sb0["joint_stat"], lm_ref))
# R 4.6.2, tstests 1.0.2 (GPL-2: numbers only), signbias_test(z, sigma = 1) on the stored series standardized
# (z = (x - mean) / sd, n - 1), run on 2026-12-09: the three coefficients, t and p, and the package's joint Wald
SB_R = {"coef": [-0.681422078815655, -0.907608187790287, 0.147122125566697],
        "t": [-1.78801648153527, -3.05417106533728, 0.598122854286339],
        "p": [0.0747996009676154, 0.00246282215429488, 0.550216877252278]}
W_R = 9.87219868503231
z_r = (x_r - x_r.mean()) / x_r.std(ddof=1)
sb_r = quiet(vol.sign_bias_test, z_r, show=False)
n_sb = len(z_r) - 1
check("sign_bias_test against R tstests on the stored series: the three coefficients, t-ratios and p-values to "
      "1e-10 relative; the package's joint statistic is a Wald chi-square W and the skill's is n R², which is "
      "n W / (W + n - 4) for the same regression (1e-10)",
      all(np.allclose(sb_r["table"][c_], SB_R[c_], rtol=1e-10, atol=0) for c_ in ("coef", "t", "p"))
      and abs(sb_r["joint_stat"] / (n_sb * W_R / (W_R + n_sb - 4)) - 1) < 1e-10,
      (sb_r["table"], sb_r["joint_stat"], n_sb * W_R / (W_R + n_sb - 4)))
check("sign_bias_test: keys of the result (alpha and the p of Ljung-Box on z² recorded; warnings a list)",
      set(sb0) == {"table", "joint_stat", "joint_p", "verdict", "alpha", "ljung_box_z2_p", "warnings"}
      and sb0["alpha"] == 0.05 and 0 <= sb0["ljung_box_z2_p"] <= 1 and isinstance(sb0["warnings"], list))
G_iid = np.random.default_rng(21229).standard_normal((4000, 400))
only_term = only_joint = mid = None
for row_ in G_iid:                                     # iid samples: the three situations the verdict must tell apart
    r_ = quiet(vol.sign_bias_test, row_, show=False)
    if r_["warnings"]:
        continue
    if only_term is None and r_["joint_p"] > 0.20 and r_["table"]["p"].min() < 0.04:
        only_term = (row_, r_)
    if only_joint is None and r_["joint_p"] < 0.04:
        only_joint = (row_, r_)
    if mid is None and 0.012 < r_["joint_p"] < 0.045:
        mid = (row_, r_)
    if only_term and only_joint and mid:
        break
check("sign_bias_test, the verdict comes from the joint test alone: a sample where one term has p < 0.04 and the "
      "joint test p > 0.20 reads 'does not reject symmetry' (v2.12.1 read 'asymmetry'); one where the joint test "
      "rejects reads 'asymmetry left in the residuals'",
      only_term is not None and only_term[1]["verdict"].startswith("the joint test does not reject symmetry")
      and "asymmetry_lr" in only_term[1]["verdict"]
      and only_joint is not None and only_joint[1]["verdict"] == "asymmetry left in the residuals: try GJR or EGARCH")
check("sign_bias_test, alpha: a joint p between 0.012 and 0.045 reads 'asymmetry left' at 5% and 'does not reject' "
      "at 1%, and 'alpha' records the level",
      mid is not None and mid[1]["verdict"].startswith("asymmetry left")
      and (lambda r_: r_["verdict"].startswith("the joint test does not reject") and r_["alpha"] == 0.01)(
          quiet(vol.sign_bias_test, mid[0], show=False, alpha=0.01))
      and raises(vol.sign_bias_test, z_iid, alpha=0.0, text="alpha must be") and raises(vol.sign_bias_test, z_iid, alpha=1.0))
raw = P_null[:400]                                     # symmetric GARCH(1,1)-t(6) returns, n = 500, no model fitted
r_raw = [quiet(vol.sign_bias_test, (v - v.mean()) / v.std(ddof=1), show=False) for v in raw]
share_j = float(np.mean([r_["joint_p"] < 0.05 for r_ in r_raw]))
share_w = float(np.mean([bool(r_["warnings"]) for r_ in r_raw]))
share_v = float(np.mean([r_["verdict"].startswith("asymmetry") for r_ in r_raw]))
check("sign_bias_test on returns of a SYMMETRIC GARCH that were only demeaned and scaled (400 samples of 500): the "
      "joint test rejects in more than 35% of them (volatility clustering, not asymmetry), the warning that z² is "
      "autocorrelated comes in more than 70%, and the verdict 'asymmetry' is left in fewer than 5%",
      share_j > 0.35 and share_w > 0.70 and share_v < 0.05, (share_j, share_w, share_v))
one = next(r_ for r_ in r_raw if r_["warnings"] and r_["joint_p"] < 0.05)
check("sign_bias_test, the warning: level 'warning', says z does not look like standardized residuals and that the "
      "test rejects for the clustering, the action names garch_fit and std_resid, and the verdict is 'not read' even "
      "though the joint test rejects",
      one["warnings"][0]["level"] == "warning" and "does not look like the standardized residuals" in one["warnings"][0]["message"]
      and "not for an asymmetry" in one["warnings"][0]["message"] and "garch_fit" in one["warnings"][0]["action"]
      and "std_resid" in one["warnings"][0]["action"] and one["verdict"].startswith("not read: z² is autocorrelated"))
quiet_guard = next((r_ for r_ in r_raw if r_["warnings"] and r_["joint_p"] > 0.10), None)
check("sign_bias_test, the guard without a joint rejection: with the warning and a joint p above 0.10 the verdict is "
      "still 'not read' (not 'does not reject symmetry')",
      quiet_guard is not None and quiet_guard["verdict"].startswith("not read: z² is autocorrelated"))
v_w = next(v for v, r_ in zip(raw, r_raw) if r_["warnings"])
out_w = shown(vol.sign_bias_test, (v_w - v_w.mean()) / v_w.std(ddof=1))
out_c = shown(vol.sign_bias_test, z_iid)
check("sign_bias_test prints the warning with its level and action, and nothing of the kind on iid z",
      "WARNING: z² is autocorrelated" in out_w and "action: fit a volatility model (garch_fit)" in out_w
      and "→ not read" in out_w and "WARNING" not in out_c and "Joint n·R²" in out_c, out_w[-500:])
mid_g = next(((v, r_) for v, r_ in zip(G_iid, (quiet(vol.sign_bias_test, v, show=False) for v in G_iid))
              if 0.012 < r_["ljung_box_z2_p"] < 0.045), None)
check("sign_bias_test, the guard's level is alpha: a series whose Ljung-Box on z² has p between 0.012 and 0.045 has "
      "the warning at 5% and not at 1%",
      mid_g is not None and bool(mid_g[1]["warnings"])
      and quiet(vol.sign_bias_test, mid_g[0], show=False, alpha=0.01)["warnings"] == [])
fits_n = [quiet(vol.garch_fit, v, "garch", show=False) for v in garch_paths(300, 1000, np.random.default_rng(21230))]
sv_ = float(np.mean([f_["sign_bias"]["verdict"].startswith("asymmetry") for f_ in fits_n]))
sw_ = float(np.mean([bool(f_["sign_bias"]["warnings"]) for f_ in fits_n]))
check("sign_bias_test on the residuals of a fitted symmetric GARCH (300 samples of 1000; bands fixed before running): "
      "verdict 'asymmetry' in at most 8% and the warning in at most 10%",
      sv_ <= 0.08 and sw_ <= 0.10, (sv_, sw_))
# ---------------------------------------------------------------- garch_fit's asymmetry LR (v2.12.2)
def garch_series(n, rng, innov, w=0.05, al=0.10, be=0.85):
    e = innov(n + 300, rng)
    x = np.empty(n + 300)
    s2 = w / (1 - al - be)
    for t in range(n + 300):
        x[t] = np.sqrt(s2) * e[t]
        s2 = w + al * x[t] ** 2 + be * s2
    return x[300:]


rng_n = np.random.default_rng(21231)
fits_norm = [quiet(vol.garch_fit, garch_series(2000, rng_n, lambda m, g: g.standard_normal(m)), "garch", show=False)
             for _ in range(60)]
n_avail = sum(np.isfinite(f_["asymmetry_lr"]["p"]) for f_ in fits_norm)
n_rej = sum(f_["asymmetry_lr"]["p"] < 0.05 for f_ in fits_norm)
check("garch_fit, asymmetry LR on 60 symmetric GARCH samples with NORMAL innovations fitted with t errors: available "
      "in all of them (v2.12.1: the GJR stopped below the GARCH's likelihood in 7% to 17%), LR >= 0, and rejected in "
      "at most 8 of 60",
      n_avail == 60 and all(f_["asymmetry_lr"]["lr"] >= 0 for f_ in fits_norm) and n_rej <= 8
      and not any("not available" in w for f_ in fits_norm for w in f_["warnings"]), (n_avail, n_rej))
x_n0 = garch_series(2000, np.random.default_rng(21232), lambda m, g: g.standard_normal(m))
f_n0 = quiet(vol.garch_fit, x_n0, "garch", show=False)
# since v2.12.4 garch_fit fits c·r when the SD of r is outside [1, 10) (this series: SD 0.9998, c = 10) and the LR
# does not depend on the unit, so the reference is arch on the same rescaled series (until v2.12.3, on x_n0 itself)
sd_n0 = float(np.std(x_n0, ddof=1))
x_n0 = x_n0 * (1.0 if 1 <= sd_n0 < 10 else 10.0 ** (-np.floor(np.log10(sd_n0))))
ll0 = arch_model(x_n0, mean="Constant", dist="t", vol="GARCH", p=1, o=0, q=1).fit(disp="off", show_warning=False)
st_ = np.r_[ll0.params.to_numpy()[:3], 0.0, ll0.params.to_numpy()[3:]]
am1 = arch_model(x_n0, mean="Constant", dist="t", vol="GARCH", p=1, o=1, q=1)
ll1 = max(float(am1.fit(disp="off", show_warning=False).loglikelihood),
          float(am1.fit(disp="off", show_warning=False, starting_values=st_).loglikelihood))
check("garch_fit, asymmetry LR = 2 x (the higher of the GJR's two likelihoods, arch's start and the GARCH estimates "
      "with gamma = 0, minus the GARCH's), computed with arch here (1e-6)",
      abs(f_n0["asymmetry_lr"]["lr"] - max(0.0, 2 * (ll1 - float(ll0.loglikelihood)))) < 1e-6, f_n0["asymmetry_lr"])
skew_in = lambda m, g: -(g.gamma(4.0, 1.0, m) - 4.0) / 2.0                                       # noqa: E731  skewness -1
x_sk = garch_series(3000, np.random.default_rng(21233), skew_in)
f_skt, f_sks, f_skj = (quiet(vol.garch_fit, x_sk, v_, dist=d_, show=False)
                       for v_, d_ in (("garch", "t"), ("garch", "skewt"), ("gjr", "normal")))
z_ = f_skt["std_resid"].to_numpy()
t3 = float(stats.ttest_1samp(z_ ** 3, 0.0).statistic)       # scipy's one-sample t of z³ against 0
is_skew_w = lambda f_: any("standardized residuals are skewed" in w for w in f_["warnings"])    # noqa: E731
check("garch_fit, skewed innovations (skewness -1, n = 3000) with symmetric errors: 'std_resid_skew' is the "
      "one-sample t of z³ against zero (scipy.stats.ttest_1samp) with a two-sided normal p, and a warning names dist='skewt' (for "
      "'garch' with t and for 'gjr' with normal errors); with dist='skewt' there is no such warning",
      abs(f_skt["std_resid_skew"]["t"] / t3 - 1) < 1e-10 and t3 < -4
      and abs(f_skt["std_resid_skew"]["p"] / (2 * stats.norm.sf(abs(t3))) - 1) < 1e-8
      and is_skew_w(f_skt) and is_skew_w(f_skj) and not is_skew_w(f_sks)
      and all("dist='skewt'" in w and "asymmetry LR" in w for w in f_skt["warnings"] if "are skewed" in w),
      (f_skt["std_resid_skew"], t3))
n_sw = sum(is_skew_w(f_) for f_ in fits_n)
check("garch_fit, the skewness warning on 300 symmetric GARCH-t(6) samples of 1000 (band fixed before running): in "
      "at most 6% of them, and at alpha = 0.01 not in a sample whose p is between 0.01 and 0.05",
      n_sw <= 18 and (lambda v: v is None or not is_skew_w(quiet(vol.garch_fit, v, "garch", alpha=0.01, show=False)))(
          next((r_ for r_, f_ in zip(garch_paths(300, 1000, np.random.default_rng(21230)), fits_n)
                if 0.012 < f_["std_resid_skew"]["p"] < 0.045), None)), n_sw)
f_ske = quiet(vol.garch_fit, x_sk, "egarch", show=False)
dm_s = np.zeros((1000, 1))
dm_s[::5, 0] = 1.0
f_skd = quiet(vol.garch_fit, x_sk[:1000], "garch", variance_dummies=dm_s, show=False)
# v2.12.16 (D5): until v2.12.15 this check required NO skewness warning for an EGARCH ("not measured there"). It was
# measured (claude/scripts/v21216/m3_resumo.log of the development repository) and the EGARCH now has its own text
check("garch_fit, scope and wording of the skewness warning: not with variance_dummies, though 'std_resid_skew' "
      "rejects there; for 'garch' and 'gjr' the text says that gamma CAN absorb the skewness and that the LR MAY "
      "reject too often",
      not is_skew_w(f_skd) and f_skd["std_resid_skew"]["p"] < 0.05
      and all("γ can absorb part of the skewness" in w and "may reject too often" in w
              for w in f_skt["warnings"] if "are skewed" in w))
f_skes = quiet(vol.garch_fit, x_sk, "egarch", dist="skewt", show=False)
w_ske = [w for w in f_ske["warnings"] if "are skewed" in w]
check("v2.12.16: an EGARCH with symmetric errors and skewed standardized residuals gets its own warning, once: it "
      "names dist='skewt' and gamma, not the asymmetry LR (an EGARCH has none), and carries the measured rejection "
      "rates of gamma = 0 (6.0% of 500 series with n = 1000, 6.6% with symmetric innovations, 8.3% of 300 with "
      "n = 2500 against 4.0% with dist='skewt'), each once; with dist='skewt' there is no such warning",
      f_ske["std_resid_skew"]["p"] < 0.05 and len(w_ske) == 1 and "'t' errors are symmetric" in w_ske[0]
      and "refit with dist='skewt' before reading γ in a long sample" in w_ske[0] and "asymmetry LR" not in w_ske[0]
      and all(w_ske[0].count(s_) == 1 for s_ in ("6.0% of 500 series with n = 1000", "6.6%",
                                                   "8.3% of 300 with n = 2500", "4.0% with dist='skewt'"))
      and not is_skew_w(f_skes), (w_ske, f_skes["warnings"]))
# v2.12.16 (mutants of the second list, claude/scripts/v21216/c2/mut/mutantes_c2_b.py of the development repository):
# the check above has only a series with a tiny p, so "always warn" and "alpha fixed at 0.05" passed it. Seeds found
# by claude/scripts/v21216/c2/busca_egskew.py: p = 0.0260 with arch 9.0 and 0.0261 with arch 7.2; p = 0.383 for the other
x_e1 = garch_series(1000, np.random.default_rng(162230), lambda m, g: -(g.gamma(40.0, 1.0, m) - 40.0) / np.sqrt(40.0))
x_e0 = garch_series(1000, np.random.default_rng(162201), lambda m, g: g.standard_normal(m))
f_e1, f_e1a, f_e0 = (quiet(vol.garch_fit, x_, "egarch", show=False, **kw_)
                     for x_, kw_ in ((x_e1, {}), (x_e1, {"alpha": 0.01}), (x_e0, {})))
check("v2.12.16: the EGARCH's skewness warning follows alpha: a series whose p is between 0.012 and 0.045 "
      "(innovations of skewness -0.32, n = 1000) has it at alpha = 0.05 and not at alpha = 0.01; a symmetric series "
      "whose p is above 0.2 has none",
      0.012 < f_e1["std_resid_skew"]["p"] < 0.045 and is_skew_w(f_e1) and not is_skew_w(f_e1a)
      and f_e0["std_resid_skew"]["p"] > 0.2 and not is_skew_w(f_e0),
      (f_e1["std_resid_skew"], f_e0["std_resid_skew"]))
f_up, f_lo = (quiet(vol.garch_fit, x_sk[:1500], "gjr", dist=d_, show=False) for d_ in ("SkewT", "skewt"))
check("garch_fit with dist='SkewT' is the fit with dist='skewt' (it was a pre-existing error: the weight of the "
      "falls in the persistence was 0.5 and the skewness warning appeared): same persistence, same warnings, "
      "'dist' is 'skewt'",
      f_up["dist"] == "skewt" and f_up["persistence"] == f_lo["persistence"] and f_up["warnings"] == f_lo["warnings"]
      and not any("are skewed" in w for w in f_up["warnings"]), (f_up["persistence"], f_lo["persistence"], f_up["warnings"]))
real_sb = vol.sign_bias_test


def fake_sb(guard):
    def f(z, show=True, alpha=0.05, lags=10):
        out_ = real_sb(z, show=False, alpha=alpha, lags=lags)
        return dict(out_, joint_p=0.001, warnings=[{"level": "warning", "message": "m", "action": "a"}] if guard else [])
    return f


try:
    vol.sign_bias_test = fake_sb(True)
    f_gd = quiet(vol.garch_fit, P_null[1], "garch", show=False)
    vol.sign_bias_test = fake_sb(False)
    f_ng = quiet(vol.garch_fit, P_null[1], "garch", show=False)
    dm_g = np.zeros((len(P_null[1]), 1))
    dm_g[::5, 0] = 1.0
    f_ngd = quiet(vol.garch_fit, P_null[1], "garch", variance_dummies=dm_g, show=False)
    vol.sign_bias_test = fake_sb(True)
    f_gdd = quiet(vol.garch_fit, P_null[1], "garch", variance_dummies=dm_g, show=False)
finally:
    vol.sign_bias_test = real_sb
check("garch_fit, 'sign-bias tests reject' consults the guard (review r1, S3-4): with a joint p of 0.001 and no "
      "asymmetry by the LR, the warning is there when the sign-bias test has no warning of its own and absent when "
      "its guard fired; the same with variance_dummies, where there is no LR (review r2, S3-4)",
      not f_ng["asymmetry_lr"]["p"] < 0.05 and any("sign-bias tests reject" in w for w in f_ng["warnings"])
      and not any("sign-bias tests reject" in w for w in f_gd["warnings"])
      and f_ngd["asymmetry_lr"] is None and any("sign-bias tests reject" in w for w in f_ngd["warnings"])
      and not any("sign-bias tests reject" in w for w in f_gdd["warnings"]),
      (f_ng["warnings"], f_gd["warnings"], f_ngd["warnings"], f_gdd["warnings"]))
from arch.univariate.base import ARCHModelResult  # noqa: E402

orig_flag = ARCHModelResult.__dict__["convergence_flag"]
try:
    ARCHModelResult.convergence_flag = property(lambda self: 1)
    f_ncv = quiet(vol.garch_fit, P_null[2], "gjr", show=False)
finally:
    ARCHModelResult.convergence_flag = orig_flag
    if hasattr(orig_flag, "__set_name__"):
        orig_flag.__set_name__(ARCHModelResult, "convergence_flag")
check("garch_fit, 'converged' follows the optimiser: False (with the warning) when arch reports a non-zero "
      "convergence flag, True otherwise; news_impact then warns not to report the numbers",
      f_ncv["converged"] is False and any("did not report convergence" in w for w in f_ncv["warnings"])
      and fj["converged"] is True
      and any("did not report convergence" in w["message"] for w in quiet(vol.news_impact, f_ncv, at="last")["warnings"]))
f_a01 = quiet(vol.garch_fit, P_null[0], "garch", alpha=0.01, lags=7, show=False)
check("garch_fit passes its alpha and lags to the sign-bias test",
      f_a01["sign_bias"]["alpha"] == 0.01 and fits_n[0]["sign_bias"]["alpha"] == 0.05
      and abs(f_a01["sign_bias"]["ljung_box_z2_p"] - f_a01["ljung_box_z2"]["p"]) < 1e-12)

# ============================================================ v2.12.7: several starts (H2) and the QML's nested check (H3)
import pandas as pd  # noqa: E402


class _FakeRes:
    def __init__(self, llf, flag, sv):
        self.loglikelihood, self.convergence_flag, self.sv = llf, flag, sv
        self.params = pd.Series([0.0, 0.1, 0.05, 0.0, 0.9, 8.0], index=["mu", "omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"])


class _FakeModel:
    """Records the starting values of each fit; llf by the start's beta (the default start has none)."""
    def __init__(self, llf_by_beta, default_llf, fail_beta=()):
        self.calls, self.llf_by_beta, self.default_llf, self.fail_beta = [], llf_by_beta, default_llf, fail_beta

    def fit(self, disp="off", show_warning=False, starting_values=None):
        self.calls.append(None if starting_values is None else np.asarray(starting_values, float).copy())
        if starting_values is None:
            return _FakeRes(self.default_llf, 0, None)
        b = round(float(starting_values[4]), 2)
        if b in self.fail_beta:
            return _FakeRes(1e9, 1, starting_values)           # not converged: never chosen, whatever its llf
        return _FakeRes(self.llf_by_beta.get(b, -100.0), 0, starting_values)


fm = _FakeModel({0.5: -90.0, 0.9: -95.0}, -99.0)
best_, info_ = vol._multi_start_fit(fm, "gjr", np.arange(10.0), refine=True)
check("H2, GJR: arch's default start and the starts with beta 0.5 and 0.9 (alpha 0.05, gamma 0), in that order; the "
      "converged fit with the highest log-likelihood is kept and the default is said to be below",
      [c is None for c in fm.calls][:3] == [True, False, False]
      and [(round(c[2], 2), round(c[3], 2), round(c[4], 2)) for c in fm.calls[1:3]] == [(0.05, 0.0, 0.5), (0.05, 0.0, 0.9)]
      and best_.loglikelihood == -90.0 and info_["chosen"] == 0 and info_["default_below"] and info_["gap"] == 9.0,
      ([None if c is None else c.tolist() for c in fm.calls], info_))
# v2.12.16: after those, the starts in the tail shape alone, from the fit kept (its other parameters as fitted)
check("v2.12.16: after the starts in alpha and beta come 4 starts that change nu alone (10, 30, 100, 499), from the fit "
      "kept; 'tried' still counts the starts in alpha and beta (3) and starts['shape']['tried'] the 4; no switch when "
      "none is more than 0.05 higher",
      len(fm.calls) == 7 and [round(float(c[5]), 6) for c in fm.calls[3:]] == [10.0, 30.0, 100.0, 499.0]
      and all(np.allclose(c[:5], best_.params.to_numpy()[:5]) for c in fm.calls[3:])
      and info_["tried"] == 3 and info_["shape"]["tried"] == 4 and info_["shape"]["switch"] is False
      and info_["shape"]["param"] == "nu", (fm.calls[3:], info_["shape"]))
fm_r = _FakeModel({0.5: -90.0, 0.9: -95.0}, -99.0)
_, info_r = vol._multi_start_fit(fm_r, "gjr", np.arange(10.0))
check("v2.12.16: without refine=True (risk.var_garch's call) the fits are those of v2.12.15: 3 calls, no start in nu",
      len(fm_r.calls) == 3 and info_r["shape"]["tried"] == 0 and info_r["tried"] == 3, info_r)
fm2 = _FakeModel({0.5: -98.0, 0.9: -50.0}, -99.0, fail_beta=(0.9,))
best2, info2 = vol._multi_start_fit(fm2, "garch", np.arange(10.0))
check("H2: a start that does not converge is never chosen, even with a higher llf; GARCH has no gamma to set",
      best2.loglikelihood == -98.0 and info2["chosen"] == 0 and info2["tried"] == 3, info2)
fm3 = _FakeModel({}, -99.0)
best3, info3 = vol._multi_start_fit(fm3, "egarch", np.arange(1.0, 11.0), refine=True)
v_ = float(np.var(np.arange(1.0, 11.0)))
om_ = sorted({round(float(c[1]), 10) for c in fm3.calls[1:9]})   # v2.12.16: calls 9 to 12 are the starts in nu
check("H2, EGARCH: the default and 8 starts (beta 0.5, 0.8, 0.9, 0.97 x alpha 0.05, 0.25), omega = (1 - beta) ln var; "
      "the default kept when no start is higher, and no 'below' flag",
      len(fm3.calls) == 13 and sorted({(round(c[2], 2), round(c[4], 2)) for c in fm3.calls[1:9]})
      == sorted((a, b) for b in (0.5, 0.8, 0.9, 0.97) for a in (0.05, 0.25))
      and om_ == sorted({round((1 - b) * np.log(v_), 10) for b in (0.5, 0.8, 0.9, 0.97)})
      and info3["chosen"] == -1 and not info3["default_below"], info3)
fm4 = _FakeModel({0.5: -98.97}, -99.0)
_, info4 = vol._multi_start_fit(fm4, "garch", np.arange(10.0))
check("H2: a start higher by only 0.03 (within the optimiser's tolerance, 0.05) does not replace the default fit",
      info4["chosen"] == -1 and not info4["default_below"] and info4["gap"] == 0.0, info4)
fm5 = _FakeModel({0.5: -80.0, 0.9: -70.0}, -100.0)
_orig_fit = fm5.fit
fm5.fit = lambda disp="off", show_warning=False, starting_values=None: (  # noqa: E731
    _FakeRes(-100.0, 1, None) if starting_values is None else _orig_fit(disp, show_warning, starting_values))
best5, info5 = vol._multi_start_fit(fm5, "garch", np.arange(10.0))
check("H2: the default did not converge and stopped below the converged starts: the highest converged start is kept "
      "(no 'below' notice: there is no default optimum to compare)", best5.loglikelihood == -70.0
      and info5["chosen"] == 1 and info5["default_failed"] and not info5["default_below"]
      and not info5["default_failed_higher"], info5)
# K1 (review r2): the default did not converge but stopped ABOVE every converged start: it is kept, not converged
fm5b = _FakeModel({0.5: -80.0, 0.9: -70.0}, 5.0)
_orig_fit_b = fm5b.fit
fm5b.fit = lambda disp="off", show_warning=False, starting_values=None: (  # noqa: E731
    _FakeRes(5.0, 1, None) if starting_values is None else _orig_fit_b(disp, show_warning, starting_values))
best5b, info5b = vol._multi_start_fit(fm5b, "garch", np.arange(10.0))
check("K1: a default that did not converge but stopped above every converged start is kept (flag not converged), "
      "default_failed_higher True, default_failed False", best5b.loglikelihood == 5.0 and best5b.convergence_flag == 1
      and info5b["chosen"] == -1 and info5b["default_failed_higher"] and not info5b["default_failed"], info5b)
fm5c = _FakeModel({0.5: 5.0, 0.9: -70.0}, 5.0)
_orig_fit_c = fm5c.fit
fm5c.fit = lambda disp="off", show_warning=False, starting_values=None: (  # noqa: E731
    _FakeRes(5.0, 1, None) if starting_values is None else _orig_fit_c(disp, show_warning, starting_values))
best5c, info5c = vol._multi_start_fit(fm5c, "garch", np.arange(10.0))
check("K1: a converged start exactly as high as where the default stopped replaces it (the boundary)",
      best5c.convergence_flag == 0 and info5c["chosen"] == 0 and info5c["default_failed"], info5c)
# end to end: an EGARCH fit with n < 750 carries the warning (n < 500 before v2.12.16); with n = 750 it does not
rg_ = np.random.default_rng(2127)
for n_, want in ((300, True), (500, True), (749, True), (750, False)):
    e_ = rg_.standard_t(6, n_) * np.sqrt(4 / 6)
    lv_ = np.zeros(n_)
    for t_ in range(1, n_):
        lv_[t_] = 0.15 * (abs(e_[t_ - 1]) - np.sqrt(2 / np.pi)) - 0.08 * e_[t_ - 1] + 0.95 * lv_[t_ - 1]
    fe_ = vol.garch_fit(pd.Series(np.exp(lv_ / 2) * e_), vol="egarch", show=False)
    got = any(w.startswith("WARNING: EGARCH with") and "fewer than 750" in w and "than the starts used here" in w
              and "3.3% with n 500, 1% with 750 and none with 1000" in w for w in fe_["warnings"])
    check(f"EGARCH with n = {n_}: the several-optima warning {got} (expected {want}); 'starts' says 10 or 11 were "
          "tried (the default, 8 in alpha and beta and, since v2.12.16, the nested constant-variance start, twice "
          "when its refinement moved nu), and the starts in nu are counted apart",
          got == want and fe_["starts"]["tried"] in (10, 11) and fe_["starts"]["shape"]["tried"] == 5
          and fe_["const_llf"] is not None, (fe_["warnings"], fe_["starts"]))
# H3: the QML with persistence near 1 stopped below the nested model without the regressors; now a WARNING says so.
# The series is the first one of claude/scripts/v2127/mede_vd_aviso.py (seed crc32 'vd-1000-0.999'), a known failure
import zlib  # noqa: E402
rq = np.random.default_rng(zlib.crc32(b"vd-1000-0.999"))
zq = rq.standard_t(6.0, 1500) * np.sqrt(4 / 6)
s2q, eq = np.empty(1500), np.empty(1500)
s2q[0] = 1.0
for t_ in range(1500):
    if t_:
        s2q[t_] = 0.001 + 0.06 * eq[t_ - 1] ** 2 + 0.939 * s2q[t_ - 1]
    eq[t_] = np.sqrt(s2q[t_]) * zq[t_]
rq_ = pd.Series(eq[500:]).reset_index(drop=True)
Dq = pd.DataFrame({"mon": (np.arange(1000) % 5 == 0).astype(float)})
fq = vol.garch_fit(rq_, vol="garch", dist="t", variance_dummies=Dq, show=False)
an_ = arch_model(rq_ * fq["scale"], vol="GARCH", p=1, q=1, dist="t").fit(disp="off", show_warning=False)
ref_llf = an_.loglikelihood + 1000 * np.log(fq["scale"])
check(f"H3: QML at persistence {fq['persistence']:.5f}, log-likelihood {ref_llf - fq['llf']:.3g} below arch's model "
      "without the regressors: nested_llf is that model's and the WARNING says the optimiser stopped short",
      abs(fq["nested_llf"] - ref_llf) < 1e-6 * abs(ref_llf) and ref_llf - fq["llf"] > 0.05
      and any("stopped short of the maximum" in w for w in fq["warnings"]), (fq["llf"], ref_llf, fq["warnings"]))
ok_rows = []
for s_ in range(3):
    rr_ = np.random.default_rng(100 + s_)
    zz = rr_.standard_t(6.0, 1500) * np.sqrt(4 / 6)
    ss, ee = np.empty(1500), np.empty(1500)
    ss[0] = 1.0
    for t_ in range(1500):
        if t_:
            ss[t_] = 0.05 + 0.06 * ee[t_ - 1] ** 2 + 0.89 * ss[t_ - 1]
        ee[t_] = np.sqrt(ss[t_]) * zz[t_]
    fo = vol.garch_fit(pd.Series(ee[500:]), vol="garch", dist="t", variance_dummies=Dq, show=False)
    ok_rows.append(fo["llf"] >= fo["nested_llf"] - 0.05 and not any("stopped short" in w for w in fo["warnings"]))
check("H3: persistence 0.95, three series: the QML at or above the nested model and no warning", all(ok_rows), ok_rows)

# review r1 of v2.12.7, S3-5 and S3-6
fm6 = _FakeModel({0.5: -99.0, 0.9: -99.0}, -99.0)
fm6.default_gamma = 0.3
_orig6 = fm6.fit


def _fit6(disp="off", show_warning=False, starting_values=None):
    r_ = _orig6(disp, show_warning, starting_values)
    if starting_values is None:
        r_.params = r_.params.copy()
        r_.params["gamma[1]"] = 0.3                      # the default fit has gamma 0.3: the starts must set it to 0
    return r_


fm6.fit = _fit6
vol._multi_start_fit(fm6, "gjr", np.arange(10.0))
check("H2: the extra starts of the GJR set gamma to 0, whatever the default fit's gamma (mutant gamma_nao_zerado)",
      all(abs(c[3]) == 0.0 for c in fm6.calls[1:3]), [c[3] for c in fm6.calls[1:]])   # calls 3 on: the starts in nu
fm7 = _FakeModel({0.5: -80.0, 0.9: -70.0}, -100.0)
_orig7 = fm7.fit
fm7.fit = lambda disp="off", show_warning=False, starting_values=None: (  # noqa: E731
    _FakeRes(-100.0, 1, None) if starting_values is None else _orig7(disp, show_warning, starting_values))
_, info7 = vol._multi_start_fit(fm7, "garch", np.arange(10.0))
check("H2: the default did not converge and another start did: default_failed True (its own NOTICE), default_below "
      "False", info7["default_failed"] and not info7["default_below"], info7)
# end to end: the reviewer's series (h2_notice_e2e.py) where a second start wins; the NOTICE comes with the gap
rgv = np.random.default_rng(zlib.crc32(b"garchZeroskewt"))
zv = rgv.standard_t(6, 1000) * np.sqrt(4 / 6)
ev, s2v = np.empty(1000), 1.0
for t_ in range(1000):
    ev[t_] = np.sqrt(s2v) * zv[t_]
    s2v = 0.05 + 0.05 * ev[t_] ** 2 + 0.08 * ev[t_] ** 2 * (ev[t_] < 0) + 0.86 * s2v
fv = vol.garch_fit(pd.Series(ev[500:] + 0.05), vol="garch", dist="skewt", mean="Zero", show=False)
check("H2 end to end (the reviewer's series, GARCH skewed t, mean Zero): the NOTICE that the default start stopped "
      "below, with the gap of 'starts' (mutant sem_notice_partida)", fv["starts"]["default_below"]
      and any(w.startswith("NOTICE: the optimiser's default start stopped") and f"{fv['starts']['gap']:.3g}" in w
              for w in fv["warnings"])
      and not any("did not converge" in w for w in fv["warnings"]), (fv["starts"], fv["warnings"]))
# the NOTICE of a default start that did not converge, end to end: the branch is reached by marking the result of the
# real _multi_start_fit (finding a series where arch's default fails depends on the optimiser and its version)
_orig_msf = vol._multi_start_fit


def _msf_failed(am_, vol_, x_, nested=None, nested_alt=None, **kw):   # v2.12.9: the nested start is passed on (4 starts for the GARCH; v2.12.13: and the unrefined one)
    res_, info_ = _orig_msf(am_, vol_, x_, nested, nested_alt, **kw)
    return res_, dict(info_, default_failed=True, default_below=False)


vol._multi_start_fit = _msf_failed
try:
    fdf = vol.garch_fit(pd.Series(ev[500:] + 0.05), vol="garch", dist="t", show=False)
finally:
    vol._multi_start_fit = _orig_msf
check("H2: when the default start did not converge and another did, the NOTICE says so with the GARCH's number of "
      "starts (review r1, S3-6; review r2, S3-7; 3 before the nested start of v2.12.9, 4 with it, 5 with the unrefined "
      "nested start of v2.12.13 when the refinement moved nu)",
      fdf["starts"]["tried"] in (4, 5) and any(w.startswith("NOTICE: the optimiser's default start did not converge")
                                                and f"of the {fdf['starts']['tried']} starts tried" in w
          for w in fdf["warnings"])
      and not any("default start stopped" in w or "every one of the other" in w for w in fdf["warnings"]),
      fdf["warnings"])
# K1 end to end with a fit that really did not converge (review r3, S3-2): arch stopped after one iteration


def _msf_k1(am_, vol_, x_, nested=None, nested_alt=None, **kw):   # v2.12.9: the nested start is passed on (v2.12.13: and the unrefined one)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_ = am_.fit(disp="off", show_warning=False, options={"maxiter": 1})
    _, info_ = _orig_msf(am_, vol_, x_, nested, nested_alt, **kw)
    return r_, dict(info_, default_failed_higher=True, default_failed=False, default_below=False, chosen=-1,
                    n_converged=1, llf_best=-np.inf, gap=0.0)


vol._multi_start_fit = _msf_k1
try:
    fdh = vol.garch_fit(pd.Series(ev[500:] + 0.05), vol="garch", dist="t", show=False)
finally:
    vol._multi_start_fit = _orig_msf
check("K1 end to end (a fit stopped by arch after one iteration): converged False, the NOTICE with the number of "
      "starts that converged (1 of the other 3: 2 before the nested start of v2.12.9; of the other 4 with the unrefined "
      "nested start of v2.12.13), and neither the 'converged from another' nor the 'stopped below' "
      "NOTICE", not fdh["converged"] and fdh["starts"]["tried"] in (4, 5)
      and any(f"the 1 of the other {fdh['starts']['tried'] - 1} starts that converged all stopped below" in w
              for w in fdh["warnings"])
      and not any("converged from another" in w or "default start stopped" in w for w in fdh["warnings"]),
      fdh["warnings"])
# K1 at the edges, with the fake model (review r3, S3-2): a default that stopped at a NaN or an infinite llf is replaced
# by any converged start; with no other start converged the default is kept and K1 says nothing
for bad in (np.nan, np.inf, -np.inf):
    fmb = _FakeModel({0.5: -80.0, 0.9: -70.0}, bad)
    _ob = fmb.fit
    fmb.fit = (lambda _ob_, bad_: lambda disp="off", show_warning=False, starting_values=None: (  # noqa: E731
        _FakeRes(bad_, 1, None) if starting_values is None else _ob_(disp, show_warning, starting_values)))(_ob, bad)
    bb, ib = vol._multi_start_fit(fmb, "garch", np.arange(10.0))
    check(f"K1: a default that did not converge with llf {bad} is replaced by the best converged start (-70)",
          bb.loglikelihood == -70.0 and ib["default_failed"] and not ib["default_failed_higher"]
          and ib["n_converged"] == 2, ib)
fmn = _FakeModel({}, -50.0, fail_beta=(0.5, 0.9))
_on = fmn.fit
fmn.fit = lambda disp="off", show_warning=False, starting_values=None: (  # noqa: E731
    _FakeRes(-50.0, 1, None) if starting_values is None else _on(disp, show_warning, starting_values))
bn, inn = vol._multi_start_fit(fmn, "garch", np.arange(10.0))
check("K1: no other start converged: the default is kept, not converged, and neither default_failed nor "
      "default_failed_higher is set (as in v2.12.6)", inn["chosen"] == -1 and bn.convergence_flag == 1
      and not inn["default_failed"] and not inn["default_failed_higher"] and inn["n_converged"] == 0, inn)
# H3 with the GJR: the nested model is arch's GJR (o = 1), not the GARCH (mutant aninhado_gjr_o0)
rg8 = np.random.default_rng(88)
z8 = rg8.standard_t(6.0, 1500) * np.sqrt(4 / 6)
e8, s8 = np.empty(1500), 1.0
for t_ in range(1500):
    e8[t_] = np.sqrt(s8) * z8[t_]
    s8 = 0.05 + 0.03 * e8[t_] ** 2 + 0.12 * e8[t_] ** 2 * (e8[t_] < 0) + 0.86 * s8
r8 = pd.Series(e8[500:]).reset_index(drop=True)
f8 = vol.garch_fit(r8, vol="gjr", dist="t", variance_dummies=Dq, show=False)
g8 = arch_model(r8 * f8["scale"], vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off", show_warning=False)
h8 = arch_model(r8 * f8["scale"], vol="GARCH", p=1, o=0, q=1, dist="t").fit(disp="off", show_warning=False)
ref8 = g8.loglikelihood + 1000 * np.log(f8["scale"])
check("H3, GJR with variance_dummies: nested_llf is arch's GJR (o = 1), and differs from the GARCH's",
      abs(f8["nested_llf"] - ref8) < 1e-6 * abs(ref8) and abs(g8.loglikelihood - h8.loglikelihood) > 1.0,
      (f8["nested_llf"], ref8, h8.loglikelihood))


# ------------------------------------------------------------------ v2.12.9: the constant-variance model is nested in
# the GARCH and the GJR, and its optimum is one more start (claude/scripts/v2129/mede_v2.py, m2_v2.py of the dev repo)
import arch as _arch  # noqa: E402

r76 = pd.Series(0.03 + 1.2 * np.random.default_rng(76).standard_normal(1000))   # busca_sementes_garch.log: v2.12.8
# reported persistence 0.888 here, 0.161 below the constant-variance model with t errors
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    f76 = vol.garch_fit(r76, show=False)


def _t_const_llf(x, nu_max=500.0):
    """Constant-variance t log-likelihood maximised by scipy (not arch), with nu in [2.05, nu_max], arch's bounds: on
    this series the unbounded optimum is nu -> infinity (scipy's t.fit gives nu ~ 5e10, the normal's -1588.036), which a
    GARCH-t of arch, with the same bound, cannot reach."""
    from scipy.optimize import minimize

    def nll(th):
        nu = th[2]
        return -np.sum(stats.t.logpdf(x, nu, th[0], np.exp(th[1]) * np.sqrt((nu - 2) / nu)))
    best = None
    for nu0 in (5.0, 30.0, 300.0, nu_max):
        o = minimize(nll, [x.mean(), 0.5 * np.log(x.var()), nu0], method="L-BFGS-B",
                     bounds=[(None, None), (None, None), (2.05, nu_max)])
        best = o if best is None or o.fun < best.fun else best
    return -float(best.fun), float(best.x[2])


ref76, nu76 = _t_const_llf(r76.to_numpy())
check("v2.12.9: const_llf is the maximum of the constant-variance t model within arch's bound on nu (scipy, another "
      "optimiser, within 0.02); here nu is at the bound of 500, since the unbounded optimum is the normal. arch's "
      "default start alone stopped elsewhere on each platform (-1588.191 here, -1588.528 in the CI): _const_fit starts "
      "also from nu = 499", f76["const_llf"] is not None and abs(f76["const_llf"] - ref76) < 0.02 and nu76 > 499,
      (f76["const_llf"], ref76, nu76))
check("v2.12.9: on the series where v2.12.8 stopped below it, the GARCH-t reaches the nested model's maximum (llf at "
      "least the scipy reference - 0.05), with no WARNING; 4 starts tried, 5 when the refinement of v2.12.13 moved nu, "
      "and 2 more since v2.12.16 when arch's default stopped below the nested model (the starts in alpha and beta are "
      "then also built on the nested fit; which start wins depends on the platform)",
      f76["llf"] >= ref76 - 0.05 and f76["starts"]["tried"] in (4, 5, 6, 7)
      and not any(str(w).startswith("WARNING") and "constant-variance model" in str(w) for w in f76["warnings"]), (f76["llf"], ref76, f76["starts"]))
r33 = pd.Series(0.03 + 1.2 * np.random.default_rng(33).standard_normal(1000))   # busca_const.log: arch's default constant
# t fit stopped at nu 205, 0.238 below the maximum within the bound (mutant const_fit_sem_limite)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    f33 = vol.garch_fit(r33, show=False)
ref33, nu33 = _t_const_llf(r33.to_numpy())
check("v2.12.9 (review r1, S1-2): const_llf reaches the maximum within arch's bound on nu (scipy, within 0.02) also on a "
      "series where arch's default start alone stopped 0.24 below it", f33["const_llf"] is not None
      and abs(f33["const_llf"] - ref33) < 0.02 and f33["llf"] >= ref33 - 0.05, (f33["const_llf"], ref33, nu33, f33["llf"]))


def _t_profile(x):
    """Constant-variance t maximum by the profile in nu (a grid of 61 points in [2.05, 500] and a bounded refinement; for
    each nu, mu and log sigma by L-BFGS-B): no assumption on where the maximum in nu is (review r2 of v2.12.9)."""
    from scipy.optimize import minimize, minimize_scalar

    def prof(nu):
        return minimize(lambda th: -np.sum(stats.t.logpdf(x, nu, th[0], np.exp(th[1]) * np.sqrt((nu - 2) / nu))),
                        [np.median(x), 0.5 * np.log(x.var())], method="L-BFGS-B").fun
    grid = np.unique(np.r_[np.geomspace(2.05, 500, 60), 500.0])
    vals = np.array([prof(v) for v in grid])
    i = int(np.argmin(vals))
    o = minimize_scalar(prof, bounds=(grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]), method="bounded",
                        options={"xatol": 1e-4})
    return -min(vals[i], o.fun)


x19 = 0.03 + 1.2 * np.random.default_rng(19).standard_t(80, 5000) / np.sqrt(80 / 78)   # busca_t80.log: the two starts
# of review r1 (default and nu = 499) stopped 0.092 below the profile maximum (nu near 148, inside the range)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    cf19 = vol._const_fit(x19, "Constant", "t")
p19 = _t_profile(x19)
check("v2.12.9 (review r2, S2-1): with a flat maximum inside the range of nu (data t(80), n 5000) _const_fit reaches the "
      "profile maximum within 0.02 (the default and the bound alone stopped 0.092 below it)",
      cf19 is not None and abs(cf19.loglikelihood - p19) < 0.02, (cf19 and cf19.loglikelihood, p19))
rn = pd.Series(0.03 + 1.2 * np.random.default_rng(23).standard_normal(1000))
for vv in ("garch", "gjr"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn_ = vol.garch_fit(rn, vol=vv, dist="normal", show=False)
        fd_ = vol.garch_fit(rn / 100, vol=vv, dist="normal", show=False)   # decimals: rescaled inside by a power of ten
    x_ = rn.to_numpy()
    closed = -len(x_) / 2 * (np.log(2 * np.pi * np.mean((x_ - x_.mean()) ** 2)) + 1)   # normal MLE, closed form
    xd = x_ / 100
    closed_d = -len(xd) / 2 * (np.log(2 * np.pi * np.mean((xd - xd.mean()) ** 2)) + 1)
    check(f"v2.12.9, {vv} with normal errors: const_llf is the closed form -n/2 (ln(2 pi s2) + 1), in % and in decimals "
          "(units of r), and the fit is not below it", abs(fn_["const_llf"] - closed) < 1e-6 * abs(closed)
          and abs(fd_["const_llf"] - closed_d) < 1e-6 * abs(closed_d) and fn_["llf"] >= closed - 0.05
          and fd_["llf"] >= closed_d - 0.05, (fn_["const_llf"], closed, fd_["const_llf"], closed_d))
# with volatility clustering the nested start stays below the others: the fit is arch's default one, as in v2.12.8
rg9 = np.random.default_rng(91)
z9 = rg9.standard_t(7.0, 2000) * np.sqrt(5 / 7)
e9, s9 = np.empty(2000), 1.0
for t_ in range(2000):
    e9[t_] = np.sqrt(s9) * z9[t_]
    s9 = 0.05 + 0.08 * e9[t_] ** 2 + 0.90 * s9
r9 = pd.Series(0.03 + e9[500:]).reset_index(drop=True)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    f9 = vol.garch_fit(r9, show=False)
    a9 = arch_model(r9 * f9["scale"], vol="GARCH", p=1, q=1, dist="t").fit(disp="off", show_warning=False)
check("v2.12.9: with clustering (GARCH 0.08/0.90) the nested start is not chosen and the persistence is that of arch's "
      "default fit to 1e-8 (the numbers of v2.12.8), far above the constant model",
      f9["starts"]["chosen"] == -1 and abs(f9["persistence"] - (a9.params["alpha[1]"] + a9.params["beta[1]"])) < 1e-8
      and f9["llf"] > f9["const_llf"] + 10, (f9["starts"], f9["persistence"]))
# the WARNING when the fit is still below the nested model, forced deterministically (where an optimiser stops differs
# between platforms): the fit returned has a log-likelihood exactly 0.3 below the constant model's


class _Below:
    def __init__(self, res, llf):
        self._res, self.loglikelihood = res, llf

    def __getattr__(self, k):
        return getattr(self._res, k)


_ms = vol._multi_start_fit


def _msf_below(am, v_, x_, nested=None, nested_alt=None, **kw):
    res_, info_ = _ms(am, v_, x_, nested, nested_alt, **kw)
    return _Below(res_, float(nested.loglikelihood) - 0.3), info_


vol._multi_start_fit = _msf_below
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fw = vol.garch_fit(r76, show=False)
finally:
    vol._multi_start_fit = _ms
ww = [str(w) for w in fw["warnings"] if str(w).startswith("WARNING") and "constant-variance model" in str(w)]
check("v2.12.9: a fit 0.3 below the nested model (forced) gets one WARNING with the gap (0.3) that says not to report the "
      "fit, its persistence or an LR against constant variance",
      len(ww) == 1 and ww[0].startswith("WARNING: this fit's log-likelihood is 0.3 below") and "Do not report this fit" in ww[0]
      and "an LR against constant variance" in ww[0], ww)
vol._multi_start_fit = lambda am, v_, x_, nested=None, nested_alt=None, **kw: (lambda rr: (_Below(rr[0], float(nested.loglikelihood) - 0.04), rr[1]))(
    _ms(am, v_, x_, nested, nested_alt, **kw))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fw2 = vol.garch_fit(r76, show=False)
finally:
    vol._multi_start_fit = _ms
check("v2.12.9 (review r1, S2-3): a fit 0.04 below the nested model, inside the old 0.05 band, now gets the WARNING with "
      "its gap", any(str(w).startswith("WARNING: this fit's log-likelihood is 0.04 below") for w in fw2["warnings"]),
      fw2["warnings"])
vol._multi_start_fit = lambda am, v_, x_, nested=None, nested_alt=None, **kw: (lambda rr: (_Below(rr[0], float(nested.loglikelihood) - 0.0005), rr[1]))(
    _ms(am, v_, x_, nested, nested_alt, **kw))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fw3 = vol.garch_fit(r76, show=False)
finally:
    vol._multi_start_fit = _ms


# review r3, S3-6: the tolerance of the WARNING pinned between 0.0009 and 0.002 (a mutant at 0.03 lived)
for _gap, _want in ((0.002, True), (0.0009, False)):
    vol._multi_start_fit = (lambda g: lambda am, v_, x_, nested=None, nested_alt=None, **kw: (lambda rr: (_Below(rr[0], float(nested.loglikelihood) - g),
                                                                                  rr[1]))(_ms(am, v_, x_, nested, nested_alt, **kw)))(_gap)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _fg = vol.garch_fit(r76, show=False)
    finally:
        vol._multi_start_fit = _ms
    _has = any("constant-variance model" in str(w) and str(w).startswith("WARNING") for w in _fg["warnings"])
    check(f"v2.12.9 (review r3, S3-6): a fit {_gap} below the nested model (forced) "
          + ("gets the WARNING" if _want else "gets no WARNING (the tolerance is 1e-3)"), _has == _want, _fg["warnings"])


class _BelowNC(_Below):
    convergence_flag = 1


vol._multi_start_fit = lambda am, v_, x_, nested=None, nested_alt=None, **kw: (lambda rr: (_BelowNC(rr[0], float(nested.loglikelihood) - 0.3), rr[1]))(
    _ms(am, v_, x_, nested, nested_alt, **kw))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fw4 = vol.garch_fit(r76, show=False)
finally:
    vol._multi_start_fit = _ms
check("v2.12.9 (review r1, S2-3): 0.0005 below (the tolerance is 1e-3) gets no "
      "WARNING; a fit that did not converge gets no WARNING of the nested model either (it is reported as not converged)",
      not any(str(w).startswith("WARNING") and "constant-variance model" in str(w) for w in fw3["warnings"])
      and not any(str(w).startswith("WARNING") and "constant-variance model" in str(w) for w in fw4["warnings"]) and not fw4["converged"],
      (fw3["warnings"], fw4["warnings"]))
# the switch below the nested model, with the fake GJR model (llf by the start's beta; the nested start has beta 0.01)


class _FakeNested:
    def __init__(self, llf):
        self.loglikelihood = llf
        self.params = pd.Series([0.0, 1.0, 8.0], index=["mu", "sigma2", "nu"])


fa = _FakeModel({0.5: -101.0, 0.9: -101.0, 0.01: -99.97}, -100.0)
ba, ia = vol._multi_start_fit(fa, "gjr", np.arange(10.0), nested=_FakeNested(-99.99), refine=True)
check("v2.12.9 (review r1, S2-3): the default 0.01 below the nested model and the nested start 0.03 above the default "
      "(under 0.05): the nested start is kept, below_nested_switch True, gap 0.03",
      ba.loglikelihood == -99.97 and ia["chosen"] == 2 and ia["below_nested_switch"] and abs(ia["gap"] - 0.03) < 1e-12
      and ia["default_below"] and ia["tried"] == 6, ia)   # 6 since v2.12.16: the default is below the nested model,
#                                                            so beta 0.5 and 0.9 are also tried with its mean and nu
fb = _FakeModel({0.5: -101.0, 0.9: -101.0, 0.01: -99.97}, -100.0)
bb_, ib = vol._multi_start_fit(fb, "gjr", np.arange(10.0), nested=_FakeNested(-100.5))
fc = _FakeModel({0.5: -101.0, 0.9: -101.0, 0.01: -99.97}, -100.0)
bc_, ic = vol._multi_start_fit(fc, "gjr", np.arange(10.0), nested=_FakeNested(-99.9995))
check("v2.12.9: above the nested model (or below it by less than 1e-3) the 0.05 rule stands: a start 0.03 higher does "
      "not replace the default (the numbers of v2.12.8)",
      bb_.loglikelihood == -100.0 and ib["chosen"] == -1 and not ib["below_nested_switch"]
      and bc_.loglikelihood == -100.0 and ic["chosen"] == -1 and not ic["below_nested_switch"], (ib, ic))


fe_ = _FakeModel({0.5: -101.0, 0.9: -99.975, 0.01: -99.98}, -100.0)
be_, ie_ = vol._multi_start_fit(fe_, "gjr", np.arange(10.0), nested=_FakeNested(-99.99))
check("v2.12.9 (review r2, S3-4): below the nested model the HIGHEST converged start is kept, not the nested one when "
      "another is higher (beta 0.9 at -99.975 against the nested start's -99.98)",
      be_.loglikelihood == -99.975 and ie_["chosen"] == 1 and ie_["below_nested_switch"], ie_)


class _FakeModelNC(_FakeModel):
    def fit(self, disp="off", show_warning=False, starting_values=None):
        if starting_values is None:
            self.calls.append(None)
            return _FakeRes(self.default_llf, 1, None)
        return super().fit(disp, show_warning, starting_values)


fd = _FakeModelNC({0.5: -101.0, 0.9: -101.0, 0.01: -100.2}, -99.5)
bd_, id_ = vol._multi_start_fit(fd, "gjr", np.arange(10.0), nested=_FakeNested(-100.0))
_ms_n = vol._multi_start_fit
vol._multi_start_fit = lambda am, v_, x_, nested=None, nested_alt=None, **kw: (lambda rr: (rr[0], dict(rr[1], default_below=True, gap=0.03,
                                                                                below_nested_switch=True)))(
    _ms_n(am, v_, x_, nested, **kw))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fsw = vol.garch_fit(r76, show=False)
finally:
    vol._multi_start_fit = _ms_n
check("v2.12.9 (review r1, S2-3): when the switch below the nested model happened, the NOTICE says why the start was kept "
      "with a gain under 0.05 (mutant notice_sem_razao)",
      any(str(w).startswith("NOTICE: the optimiser's default start stopped at a log-likelihood 0.03 below")
          and "below the constant-variance model nested in this one, so the higher start is kept even with a gain under 0.05"
          in str(w) for w in fsw["warnings"]), fsw["warnings"])
check("v2.12.9: K1 of v2.12.7 stands with the nested start: a default that did not converge and stopped above every "
      "converged start is kept, not converged, even when the converged starts are below the nested model",
      bd_.loglikelihood == -99.5 and bd_.convergence_flag == 1 and id_["chosen"] == -1
      and id_["default_failed_higher"] and not id_["below_nested_switch"], id_)
# _const_fit with arch's constant fit not converged (finite llf): no nested model, the NOTICE (review r1, S3-7)


class _Flag1:
    def __init__(self, res):
        self._res = res

    def __getattr__(self, k):
        return 1 if k == "convergence_flag" else getattr(self._res, k)


_am_real = _arch.arch_model


def _const_nc(*a, **k):
    m = _am_real(*a, **k)
    if k.get("vol") == "Constant":
        f0 = m.fit
        m.fit = lambda *aa, **kk: _Flag1(f0(*aa, **kk))
    return m


_rec_sv = {}


def _const_rec(*a, **k):
    m = _am_real(*a, **k)
    if k.get("vol") == "Constant":
        f0, d0 = m.fit, k.get("dist")
        _rec_sv.setdefault(d0, [])

        def _f(*aa, **kk):
            sv = kk.get("starting_values")
            _rec_sv[d0].append(None if sv is None else float(np.asarray(sv)[2]))
            return f0(*aa, **kk)
        m.fit = _f
    return m


_arch.arch_model = _const_rec
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vol._const_fit(r76.to_numpy(), "Constant", "t")
        vol._const_fit(r76.to_numpy(), "Constant", "skewt")
        vol._const_fit(r76.to_numpy(), "Constant", "normal")
finally:
    _arch.arch_model = _am_real
check("v2.12.9 (review r2, S2-1 and S3-4): _const_fit starts from arch's default and from nu = 499, 30, 100, 200 (t) and "
      "eta = 299, 30, 100 (skewed t); normal errors have no third parameter and one start. v2.12.13: on this series the "
      "refinement moves nu and eta (here; on the CI's Python 3.13 it did not move eta), and arch is then fitted once more "
      "from the refined point (inside arch's bounds); review r2 of v2.12.13: one more start from the sample moments "
      "(shape 10)",
      _rec_sv.get("t", [])[:6] == [None, 499.0, 30.0, 100.0, 200.0, 10.0] and len(_rec_sv.get("t", [])) in (6, 7)
      and all(2.05 <= v <= 500.0 for v in _rec_sv["t"][6:])
      and _rec_sv.get("skewt", [])[:5] == [None, 299.0, 30.0, 100.0, 10.0] and len(_rec_sv.get("skewt", [])) in (5, 6)
      and all(2.05 <= v <= 300.0 for v in _rec_sv["skewt"][5:])
      and len(_rec_sv.get("normal", [])) == 1, _rec_sv)
_arch.arch_model = _const_nc
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fnc = vol.garch_fit(r76, show=False)
finally:
    _arch.arch_model = _am_real
check("v2.12.9 (review r1, S3-7): an arch constant fit that did not converge (finite llf) is not used: const_llf None, "
      "3 starts, the NOTICE", fnc["const_llf"] is None and fnc["starts"]["tried"] == 3
      and any(str(w).startswith("NOTICE: the check against the constant-variance model") for w in fnc["warnings"]),
      fnc["warnings"])
# the NOTICE when arch's constant-variance fit fails
_am = _arch.arch_model


def _no_const(*a, **k):
    if k.get("vol") == "Constant":
        raise RuntimeError("forced")
    return _am(*a, **k)


_arch.arch_model = _no_const
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fx = vol.garch_fit(r76, show=False)
finally:
    _arch.arch_model = _am
check("v2.12.9: when arch's constant-variance fit fails, const_llf is None, 3 starts are tried (no nested start) and a "
      "NOTICE says the check could not be run", fx["const_llf"] is None and fx["starts"]["tried"] == 3
      and any(str(w).startswith("NOTICE: the check against the constant-variance model") for w in fx["warnings"]),
      fx["warnings"])
# the nested start itself (deterministic, whatever arch's optimiser does): the values passed to arch for the last start
# of a GJR-t are the constant fit's mu and nu, omega = 0.98 sigma2, alpha = beta = 0.01 and gamma = 0 (mutant
# aninhada_gamma_nao_zerado: with gamma left at the default fit's value the fit stayed at the lower optimum of v2.12.8
# in 5 of 120 GJR-t series with n 2500 and found a higher one in 3: claude/scripts/v2129/caso_gamma.log)
_seen = []
_amj = arch_model(r9 * f9["scale"], vol="GARCH", p=1, o=1, q=1, dist="t")
_fit0 = _amj.fit


def _rec(*a, **k):
    _seen.append(k.get("starting_values"))
    return _fit0(*a, **k)


_amj.fit = _rec
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _cf = arch_model(r9 * f9["scale"], vol="Constant", dist="t").fit(disp="off", show_warning=False)
    vol._multi_start_fit(_amj, "gjr", (r9 * f9["scale"]).to_numpy(), nested=_cf)
_sv = _seen[3]
check("v2.12.9: the nested start of a GJR-t is mu and nu of the constant fit, omega = 0.98 sigma2, alpha = beta = 0.01 "
      "and gamma = 0 (6 values, in arch's order; the last of the 4 starts in alpha and beta, before the starts in nu "
      "of v2.12.16)",
      len(_seen) >= 4 and _sv is not None and len(_sv) == 6
      and abs(_sv[0] - _cf.params["mu"]) < 1e-12 and abs(_sv[1] - 0.98 * _cf.params["sigma2"]) < 1e-12
      and _sv[2] == 0.01 and _sv[3] == 0.0 and _sv[4] == 0.01 and abs(_sv[5] - _cf.params["nu"]) < 1e-12,
      (_sv, dict(_cf.params)))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fe9 = vol.garch_fit(r9, vol="egarch", show=False)
check("v2.12.16: the EGARCH has the nested start and const_llf too (it had 9 starts and const_llf None until v2.12.15)",
      fe9["starts"]["tried"] in (10, 11) and fe9["const_llf"] is not None and fe9["llf"] >= fe9["const_llf"] - 1e-3,
      (fe9["starts"], fe9["const_llf"], fe9["llf"]))

# ------------------------------------------------------------------ v2.12.14: one name per error distribution
import arch as _arch14  # noqa: E402

_calls14 = []
_am14 = _arch14.arch_model


def _rec_am(*a, **k):
    _calls14.append(k.get("dist"))
    return _am14(*a, **k)


_arch14.arch_model = _rec_am
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fn_a = vol.garch_fit(r9, dist="StudentsT", show=False)
        n_a = len(_calls14)
        fn_b = vol.garch_fit(r9, dist="t", show=False)
finally:
    _arch14.arch_model = _am14
check("v2.12.14: garch_fit(dist='StudentsT') is garch_fit(dist='t'): the result says dist 't', every arch model is "
      "built with 't' in both calls, and the two fits have the same log-likelihood and parameters",
      fn_a["dist"] == "t" == fn_b["dist"] and n_a > 0 and set(_calls14) == {"t"} and fn_a["llf"] == fn_b["llf"]
      and fn_a["params"].equals(fn_b["params"]), (fn_a["dist"], set(_calls14), fn_a["llf"], fn_b["llf"]))
_dm14 = pd.DataFrame({"d": (np.arange(len(r9)) % 5 == 0).astype(float)}, index=getattr(r9, "index", None))
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fv14 = vol.garch_fit(r9, dist="StudentsT", variance_dummies=_dm14, show=False)
    _vd14 = fv14["dist"]
except Exception as e_:  # noqa: BLE001
    _vd14 = f"{type(e_).__name__}: {e_}"
check("v2.12.14: with variance_dummies, dist='StudentsT' is accepted as 't' (before, only the exact names 'normal' and "
      "'t' passed the check)", _vd14 == "t", _vd14)
try:
    vol.garch_fit(r9, dist="laplace", show=False)
    _bad14 = ""
except ValueError as e_:
    _bad14 = str(e_)
check("v2.12.14: a name arch does not have is refused at the top of garch_fit with the names it takes",
      "laplace" in _bad14 and "studentst" in _bad14, _bad14)

# ============================================================ v2.12.16: the tail shape, the EGARCH's nested model, k extreme
# returns in the asymmetry check, a QML parameter at its bound. The checks of the mechanism use fake fits that record
# every call (a check that depends on where arch stops changes with arch's version: lesson of v2.12.13); the end-to-end
# ones only require what holds wherever arch stops
import zlib as _zlib16  # noqa: E402
import arch as _arch16  # noqa: E402


class _Res16:
    def __init__(self, llf, flag, params):
        self.loglikelihood, self.convergence_flag, self.params = llf, flag, params


class _Model16:
    """A fake arch model: the default fit is `default` = (llf, flag, values); any other fit is rule(start) -> (llf,
    flag), with the starting values as its parameters. Every call is recorded."""
    def __init__(self, names, default, rule):
        self.names, self.default, self.rule, self.calls = list(names), default, rule, []

    def fit(self, disp="off", show_warning=False, starting_values=None):
        self.calls.append(None if starting_values is None else np.asarray(starting_values, float).copy())
        if starting_values is None:
            return _Res16(self.default[0], self.default[1], pd.Series(self.default[2], index=self.names, dtype=float))
        sv = pd.Series(np.asarray(starting_values, float), index=self.names)
        llf, flag = self.rule(sv)
        return _Res16(llf, flag, sv)


class _Nested16:
    def __init__(self, llf, **params):
        self.loglikelihood, self.params = llf, pd.Series(params, dtype=float)


_EG16 = ["mu", "omega", "alpha[1]", "gamma[1]", "beta[1]", "nu"]
_x16 = np.arange(1.0, 11.0)


def _safe16(f, *a, **kw):
    """f(*a, **kw), or the exception (a check then fails with a FAIL line instead of stopping the file)."""
    try:
        return f(*a, **kw)
    except Exception as ex:  # noqa: BLE001
        return ex


# --- VOL-19: an EGARCH default fit that "converged" at an absurd point (nu 2.05, alpha -700); the starts that take nu
# and the mean from it do not converge. The same starts are tried again on the nested fit's mean and nu
def _rule19(sv):
    if abs(sv["nu"] - 2.05) < 1e-9:
        return 1e9, 1
    ab = (round(float(sv["alpha[1]"]), 2), round(float(sv["beta[1]"]), 2))
    return {(0.01, 0.01): -99.5, (0.05, 0.97): -90.0}.get(ab, -95.0), 0


_n19 = _Nested16(-100.0, mu=0.02, sigma2=4.0, nu=7.5)
m19 = _Model16(_EG16, (-3600.0, 0, [0.1, 0.0, -700.0, 993.0, 0.5, 2.05]), _rule19)
r19 = _safe16(vol._multi_start_fit, m19, "egarch", _x16, nested=_n19, refine=True)
b19, i19 = r19 if isinstance(r19, tuple) else (None, {})
c19 = m19.calls
_ab16 = [(a_, b_) for b_ in (0.5, 0.8, 0.9, 0.97) for a_ in (0.05, 0.25)]
check("v2.12.16 (VOL-19), EGARCH, the default 'converged' 3500 below the nested model at nu 2.05 and the 8 starts built "
      "on it do not converge: the nested start (omega = 0.99 ln sigma2, alpha = beta = 0.01, gamma = 0, mu and nu of "
      "the nested fit) and then the 8 starts again with mu and nu of the nested fit and omega = (1 - beta) ln sigma2; "
      "18 tried, the highest converged one kept (llf -90, the start alpha 0.05 beta 0.97 on the nested fit), gap 3510; "
      "the 5 starts in nu that follow change nu alone in that fit",
      isinstance(r19, tuple) and len(c19) == 23 and i19["tried"] == 18 and b19.loglikelihood == -90.0
      and i19["chosen"] == 15 and i19["default_below"] and abs(i19["gap"] - 3510.0) < 1e-9 and i19["n_converged"] == 9
      and all(abs(c[5] - 2.05) < 1e-12 and c[0] == 0.1 for c in c19[1:9])
      and np.allclose(c19[9], [0.02, 0.99 * np.log(4.0), 0.01, 0.0, 0.01, 7.5], rtol=0, atol=1e-12)
      and all(np.allclose(c, [0.02, (1 - b_) * np.log(4.0), a_, 0.0, b_, 7.5], rtol=0, atol=1e-12)
              for c, (a_, b_) in zip(c19[10:18], _ab16))
      # the starts in nu are built on the fit KEPT (mutant forma_de_p0: on the default fit's parameters)
      and [float(c[5]) for c in c19[18:]] == [10.0, 30.0, 100.0, 499.0, 7.5]
      and all(np.allclose(c[:5], [0.02, 0.03 * np.log(4.0), 0.05, 0.0, 0.97], rtol=0, atol=1e-12) for c in c19[18:]),
      (r19 if not isinstance(r19, tuple) else i19, len(c19)))
m19b = _Model16(_EG16, (-3600.0, 0, [0.1, 0.0, -700.0, 993.0, 0.5, 2.05]), _rule19)
r19b = _safe16(vol._multi_start_fit, m19b, "egarch", _x16, nested=_n19)
check("v2.12.16: without refine=True (risk.var_garch's call) the EGARCH has neither the nested start nor those starts: "
      "9 fits, the default kept (as in v2.12.15)",
      isinstance(r19b, tuple) and len(m19b.calls) == 9 and r19b[1]["tried"] == 9 and r19b[1]["chosen"] == -1
      and r19b[0].loglikelihood == -3600.0 and r19b[1]["shape"]["tried"] == 0, r19b)
_tr16 = {}
for _tag, _llf0, _flag0 in (("0.0005 below", -100.0005, 0), ("0.002 below", -100.002, 0), ("not converged", -50.0, 1)):
    _m = _Model16(_EG16, (_llf0, _flag0, [0.1, 0.0, 0.1, 0.0, 0.9, 8.0]), lambda sv: (-200.0, 0))
    _r = _safe16(vol._multi_start_fit, _m, "egarch", _x16, nested=_n19, refine=True)
    _tr16[_tag] = _r[1]["tried"] if isinstance(_r, tuple) else _r
check("v2.12.16: the starts are tried again on the nested fit only when the default did not converge or stopped more "
      "than 0.001 below it (_NESTED_TOL): 10 fits with the default 0.0005 below, 18 with it 0.002 below, 18 when it "
      "did not converge", _tr16 == {"0.0005 below": 10, "0.002 below": 18, "not converged": 18}, _tr16)
m19g = _Model16(_EG16, (-100.01, 0, [0.1, 0.3, 0.1, 0.05, 0.8, 9.0]), lambda sv: (-150.0, 0))
r19g = _safe16(vol._multi_start_fit, m19g, "gjr", _x16, nested=_n19, refine=True)
check("v2.12.16, GJR with the default 0.01 below the nested model: beta 0.5 and 0.9 again with mu and nu of the nested "
      "fit and omega = sigma2 max(1 - alpha - beta, 0.01) (1.8 and 0.2 with sigma2 4), gamma 0; 6 tried",
      isinstance(r19g, tuple) and r19g[1]["tried"] == 6 and len(m19g.calls) >= 6
      and np.allclose(m19g.calls[4], [0.02, 1.8, 0.05, 0.0, 0.5, 7.5], rtol=0, atol=1e-12)
      and np.allclose(m19g.calls[5], [0.02, 0.2, 0.05, 0.0, 0.9, 7.5], rtol=0, atol=1e-12),
      (r19g if not isinstance(r19g, tuple) else r19g[1], m19g.calls[4:6]))

_rule_bn = lambda sv: ((-99.97, 0) if (round(float(sv["alpha[1]"]), 2), round(float(sv["beta[1]"]), 2)) == (0.01, 0.01)  # noqa: E731
                       else (-101.0, 0))
_bn16r = {}
for _rf in (True, False):
    _m = _Model16(_EG16, (-100.0, 0, [0.1, 0.0, 0.1, 0.0, 0.9, 7.5]), _rule_bn)
    _bn16r[_rf] = _safe16(vol._multi_start_fit, _m, "egarch", _x16, nested=_Nested16(-99.99, mu=0.02, sigma2=4.0, nu=7.5),
                          **({"refine": True} if _rf else {}))
check("v2.12.16, EGARCH with the default 0.01 below the nested model and the nested start 0.03 above the default "
      "(under 0.05): the nested start is kept and below_nested_switch is True, as for the GARCH since v2.12.9; "
      "without refine=True the default stays (v2.12.15)",
      all(isinstance(r_, tuple) for r_ in _bn16r.values()) and _bn16r[True][0].loglikelihood == -99.97
      and _bn16r[True][1]["below_nested_switch"] is True and _bn16r[True][1]["chosen"] == 8
      and abs(_bn16r[True][1]["gap"] - 0.03) < 1e-12
      and _bn16r[False][0].loglikelihood == -100.0 and _bn16r[False][1]["below_nested_switch"] is False, _bn16r)


# --- VOL-03: the starts in the tail shape alone, and the 0.05 rule on both sides
def _rule_shape(gain):
    def rule(sv):
        if sv["nu"] == 8.0:
            return -100.2, 0
        if sv["nu"] == 30.0:
            return -100.0 + gain, 0
        if sv["nu"] == 100.0:
            return 1e9, 1                 # not converged: never chosen, whatever its log-likelihood
        return -101.0, 0
    return rule


_sh16 = {}
for _g in (0.051, 0.049):
    _m = _Model16(_EG16, (-100.0, 0, [0.0, 0.1, 0.05, 0.0, 0.9, 8.0]), _rule_shape(_g))
    _sh16[_g] = (_safe16(vol._multi_start_fit, _m, "gjr", _x16, refine=True), _m)
(_bs, _is), _ms_ = _sh16[0.051] if isinstance(_sh16[0.051][0], tuple) else ((None, {"shape": {}}), _sh16[0.051][1])
check("v2.12.16 (VOL-03): a start in nu alone 0.051 above the fit kept replaces it: shape = {switch True, gap 0.051, "
      "param 'nu', from 8, to 30}, llf_best is the higher one, 'tried' stays 3 and the 4 starts in nu are counted "
      "apart; 'chosen' and 'default_below' still describe the starts in alpha and beta (the default); a start in nu "
      "that did not converge is not taken whatever its log-likelihood",
      _bs is not None and _bs.loglikelihood == -100.0 + 0.051 and _is["shape"]["switch"] is True
      and abs(_is["shape"]["gap"] - 0.051) < 1e-9 and _is["shape"]["from"] == 8.0 and _is["shape"]["to"] == 30.0
      and _is["shape"]["param"] == "nu" and _is["shape"]["tried"] == 4 and _is["tried"] == 3
      and _is["llf_best"] == -100.0 + 0.051 and _is["chosen"] == -1 and not _is["default_below"]
      and [float(c[5]) for c in _ms_.calls[3:]] == [10.0, 30.0, 100.0, 499.0], _is)
_r49 = _sh16[0.049][0]
check("v2.12.16: a start in nu alone only 0.049 above (within the optimiser's tolerance, 0.05) does not replace the fit: "
      "switch False, gap 0, from and to NaN, the default's log-likelihood",
      isinstance(_r49, tuple) and _r49[0].loglikelihood == -100.0 and _r49[1]["shape"]["switch"] is False
      and _r49[1]["shape"]["gap"] == 0.0 and np.isnan(_r49[1]["shape"]["from"]) and np.isnan(_r49[1]["shape"]["to"])
      and _r49[1]["shape"]["tried"] == 4 and _r49[1]["llf_best"] == -100.0, _r49)
_SK16 = ["mu", "omega", "alpha[1]", "beta[1]", "eta", "lambda"]
_nsk = _Nested16(-100.5, mu=0.02, sigma2=4.0, eta=12.0, **{"lambda": -0.4})
msk = _Model16(_SK16, (-100.0, 0, [0.0, 0.1, 0.05, 0.9, 50.0, -0.1]),
               lambda sv: ((-99.5, 0) if (sv["eta"], sv["lambda"], sv["alpha[1]"], sv["beta[1]"]) == (12.0, -0.4, 0.05, 0.9)
                           else (-101.0, 0)))
rsk = _safe16(vol._multi_start_fit, msk, "garch", _x16, nested=_nsk, refine=True)
check("v2.12.16, skewed t: the starts in eta alone are 10, 30, 100 and 299 with lambda as fitted, and one more has the "
      "eta AND the lambda of the nested constant fit (12 and -0.4), every other parameter as fitted; that one is 0.5 "
      "higher here and replaces the fit (param 'eta', from 50 to 12, 5 tried)",
      isinstance(rsk, tuple) and len(msk.calls) == 9
      and [(float(c[4]), float(c[5])) for c in msk.calls[4:]] == [(10.0, -0.1), (30.0, -0.1), (100.0, -0.1),
                                                                    (299.0, -0.1), (12.0, -0.4)]
      and all(np.array_equal(c[:4], [0.0, 0.1, 0.05, 0.9]) for c in msk.calls[4:])
      and rsk[1]["shape"] == {"tried": 5, "gap": 0.5, "switch": True, "param": "eta", "from": 50.0, "to": 12.0}
      and rsk[0].loglikelihood == -99.5, rsk if not isinstance(rsk, tuple) else (rsk[1]["shape"], msk.calls[4:]))
mnc = _Model16(_EG16, (-100.0, 1, [0.0, 0.1, 0.05, 0.0, 0.9, 8.0]), lambda sv: (-50.0, 1))
rnc = _safe16(vol._multi_start_fit, mnc, "gjr", _x16, refine=True)
mno = _Model16(_EG16[:5], (-100.0, 0, [0.0, 0.1, 0.05, 0.0, 0.9]), lambda sv: (-101.0, 0))
rno = _safe16(vol._multi_start_fit, mno, "gjr", _x16, refine=True)
check("v2.12.16: no start in the shape from a fit that did not converge (3 fits), nor with normal errors, which have "
      "no shape (param None)",
      isinstance(rnc, tuple) and len(mnc.calls) == 3 and rnc[1]["shape"]["tried"] == 0 and rnc[1]["shape"]["param"] == "nu"
      and isinstance(rno, tuple) and len(mno.calls) == 3 and rno[1]["shape"]["tried"] == 0
      and rno[1]["shape"]["param"] is None, (rnc, rno))

# --- the NOTICE of garch_fit when the start in the shape replaced the fit (forced: the text and its three numbers)
_rg16 = np.random.default_rng(21216)
_e16 = _rg16.standard_normal(900)
x16 = np.empty(900)
_h = 1.0
for _t in range(900):
    x16[_t] = np.sqrt(_h) * _e16[_t]
    _h = 0.05 + 0.15 * x16[_t] ** 2 + 0.80 * _h
x16 = pd.Series(x16[300:]).reset_index(drop=True)
_msf16 = vol._multi_start_fit
_nt16 = {}
for _sw in (True, False):
    vol._multi_start_fit = (lambda sw: lambda *a, **kw: (lambda rr: (rr[0], dict(rr[1], shape={
        "tried": 5, "gap": 0.12345 if sw else 0.0, "switch": sw, "param": "nu", "from": 12.3456, "to": 250.04})))(
            _msf16(*a, **kw)))(_sw)
    try:
        _f = _safe16(quiet, vol.garch_fit, x16, "garch", show=False)
    finally:
        vol._multi_start_fit = _msf16
    _nt16[_sw] = [w for w in _f["warnings"] if "tail shape alone" in w] if isinstance(_f, dict) else _f
check("v2.12.16: when a start in the shape replaced the fit, garch_fit prints one NOTICE with the gain (3 significant "
      "digits) and nu before and after (4): 'raised the log-likelihood by 0.123: nu went from 12.35 to 250 ('; none "
      "when it did not",
      isinstance(_nt16[True], list) and len(_nt16[True]) == 1
      and _nt16[True][0].startswith("NOTICE: a start in the tail shape alone raised the log-likelihood by 0.123: nu went "
                                    "from 12.35 to 250 (")
      and "The log-likelihood, AIC and BIC are those of the higher fit" in _nt16[True][0] and _nt16[False] == [], _nt16)


# --- VOL-19 end to end: the series where v2.12.15 reported alpha -700, gamma 993 and nu 2.05 as converged (arch 9.0;
# seed and index from claude/scripts/v21216/p0_vol10.py of the development repository, cell e97 n 750, series 7)
def _egarch_path16(z, beta=0.97, al=0.15, ga=-0.08, burn=500):
    lv = np.zeros(len(z))
    for t_ in range(1, len(z)):
        lv[t_] = al * (abs(z[t_ - 1]) - np.sqrt(2 / np.pi)) + ga * z[t_ - 1] + beta * lv[t_ - 1]
    return (np.exp(lv / 2) * z)[burn:]


_rg19 = np.random.default_rng(_zlib16.crc32(b"v21216:vol10:e97:750"))
for _ in range(8):
    x19 = _egarch_path16(_rg19.standard_t(6, 1250) * np.sqrt(4 / 6))
f19 = _safe16(quiet, vol.garch_fit, pd.Series(x19), "egarch", show=False)
_w19 = [w for w in f19["warnings"] if w.startswith("WARNING: this fit's log-likelihood")] if isinstance(f19, dict) else []
check("v2.12.16 (VOL-19) end to end, the series is the stored one (its sum to 1e-9) and the EGARCH now has const_llf; "
      "the fit is at or above the constant-variance model (within 0.001) or carries the WARNING that says it is "
      "below; and it is not the absurd point (|alpha| under 5 and nu above 2.06) unless that WARNING is there",
      isinstance(f19, dict) and abs(float(np.sum(x19)) - 6.6482157078) < 1e-9 and f19["const_llf"] is not None
      and np.isfinite(f19["const_llf"]) and (f19["llf"] >= f19["const_llf"] - 1e-3 or len(_w19) == 1)
      and ((abs(f19["params"]["coef"]["alpha[1]"]) < 5 and f19["params"]["coef"]["nu"] > 2.06) or len(_w19) == 1),
      f19 if not isinstance(f19, dict) else (f19["llf"], f19["const_llf"], dict(f19["params"]["coef"]), f19["warnings"]))


# --- const_llf of the EGARCH against an independent maximum of the constant-variance t model (scipy's t density
# and optimiser, no arch), and equal to the GARCH's on the same series (the nested model does not depend on vol)
def _t_const16(x, nu_max=500.0):
    from scipy.optimize import minimize

    def nll(th):
        return -np.sum(stats.t.logpdf(x, th[2], th[0], np.exp(th[1]) * np.sqrt((th[2] - 2) / th[2])))
    best = None
    for nu0 in (5.0, 30.0, 300.0, nu_max):
        o = minimize(nll, [x.mean(), 0.5 * np.log(x.var()), nu0], method="L-BFGS-B",
                     bounds=[(None, None), (None, None), (2.05, nu_max)])
        best = o if best is None or o.fun < best.fun else best
    return -float(best.fun)


_rc16 = np.random.default_rng(162).standard_t(5, 800) * 0.9 + 0.02
fce, fcg = (_safe16(quiet, vol.garch_fit, pd.Series(_rc16), v_, show=False) for v_ in ("egarch", "garch"))
_ref16 = _t_const16(_rc16)
check("v2.12.16: const_llf of an EGARCH-t is the maximum of the constant-variance t model (scipy, within 1e-3 on iid "
      "t(5) data, n 800) and the same number as the GARCH's on that series; the EGARCH fit is not below it",
      isinstance(fce, dict) and isinstance(fcg, dict) and fce["const_llf"] is not None
      and abs(fce["const_llf"] - _ref16) < 1e-3 and abs(fce["const_llf"] - fcg["const_llf"]) < 1e-9
      and (fce["llf"] >= fce["const_llf"] - 1e-3
           or any(w.startswith("WARNING: this fit's log-likelihood") for w in fce["warnings"])),
      (fce if not isinstance(fce, dict) else (fce["const_llf"], fce["llf"]), _ref16))

# --- VOL-13: the asymmetry check with the 2 and the 3 largest |z| (the decisions with a fake check; then the real one)
_g16 = np.random.default_rng(1613)
_z16 = _g16.standard_t(6, 2300) * np.sqrt(4 / 6)
xa16 = np.empty(2300)
_h = 1.0
for _t in range(2300):
    xa16[_t] = np.sqrt(_h) * _z16[_t]
    _h = 0.05 + (0.02 + 0.25 * (xa16[_t] < 0)) * xa16[_t] ** 2 + 0.80 * _h
xa16 = pd.Series(xa16[300:] / 50.0).reset_index(drop=True)         # SD about 0.02: the fit runs on 100 r
_wl16 = vol._lr_without_largest


def _fake_wl(ps, rec):
    def f(s, zr, mean, dist, k=1):
        rec.append(k)
        if ps[k - 1] is None:
            return None
        return {"label": 10, "value": 5.0, "z": -7.0, "lr": 1.0 + k, "p": ps[k - 1], "gamma": 0.1, "k": k,
                "labels": [10, 20, 30][:k], "values": [5.0, -4.0, 3.0][:k], "zs": [-7.0, 6.0, -5.0][:k]}
    return f


def _run_wl(ps):
    rec = []
    vol._lr_without_largest = _fake_wl(ps, rec)
    try:
        f = _safe16(quiet, vol.garch_fit, xa16, "garch", show=False)
    finally:
        vol._lr_without_largest = _wl16
    if not isinstance(f, dict):
        return dict(rec=rec, err=f, rej=False, on=[], nr=[], k=None, first=None, vals=None)
    a = f["asymmetry_lr"]
    ks = a.get("without_largest_k") or []
    return dict(rec=rec, rej=bool(a["p"] < 0.05) and f["scale"] == 100.0,
                on=[w for w in f["warnings"] if w.startswith("the asymmetry LR rests on")],
                nr=[w for w in f["warnings"] if "could not be run" in w],
                k=[None if c is None else c["k"] for c in ks], first=a.get("without_largest"),
                vals=None if not ks or ks[-1] is None else (ks[-1]["value"], ks[-1]["values"]))


w2, w3, w0, w1, wb = (_run_wl(p_) for p_ in ((0.01, 0.2, 0.9), (0.01, 0.01, 0.2), (0.01, 0.01, 0.01), (0.2, 0.9, 0.9),
                                             (0.05, 0.9, 0.9)))
check("v2.12.16 (VOL-13), the LR rejects and no longer does without the 2 largest |z|: the check stops at k = 2 (calls "
      "1, 2), one warning 'rests on 2 observations' names both (label, return in the units of r, z) and the LR without "
      "them; 'without_largest' is still the check of one and 'without_largest_k' has both",
      w2["rej"] and w2["rec"] == [1, 2] and w2["k"] == [1, 2] and w2["first"]["k"] == 1 and len(w2["on"]) == 1
      and w2["on"][0].startswith("the asymmetry LR rests on 2 observations: with the returns of the 2 largest |z| "
                                 "(10: 0.05, z = -7.0; 20: -0.04, z = 6.0) set to the sample mean, LR = 3.00, p = 0.2 (it was ")
      and w2["vals"] == (0.05, [0.05, -0.04]) and not w2["nr"], w2)
check("v2.12.16: it goes on to the 3 largest when the LR still rejects without 2 ('rests on 3 observations', the three "
      "named); when it rejects without 1, 2 and 3 there is no such warning and the three checks are kept",
      w3["rec"] == [1, 2, 3] and len(w3["on"]) == 1
      and "rests on 3 observations: with the returns of the 3 largest |z| (10: 0.05, z = -7.0; 20: -0.04, z = 6.0; "
          "30: 0.03, z = -5.0) set to the sample mean, LR = 4.00, p = 0.2 (it was " in w3["on"][0]
      and w0["rej"] and w0["rec"] == [1, 2, 3] and w0["on"] == [] and w0["nr"] == [] and w0["k"] == [1, 2, 3], (w3, w0))
check("v2.12.16: when the LR no longer rejects without the largest |z| alone the check stops there (one call) with "
      "the text of v2.12.3 ('rests on one observation'); p equal to alpha counts as not rejecting",
      w1["rec"] == [1] and len(w1["on"]) == 1 and w1["on"][0].startswith("the asymmetry LR rests on one observation: ")
      and "(10: 0.05, z = -7.0)" in w1["on"][0] and w1["k"] == [1]
      and wb["rec"] == [1] and len(wb["on"]) == 1 and "rests on one observation" in wb["on"][0], (w1, wb))
wn2, wna, wn1, wn3 = (_run_wl(p_) for p_ in ((0.01, None, 0.01), (None, None, None), (None, 0.2, 0.9), (None, 0.01, 0.01)))
check("v2.12.16: a check that could not be run is said, by its k ('for k = 2 of the largest |z|') when the others ran "
      "and still reject (also 'for k = 1' when only the first failed), with the text of v2.12.3 when none ran; when "
      "a later one ran and no longer rejects, its warning comes ('rests on 2 observations') and 'without_largest' is "
      "None",
      wn2["rec"] == [1, 2, 3] and len(wn2["nr"]) == 1 and "could not be run for k = 2 of the largest |z|" in wn2["nr"][0]
      and wn2["on"] == [] and wna["rec"] == [1, 2, 3] and len(wna["nr"]) == 1
      and "rests on one observation could not be run" in wna["nr"][0] and wna["on"] == [] and wna["first"] is None
      and wn1["rec"] == [1, 2] and len(wn1["on"]) == 1 and "rests on 2 observations" in wn1["on"][0]
      and wn1["first"] is None and wn1["nr"] == []
      and wn3["rec"] == [1, 2, 3] and len(wn3["nr"]) == 1 and wn3["on"] == []
      and "rests on a few observations could not be run for k = 1 of the largest |z|" in wn3["nr"][0], (wn2, wna, wn1, wn3))
# the real check: which observations are replaced, what it returns, and the GJR's two starts (mutant gf_wl_uma_partida)
_s16 = xa16 * 100.0 + np.where(np.arange(len(xa16)) % 5 == 0, 3.0, 0.0)     # mean well above the median
_zr16 = np.full(len(_s16), 0.1)
_zr16[[500, 700, 100, 300]] = [-9.0, 8.0, -7.0, np.nan]


class _P16:
    """An arch result with another log-likelihood, reported as converged."""
    def __init__(self, res, llf):
        self._r, self.loglikelihood, self.convergence_flag = res, llf, 0

    def __getattr__(self, k):
        return getattr(self._r, k)


def _real_wl(k, bump=None, zr=_zr16):
    seen, fits, orig = [], [], _arch16.arch_model

    def am_rec(y, *a, **kw):
        seen.append(np.asarray(y, float).copy())
        m = orig(y, *a, **kw)
        of = m.fit

        def fit(**fk):
            r = of(**fk)
            if bump is not None and len(fits) == 1:
                r = _P16(r, float(fits[0][1].loglikelihood) + 1.0)          # the GJR from arch's start: 1 above the GARCH
            elif bump is not None and len(fits) == 2:
                r = _P16(r, float(fits[0][1].loglikelihood) + 1.0 + bump)   # the GJR from the GARCH estimates
            fits.append((fk.get("starting_values"), r, kw.get("o")))
            return r
        m.fit = fit
        return m
    _arch16.arch_model = am_rec
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = _safe16(vol._lr_without_largest, _s16, pd.Series(zr), "Constant", "t", k=k)
    finally:
        _arch16.arch_model = orig
    return out, seen, fits


_pos16 = [500, 700, 100]
_okk = {}
for _k in (2, 3):
    _o, _seen, _ = _real_wl(_k)
    _p = _pos16[:_k]
    _okk[_k] = (len(_seen) == 2 and all(np.allclose(v[_p], float(_s16.mean()), rtol=0, atol=1e-12)
                                        and np.array_equal(np.delete(v, _p), np.delete(_s16.to_numpy(), _p)) for v in _seen)
                and (_o is None or (isinstance(_o, dict) and _o["k"] == _k and _o["labels"] == _p
                                    and _o["values"] == [float(_s16.iloc[i]) for i in _p]
                                    and _o["zs"] == [-9.0, 8.0, -7.0][:_k]
                                    and (_o["label"], _o["value"], _o["z"]) == (500, float(_s16.iloc[500]), -9.0))))
_zf16 = np.full(len(_s16), np.nan)
_zf16[[5, 6]] = [3.0, -2.0]
check("v2.12.16: _lr_without_largest with k = 2 and 3 sets exactly the k observations of the largest |z| (500, 700, 100, "
      "largest first; a NaN is never one of them) to the sample mean in both fits and returns them in that order with "
      "'label', 'value' and 'z' of the largest; None with fewer than k finite residuals or k = 0",
      _okk == {2: True, 3: True} and _safe16(vol._lr_without_largest, _s16, pd.Series(_zf16), "Constant", "t", k=3) is None
      and _safe16(vol._lr_without_largest, _s16, pd.Series(_zr16), "Constant", "t", k=0) is None, _okk)
_lr16 = {}
for _bump in (5.0, -5.0):
    _o, _, _fits = _real_wl(1, bump=_bump)
    _st = ([float(_fits[0][1].params[nm]) if nm in _fits[0][1].params.index else 0.0 for nm in _fits[1][1].params.index]
           if len(_fits) == 3 else None)
    _lr16[_bump] = (len(_fits) == 3 and [f_[2] for f_ in _fits] == [0, 1, 1] and _fits[0][0] is None
                    and _fits[1][0] is None and _st is not None and "gamma[1]" in _fits[1][1].params.index
                    and np.array_equal(np.asarray(_fits[2][0], float), np.asarray(_st))
                    and isinstance(_o, dict) and abs(_o["lr"] - (12.0 if _bump > 0 else 2.0)) < 1e-9,
                    _o if not isinstance(_o, dict) else _o["lr"], len(_fits))
check("v2.12.16 (mutant gf_wl_uma_partida): _lr_without_largest fits the GARCH, the GJR from arch's start and the GJR "
      "from the GARCH's estimates with gamma = 0 (three fits, the third's starting values are those), and the LR uses "
      "the higher of the two GJR fits: 12 when the second start is 5 above the first, 2 when it is 5 below (the first "
      "is 1 above the GARCH in both)", all(v[0] for v in _lr16.values()), _lr16)

# --- VOL-20: a variance parameter of the QML (variance_dummies) at its bound
x16b = x16 * 3.0                 # variance about 9: the bound of omega is relative to it
_D16 = np.zeros((len(x16), 1))
_D16[::5, 0] = 1.0
_mle16 = vol._garch_mle


def _mle_with(vals):
    def f(*a, **kw):
        out = list(_mle16(*a, **kw))
        th, names = np.array(out[0], float), list(out[4])
        for nm, v_ in vals.items():
            th[names.index(nm)] = v_
        out[0] = th
        return tuple(out)
    return f


def _bound_notes(vals):
    vol._garch_mle = _mle_with(vals)
    try:
        f = _safe16(quiet, vol.garch_fit, x16b, "garch", dist="normal", variance_dummies=_D16, show=False)
    finally:
        vol._garch_mle = _mle16
    return [w for w in f["warnings"] if "at the lower bound of the parameter space" in w] if isinstance(f, dict) else f


fq16 = _safe16(quiet, vol.garch_fit, x16b, "garch", dist="normal", variance_dummies=_D16, show=False)
_c16 = fq16["scale"] if isinstance(fq16, dict) else np.nan
_v16 = float(np.var(x16b.to_numpy() * _c16))
_bn = {k_: _bound_notes(v_) for k_, v_ in {
    "alpha 0": {"alpha[1]": 0.0}, "alpha 1e-6": {"alpha[1]": 1e-6}, "alpha 2e-6": {"alpha[1]": 2e-6},
    "alpha and beta 0": {"alpha[1]": 0.0, "beta[1]": 0.0}, "beta 0": {"beta[1]": 0.0},
    "omega 0.5e-6 var": {"omega": 0.5e-6 * _v16}, "omega 2e-6 var": {"omega": 2e-6 * _v16}}.items()}
_pq = fq16["params"]["coef"] if isinstance(fq16, dict) else {}
check("v2.12.16 (VOL-20): with variance_dummies, alpha or beta at or under 1e-6, or omega at or under 1e-6 of the "
      "variance, gets one NOTICE that names the parameters at the bound and only those (alpha alone; beta alone; "
      "'alpha[1], beta[1] are'; omega alone), and says that the standard errors, tests and intervals do not have "
      "their usual reading, with the measured 4% and 0.04% once each; none at 2e-6, nor in the interior fit of this "
      "series (variance above 5 and fitted without rescaling, so 1e-6 of the variance is not 1e-6)",
      isinstance(fq16, dict) and _c16 == 1.0 and _v16 > 5 and _pq["alpha[1]"] > 1e-3 and _pq["beta[1]"] > 1e-3 and _pq["omega"] * _c16 ** 2 > 1e-3 * _v16
      and not any("at the lower bound" in w for w in fq16["warnings"])
      and all(isinstance(v_, list) for v_ in _bn.values())
      and [len(_bn[k_]) for k_ in ("alpha 0", "alpha 1e-6", "alpha 2e-6", "alpha and beta 0", "beta 0",
                                   "omega 0.5e-6 var", "omega 2e-6 var")] == [1, 1, 0, 1, 1, 1, 0]
      and _bn["alpha 0"][0].startswith("NOTICE: alpha[1] is at the lower bound of the parameter space: the standard "
                                       "errors, tests and intervals of this fit (the regressor tests included)")
      and _bn["beta 0"][0].startswith("NOTICE: beta[1] is at the lower bound")
      and _bn["alpha and beta 0"][0].startswith("NOTICE: alpha[1], beta[1] are at the lower bound")
      and _bn["omega 0.5e-6 var"][0].startswith("NOTICE: omega is at the lower bound")
      and _bn["alpha 0"][0].count("up to 4%") == 1 and _bn["alpha 0"][0].count("against 0.04% in the others") == 1,
      (_bn, dict(_pq) if isinstance(fq16, dict) else fq16))
fnb = _safe16(quiet, vol.garch_fit, x16b, "garch", dist="normal", show=False)
check("v2.12.16: that NOTICE belongs to the QML with variance_dummies; arch's fit without them does not print it",
      isinstance(fnb, dict) and not any("at the lower bound of the parameter space" in w for w in fnb["warnings"]), fnb)


# --- VOL-03, replication: the maximum of a GARCH(1,1)-t over nu by an INDEPENDENT profile (scipy's t density, the
# variance recursion and arch's backcast written here, scipy's L-BFGS-B; no arch). The two series are #2 and #4 of the
# cell tn2500 of the measurement (GARCH, normal innovations, dist 't', n 2500; claude/scripts/v21216/c2/perfil_nu.py
# of the development repository): with arch 9.0 the fit of v2.12.15 stopped 0.2249 and 0.1967 below this profile
def _llf_t16(th, x, nu):
    mu, om, a, b = th
    e = x - mu
    e0 = x - x.mean()                      # arch computes the backcast once, on the residuals at the sample mean
    tau = min(75, len(e))
    w = 0.94 ** np.arange(tau)
    h = float(np.sum(e0[:tau] ** 2 * w / w.sum()))
    e2, s2 = h, np.empty(len(e))
    for t_ in range(len(e)):
        h = om + a * e2 + b * h
        s2[t_], e2 = h, e[t_] ** 2
    if not (np.all(np.isfinite(s2)) and s2.min() > 0):
        return -np.inf
    return float(np.sum(stats.t.logpdf(e, nu, 0.0, np.sqrt(s2 * (nu - 2) / nu))))


def _profile16(x, th0):
    from scipy.optimize import minimize
    top = -np.inf
    for nu in (3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40, 55, 75, 100, 140, 200, 300, 499):
        o = minimize(lambda th: min(-_llf_t16(th, x, nu), 1e300), th0, method="L-BFGS-B",
                     bounds=[(None, None), (1e-8, None), (0.0, 1.0), (0.0, 0.9999)])
        top = max(top, -float(o.fun))
    return top


_rgp = np.random.default_rng(_zlib16.crc32(b"v21216:vol03b:garch:normal:2500"))
_pr16 = []
for _i in range(5):
    _zp = _rgp.standard_normal(3000)
    _ep, _h = np.empty(3000), 0.05 / (1 - 0.08 - 0.90)
    for _t in range(3000):
        _ep[_t] = np.sqrt(_h) * _zp[_t]
        _h = 0.05 + 0.08 * _ep[_t] ** 2 + 0.90 * _h
    if _i not in (2, 4):
        continue
    _xp = 0.03 + _ep[500:]
    _fp = _safe16(quiet, vol.garch_fit, pd.Series(_xp), "garch", dist="t", show=False)
    if not isinstance(_fp, dict):
        _pr16.append(dict(err=_fp))
        continue
    _pc = _fp["params"]["coef"]
    _thp = np.array([_pc["mu"], _pc["omega"], _pc["alpha[1]"], _pc["beta[1]"]], float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _amp = arch_model(pd.Series(_xp), mean="Constant", dist="t", vol="GARCH", p=1, o=0, q=1)
        _cfp = vol._const_fit(pd.Series(_xp), "Constant", "t")
        _old = _safe16(vol._multi_start_fit, _amp, "garch", pd.Series(_xp), nested=_cfp,
                       nested_alt=getattr(_cfp, "unrefined", None))          # the call of v2.12.15: no start in nu
    _old_llf = float(_old[0].loglikelihood) if isinstance(_old, tuple) else np.nan
    _top = _profile16(_xp, _thp)
    _pr16.append(dict(i=_i, sum=float(_xp.sum()), scale=_fp["scale"], llf=_fp["llf"], top=_top, old=_old_llf,
                      ver=_llf_t16(_thp, _xp, float(_pc["nu"])) - _fp["llf"], nu=float(_pc["nu"]),
                      switch=_fp["starts"]["shape"]["switch"],
                      notice=sum("tail shape alone" in w for w in _fp["warnings"])))
check("v2.12.16 (VOL-03), replication on two stored series (sums to 1e-8; fitted without rescaling): the independent "
      "likelihood at the fitted parameters is the fit's log-likelihood to 1e-6 (so the profile and arch measure the "
      "same thing), and the fit is within 0.05 of the independent profile's maximum over nu, the gain a start must "
      "have to replace the fit (0.0000 on both with arch 9.0; 0.0156 on the second with arch 7.2, where the starts of "
      "v2.12.15 already stop that close and no start in nu replaces them)",
      len(_pr16) == 2 and all("err" not in d_ for d_ in _pr16)
      and all(abs(d_["sum"] - s_) < 1e-8 for d_, s_ in zip(_pr16, (3.5047003143, -22.9999167831)))
      and all(d_["scale"] == 1.0 and abs(d_["ver"]) < 1e-6 and d_["llf"] >= d_["top"] - 0.05 for d_ in _pr16), _pr16)
check("v2.12.16: the fit is never below the one from the starts of v2.12.15 alone (the same call without refine=True), "
      "and a NOTICE comes exactly when a start in nu replaced the fit",
      len(_pr16) == 2 and all("err" not in d_ and d_["llf"] >= d_["old"] - 1e-9 and d_["notice"] == int(d_["switch"])
                              for d_ in _pr16), _pr16)
_n_old = sum("err" not in d_ and d_["top"] - d_["old"] > 0.05 for d_ in _pr16)
check("v2.12.16: on at least one of the two series the starts of v2.12.15 alone stop more than 0.05 below the "
      f"independent profile ({_n_old} of 2 here; 2 of 2 with arch 9.0: 0.2249 and 0.1967), so the two checks above are "
      "not passed by a fit that was already at the maximum", _n_old >= 1,
      [(d_.get("top", np.nan) - d_.get("old", np.nan)) for d_ in _pr16])


# --- VOL-16, replication: the QML standard errors (variance_dummies) against a sandwich built from ANALYTIC scores
# written here (the recursion of the variance's derivatives, backcast included) and a Hessian by central differences
# of those scores, with two step sizes. statsmodels' approx_hess and approx_fprime, which the function uses, are not
# called. Normal QML on t(6) innovations, so that the sandwich and the inverse Hessian differ
def _scores16(th, r, D):
    k_, p_ = D.shape[1], len(th)
    mu, omega, alpha, beta, delta = th[0], th[1], th[2], th[3], th[4:4 + k_]
    e = r - mu
    tau = min(75, len(e))
    w = 0.94 ** np.arange(tau)
    w = w / w.sum()
    bc, dbc = float(np.sum(e[:tau] ** 2 * w)), float(-2 * np.sum(e[:tau] * w))
    pe2, ps2, dpe2 = bc, bc, dbc
    dps2 = np.zeros(p_)
    dps2[0] = dbc
    S = np.zeros((len(r), p_))
    exo = D @ delta
    for t_ in range(len(r)):
        s2 = omega + exo[t_] + alpha * pe2 + beta * ps2
        d = beta * dps2
        d[0] += alpha * dpe2
        d[1] += 1.0
        d[2] += pe2
        d[3] += ps2
        d[4:4 + k_] += D[t_]
        S[t_] = (-0.5 / s2 + 0.5 * e[t_] ** 2 / s2 ** 2) * d
        S[t_, 0] += e[t_] / s2
        pe2, dpe2, ps2, dps2 = e[t_] ** 2, -2 * e[t_], s2, d
    return S


def _ref_se16(th, r, D, se0, f):
    S = _scores16(th, r, D)
    H = np.zeros((len(th), len(th)))
    for j in range(len(th)):
        h = f * max(abs(th[j]), se0[j], 1e-8)
        up, dn = th.copy(), th.copy()
        up[j] += h
        dn[j] -= h
        H[:, j] = (_scores16(up, r, D).sum(0) - _scores16(dn, r, D).sum(0)) / (2 * h)
    Hi = np.linalg.inv(-0.5 * (H + H.T))
    return np.sqrt(np.diag(Hi @ (S.T @ S) @ Hi)), np.sqrt(np.diag(Hi)), S.sum(0)


_rq16 = np.random.default_rng(1616)
_zq = _rq16.standard_t(6, 1300) * np.sqrt(4 / 6)
_mon = (np.arange(1300) % 5 == 0).astype(float)
_eq, _h = np.empty(1300), 4.0
for _t in range(1300):
    _h = 0.20 + 0.20 * _mon[_t] + 0.10 * (_eq[_t - 1] ** 2 if _t else 4.0) + 0.84 * _h      # SD about 2: no rescaling
    _eq[_t] = np.sqrt(_h) * _zq[_t]
xq16, Dq16 = pd.Series(0.03 + _eq[300:]), _mon[300:, None]
fq2 = _safe16(quiet, vol.garch_fit, xq16, "garch", dist="normal", variance_dummies=Dq16, show=False)
if isinstance(fq2, dict):
    _thq = fq2["params"]["coef"].to_numpy(float)
    _seq = fq2["params"]["se"].to_numpy(float)
    _r1, _cl1, _g1 = _ref_se16(_thq, xq16.to_numpy(), Dq16, _seq, 1e-4)
    _r2, _, _ = _ref_se16(_thq, xq16.to_numpy(), Dq16, _seq, 3e-5)
    _q16 = dict(scale=fq2["scale"], rel=float(np.max(np.abs(_seq / _r1 - 1))), agree=float(np.max(np.abs(_r2 / _r1 - 1))),
                foc=float(np.max(np.abs(_g1 * _seq))), classic=float(np.max(np.abs(_cl1 / _r1 - 1))),
                interior=bool(_thq[2] > 1e-3 and _thq[3] > 1e-3 and _thq[1] > 1e-3 * xq16.var()),
                names=list(fq2["params"].index), bound=sum("at the lower bound" in w for w in fq2["warnings"]))
else:
    _q16 = dict(err=fq2)
check("v2.12.16 (VOL-16), replication: at an interior optimum of the QML with a regressor in the variance (normal "
      "likelihood, t(6) innovations, n 1000, fitted without rescaling) the analytic scores sum to zero (under 0.01 "
      "standard errors of each parameter), and the standard errors of garch_fit are within 0.2% of a sandwich built "
      "from analytic scores (two step sizes of its Hessian agree to 0.05%; measured 0.04% over 64 interior fits); "
      "that reference differs from the inverse Hessian alone by more than 5%, so the check tells them apart; no "
      "NOTICE of a parameter at its bound",
      "err" not in _q16 and _q16["scale"] == 1.0 and _q16["names"] == ["mu", "omega", "alpha[1]", "beta[1]", "delta[0]"]
      and _q16["interior"] and _q16["foc"] < 0.01 and _q16["rel"] < 2e-3 and _q16["agree"] < 5e-4
      and _q16["classic"] > 0.05 and _q16["bound"] == 0, _q16)


# --- TST-01 (mutant neighbour_best of v2.12.13): the inner search of _refine_shape also starts from the solution at the
# NEAREST shape already evaluated, not from the best one. Every inner minimisation is recorded, and the outer search is
# replaced by one that evaluates the profile at nu = 6, 200, 150, 7 and 40 in that order: on t(8) data the best shape so
# far is then 6 or 7 while the nearest (in log shape) to 150 is 200 and to 40 is 150 (in Brent's own path the two
# coincided at every shape, which is why the mutant lived)
import scipy.optimize as _so16  # noqa: E402

_xn16 = np.random.default_rng(1601).standard_t(8, 500) * 1.1 + 0.05
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _amn = arch_model(pd.Series(_xn16), mean="Constant", dist="t", vol="Constant")
    _bn16 = _amn.fit(disp="off", show_warning=False)
_rec_n, _min16, _msc16 = [], _so16.minimize, _so16.minimize_scalar
_NU16 = (6.0, 200.0, 150.0, 7.0, 40.0)


def _min_rec(fun, x0, args=(), **kw):
    o = _min16(fun, x0, args=args, **kw)
    if kw.get("method") == "L-BFGS-B" and len(args) == 1:
        _rec_n.append((float(np.log(args[0])), np.asarray(x0, float).copy(), float(o.fun), np.asarray(o.x, float).copy()))
    return o


def _scalar_drive(prof, bounds=None, method=None, options=None):
    for nu_ in _NU16:
        prof(float(np.log(nu_)))


_so16.minimize, _so16.minimize_scalar = _min_rec, _scalar_drive
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _rf16 = _safe16(vol._refine_shape, _amn, _bn16, "nu")
finally:
    _so16.minimize, _so16.minimize_scalar = _min16, _msc16
_groups, _sol, _bad, _differ, _later = [], {}, 0, 0, 0
for _u, _x0, _fun, _x in _rec_n:
    if _groups and _groups[-1][0] == _u:
        _groups[-1][1].append((_x0, _fun, _x))
    else:
        _groups.append((_u, [(_x0, _fun, _x)]))
for _u, _calls in _groups:
    if _sol:
        _later += 1
        _near = min(_sol, key=lambda v: abs(v - _u))
        _best = min(_sol, key=lambda v: _sol[v][0])
        _bad += not (len(_calls) == 2 and np.array_equal(_calls[1][0], _sol[_near][1]))
        _differ += not np.array_equal(_sol[_near][1], _sol[_best][1])
    _b = min(_calls, key=lambda c: c[1])
    _sol[_u] = (_b[1], _b[2])
check("v2.12.16 (TST-01): at every shape after the first, _refine_shape runs the inner search twice, from arch's point "
      "and from the solution at the nearest shape already evaluated (in log shape); with the profile evaluated at nu "
      f"6, 200, 150, 7, 40, that nearest solution is not the best one so far at {_differ} of the {_later} later shapes "
      "(at least 2: at 150 and at 40), so starting from the best so far would not pass",
      not isinstance(_rf16, Exception) and [round(float(np.exp(g_[0])), 6) for g_ in _groups] == list(_NU16)
      and _later == 4 and _bad == 0 and _differ >= 2, (type(_rf16).__name__, _later, _bad, _differ))

# --- TST-05: four significant figures in the printed tables, and the verdict of the asymmetry LR under a change of unit
check("v2.12.16 (TST-05): the tables of garch_fit and news_impact print four significant figures (1.235e-05, not "
      "1.23e-05; 0.0001235; 1234 for 1234.4); text and non-finite values pass through",
      vol._fmt_sig(1.23456e-5) == "1.235e-05" and vol._fmt_sig(0.000123456) == "0.0001235"
      and vol._fmt_sig(np.float64(1234.4)) == "1234" and vol._fmt_sig("x") == "x" and vol._fmt_sig(float("nan")) == "nan")


def _serie_t05(seed, n=1000):
    g = np.random.default_rng(seed)
    z = g.standard_t(6, n + 300) * np.sqrt(4 / 6)
    x, h = np.empty(n + 300), 2.5
    for t_ in range(n + 300):
        x[t_] = np.sqrt(h) * z[t_]
        h = 0.05 + 0.08 * x[t_] ** 2 + 0.90 * h
    return x[300:]


# seeds from claude/scripts/v21216/c2/busca_tst05.py of the development repository: on symmetric GARCH-t(6) data the LR
# rejects without a wide margin on one (LR 5.14, p 0.023 with arch 9.0) and does not on the other (LR 0.39, p 0.53)
_t05 = {}
for _seed in (162127, 162001):
    _xs = _serie_t05(_seed)
    _t05[_seed] = [(lambda f_: None if not isinstance(f_, dict) else
                    (f_["scale"], f_["asymmetry_lr"]["lr"], f_["asymmetry_lr"]["p"],
                     sum("rests on" in w for w in f_["warnings"]),
                     sum(w.startswith("asymmetry omitted") for w in f_["warnings"])))(
                         _safe16(quiet, vol.garch_fit, pd.Series(_xs * k_), "garch", show=False)) for k_ in (1.0, 0.01, 4.0)]
check("v2.12.16 (TST-05): the verdict of the asymmetry LR does not depend on the unit of the returns, on a series where "
      "it rejects without a wide margin (p between 0.005 and 0.045) and on one where it does not (p above 0.1): in "
      "decimals (fitted on 100 r) and times 4, the LR within 1e-3, the same side of 5%, and the same warnings about "
      "it ('asymmetry omitted', 'rests on')",
      all(v_ is not None for r_ in _t05.values() for v_ in r_)
      and [r_[1][0] for r_ in _t05.values()] == [100.0, 100.0]
      and 0.005 < _t05[162127][0][2] < 0.045 and _t05[162001][0][2] > 0.1
      and all(abs(v_[1] - r_[0][1]) < 1e-3 and (v_[2] < 0.05) == (r_[0][2] < 0.05) and v_[3:] == r_[0][3:]
              for r_ in _t05.values() for v_ in r_[1:])
      and _t05[162127][0][4] == 1 and _t05[162001][0][4] == 0, _t05)
# ============================================================ v2.12.16, review r1: the checks its mutants asked for
# (claude/revisao-v2.12.16-r1.md of the development repository, F2, F4 and F6)
# --- F2.1: the p of the real _lr_without_largest is the chi-square(1) tail of its LR, whatever k
_fr1 = _safe16(quiet, vol.garch_fit, x16, "garch", show=False)
_wr1 = {k_: _safe16(vol._lr_without_largest, x16, _fr1["std_resid"], "Constant", "t", k=k_) for k_ in (1, 2, 3)} \
    if isinstance(_fr1, dict) else {}
check("review r1 (F2): the p of _lr_without_largest is the chi-square(1) tail of its LR for k = 1, 2 and 3 (it is the "
      "p that stops the loop and is printed), with an LR above 0.01 in at least one of k = 2 and 3 (at an LR of 0 every "
      "degree of freedom gives p = 1)",
      len(_wr1) == 3 and all(isinstance(v_, dict) and abs(v_["p"] - float(stats.chi2.sf(v_["lr"], 1))) < 1e-12 and v_["k"] == k_
                             for k_, v_ in _wr1.items())
      and max(_wr1[2]["lr"], _wr1[3]["lr"]) > 0.01,
      {k_: (v_["lr"], v_["p"]) if isinstance(v_, dict) else v_ for k_, v_ in _wr1.items()})

# --- F2.2: const_llf of an EGARCH in the units of r when the series is rescaled
fce_s = _safe16(quiet, vol.garch_fit, pd.Series(_rc16 * 0.01), "egarch", show=False)
check("review r1 (F2): const_llf of an EGARCH is in the units of r: the same series times 0.01 is rescaled by "
      "garch_fit and its const_llf is higher by n ln 100, to 1e-3",
      isinstance(fce, dict) and isinstance(fce_s, dict) and fce_s["scale"] != 1.0 and fce_s["const_llf"] is not None
      and abs(fce_s["const_llf"] - fce["const_llf"] - len(_rc16) * np.log(100.0)) < 1e-3,
      (fce_s if not isinstance(fce_s, dict) else (fce_s["scale"], fce_s["const_llf"]), fce["const_llf"] if isinstance(fce, dict) else fce))

# --- F2.3 and F2.4: the bound NOTICE under rescaling, and never for gamma
x16c = x16b * 0.001


def _bound_notes_on(x_, v_name, vals):
    vol._garch_mle = _mle_with(vals)
    try:
        f = _safe16(quiet, vol.garch_fit, x_, v_name, dist="normal", variance_dummies=_D16, show=False)
    finally:
        vol._garch_mle = _mle16
    return [w for w in f["warnings"] if "at the lower bound of the parameter space" in w] if isinstance(f, dict) else f


fq16c = _safe16(quiet, vol.garch_fit, x16c, "garch", dist="normal", variance_dummies=_D16, show=False)
_c16c = fq16c["scale"] if isinstance(fq16c, dict) else np.nan
_v16c = float(np.var(x16c.to_numpy() * _c16c))
_bnc = {k_: _bound_notes_on(x16c, "garch", {"omega": m_ * _v16c}) for k_, m_ in (("0.5e-6", 0.5e-6), ("2e-6", 2e-6))}
check("review r1 (F2): the bound of omega is relative to the variance of the series as fitted: the series in units of "
      "0.001 is rescaled (scale above 1), and omega at 0.5e-6 of the rescaled variance gets the NOTICE, at 2e-6 none "
      "(with the variance of the series as given, about 1e-5, neither would)",
      _c16c > 1.0 and float(np.var(x16c.to_numpy())) < 1e-4 and _v16c > 1e-2
      and isinstance(_bnc["0.5e-6"], list) and len(_bnc["0.5e-6"]) == 1 and _bnc["0.5e-6"][0].startswith("NOTICE: omega is at")
      and _bnc["2e-6"] == [], (_c16c, _v16c, _bnc))
_bng = {k_: _bound_notes_on(x16b, "gjr", v_) for k_, v_ in (("gamma -0.05", {"gamma[1]": -0.05}), ("gamma 0", {"gamma[1]": 0.0}),
                                                             ("gamma 0, alpha 0", {"gamma[1]": 0.0, "alpha[1]": 0.0}))}
check("review r1 (F2): the NOTICE never names gamma, which has no lower bound at 0 in a GJR: none with gamma at -0.05 "
      "or at 0 and the others interior; with alpha at 0 too it names alpha[1] alone",
      _bng["gamma -0.05"] == [] and _bng["gamma 0"] == [] and isinstance(_bng["gamma 0, alpha 0"], list)
      and len(_bng["gamma 0, alpha 0"]) == 1 and _bng["gamma 0, alpha 0"][0].startswith("NOTICE: alpha[1] is at the lower bound"),
      _bng)

# --- F2.5 and F2.6: the NOTICE of the shape with a skewed t names eta
vol._multi_start_fit = lambda *a, **kw: (lambda rr: (rr[0], dict(rr[1], shape={
    "tried": 5, "gap": 0.12345, "switch": True, "param": "eta", "from": 12.3456, "to": 250.04})))(_msf16(*a, **kw))
try:
    _fe = _safe16(quiet, vol.garch_fit, x16, "garch", dist="skewt", show=False)
finally:
    vol._multi_start_fit = _msf16
_ne = [w for w in _fe["warnings"] if "tail shape alone" in w] if isinstance(_fe, dict) else _fe
check("review r1 (F2): with a skewed t the NOTICE of the shape names eta ('eta went from 12.35 to 250 (', 'nearly "
      "flat in eta') and not nu",
      isinstance(_ne, list) and len(_ne) == 1 and "raised the log-likelihood by 0.123: eta went from 12.35 to 250 (" in _ne[0]
      and "nearly flat in eta" in _ne[0] and "nu" not in _ne[0].replace("numbers", ""), _ne)

# --- F2.7, F2.8, F4 and a mutant of the shape's "tried": a start in alpha and beta wins first (the nested one, whose
# nu is not the default's), then two starts in the shape are above it and one raises
_G16 = ["mu", "omega", "alpha[1]", "beta[1]", "nu"]


def _rule_r1(sv):
    if (round(float(sv["alpha[1]"]), 2), round(float(sv["beta[1]"]), 2)) != (0.01, 0.01):
        return -100.5, 0
    nu_ = round(float(sv["nu"]), 1)
    if nu_ == 30.0:
        raise RuntimeError("a start in the shape that fails")
    return {7.5: -99.0, 10.0: -98.8, 100.0: -98.5, 499.0: -98.7}[nu_], 0


m_r1 = _Model16(_G16, (-100.0, 0, [0.1, 0.1, 0.1, 0.8, 5.0]), _rule_r1)
r_r1 = _safe16(vol._multi_start_fit, m_r1, "garch", _x16, nested=_Nested16(-101.0, mu=0.02, sigma2=4.0, nu=7.5), refine=True)
b_r1, i_r1 = r_r1 if isinstance(r_r1, tuple) else (None, {})
_sh1 = i_r1.get("shape", {})
check("review r1 (F2, F4): the nested start (nu 7.5) wins by 1.0 over the default (nu 5), then the starts in nu at 10 "
      "(+0.2), 100 (+0.5) and 499 (+0.3) are above it and the one at 30 raises: the fit kept is the highest (nu 100), "
      "shape = tried 5 (the failed start counts), gap 0.5, from 7.5 (the fit kept, not the default's 5), to 100; "
      "'gap' of the starts is 1.0, the gain before the shape, and the two gaps add up to llf_best - llf_default",
      b_r1 is not None and b_r1.loglikelihood == -98.5 and float(b_r1.params["nu"]) == 100.0
      and _sh1.get("tried") == 5 and _sh1.get("switch") is True and abs(_sh1.get("gap", 0) - 0.5) < 1e-12
      and _sh1.get("from") == 7.5 and _sh1.get("to") == 100.0 and i_r1.get("chosen") == len(vol._STARTS["garch"])
      and abs(i_r1.get("gap", 0) - 1.0) < 1e-12 and i_r1.get("default_below") is True
      and abs(i_r1["gap"] + _sh1["gap"] - (i_r1["llf_best"] - i_r1["llf_default"])) < 1e-12,
      r_r1 if not isinstance(r_r1, tuple) else i_r1)

# --- review r2 (R2-2): 'gap' is 0 when the default is kept (chosen -1) although a start in the shape then wins, and
# when the default did not converge
def _rule_r2(sv):
    if (round(float(sv["alpha[1]"]), 2), round(float(sv["beta[1]"]), 2)) != (0.1, 0.8):
        return -100.5, 0
    return {5.0: -100.0, 10.0: -99.4}.get(round(float(sv["nu"]), 1), -100.2), 0


r_r2a = _safe16(vol._multi_start_fit, _Model16(_G16, (-100.0, 0, [0.1, 0.1, 0.1, 0.8, 5.0]), _rule_r2), "garch", _x16, refine=True)
r_r2b = _safe16(vol._multi_start_fit, _Model16(_G16, (-120.0, 1, [0.1, 0.1, 0.1, 0.8, 5.0]), lambda sv: (-100.5, 0)), "garch", _x16, refine=True)
i_r2a, i_r2b = (r_[1] if isinstance(r_, tuple) else {} for r_ in (r_r2a, r_r2b))
check("review r2 (R2-2): the default is kept (every start in alpha and beta is lower) and the start in nu at 10 wins "
      "by 0.6: chosen -1, 'gap' 0 (not 0.6), default_below False, shape gap 0.6; a default that did not converge "
      "(stopped at -120) replaced by a converged start at -100.5: 'gap' 0, not 19.5, and default_below False",
      i_r2a.get("chosen") == -1 and i_r2a.get("gap") == 0.0 and i_r2a.get("default_below") is False
      and abs(i_r2a.get("shape", {}).get("gap", 0) - 0.6) < 1e-12 and i_r2a.get("llf_best") == -99.4
      and i_r2b.get("chosen", -1) >= 0 and i_r2b.get("gap") == 0.0 and i_r2b.get("default_below") is False
      and i_r2b.get("llf_best") == -100.5,
      (i_r2a, i_r2b))

# --- F6: the GED, whose shape arch also calls nu, gets no start in the shape (not measured); the t does
_ged = {}
for _d in ("ged", "t"):
    _am = _arch16.arch_model(x16, mean="Constant", vol="GARCH", p=1, o=0, q=1, dist=_d)
    _r = _safe16(vol._multi_start_fit, _am, "garch", x16.to_numpy(), refine=True)
    _ged[_d] = _r[1]["shape"] if isinstance(_r, tuple) else _r
_fged = _safe16(quiet, vol.garch_fit, x16, "garch", dist="ged", show=False)
check("review r1 (F6): with GED errors no start in the shape is tried (param None, tried 0, also through garch_fit) "
      "although arch names its shape nu; with t errors param is 'nu' and 4 or 5 starts are tried",
      isinstance(_ged["ged"], dict) and _ged["ged"]["param"] is None and _ged["ged"]["tried"] == 0
      and isinstance(_ged["t"], dict) and _ged["t"]["param"] == "nu" and _ged["t"]["tried"] in (4, 5)
      and isinstance(_fged, dict) and _fged["starts"]["shape"]["tried"] == 0 and "nu" in _fged["params"]["coef"].index,
      _ged)

# --- a mutant of the reviewer's: the EGARCH's skewness warning at an n under 1000
f_ske9 = _safe16(quiet, vol.garch_fit, x_sk[:900], "egarch", show=False)
check("review r1 (F2): the EGARCH's skewness warning does not depend on n: with 900 returns of the skewed series "
      "(p below 0.05) it is printed once",
      isinstance(f_ske9, dict) and f_ske9["std_resid_skew"]["p"] < 0.05 and sum("standardized residuals are skewed" in w for w in f_ske9["warnings"]) == 1,
      f_ske9["std_resid_skew"] if isinstance(f_ske9, dict) else f_ske9)


# ================================================================ v2.12.17: stylized_facts prints the detectable AR(1) coefficient
# RESP-03 of the backlog: when the robust Ljung-Box does not reject, power_note gives (z_{1-alpha/2} + z_0.80) x the HC3
# SE of the AR(1) slope and "ar1_mde" holds it. Reference: statsmodels OLS HC3 (not the function's numpy).
_r17 = np.random.default_rng(2121705)
_e17 = _r17.standard_normal(1000)
_x17 = _e17[200:].copy()   # white noise (review r1: the former loop was an AR(1) with phi = 0, the same series)
_sf17 = quiet(vol.stylized_facts, _x17, show=False)
_txt17 = shown(vol.stylized_facts, _x17)
_m17 = _sf17["ljung_box_robust"].get("ar1_mde") or {}
_ref17 = sm.OLS(_x17[1:], sm.add_constant(_x17[:-1])).fit(cov_type="HC3")
_z17 = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
check("v2.12.17 stylized_facts: robust Ljung-Box does not reject; 'ar1_mde' has coef and HC3 SE equal to statsmodels "
      "OLS HC3 to 1e-10 and mde = (z_0.975 + z_0.80) x SE",
      _sf17["ljung_box_robust"]["p"] >= 0.05 and abs(_m17.get("coef", np.nan) - _ref17.params[1]) < 1e-10
      and abs(_m17.get("se", np.nan) / _ref17.bse[1] - 1) < 1e-10
      and abs(_m17.get("mde", np.nan) - _z17 * _ref17.bse[1]) < 1e-10, (_sf17["ljung_box_robust"]["p"], _m17))
check("v2.12.17 stylized_facts prints the note with the number as stored (3 significant digits), about 80% power, the "
      "test it belongs to and the measured 73% to 81%",
      "Note: " + _sf17["ljung_box_robust"]["power_note"] in _txt17
      and f"= {_m17.get('mde', np.nan):.3g} (" in _sf17["ljung_box_robust"]["power_note"]
      and all(s in _sf17["ljung_box_robust"]["power_note"] for s in (
          "about 80% power at level 0.05", "the t test of that coefficient", "73% to 81%",
          "it says nothing about the power of the Ljung-Box")), _sf17["ljung_box_robust"]["power_note"][-300:])
_sf17b = quiet(vol.stylized_facts, _x17, alpha=0.01, show=False)
_m17b = _sf17b["ljung_box_robust"].get("ar1_mde") or {}
check("v2.12.17 (review r1) stylized_facts passes its alpha to the note: at alpha 0.01 the number is "
      "(z_0.995 + z_0.80) / (z_0.975 + z_0.80) times the one at 0.05, the note says 'at level 0.01', and the estimate "
      "printed is the coefficient, not the SE",
      abs(_m17b.get("mde", np.nan) / _m17.get("mde", np.nan)
          - (stats.norm.ppf(0.995) + stats.norm.ppf(0.8)) / (stats.norm.ppf(0.975) + stats.norm.ppf(0.8))) < 1e-10
      and "at level 0.01 is" in _sf17b["ljung_box_robust"]["power_note"]
      and f"estimate {_m17.get('coef', np.nan):.3g})" in _sf17["ljung_box_robust"]["power_note"]
      and f"(HC3) {_m17.get('se', np.nan):.3g};" in _sf17["ljung_box_robust"]["power_note"], (_m17b, _m17))
_ar17 = np.empty(1000)
_ar17[0] = 0.0
_ea = np.random.default_rng(2121706).standard_normal(1000)
for _t in range(1, 1000):
    _ar17[_t] = 0.4 * _ar17[_t - 1] + _ea[_t]
_sfa = quiet(vol.stylized_facts, _ar17[200:], show=False)
check("v2.12.17 stylized_facts: when the robust Ljung-Box rejects (AR(1) 0.4), power_note is '' and 'ar1_mde' is None",
      _sfa["ljung_box_robust"]["p"] < 0.05 and _sfa["ljung_box_robust"]["power_note"] == ""
      and _sfa["ljung_box_robust"]["ar1_mde"] is None, _sfa["ljung_box_robust"]["p"])
_d17 = " ".join(vol.stylized_facts.__doc__.split())
check("v2.12.17 the docstring of stylized_facts names 'ar1_mde', the measured 73% to 81% with n 250 to 2500 and 66% to "
      "77% with n 20 to 200, the t test that rejects and the caution (reviews r1 and r2)",
      '"ar1_mde"' in vol.stylized_facts.__doc__ and "73% to 81%" in _d17 and "66% to 77% with n 20 to 200" in _d17
      and "n 250 to 2500" in _d17 and "rejects on the sample" in _d17 and "mostly of exact zeros" in _d17 and "can both be off" in _d17)


print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
