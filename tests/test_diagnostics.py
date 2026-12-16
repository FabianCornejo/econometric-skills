"""Replications for six functions of diagnostics.py that had no test (VALIDATION.md level D until v2.6.11).

Each function is checked against a published number (the edition and page are fixed below) and against the same
quantity computed here by another route, written from the textbook definition and not from the implementation.

References (Wooldridge and Greene read in the texts on 2026-11-16; the extraction of the PDFs drops minus signs, so
the signs below come from the definitions. Baltagi not read: the pages come from the comments of R's plm tests; the numbers are reproduced to the printed digits):
  Wooldridge, J.M. (2000), Introductory Econometrics: A Modern Approach, 1st ed., South-Western.
      Example 8.5, p. 260 (special White test, log housing price equation 8.18): R² = .0392, LM ≈ 3.45, p = .178.
      Example 9.8, p. 301-302 (RDCHEM): with the 32 firms, sales .000053 (.000044), R² = .0761; without the
      largest firm (n = 31), sales .000186 (.000084), profmarg .0478 (.0445), R² = .1728; largest residual about
      6.37, residual of the largest firm 1.62, sigma-hat 1.82.
      Section 18.4, p. 587-588 (INTQRT): the basic Engle-Granger test regresses u_t on u_{t-1} (no lags);
      5% critical value -3.34 (Table 18.4). Example 18.6, p. 591: OLS of r6 on r3 gives 1.026 (.0077).
      Example 15.1, p. 467 and Example 15.8, p. 485 (MROZ; section 8, iv_report, added in v2.6.12; read in the PDF
      on 2026-11-17): first stage .269 (.029), R² .173, 2SLS .059 (.035); overidentification R² .0009.
  Baltagi, B.H. (2013), Econometric Analysis of Panel Data, 5th ed., Wiley (Grunfeld data, 10 firms):
      p. 81, Hausman m1 = 2.33; p. 108, Table 4.2, Breusch-Pagan LM_mu = 798.162.
  Greene, W.H. (2012), Econometric Analysis, 7th ed., Pearson: eq. (11-42) and Example 11.6, p. 376-377
      (n = 595, T = 7, sum of squared group-mean residuals 53.824384, total sum of squared residuals 607.1265,
      LM = 3881.34); Example 11.8, p. 380 (the classical Hausman maintains the random-effects assumptions).

Data: Grunfeld from statsmodels.datasets (public domain; the 11-firm file, American Steel dropped to get Baltagi's 10
firms); HPRICE1, RDCHEM and INTQRT from the wooldridge package. Tolerance for published numbers: half the last
printed digit (v2.6.7 rule). Tolerance for the other routes: 1e-10 relative (closed-form rule).

Run from the repository root:  python3 tests/test_diagnostics.py
"""
import contextlib
import io
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)

import diagnostics as dg  # noqa: E402
import state_space as ss  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
import wooldridge as woo  # noqa: E402
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects  # noqa: E402

warnings.filterwarnings("ignore")
results = []


def check(name, cond, info=""):
    results.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def quiet(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a, **k)
    return out, buf.getvalue()


# ============================================================================== Grunfeld (Baltagi, 10 firms)
gr = sm.datasets.grunfeld.load_pandas().data
gr = gr[gr.firm != "American Steel"].copy()
gr["year"] = gr.year.astype(int)
gr = gr.set_index(["firm", "year"]).sort_index()
check("Grunfeld: 10 firms x 20 years after dropping American Steel (Baltagi's sample)",
      gr.index.get_level_values(0).nunique() == 10 and len(gr) == 200, gr.shape)
GX = sm.add_constant(gr[["value", "capital"]])
fe_u = PanelOLS(gr.invest, GX, entity_effects=True).fit(cov_type="unadjusted")
re_u = RandomEffects(gr.invest, GX).fit(cov_type="unadjusted")

# -------------------------------------------------------------------------------------------- 1. hausman
h, h_txt = quiet(dg.hausman, fe_u, re_u)
check("B2.33 Hausman FE vs RE on Grunfeld reproduces Baltagi (2013, 5th ed., p. 81) m1 = 2.33",
      close(h["statistic"], 2.33, 0.005) and h["df"] == 2, h)


def fe_re_by_hand(d, y, xs):
    """Within and Swamy-Arora random-effects estimators written from Baltagi (2013, ch. 2) for a balanced panel."""
    ids = d.index.get_level_values(0)
    N, T = ids.nunique(), int(d.groupby(level=0).size().iloc[0])
    Y, X = d[y].to_numpy(float), d[xs].to_numpy(float)
    ym = d[y].groupby(level=0).transform("mean").to_numpy()
    Xm = d[xs].groupby(level=0).transform("mean").to_numpy()
    Yw, Xw = Y - ym, X - Xm
    b_w = np.linalg.solve(Xw.T @ Xw, Xw.T @ Yw)
    e_w = Yw - Xw @ b_w
    k = X.shape[1]
    s2_e = e_w @ e_w / (N * T - N - k)
    V_fe = s2_e * np.linalg.inv(Xw.T @ Xw)
    yb = d[y].groupby(level=0).mean().to_numpy()
    Xb = np.column_stack([np.ones(N), d[xs].groupby(level=0).mean().to_numpy()])
    bb = np.linalg.lstsq(Xb, yb, rcond=None)[0]
    eb = yb - Xb @ bb
    s2_1 = T * (eb @ eb) / (N - k - 1)                 # sigma_1^2 = T sigma_u^2 + sigma_e^2
    theta = 1 - np.sqrt(s2_e / s2_1)
    Ys = Y - theta * ym
    Xs = np.column_stack([np.full(len(Y), 1 - theta), X - theta * Xm])
    b_re = np.linalg.solve(Xs.T @ Xs, Xs.T @ Ys)
    e_re = Ys - Xs @ b_re
    s2_re = e_re @ e_re / (len(Y) - k - 1)
    V_re = s2_re * np.linalg.inv(Xs.T @ Xs)
    d_ = b_w - b_re[1:]
    return float(d_ @ np.linalg.inv(V_fe - V_re[1:, 1:]) @ d_)


H_hand = fe_re_by_hand(gr, "invest", ["value", "capital"])
check("hausman: equals the statistic from FE and Swamy-Arora RE written by hand (relative 1e-10)",
      rel(h["statistic"], H_hand) < 1e-10, (h["statistic"], H_hand))
check("hausman: valid, classical covariances, 'Do not reject' and the printed line",
      h["valid"] and h["classical_cov"] is True and h["conclusion"].startswith("Do not reject H0")
      and "Hausman: χ²(2) = 2.330, p = 0.3119" in h_txt, (h, h_txt))
fe_r = PanelOLS(gr.invest, GX, entity_effects=True).fit(cov_type="robust")
re_r = RandomEffects(gr.invest, GX).fit(cov_type="robust")
hr = dg.hausman(fe_r, re_r, show=False)
check("hausman with robust covariances: classical_cov False and no verdict ('Not interpretable', names the "
      "covariances and mundlak_test; no 'random effects acceptable')",
      hr["classical_cov"] is False and hr["conclusion"].startswith("Not interpretable")
      and "Robust/Robust" in hr["conclusion"] and "mundlak_test" in hr["conclusion"]
      and "acceptable" not in hr["conclusion"], hr)
fe_c = PanelOLS(gr.invest, GX, entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
hc = dg.hausman(fe_c, re_u, show=False)
check("hausman: one clustered fit is enough to withhold the verdict", hc["classical_cov"] is False
      and hc["conclusion"].startswith("Not interpretable") and "Clustered/Unadjusted" in hc["conclusion"], hc)
idx = ["const", "x1", "x2"]


def fake(b, V):
    return SimpleNamespace(params=pd.Series(b, index=idx), cov=pd.DataFrame(V, index=idx, columns=idx))


fa = fake([1.0, 0.5, 0.2], np.diag([1.0, 0.04, 0.03]))
fb = fake([1.0, 0.3, 0.1], np.diag([1.0, 0.02, 0.01]))
hn = dg.hausman(fa, fb, show=False)
H_n = 0.2 ** 2 / 0.02 + 0.1 ** 2 / 0.02
check("hausman: results without _cov_type → classical_cov None, verdict kept; closed form 0.2²/0.02 + 0.1²/0.02",
      hn["classical_cov"] is None and close(hn["statistic"], H_n, 1e-12) and hn["df"] == 2
      and not hn["conclusion"].startswith("Not interpretable"), hn)
hv = dg.hausman(fake([1.0, 0.5, 0.2], np.diag([1.0, 0.01, 0.03])), fb, show=False)
check("hausman: V_FE − V_RE not positive semidefinite → valid False and the Mundlak warning",
      hv["valid"] is False and "not positive semidefinite" in hv["conclusion"], hv)
hneg = dg.hausman(fake([1.0, 0.5, 0.2], np.diag([1.0, 0.01, 0.005])), fb, show=False)
hneg2 = dg.hausman(fake([1.0, 0.5, 0.2], np.diag([1.0, 0.02 + 0.04 / 0.3, 0.01 - 0.0125])), fb, show=False)  # 0.3 − 0.8
check("hausman (review r2): a small negative statistic is also 'Not interpretable'",
      close(hneg2["statistic"], -0.5, 1e-10) and hneg2["conclusion"].startswith("Not interpretable"), hneg2)
hpsd = dg.hausman(fake([1.0, 0.5, 0.2 + 1e-6], np.diag([1.0, 0.04, 0.01 - 1e-12])), fb, show=False)
# v2.6.12 (v2.6.11 leftover): this check fixed a statistic of −1 made of rounding (an eigenvalue of −1e-12 inverted)
# next to valid True. That eigenvalue is within the zero cut, so it is zero: df 1, statistic
# 0.2²/0.02 = 2, valid True, and a verdict (after review r2 the cut is on D⁻¹VD⁻¹, D = √diag V_FE: −1e-12/0.01 = −1e-10,
# within 1e-8 of the largest eigenvalue of D⁻¹V_FE D⁻¹, which is 1)
check("hausman (v2.6.12): an eigenvalue of −1e-12 (−1e-10 after scaling, within the 1e-8 cut) is zero: df 1, statistic "
      "0.2²/0.02 = 2, valid True, no 'Not interpretable'",
      hpsd["valid"] and hpsd["df"] == 1 and close(hpsd["statistic"], 2.0, 1e-9)
      and not hpsd["conclusion"].startswith("Not interpretable"), hpsd)
hpsd2 = dg.hausman(fake([1.0, 0.5, 0.2 + 1e-6], np.diag([1.0, 0.04, 0.01 - 1e-9])), fb, show=False)
check("hausman (v2.6.12): the other side, an eigenvalue of −1e-9 (−1e-7 after scaling, beyond the 1e-8 cut) keeps df 2, "
      "valid False and 'Not interpretable'", hpsd2["df"] == 2 and not hpsd2["valid"] and hpsd2["statistic"] < 0
      and hpsd2["conclusion"].startswith("Not interpretable"), hpsd2)
check("hausman: a negative statistic (−0.2²/0.01 − 0.1²/0.005 = −6) is 'Not interpretable', never 'random effects "
      "acceptable' (review r1)", close(hneg["statistic"], -6.0, 1e-10) and hneg["conclusion"].startswith("Not interpretable")
      and "acceptable" not in hneg["conclusion"], hneg)

# v2.6.12 review r1 (r1-B): the zero-eigenvalue cut is made on D⁻¹(V_FE − V_RE)D⁻¹, D = √diag(V_FE), so it does not
# depend on units. Grunfeld with value × 1e4 and WAGEPAN with exper in days give the same statistic and df
gr4 = gr.assign(value=gr.value * 1e4)
GX4 = sm.add_constant(gr4[["value", "capital"]])
h4 = dg.hausman(PanelOLS(gr4.invest, GX4, entity_effects=True).fit(cov_type="unadjusted"),
                RandomEffects(gr4.invest, GX4).fit(cov_type="unadjusted"), show=False)
check("hausman (v2.6.12): Grunfeld with value × 1e4 → the same 2.33 with df 2 (it gave χ²(1) = 0.634)",
      rel(h4["statistic"], h["statistic"]) < 1e-6 and h4["df"] == 2, h4)
wp = woo.data("wagepan").set_index(["nr", "year"])
hw = []
for sc in (1.0, 365.0):
    dw = wp.assign(exper=wp.exper * sc, expersq=(wp.exper * sc) ** 2)
    fw = "lwage ~ 1 + exper + expersq + union + married + hours"
    hw.append(dg.hausman(PanelOLS.from_formula(fw + " + EntityEffects", dw, drop_absorbed=True).fit(cov_type="unadjusted"),
                         RandomEffects.from_formula(fw, dw).fit(cov_type="unadjusted"), show=False))
check("hausman (v2.6.12): WAGEPAN, exper in years and in days → the same statistic (relative 1e-6) and df 5, 'Not "
      "interpretable' (V not PSD); the unscaled cut gave χ²(4) = 163.6, 'Reject'", rel(hw[0]["statistic"], hw[1]["statistic"])
      < 1e-6 and hw[0]["df"] == hw[1]["df"] == 5 and not hw[0]["valid"]
      and hw[0]["conclusion"].startswith("Not interpretable"), hw)
hz = dg.hausman(fake([1.0, 0.5, 0.2], np.diag([1.0, 0.04, 0.03])), fake([1.0, 0.5, 0.2], np.diag([1.0, 0.04, 0.03])),
                show=False)
check("hausman (v2.6.12): V_FE − V_RE = 0 → df 0 and 'Not computed', never 'random effects acceptable'",
      hz["df"] == 0 and hz["conclusion"].startswith("Not computed") and "acceptable" not in hz["conclusion"], hz)

# -------------------------------------------------------------------------------------------- 2. panel_bp_lm
pooled = PooledOLS(gr.invest, GX).fit()
bp, bp_txt = quiet(dg.panel_bp_lm, pooled.resids)
check("B798 Breusch-Pagan LM on Grunfeld pooled residuals reproduces Baltagi (2013, 5th ed., p. 108) 798.162",
      close(bp["LM"], 798.162, 0.0005), bp)
# v2.6.11 review r1: the matrix-form check copied the implementation's outer factor; the factor is checked instead by
# its null distribution (χ²(1)), balanced and unbalanced. Bands fixed before running: 2000 samples, 5% ± 3 Monte
# Carlo SEs (0.49 pp) = [3.5%, 6.5%]. The mean-T factor used until this review rejected about 21% on the unbalanced design.
_rng_bp = np.random.default_rng(20261117)


def _bp_size(unbalanced, reps=2000):
    rej = 0
    for _ in range(reps):
        Ti = _rng_bp.integers(2, 9, 40) if unbalanced else np.full(40, 5)
        ids = np.repeat(np.arange(40), Ti)
        tt = np.concatenate([np.arange(k) for k in Ti])
        u = _rng_bp.normal(size=len(ids))
        rej += dg.panel_bp_lm(pd.Series(u - u.mean(), index=pd.MultiIndex.from_arrays([ids, tt])), show=False)["p"] < 0.05
    return rej / reps


size_bal, size_unb = _bp_size(False), _bp_size(True)
check("panel_bp_lm: size under H0 in [3.5%, 6.5%], balanced (40 x 5) and unbalanced (T_i from 2 to 8), 2000 samples",
      0.035 <= size_bal <= 0.065 and 0.035 <= size_unb <= 0.065, (size_bal, size_unb))
one, one_txt = quiet(dg.panel_bp_lm, pd.Series(np.arange(5.0) - 2, index=pd.MultiIndex.from_arrays([range(5), [0] * 5])))
check("panel_bp_lm (review r2): every T_i = 1 → not defined (NaN), no verdict", np.isnan(one["LM"])
      and "not defined" in one_txt and "acceptable" not in one_txt, (one, one_txt))
nan_e = pd.Series([1.0, np.nan, -2.0, np.nan, 0.5, np.nan, 3.0, np.nan],
                  index=pd.MultiIndex.from_arrays([[0, 0, 1, 1, 2, 2, 3, 3], [0, 1] * 4]))
nn, nn_txt = quiet(dg.panel_bp_lm, nan_e)
zz, zz_txt = quiet(dg.panel_bp_lm, pd.Series(0.0, index=pd.MultiIndex.from_product([range(3), range(2)])))
check("panel_bp_lm (review r3): NaN rows are dropped first (here every T_i becomes 1) and zero residuals give no "
      "verdict", np.isnan(nn["LM"]) and "not defined" in nn_txt and np.isnan(zz["LM"]) and "acceptable" not in zz_txt,
      (nn_txt, zz_txt))
check("panel_bp_lm: printed verdict when p < 5%", "individual effects present" in bp_txt, bp_txt)
# Greene's Example 11.6 has no open data; residuals with the published sufficient statistics give the same LM.
n6, T6, sq_means, ssr6 = 595, 7, 53.824384, 607.1265
m = np.full(n6, np.sqrt(sq_means / n6))
w_ss = ssr6 - T6 * sq_means
pat = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0])
dev = np.tile(pat * np.sqrt(w_ss / (n6 * (pat @ pat))), n6)
e6 = pd.Series(np.repeat(m, T6) + dev,
               index=pd.MultiIndex.from_product([range(n6), range(T6)], names=["i", "t"]))
check("G11.6 residuals built with Greene's sums (595 x 7; 53.824384; 607.1265)",
      close((e6.groupby(level=0).mean() ** 2).sum(), sq_means, 1e-9) and close((e6 ** 2).sum(), ssr6, 1e-9))
g6 = dg.panel_bp_lm(e6, show=False)
# eq. (11-42) with Greene's printed sums gives 3881.345; the printed 3881.34 is 0.005 away (1.3e-6 relative). The sums
# are printed rounded: with the SSR at the top of its rounding interval (607.12655) the equation gives 3881.3442, which
# rounds to the printed value (review r1). Tolerance 0.01 = the input rounding plus half the last printed digit.
check("G11.6 Breusch-Pagan LM reproduces Greene (2012, 7th ed., Example 11.6, p. 377) 3881.34",
      close(g6["LM"], 3881.34, 0.01), g6)
small = pd.Series([0.3, -0.3, 0.1, -0.1, -0.2, 0.2],
                  index=pd.MultiIndex.from_product([range(3), range(2)]))
s_out, s_txt = quiet(dg.panel_bp_lm, small)
check("panel_bp_lm: no group effect in the residuals → LM = 3*2/(2*1)*(0 − 1)² = 3, verdict 'pooled OLS acceptable'",
      close(s_out["LM"], 3.0, 1e-12) and "pooled OLS acceptable" in s_txt, (s_out, s_txt))

# -------------------------------------------------------------------------------------------- 3. white_simplified
hp = woo.data("hprice1")
r818 = smf.ols("lprice ~ llotsize + lsqrft + bdrms", hp).fit()
lm, p = dg.white_simplified(r818)
check("W8.5 special White test reproduces Wooldridge (2000, 1st ed., Example 8.5, p. 260): LM ≈ 3.45, p = .178, "
      "R² = .0392", close(lm, 3.45, 0.005) and close(p, 0.178, 0.0005) and close(lm / len(hp), 0.0392, 0.00005),
      (lm, p))
Xh = np.column_stack([np.ones(len(hp)), hp.llotsize, hp.lsqrft, hp.bdrms])   # the logged columns of the file
yh = hp.lprice.to_numpy(float)
bh = np.linalg.lstsq(Xh, yh, rcond=None)[0]
fit = Xh @ bh
u2 = (yh - fit) ** 2
Z = np.column_stack([np.ones(len(hp)), fit, fit ** 2])
g = np.linalg.lstsq(Z, u2, rcond=None)[0]
r2_aux = 1 - ((u2 - Z @ g) ** 2).sum() / ((u2 - u2.mean()) ** 2).sum()
check("white_simplified: LM = n·R² of û² on (1, ŷ, ŷ²) computed by hand (relative 1e-10)",
      rel(lm, len(hp) * r2_aux) < 1e-10, (lm, len(hp) * r2_aux))
lm_r, _ = dg.white_simplified(smf.ols("lprice ~ llotsize + lsqrft + bdrms", hp).fit(cov_type="HC3"))
check("white_simplified: same LM from a fit with robust covariance (uses residuals and X only)",
      close(lm_r, lm, 1e-12), (lm_r, lm))

# -------------------------------------------------------------------------------------------- 4. vif_table
rlev = smf.ols("price ~ lotsize + sqrft + bdrms", hp).fit()
v = dg.vif_table(rlev)
Xc = hp[["lotsize", "sqrft", "bdrms"]].to_numpy(float)
vif_corr = np.diag(np.linalg.inv(np.corrcoef(Xc.T)))
check("vif_table: equals the diagonal of the inverse correlation matrix (relative 1e-10); no Intercept row",
      list(v.Variable) == ["lotsize", "sqrft", "bdrms"] and rel(v.VIF, vif_corr) < 1e-10, (v, vif_corr))
v0 = dg.vif_table(smf.ols("price ~ lotsize + sqrft + bdrms - 1", hp).fit())
# Without a constant: uncentered VIF (Stata's estat vif, uncentered), by another route: (X'X)⁻¹_jj · x_j'x_j.
XtX = Xc.T @ Xc
vif_unc = np.diag(np.linalg.inv(XtX)) * np.diag(XtX)
check("vif_table: a model without a constant gives the uncentered VIF, (X'X)⁻¹_jj·x_j'x_j (relative 1e-10), Kind says so",
      list(v0.Variable) == list(v.Variable) and rel(v0.VIF, vif_unc) < 1e-10 and set(v0.Kind) == {"uncentered"}
      and set(v.Kind) == {"centered"}, v0)
_rg = np.random.default_rng(7)
_g = _rg.integers(0, 3, 300)
_d = pd.DataFrame({"g": _g, "x": _rg.normal(size=300) + 0.3 * _g})
_d["y"] = _d.x + _d.g + _rg.normal(size=300)
vd = dg.vif_table(smf.ols("y ~ 0 + C(g) + x", _d).fit())
Xd = smf.ols("y ~ 0 + C(g) + x", _d).fit().model.exog
vd_ref = np.diag(np.linalg.inv(Xd.T @ Xd)) * np.diag(Xd.T @ Xd)
check("vif_table: a full set of dummies without a constant is not perfect collinearity (finite, uncentered)",
      np.isfinite(vd.VIF).all() and rel(vd.VIF, vd_ref) < 1e-10, vd)
hp2 = hp.assign(k=5.0, sqrft2=2 * hp.sqrft)
vc = dg.vif_table(sm.OLS(hp2.price, hp2[["k", "lotsize", "sqrft", "sqrft2"]]).fit())
check("vif_table: a constant column under another name is skipped; perfect collinearity gives inf",
      list(vc.Variable) == ["lotsize", "sqrft", "sqrft2"] and np.isinf(vc.VIF.iloc[1]) and np.isinf(vc.VIF.iloc[2])
      and np.isfinite(vc.VIF.iloc[0]), vc)
vk = vc.set_index("Variable")
check("vif_table (review r2): a constant column named 'k' makes it centered — Kind and the value of lotsize "
      "(perfectly collinear sqrft/sqrft2 aside)", set(vc.Kind) == {"centered"} and np.isfinite(vk.VIF["lotsize"])
      and vk.VIF["lotsize"] > 1, vc)
hz = hp.assign(z=0.0)
vz = dg.vif_table(sm.OLS(hz.price, hz[["z", "lotsize", "sqrft", "bdrms"]]).fit())
check("vif_table (review r2): an all-zero column is not a constant (uncentered) and has no row",
      set(vz.Kind) == {"uncentered"} and list(vz.Variable) == ["lotsize", "sqrft", "bdrms"]
      and rel(vz.VIF, vif_unc) < 1e-10, vz)
_r = np.random.default_rng(3)
hn_ = hp.assign(s2=hp.sqrft + _r.normal(0, 1.0, len(hp)))
vn = dg.vif_table(smf.ols("price ~ sqrft + s2", hn_).fit())
check("vif_table (review r2): near (not exact) collinearity gives a large finite VIF", np.isfinite(vn.VIF).all()
      and vn.VIF.min() > 1e3, vn)
hcst = hp.assign(const=3.7 + 4e-15 * (np.arange(len(hp)) % 2))
vcs = dg.vif_table(sm.OLS(hcst.price, hcst[["const", "lotsize", "sqrft", "bdrms"]]).fit())
check("vif_table (review r2): a constant with 4e-15 noise is still a constant (centered, same values)",
      set(vcs.Kind) == {"centered"} and rel(vcs.VIF, vif_corr) < 1e-8, vcs)
hnm = hp.assign(const=hp.lotsize)
vnm = dg.vif_table(sm.OLS(hnm.price, hnm[["const", "sqrft", "bdrms"]]).fit())
check("vif_table (review r3): a non-constant column named 'const' is a regressor (its row is there, uncentered)",
      list(vnm.Variable) == ["const", "sqrft", "bdrms"] and rel(vnm.VIF, vif_unc) < 1e-10, vnm)
v1 = dg.vif_table(smf.ols("price ~ sqrft", hp).fit())
check("vif_table: a single regressor has VIF 1", len(v1) == 1 and close(v1.VIF.iloc[0], 1.0, 1e-12), v1)
v_none = dg.vif_table(smf.ols("price ~ 1", hp).fit())
check("vif_table: a model with only a constant gives an empty table with the three columns",
      v_none.empty and list(v_none.columns) == ["Variable", "VIF", "Kind"], v_none)

# -------------------------------------------------------------------------------------------- 5. influence
rd = woo.data("rdchem")
r98 = smf.ols("rdintens ~ sales + profmarg", rd).fit()
check("W9.8 data: the full-sample fit matches the book (sales .000053 (.000044), R² = .0761, n = 32)",
      close(r98.params["sales"], 0.000053, 5e-7) and close(r98.bse["sales"], 0.000044, 5e-7)
      and close(r98.rsquared, 0.0761, 0.00005) and r98.nobs == 32, r98.params)
inf, inf_txt = quiet(dg.influence, r98, top=3)
big = int(rd.sales.idxmax())
check("influence: the largest firm (sales ≈ $40 billion) is the most influential observation",
      inf.index[0] == big and inf.loc[big, "most_affected_coef"] == "sales", inf.head(3))
# the deleted-observation coefficient rebuilt from the function's own columns (h, DFBETAS)
Xr = r98.model.exog
n_r, k_r = Xr.shape
XtXi = np.linalg.inv(Xr.T @ Xr)
e_r = r98.resid.to_numpy()
h_b = inf.loc[big, "leverage_h"]
s_del = np.sqrt((e_r @ e_r - e_r[big] ** 2 / (1 - h_b)) / (n_r - k_r - 1))
j = list(r98.model.exog_names).index("sales")
b_del = r98.params["sales"] - inf.loc[big, "max_|DFBETA|"] * np.sign(e_r[big] * (XtXi @ Xr[big])[j]) \
    * s_del * np.sqrt(XtXi[j, j])
check("W9.8 influence: the sales coefficient without the largest firm, rebuilt from the function's DFBETA and "
      "leverage, reproduces Wooldridge (2000, 1st ed., Example 9.8, p. 301) .000186",
      close(b_del, 0.000186, 5e-7), b_del)
r31 = smf.ols("rdintens ~ sales + profmarg", rd.drop(index=big)).fit()
check("W9.8 data: without the largest firm the book's numbers (.000186 (.000084), .0478 (.0445), R² = .1728)",
      close(r31.params["sales"], 0.000186, 5e-7) and close(r31.bse["sales"], 0.000084, 5e-7)
      and close(r31.params["profmarg"], 0.0478, 0.00005) and close(r31.bse["profmarg"], 0.0445, 0.00005)
      and close(r31.rsquared, 0.1728, 0.00005), r31.params)
# p. 302 also prints sigma-hat = 1.82, which no usual definition gives with these data (sqrt(SSR/29) = 1.862,
# sqrt(SSR/32) = 1.772) while the coefficients and R² match: not used (probably a misprint).
check("W9.8 data: largest residual about 6.37, residual of the largest firm −1.62 (p. 302, read on the page image)",
      close(e_r.max(), 6.37, 0.005) and close(e_r[big], -1.62, 0.005), (e_r.max(), e_r[big]))
# every column by refitting without each observation (n regressions), and h_ii from a QR decomposition
Q, _ = np.linalg.qr(Xr)
h_qr = (Q ** 2).sum(axis=1)
y_r = r98.model.endog
dfb_ref, cook_ref = np.zeros((n_r, k_r)), np.zeros(n_r)
for i in range(n_r):
    keep = np.arange(n_r) != i
    b_i = np.linalg.lstsq(Xr[keep], y_r[keep], rcond=None)[0]
    ei = y_r[keep] - Xr[keep] @ b_i
    s_i = np.sqrt(ei @ ei / (n_r - 1 - k_r))
    dfb_ref[i] = (r98.params.to_numpy() - b_i) / (s_i * np.sqrt(np.diag(XtXi)))
    db = r98.params.to_numpy() - b_i
    cook_ref[i] = db @ Xr.T @ Xr @ db / (k_r * r98.scale)
loo = e_r / (1 - h_qr)
ref = pd.DataFrame({"h": h_qr, "infl": np.abs(h_qr * loo), "dfb": np.abs(dfb_ref).max(axis=1), "cook": cook_ref})
got = inf.sort_index()
check("influence: leverage (QR), |h·ẽ|, max |DFBETA| and Cook's distance equal n refits without each observation "
      "(relative 1e-10)", max(rel(got["leverage_h"], ref.h), rel(got["influence_|h·ẽ|"], ref.infl),
                             rel(got["max_|DFBETA|"], ref.dfb), rel(got["cook"], ref.cook)) < 1e-10,
      (rel(got["leverage_h"], ref.h), rel(got["max_|DFBETA|"], ref.dfb), rel(got["cook"], ref.cook)))
check("influence: rows sorted by |h·ẽ| (descending)", inf["influence_|h·ẽ|"].is_monotonic_decreasing)
check("influence: printed thresholds k/n = 0.094, 2k/n = 0.188, 2/√n = 0.354, the top 3 rows and the advice",
      "Mean leverage = k/n = 0.094" in inf_txt and "h > 0.188 (2k/n)" in inf_txt and "> 0.354 (2/√n)" in inf_txt
      and "report results with and without them" in inf_txt and inf_txt.count("\n") >= 6, inf_txt)

# -------------------------------------------------------------------------------------------- 6. cointegration
iq = woo.data("intqrt")
ci, ci_txt = quiet(dg.cointegration, iq[["r6", "r3"]], k_ar_diff=1)
eg = ci["engle_granger"]
u = sm.OLS(iq.r6.to_numpy(), sm.add_constant(iq.r3.to_numpy())).fit()
check("W18.6 data: OLS of r6 on r3 gives 1.026 (.0077) (Wooldridge 2000, 1st ed., p. 591)",
      close(u.params[1], 1.026, 0.0005) and close(u.bse[1], 0.0077, 0.00005), u.params)
uh = u.resid
du, ul = np.diff(uh), uh[:-1]
t_basic = (ul @ du / (ul @ ul) - 0) / np.sqrt(((du - ul * (ul @ du / (ul @ ul))) ** 2).sum()
                                                / (len(du) - 1) / (ul @ ul))
check("W18.4 cointegration: BIC picks no lags, and the statistic is the book's basic test (Δû on û₋₁, no constant) "
      "computed by hand (relative 1e-10)", eg["lags_bic"] == 0 and rel(eg["statistic_bic"], t_basic) < 1e-10,
      (eg["lags_bic"], eg["statistic_bic"], t_basic))
check("W18.4 cointegration: the basic test rejects at the book's 5% critical value −3.34 (Table 18.4, p. 588)",
      eg["statistic_bic"] < -3.34 and eg["p_bic"] < 0.05, eg)
check("cointegration: AIC picks 6 lags and does not reject (t = −3.132, p = 0.082): lag_sensitive, 'Inconclusive'",
      eg["lags_aic"] == 6 and close(eg["statistic"], -3.132, 0.0005) and eg["p"] > 0.05 and eg["lag_sensitive"]
      and eg["conclusion"].startswith("Inconclusive"), eg)
from statsmodels.tsa.stattools import coint  # noqa: E402
c_aic, c_bic = coint(iq.r6, iq.r3, trend="c", autolag="aic"), coint(iq.r6, iq.r3, trend="c", autolag="bic")
check("cointegration: statistic and p are statsmodels' coint with autolag aic and bic",
      close(eg["statistic"], c_aic[0], 1e-12) and close(eg["p"], c_aic[1], 1e-12)
      and close(eg["statistic_bic"], c_bic[0], 1e-12) and close(eg["p_bic"], c_bic[1], 1e-12), (eg, c_aic, c_bic))
check("cointegration: the printed lines give both lag choices and the inconclusive verdict",
      "lags chosen by AIC: 6 → t=-3.132, p=0.0821" in ci_txt and "lags chosen by BIC: 0 → t=-8.389" in ci_txt
      and "→ Inconclusive: the conclusion depends on the lag choice" in ci_txt, ci_txt)


def johansen_by_hand(Y, k_ar_diff):
    """Trace statistics of Johansen (1988) with an unrestricted constant: reduced-rank regression of ΔY_t and
    Y_{t-1} on (1, ΔY_{t-1}, ..., ΔY_{t-k}), then -T Σ log(1 - λ_i)."""
    dY = np.diff(Y, axis=0)
    T_ = len(dY) - k_ar_diff
    Zl = np.column_stack([np.ones(T_)] + [dY[k_ar_diff - i - 1:len(dY) - i - 1] for i in range(k_ar_diff)])
    R0 = dY[k_ar_diff:] - Zl @ np.linalg.lstsq(Zl, dY[k_ar_diff:], rcond=None)[0]
    L = Y[k_ar_diff:-1]
    R1 = L - Zl @ np.linalg.lstsq(Zl, L, rcond=None)[0]
    S00, S11, S01 = R0.T @ R0 / T_, R1.T @ R1 / T_, R0.T @ R1 / T_
    lam = np.sort(np.linalg.eigvals(np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01))).real)[::-1]
    return np.array([-T_ * np.log(1 - lam[r:]).sum() for r in range(Y.shape[1])])


tr_hand = johansen_by_hand(iq[["r6", "r3"]].to_numpy(float), 1)
check("cointegration: Johansen trace statistics equal the reduced-rank regression written by hand (relative 1e-10)",
      rel(ci["johansen"]["Trace"], tr_hand) < 1e-10, (ci["johansen"]["Trace"].to_list(), tr_hand))
check("cointegration: full rank with det_order=0 → the note says not to conclude I(0) and names johansen_trace 'ci'",
      ci["rank_trace"] == 2 and ci["johansen_note"] == dg.FULL_RANK_DET0
      and "do not conclude I(0)" in ci_txt and "deterministic='ci'" in ci_txt
      and "probably I(0)" not in ci_txt, ci_txt)
rng = np.random.default_rng(20261117)
wn = pd.DataFrame(rng.normal(size=(300, 2)), columns=["a", "b"])
c1 = dg.cointegration(wn, det_order=1, show=False)
check("cointegration: full rank with det_order=1 keeps the old note ('probably I(0)')",
      c1["rank_trace"] == 2 and c1["johansen_note"].startswith("Full rank: the series are probably I(0)"), c1)


def ecm_pair(rng, n, a):
    """y and x I(1); y − x I(0) with adjustment a (a = 0: no cointegration)."""
    x = np.cumsum(rng.normal(size=n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] + a * (y[t - 1] - x[t - 1]) + rng.normal()
    return pd.DataFrame({"y": y, "x": x})


# Known truth, bands fixed before the first run: cointegrated (a = −0.2, n = 200): "Cointegrated" in at least 80% of
# 200 samples; independent random walks: "Cointegrated" in at most 10%.
rng = np.random.default_rng(611)
conc = {"coint": [], "none": []}
for _ in range(200):
    for key, a in (("coint", -0.2), ("none", 0.0)):
        conc[key].append(dg.cointegration(ecm_pair(rng, 200, a), show=False)["engle_granger"]["conclusion"])
rate_c = np.mean([c == "Cointegrated" for c in conc["coint"]])
rate_n = np.mean([c == "Cointegrated" for c in conc["none"]])
inc = np.mean([c.startswith("Inconclusive") for c in conc["coint"] + conc["none"]])
print(f"   known truth: 'Cointegrated' {rate_c:.3f} (cointegrated), {rate_n:.3f} (independent walks); "
      f"inconclusive {inc:.3f} overall")
check("cointegration known truth: 'Cointegrated' in ≥ 80% of cointegrated samples and ≤ 10% of independent walks "
      "(200 each)", rate_c >= 0.80 and rate_n <= 0.10, (rate_c, rate_n))
agree = dg.cointegration(ecm_pair(np.random.default_rng(5), 400, -0.5), show=False)["engle_granger"]
check("cointegration: when AIC and BIC agree the verdict is firm ('Cointegrated', lag_sensitive False)",
      agree["conclusion"] == "Cointegrated" and agree["lag_sensitive"] is False, agree)
orig_adf = dg.adfuller
try:
    dg.adfuller = lambda *a, **k: (orig_adf(*a, **k)[0] + 1.0,) + tuple(orig_adf(*a, **k)[1:])
    odd, odd_txt = quiet(dg.cointegration, iq[["r6", "r3"]])
finally:
    dg.adfuller = orig_adf
check("cointegration: when the re-run ADF does not match coint, the lag is reported as unknown (None, '?')",
      odd["engle_granger"]["lags_aic"] is None and "lags chosen by AIC: ? →" in odd_txt, odd["engle_granger"])

# -------------------------------------------------------------------------------------------- 7. cointegration_pretest
pt, pt_txt = quiet(ss.cointegration_pretest, iq.r6, iq.r3)
check("cointegration_pretest on INTQRT: EG by AIC and BIC both ways; lag-sensitive; Johansen det_order=0 gives full "
      "rank, so no verdict (review r1: it printed 'cointegrated' next to the full-rank caveat)",
      close(pt["EG_p_y_on_x"], c_aic[1], 1e-12) and close(pt["EG_p_y_on_x_bic"], c_bic[1], 1e-12)
      and pt["EG_p_x_on_y"] < 0.05 and pt["EG_p_x_on_y_bic"] < 0.05 and pt["EG_lag_sensitive"]
      and not pt["cointegrated_5%"] and pt["johansen_full_rank"] and "do not conclude I(0)" in pt_txt
      and "no verdict" in pt_txt and "→ cointegrated" not in pt_txt
      and "only a direction where both reject counts" in pt_txt, pt)
rw = ecm_pair(np.random.default_rng(12), 300, 0.0)
pr = ss.cointegration_pretest(rw.y, rw.x, show=False)
check("cointegration_pretest: independent random walks are not cointegrated",
      not pr["cointegrated_5%"] and min(pr["EG_p_y_on_x"], pr["EG_p_x_on_y"]) > 0.05, pr)

# v2.6.11 review r1: controlled Engle-Granger and Johansen (replaced in the modules for the call) for the branches the
# INTQRT case cannot separate. Engle-Granger p-values by (dependent, criterion); Johansen with chosen statistics.
import statsmodels.tsa.vector_ar.vecm as _vecm


def _fake_joh(lr2, cv=(15.494, 3.841), cvm=(14.264, 3.841)):
    # review r2: the identities of the real object hold (trace = cumulative sum of max-eigen from the end)
    lr2 = np.array(lr2, float)
    lr1 = np.cumsum(lr2[::-1])[::-1]
    return SimpleNamespace(lr1=lr1, lr2=lr2,
                           cvt=np.column_stack([np.zeros(2), np.array(cv), np.zeros(2)]),
                           cvm=np.column_stack([np.zeros(2), np.array(cvm), np.zeros(2)]))


joh_calls = []


def _run(fn, pmap, joh, *a, **kw):
    o_eg, o_j = dg._engle_granger, _vecm.coint_johansen
    try:
        dg._engle_granger = lambda y, xs, trend, crit: {"statistic": -1.0, "p": pmap[(y.name, crit)], "lags": 0}
        _vecm.coint_johansen = lambda *aa, **kk: (joh_calls.append((aa, kk)), joh)[1]
        return quiet(fn, *a, **kw)
    finally:
        dg._engle_granger, _vecm.coint_johansen = o_eg, o_j


J_r1 = _fake_joh([29.0, 1.0])          # trace 30, 1: rank 1 (rejects r = 0, not r ≤ 1)
J_full = _fake_joh([21.0, 9.0])        # trace 30, 9: full rank
cases = {
    "y~x both reject": ({("r6", "aic"): .01, ("r6", "bic"): .01, ("r3", "aic"): .5, ("r3", "bic"): .5}, J_r1, True, False),
    "x~y both reject, y~x sensitive": ({("r6", "aic"): .01, ("r6", "bic"): .2, ("r3", "aic"): .01, ("r3", "bic"): .01},
                                       J_r1, True, True),
    "only x~y, and sensitive": ({("r6", "aic"): .5, ("r6", "bic"): .5, ("r3", "aic"): .01, ("r3", "bic"): .2},
                                J_r1, False, True),
}
res_c = {k: _run(ss.cointegration_pretest, pm, jh, iq.r6, iq.r3)[0] for k, (pm, jh, _, _) in cases.items()}
check("cointegration_pretest: each direction counts only when AIC and BIC reject; sensitivity in either direction",
      all(res_c[k]["cointegrated_5%"] is exp and res_c[k]["EG_lag_sensitive"] is sens
          and res_c[k]["johansen_full_rank"] is False for k, (_, _, exp, sens) in cases.items()),
      {k: (v["cointegrated_5%"], v["EG_lag_sensitive"]) for k, v in res_c.items()})
pm_ok = cases["y~x both reject"][0]
joh_calls.clear()
r_j, j_txt = _run(ss.cointegration_pretest, pm_ok, _fake_joh([9.0, 1.0]), iq.r6, iq.r3)
pre_det = [kk.get("det_order", aa[1] if len(aa) > 1 else None) for aa, kk in joh_calls]
r_z, z_txt = _run(ss.cointegration_pretest, pm_ok, _fake_joh([10.21, 5.05]), iq.r6, iq.r3)
r_f, f_txt = _run(ss.cointegration_pretest, pm_ok, J_full, iq.r6, iq.r3)
check("cointegration_pretest: Johansen not rejecting r = 0 → 'NOT clearly cointegrated'; full rank → no verdict, "
      "flagged; Johansen called with det_order=0",
      not r_j["cointegrated_5%"] and not r_j["johansen_full_rank"] and "NOT clearly cointegrated" in j_txt
      and not r_f["cointegrated_5%"] and r_f["johansen_full_rank"] and "no verdict" in f_txt and pre_det == [0],
      (r_j, r_f, pre_det))
check("cointegration_pretest (review r2): r = 0 not rejected but r ≤ 1 rejected (trace 15.26, 5.05) is rank 0, "
      "not 'full rank'", not r_z["johansen_full_rank"] and "full rank" not in z_txt
      and "NOT clearly cointegrated" in z_txt, (r_z, z_txt))

pm_agree = {("r6", "aic"): .01, ("r6", "bic"): .01}
pm_sens = {("r6", "aic"): .2, ("r6", "bic"): .01}
d0, d0_txt = _run(dg.cointegration, pm_sens, J_full, iq[["r6", "r3"]], det_order=0)
dm, dm_txt = _run(dg.cointegration, pm_agree, J_full, iq[["r6", "r3"]], det_order=-1)
d1, _ = _run(dg.cointegration, pm_agree, J_full, iq[["r6", "r3"]], det_order=1)
dok, _ = _run(dg.cointegration, pm_agree, J_r1, iq[["r6", "r3"]], det_order=0)
dsi, dsi_txt = _run(dg.cointegration, pm_sens, J_full, iq[["r6", "r3"]], det_order=1)
check("cointegration: full rank with det_order=0 → FULL_RANK_DET0; with det_order −1 or 1 → the I(0) note; rank 1 → "
      "no note (the max-eigenvalue-only full rank cannot happen with two series: review r2)",
      d0["johansen_note"] == dg.FULL_RANK_DET0
      and dm["johansen_note"] and "probably I(0)" in dm["johansen_note"]
      and d1["johansen_note"] and "probably I(0)" in d1["johansen_note"] and dok["johansen_note"] is None,
      (d0["johansen_note"], dm["johansen_note"], d1["johansen_note"], dok["johansen_note"]))
check("cointegration: Inconclusive with another note still tells to weigh the Johansen result",
      dsi["engle_granger"]["lag_sensitive"] and "weigh the Johansen result below" in dsi_txt, dsi_txt)
check("cointegration: Inconclusive with the det_order=0 full rank does not tell to weigh that Johansen result",
      d0["engle_granger"]["lag_sensitive"] and "not usable here" in d0_txt and "weigh the Johansen" not in d0_txt,
      d0_txt)

# -------------------------------------------------------------------------------------------- 8. iv_report (v2.6.12)
# Wooldridge (2000, 1st ed.) Example 15.1, p. 467 (MROZ, working women): first stage educ = 10.24 + .269 fatheduc,
# (.28) (.029), n = 428, R² = .173; 2SLS educ .059 (.035). The book's "t = 9.28" is .269/.029, computed from the
# rounded numbers (the data give 9.4255), so the F is checked against the classical F by another route instead.
# Example 15.8, p. 485: overidentification R² = .0009 (the book's nR² = .3852 is 428 × .0009, the rounded R²).
mroz = woo.data("mroz").dropna(subset=["wage"]).assign(expersq=lambda t: t.exper ** 2)
r151, _ = quiet(dg.iv_report, "lwage ~ 1 + [educ ~ fatheduc]", mroz, cov_type="unadjusted")
fsr = sm.OLS(mroz.educ, sm.add_constant(mroz[["fatheduc"]])).fit()
check("W15.1 (1st ed., p. 467): n = 428, first-stage .269 (.029), R² .173 and partial R² .173 (half the last digit), "
      "2SLS .059 (.035)", r151["n"] == 428 and close(fsr.params.fatheduc, 0.269, 0.0005)
      and close(fsr.bse.fatheduc, 0.029, 0.0005) and close(fsr.rsquared, 0.173, 0.0005)
      and close(r151["first_stage"]["partial R²"].iloc[0], 0.173, 0.0005)
      and close(r151["table"].loc["educ", "2SLS"], 0.059, 0.0005)
      and close(r151["table"].loc["educ", "2SLS se"], 0.035, 0.0005), r151["first_stage"])
check("iv_report (v2.6.12): unadjusted first-stage F on W15.1 = t² of the simple regression (one instrument, "
      "classical F; relative 1e-10; linearmodels' own Wald is 428/426 times it)",
      rel(r151["first_stage"]["partial F"].iloc[0], fsr.tvalues.fatheduc ** 2) < 1e-10,
      (r151["first_stage"]["partial F"].iloc[0], fsr.tvalues.fatheduc ** 2))
r158, _ = quiet(dg.iv_report, "lwage ~ 1 + exper + expersq + [educ ~ motheduc + fatheduc]", mroz, cov_type="unadjusted")
check("W15.8 (1st ed., p. 485): Sargan R² = nR²/n = .0009 (half the last digit); nR² .378 and p .539 from the data, "
      "not the book's .3852 (428 × the rounded R²)", close(r158["tests"].iloc[1]["statistic"] / 428, 0.0009, 0.00005)
      and close(r158["tests"].iloc[1]["statistic"], 0.378, 0.0005) and close(r158["tests"].iloc[1]["p"], 0.539, 0.0005),
      r158["tests"])


# --- v2.7.4: missing values inside a series in stationarity (before: the two sides were joined silently) ---------
rng74 = np.random.default_rng(7404)
y74 = pd.Series(np.cumsum(rng74.normal(size=300)), name="y74")
g1 = y74.copy(); g1.iloc[100:180] = np.nan
st1 = dg.stationarity(g1, show=False)
w1 = st1.attrs["warnings"]
check("v2.7.4 stationarity: an interior gap is reported (80 missing, 1 gap) in attrs['warnings']",
      len(w1) == 1 and "80 missing value(s) inside the series (1 gap(s))" in w1[0], w1)
ref1 = dg.stationarity(g1.dropna().reset_index(drop=True), show=False)
check("v2.7.4 stationarity: the numbers with a gap are those of the joined series (only the warning is new)",
      np.allclose(st1[["ADF", "KPSS", "DF-GLS"]].to_numpy(float), ref1[["ADF", "KPSS", "DF-GLS"]].to_numpy(float),
                  rtol=0, atol=0, equal_nan=True) and not ref1.attrs["warnings"])
g2 = y74.copy(); g2.iloc[[50, 51, 52, 200]] = np.nan
w2 = dg.stationarity(g2, show=False).attrs["warnings"]
check("v2.7.4 stationarity: two gaps of 3 and 1 values are counted as 4 missing in 2 gaps",
      len(w2) == 1 and "4 missing value(s) inside the series (2 gap(s))" in w2[0], w2)
g3 = y74.copy(); g3.iloc[:20] = np.nan; g3.iloc[-15:] = np.nan
st3 = dg.stationarity(g3, show=False)
ref3 = dg.stationarity(y74.iloc[20:-15], show=False)
check("v2.7.4 stationarity: missing values only at the ends give no warning and the same numbers",
      st3.attrs["warnings"] == [] and np.allclose(st3[["ADF", "KPSS", "DF-GLS"]].to_numpy(float),
                                                  ref3[["ADF", "KPSS", "DF-GLS"]].to_numpy(float), rtol=0, atol=0))
g4 = y74.copy(); g4.iloc[:20] = np.nan; g4.iloc[150] = np.nan
w4 = dg.stationarity(g4, show=False).attrs["warnings"]
check("v2.7.4 stationarity: a leading block does not count as a gap, an interior value does (1 missing, 1 gap)",
      len(w4) == 1 and "1 missing value(s) inside the series (1 gap(s))" in w4[0], w4)
g5 = pd.Series(y74.to_numpy().copy(), index=pd.date_range("2000-01-01", periods=300, freq="MS")); g5.iloc[120] = np.nan
check("v2.7.4 stationarity: the check also works on a date index", len(dg.stationarity(g5, show=False).attrs["warnings"]) == 1)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    dg.stationarity(g1)
check("v2.7.4 stationarity show: prints the gap warning", "Warning: 80 missing value(s) inside the series" in buf.getvalue())
dfm = pd.DataFrame({"a": g1.to_numpy().copy(), "b": y74.to_numpy().copy()})  # copies: no copy-on-write in pandas 2.2
sm74 = dg.stationarity_many(dfm, show=False)
check("v2.7.4 stationarity_many: a 'Warnings' column carries each series' warnings ('' when none)",
      list(sm74.columns) == ["Series", "Suggested order", "Warnings"]
      and sm74.loc[0, "Warnings"].startswith("80 missing value(s)") and sm74.loc[1, "Warnings"] == "", sm74.to_dict())
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    dg.stationarity_many(dfm)
o74 = buf.getvalue()
check("v2.7.4 stationarity_many show: the summary keeps two columns and a 'Warning (a): …' line follows it",
      "Warning (a): 80 missing value(s)" in o74 and "Warning (b)" not in o74
      and "Warnings" not in o74.split("Summary:")[1].splitlines()[1], o74[-400:])


# review r1 B3: repeated index labels (no missing value; and with a gap)
for lab_, idx_ in (("first two labels equal", [0, 0] + list(range(2, 300))), ("every label equal", [7] * 300)):
    gd = pd.Series(y74.to_numpy().copy(), index=idx_)
    try:
        sd = dg.stationarity(gd, show=False)
        ok_ = sd.attrs["warnings"] == [] and np.allclose(sd[["ADF", "KPSS"]].to_numpy(float),
                                                         dg.stationarity(y74, show=False)[["ADF", "KPSS"]].to_numpy(float),
                                                         rtol=0, atol=0)
        gd2 = gd.copy(); gd2.iloc[[100, 101]] = np.nan
        ok_ = ok_ and "2 missing value(s) inside the series (1 gap(s))" in dg.stationarity(gd2, show=False).attrs["warnings"][0]
        info = ""
    except Exception as e_:                                          # noqa: BLE001
        ok_, info = False, f"{type(e_).__name__}: {e_}"
    check(f"v2.7.4 review r1 B3: stationarity with repeated index labels ({lab_}): runs, same numbers, no warning; a "
          "gap is counted by position", ok_, info)

# ---------------------------------------------------------------------------------------------------------------
# v2.12.10 (VALIDATION.md levels D/C -> A/B): compare_standard_errors and comparison_table against OLS written
# here in numpy ((X'X)^-1 X'y; classical, HC3 and Bartlett HAC sandwiches from their formulas, MacKinnon-White 1985
# and Newey-West 1987), newey_west_lags against floor(4 (n/100)^(2/9)) (Newey-West 1994), stationarity_many
# against a known truth. Tolerance 1e-10 relative (closed-form rule).
# ---------------------------------------------------------------------------------------------------------------
import math  # noqa: E402
from scipy import stats as _st  # noqa: E402


def _ols_np(y, X, kind="classical", L=0):
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    if kind == "classical":
        V = XtXi * (u @ u) / (n - k)
    elif kind == "HC3":
        h = np.einsum("ij,jk,ik->i", X, XtXi, X)
        V = XtXi @ (X.T * (u ** 2 / (1 - h) ** 2)) @ X @ XtXi
    else:                                            # Bartlett HAC, no small-sample factor
        S = (X * u[:, None]).T @ (X * u[:, None])
        for l_ in range(1, L + 1):
            G = (X[l_:] * u[l_:, None]).T @ (X[:-l_] * u[:-l_, None])
            S += (1 - l_ / (L + 1)) * (G + G.T)
        V = XtXi @ S @ XtXi
    se = np.sqrt(np.diag(V))
    return b, se, u


_g10 = np.random.default_rng(212104)
_n10 = 120
_x10, _z10 = _g10.normal(size=_n10), _g10.normal(size=_n10)
_e10 = _g10.normal(size=_n10) * (1 + np.abs(_x10))
for _t in range(1, _n10):
    _e10[_t] += 0.5 * _e10[_t - 1]
_d10 = pd.DataFrame({"y": 1 + 2 * _x10 - _z10 + _e10, "x": _x10, "z": _z10})
_X10 = np.column_stack([np.ones(_n10), _x10, _z10])
_cse = dg.compare_standard_errors("y ~ x + z", _d10, hac_lags=4)
_b, _sc, _u = _ols_np(_d10.y.to_numpy(), _X10)
_, _s3, _ = _ols_np(_d10.y.to_numpy(), _X10, "HC3")
_, _sh, _ = _ols_np(_d10.y.to_numpy(), _X10, "HAC", 4)
_pc = 2 * _st.t.sf(np.abs(_b / _sc), _n10 - 3)
_ph = 2 * _st.norm.sf(np.abs(_b / _sh))
_p3 = 2 * _st.norm.sf(np.abs(_b / _s3))


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a, float) / np.asarray(b, float) - 1)))


check("v2.12.10: compare_standard_errors: coefficients, classical SE and p (t with n - k df), HC3 and Bartlett "
      "HAC(4) SE and p (normal) equal the numpy formulas; HAC has no n/(n - k) factor (the docstring says so)",
      list(_cse.columns) == ["coef", "se_Classical", "p_Classical", "se_HC3", "p_HC3", "se_HAC(4)", "p_HAC(4)"]
      and _rel(_cse["coef"], _b) < 1e-10 and _rel(_cse["se_Classical"], _sc) < 1e-10 and _rel(_cse["p_Classical"], _pc) < 1e-8
      and _rel(_cse["se_HC3"], _s3) < 1e-10 and _rel(_cse["p_HC3"], _p3) < 1e-8 and _rel(_cse["se_HAC(4)"], _sh) < 1e-10 and _rel(_cse["p_HAC(4)"], _ph) < 1e-8
      and _rel(_cse["se_HAC(4)"], _sh * math.sqrt(_n10 / (_n10 - 3))) > 0.01,
      _cse)
check("v2.12.10: compare_standard_errors without hac_lags has only the classical and HC3 columns",
      list(dg.compare_standard_errors("y ~ x + z", _d10).columns) == ["coef", "se_Classical", "p_Classical", "se_HC3", "p_HC3"])

check("v2.12.10 (mutants after review r2): compare_standard_errors with hac_lags=1 has the HAC(1) column, the Bartlett "
      "sandwich with one lag", "se_HAC(1)" in dg.compare_standard_errors("y ~ x + z", _d10, hac_lags=1)
      and _rel(dg.compare_standard_errors("y ~ x + z", _d10, hac_lags=1)["se_HAC(1)"], _ols_np(_d10.y.to_numpy(), _X10, "HAC", 1)[1]) < 1e-10)
check("v2.12.10 (review r1 S3-3): compare_standard_errors with hac_lags=0 gives no HAC column, as with None (the "
      "docstring says so)", list(dg.compare_standard_errors("y ~ x + z", _d10, hac_lags=0).columns)
      == ["coef", "se_Classical", "p_Classical", "se_HC3", "p_HC3"])
import statsmodels.formula.api as _smf  # noqa: E402
_tab_ok, _star_ok, _seen = True, True, set()
for _s in range(12):
    _gs = np.random.default_rng([212105, _s])
    _dd = pd.DataFrame({"x": _gs.normal(size=40), "z": _gs.normal(size=40)})
    _dd["y"] = 0.4 * _dd.x + 0.25 * _dd.z + _gs.normal(size=40)
    _m1, _m2 = _smf.ols("y ~ x", _dd).fit(), _smf.ols("y ~ x + z", _dd).fit()
    _ct = dg.comparison_table({"(1)": _m1, "(2)": _m2}).tables[0]
    for _col, _cols in (("(1)", ["x"]), ("(2)", ["x", "z"])):
        _Xs = np.column_stack([np.ones(40)] + [_dd[c].to_numpy() for c in _cols])
        _bb, _ss, _ = _ols_np(_dd.y.to_numpy(), _Xs)
        _pp = 2 * _st.t.sf(np.abs(_bb / _ss), 40 - _Xs.shape[1])
        for _j, _nm in enumerate(["Intercept"] + _cols):
            _cell = str(_ct.loc[_nm, _col]) if _nm in _ct.index else ""
            _i = list(_ct.index).index(_nm)
            _se_cell = str(_ct.iloc[_i + 1][_col]).strip()
            _nst = int(_pp[_j] < 0.1) + int(_pp[_j] < 0.05) + int(_pp[_j] < 0.01)
            _seen.add(int(_nst))
            _star_ok = _star_ok and _cell.strip() == f"{_bb[_j]:.4f}" + "*" * _nst
            _tab_ok = _tab_ok and _se_cell == f"({_ss[_j]:.4f})"
    # v2.12.15: the row "Adj. R²" this check asked for repeated statsmodels' own "R-squared Adj." and is gone
    _tab_ok = _tab_ok and str(_ct.loc["N", "(2)"]).strip() == "40" \
        and str(_ct.loc["R-squared Adj.", "(2)"]).strip() == f"{_m2.rsquared_adj:.4f}" \
        and "Adj. R²" not in _ct.index and sum("Adj" in str(_i) for _i in _ct.index) == 1
check("v2.12.10: comparison_table: each coefficient (4 decimals) and SE in parentheses equal OLS in numpy; N and "
      "the adjusted R² once, in statsmodels' row 'R-squared Adj.' (v2.12.15: not twice); 12 designs", _tab_ok)
check("v2.12.10: comparison_table: stars by p < 0.1, < 0.05, < 0.01 from the numpy t test (0, 1, 2 and 3 stars all "
      "met in the 12 designs)", _star_ok and _seen == {0, 1, 2, 3}, _seen)

_nw = {n_: dg.newey_west_lags(n_) for n_ in (1, 2, 50, 100, 199, 249, 250, 1000, 5000)}
_nw_ref = {n_: max(1, math.floor(4 * (n_ / 100) ** (2 / 9))) for n_ in _nw}
# the integer steps 1 -> 2, 2 -> 3, 3 -> 4 and 4 -> 5 are at n = 100 (k/4)^4.5: 4.42, 27.40, 100 (exact), 272.96
check("v2.12.10: newey_west_lags is floor(4 (n/100)^(2/9)), at least 1 (Newey-West 1994), with each integer step "
      "on both sides",
      _nw == _nw_ref and list(_nw.values()) == [1, 1, 3, 4, 4, 4, 4, 6, 9]
      and [dg.newey_west_lags(n_) for n_ in (4, 5, 27, 28, 99, 100, 272, 273)] == [1, 2, 2, 3, 3, 4, 4, 5]
      # the floor of 1 binds only at n = 0: from n = 1 the formula already gives 4 x 0.01^(2/9) = 1.43
      and dg.newey_west_lags(0) == 1,
      (_nw, [dg.newey_west_lags(n_) for n_ in (4, 5, 27, 28, 99, 100, 272, 273)]))

_g11 = np.random.default_rng(212106)
_ar = np.zeros(400)
_eps = _g11.normal(size=400)
for _t in range(1, 400):
    _ar[_t] = 0.5 * _ar[_t - 1] + _eps[_t]
_many = pd.DataFrame({"ruido": _g11.normal(size=400), "passeio": np.cumsum(_g11.normal(size=400)), "ar05": _ar})
with contextlib.redirect_stdout(io.StringIO()):
    _sm = dg.stationarity_many(_many, show=False)
_orig_stat = dg.stationarity


def _fake_stat(x, name, show=True, alpha=0.05):
    t = pd.DataFrame()
    t.attrs = {"suggested_order": "I(0)", "warnings": ["first warning", "second warning"] if name == "b" else []}
    return t


dg.stationarity = _fake_stat
try:
    _sep = dg.stationarity_many(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}), show=False)
except Exception as _e_sep:                              # noqa: BLE001  (a FAIL, not a crash; review r2 S3-10)
    _sep = pd.DataFrame({"Warnings": [f"{type(_e_sep).__name__}: {_e_sep}"]})
finally:
    dg.stationarity = _orig_stat
check("v2.12.10 (review r1 S3-3): stationarity_many joins a series' warnings with ' | ' and leaves '' when there is "
      "none (stationarity replaced in the test by one that returns two warnings)",
      _sep["Warnings"].tolist() == ["", "first warning | second warning"], _sep)
check("v2.12.10: stationarity_many on white noise, a random walk and an AR(0.5) (n 400): suggested orders I(0), I(1), I(0) "
      "in the column order, each equal to stationarity()'s",
      _sm["Series"].tolist() == ["ruido", "passeio", "ar05"] and _sm["Suggested order"].tolist() == ["I(0)", "I(1)", "I(0)"]
      and all(_sm["Suggested order"][i] == dg.stationarity(_many[c], c, show=False).attrs["suggested_order"]
              for i, c in enumerate(_many.columns)), _sm)

passed = sum(results)
print(f"\n{passed}/{len(results)} checks passed")
sys.exit(0 if passed == len(results) else 1)
