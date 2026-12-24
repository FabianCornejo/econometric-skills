"""v2.12.5: propensity_score refuses separation and non-convergence; ipw and nn_match refuse scores at 0 or 1;
aipw warns on separation and heavy clipping; policy_value leaves out the units that learned the rule.

Before v2.12.5 propensity_score silenced the logit's warnings and printed a pseudo-R² of 1 and an overlap verdict
from fits that had not converged (separation: some covariate predicts the treatment perfectly); aipw returned an
ATE of 0.76 for a true 1 (SE 0.06) with 99% of the scores clipped and no warning; policy_value with idx=None valued
a rule on the units that had learned it (a depth-2 policy_tree was up to 2.4 SD too high, CI coverage down to 45%).

References (none copies the implementation): R's detectseparation 0.4.0 (linear program of Konis 2007) for the
separation verdicts and glm(family = binomial) for the scores, run once on notebook 1 and stored in
tools/r_reference/output/separation_v2125_reference.json (data: tests/data/separation_v2125.csv, built by
tools/r_reference/make_separation_v2125_data.py); the known value of a fixed rule in a simulation
(E[0.5·x1·1{x1 > 0}] = 0.5·φ(0) = 0.1995); counts constructed by hand for the 10-per-parameter notice and the
5% clipping warning. Measurements behind the numbers in docstrings and warnings: claude/scripts/v2125 of the dev
repository.

Run from the repository root:  python3 tests/test_v2125.py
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
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

import causal  # noqa: E402
import hte  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def shown(f, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = f(*a, **kw)
    return r, buf.getvalue()


def refusal(f, *a, **kw):
    """The ValueError message of f(*a, **kw), or None when it does not raise one."""
    try:
        shown(f, *a, **kw)
    except ValueError as e:
        return str(e)
    return None


read = lambda f: (ROOT / f).read_text(encoding="utf-8")  # noqa: E731

# ================================================================ 1. separation against R's detectseparation
ref = json.loads(read("tools/r_reference/output/separation_v2125_reference.json"))
dat = pd.read_csv(ROOT / "tests" / "data" / "separation_v2125.csv")
FORM = {"A": ["x1"], "B": ["x1", "z"], "C": ["x1", "x2"], "D": ["x1"], "E": ["x1", "x2", "x3"],
        "F": ["b1", "b2", "b3"], "H": ["b1", "b2", "b3"], "G": ["x1", "z"]}
check("the R reference was made with detectseparation 0.4.0 and every set converged in glm when not separated",
      "detectseparation: 0.4.0" in read("tools/r_reference/output/separation_v2125_reference.txt")
      and all(ref[k].get("converged", True) for k in FORM))
sub = {k: dat[dat["set"] == k].reset_index(drop=True) for k in FORM}
msgs = {k: refusal(causal.propensity_score, sub[k], "d", FORM[k], show=False) for k in FORM}
check("propensity_score refuses exactly the sets R calls separated (A, B, F, G) and fits the others (C, D, E, H)",
      all((msgs[k] is not None) == ref[k]["separation"] for k in FORM)
      and [k for k in FORM if ref[k]["separation"]] == ["A", "B", "F", "G"], {k: msgs[k] is not None for k in FORM})
aslist = lambda v: [v] if isinstance(v, str) else list(v)  # noqa: E731  (jsonlite writes a one-name vector as text)
names = {k: [c for c in aslist(ref[k]["infinite"]) if c != "(Intercept)"] for k in FORM if ref[k]["separation"]}
check("the refusal names the covariate whose coefficient R finds infinite (A: x1, B: z, F: b1, G: z) and no other",
      all(re.search(rf"separation: {nm[0]} predict", msgs[k] or "") for k, nm in names.items())
      and names == {"A": ["x1"], "B": ["z"], "F": ["b1"], "G": ["z"]}, {k: (msgs[k] or "")[:90] for k in names})
check("the refusal says what separation means and what to do (common support, merge categories, Firth's caveat)",
      all(all(t in (msgs[k] or "") for t in ("no maximum-likelihood estimate", "no comparison units",
                                               "Action:", "common support", "merge sparse categories", "Firth"))
          for k in names))
sp = {k: causal._separation(np.column_stack([np.ones(len(sub[k]))] + [sub[k][c] for c in FORM[k]]),
                            sub[k]["d"].to_numpy()) for k in ("A", "B", "C")}
check("complete separation (A, d = 1{x1 > 0.1}) is labelled complete with every unit predicted; B quasi-complete "
      "with fewer than all; C none", sp["A"]["kind"] == "complete" and sp["A"]["n_predicted"] == 40
      and sp["B"]["kind"] == "quasi-complete" and 0 < sp["B"]["n_predicted"] < 60 and sp["C"]["kind"] is None, sp)
def same(mine, theirs, tol):
    """Relative difference against R's value (the helper tools/validation_diffs.py measures)."""
    return abs(float(mine) - float(theirs)) <= tol * abs(float(theirs))


pairs = []
for k in ("C", "D", "E", "H"):
    ps, _ = shown(causal.propensity_score, sub[k], "d", FORM[k], show=False)
    pairs += list(zip(ps.to_numpy(), np.array(ref[k]["fitted"])))
check("without separation the scores equal R's glm fitted values, p and 1 - p each to 1e-8 relative (sets C, D, E, H)",
      len(pairs) == 510 and all([same(a, b, 1e-8) and same(1 - a, 1 - b, 1e-8) for a, b in pairs]))
psE, _ = shown(causal.propensity_score, sub["E"], "d", FORM["E"], show=False)
check("the other side of the boundary: set E (rare treatment) has a converged score within 1e-8 of 0 and is not "
      "refused (an extreme score alone is not separation)", float(psE.min()) < 1e-8 and msgs["E"] is None,
      float(psE.min()))

# ================================================================ 2. equivariance of the separation check
rng = np.random.default_rng(21251)
n = 300
x, z = rng.normal(size=n), rng.integers(0, 2, n)
d_sep = np.where(z == 1, 1, rng.random(n) < 0.3).astype(int)
d_ok = (rng.random(n) < 1 / (1 + np.exp(-0.5 * x + 0.4 * z))).astype(int)
scales = [(1, 0, 1, 0), (1e6, 1e9, 1e-6, 0), (1e-6, 0, 1e6, 1e3), (1, 1e12, 1, 0), (1e-8, 5, 1e8, -7)]
v_sep, v_ok, ps_ok, lost = [], [], [], []
for fx, sx, fz, sz in scales:
    lost.append(float(np.max(np.abs(((x * fx + sx) - sx) / fx - x))))   # what float storage of x already lost
    v_sep.append(refusal(causal.propensity_score, pd.DataFrame({"d": d_sep, "x": x * fx + sx, "z": z * fz + sz}),
                         "d", ["x", "z"], show=False))
    dfo = pd.DataFrame({"d": d_ok, "x": x * fx + sx, "z": z * fz + sz})
    v_ok.append(refusal(causal.propensity_score, dfo, "d", ["x", "z"], show=False))
    if v_ok[-1] is None:
        ps_ok.append(shown(causal.propensity_score, dfo, "d", ["x", "z"], show=False)[0].to_numpy())
check("rescaling and shifting each covariate on its own (1e-8 to 1e8, offsets to 1e12) never hides the separation "
      "and always names z", all(m and "separation: z predict" in m for m in v_sep), [(m or "")[:60] for m in v_sep])
check("... and never invents one (nor fails to converge) in data without it, at any of these scales",
      all(m is None for m in v_ok), [(m or "")[:80] for m in v_ok])
drift = [float(np.max(np.abs(p - ps_ok[0]) / ps_ok[0])) for p in ps_ok] if len(ps_ok) == len(scales) else [1.0]
check("... and the scores do not move with the units: 1e-10 relative where the data keep their digits, and no more "
      "than 10 times what storing x at that scale already lost (6e-5 with x + 1e12)",
      max(drift[:3]) < 1e-10 and all(dr <= 10 * max(lo, 1e-13) for dr, lo in zip(drift, lost)), (drift, lost))

w_near = x + 1e-8 * z    # z lives in span(x, w) only at the 1e-8 scale: 50 times the QR cut of 1e-10, below 1e-7
m_near = refusal(causal.propensity_score, pd.DataFrame({"d": d_sep, "x": x, "w": w_near}), "d", ["x", "w"], show=False)
check("a separating direction carried by two nearly collinear columns (w = x + 1e-8·z) is still found",
      m_near is not None and "quasi-complete separation" in m_near, m_near)
one = pd.DataFrame({"d": d_ok, "x": x, "z": 0})
k1 = int(np.flatnonzero(d_ok == 1)[0])
one.loc[k1, "z"] = 1                         # z = 1 for a single treated unit: the smallest separation there is
m_one = refusal(causal.propensity_score, one, "d", ["x", "z"], show=False)
sp1 = causal._separation(np.column_stack([np.ones(n), x, one["z"]]), d_ok)
check("a single treated unit set apart by z is quasi-complete separation (the linear program's optimum is 1, the "
      "smallest possible) and is refused, naming z and 'about 1 of 300'", m_one is not None
      and "quasi-complete separation: z predict(s) d perfectly for about 1 of 300 units" in m_one
      and sp1["n_predicted"] == 1, m_one)
x2 = rng.normal(size=n)
both = refusal(causal.propensity_score, pd.DataFrame({"d": (x + 0.3 * x2 > 0).astype(int), "x": x, "x2": x2}), "d",
               ["x", "x2"], show=False)
check("separation by an uneven combination (d = 1{x + 0.3·x2 > 0}) names both covariates and all units",
      both is not None and "complete separation: x, x2 predict(s) d perfectly for all 300 units" in both, both)
xt = np.r_[x[:298], 0.0, 0.0]                # two units tied at the threshold, one treated and one not
tie = refusal(causal.propensity_score, pd.DataFrame({"d": np.r_[(x[:298] > 0).astype(int), 1, 0], "x": xt}), "d",
              ["x"], show=False)
check("quasi-complete separation with margins of every size (d = 1{x > 0} and two units tied at 0): the count is "
      "the 298 units off the threshold", tie is not None and "for about 298 of 300 units" in tie, tie)
nB = int(sub["B"]["z"].sum())
check(f"set B: the count is the {nB} units with z = 1 (R's infinite coefficient is z's)",
      f"about {nB} of 60 units" in (msgs["B"] or ""), msgs["B"])

# ================================================================ 3. no score from a fit that failed
# columns that add nothing to the column space: left out with a NOTICE, the scores those of the model without them
# (before the review's E2 the refusal depended on rounding: 24 of 40 such samples refused, 16 fitted, in 0.15)
ok_c, ok_g, ref_c, ref_g = [], [], [], []
for sd_ in range(12):
    rg = np.random.default_rng(500 + sd_)
    xx = rg.normal(size=80)
    dd = (rg.random(80) < 1 / (1 + np.exp(-0.7 * xx))).astype(int)
    gg = rg.choice(list("abc"), 80)
    D = pd.DataFrame({"d": dd, "x": xx, "c": 3.0, "ga": (gg == "a") * 1.0, "gb": (gg == "b") * 1.0,
                      "gc": (gg == "c") * 1.0})
    pc, _ = shown(causal.propensity_score, D, "d", ["x", "c"], show=False)
    pg, _ = shown(causal.propensity_score, D, "d", ["x", "ga", "gb", "gc"], show=False)
    rc, _ = shown(causal.propensity_score, D, "d", ["x"], show=False)
    rgf, _ = shown(causal.propensity_score, D, "d", ["x", "ga", "gb"], show=False)
    ok_c.append(pc.attrs["warnings"]); ok_g.append(pg.attrs["warnings"])
    ref_c.append(float(np.max(np.abs(pc - rc)))); ref_g.append(float(np.max(np.abs(pg - rgf))))
check("a covariate constant in the sample (c = 3) is left out with a NOTICE naming c, in every one of 12 samples, "
      "and the scores equal those without c (1e-12)", all(len(w) == 1 and w[0]["level"] == "notice"
      and w[0]["message"].startswith("c left out of the logit") for w in ok_c) and max(ref_c) < 1e-12, (ok_c[:1], ref_c))
check("the dummy trap (x + ga + gb + gc with a constant) leaves out gc with a NOTICE; the scores equal x + ga + gb",
      all(w[0]["level"] == "notice" and w[0]["message"].startswith("gc left out of the logit") for w in ok_g)
      and max(ref_g) < 1e-12,
      (ok_g[:1], ref_g))
import statsmodels.discrete.discrete_model as sdm  # noqa: E402
_orig_fit = sdm.Logit.fit
sdm.Logit.fit = lambda self, *a, **kw: _orig_fit(self, *a, **{**kw, "maxiter": 1})
try:
    m = refusal(causal.propensity_score, sub["C"], "d", FORM["C"], show=False)
    out_nc = shown_txt = None
    try:
        _, shown_txt = shown(causal.propensity_score, sub["C"], "d", FORM["C"], show=True)
    except ValueError:
        pass
finally:
    sdm.Logit.fit = _orig_fit
check("a logit that stops before converging (maxiter 1, no separation) is refused with both actions (separation, "
      "nearly collinear covariates), and nothing is printed", m is not None and "did not converge" in m
      and "common support" in m and "nearly collinear covariates" in m and shown_txt is None, m)


def _raise_linalg(self, *a, **kw):
    raise np.linalg.LinAlgError("Singular matrix")


sdm.Logit.fit = _raise_linalg
try:
    m_la = refusal(causal.propensity_score, sub["C"], "d", FORM["C"], show=False)
finally:
    sdm.Logit.fit = _orig_fit
check("a singular information matrix in the fit (mock; nearly collinear columns reach it at random, 1e-8 apart) "
      "gives the skill's ValueError with the action, not numpy's", m_la is not None
      and "information matrix is singular" in m_la and "drop or combine nearly collinear covariates" in m_la, m_la)
check("a binary treatment with both values is required",
      "binary" in (refusal(causal.propensity_score, sub["C"].assign(d=1), "d", FORM["C"]) or ""))

# ================================================================ 4. what a successful fit prints and records
psC, txt = shown(causal.propensity_score, sub["C"], "d", FORM["C"])
u = psC.attrs.get("used", {})
check("attrs: used with n, formula, converged, separation, per_parameter, version",
      u.get("n") == 80 and u.get("formula") == "d ~ x1 + x2" and u.get("converged") is True
      and u.get("separation") is False and u.get("per_parameter", 0) > 10
      and u.get("skill_version") and psC.attrs.get("warnings") == [] and psC.name == "pscore", u)
check("stdout keeps the overlap summary and the verdict", all(t in txt for t in (
    "Propensity score (logit, pseudo-R²", "treated  range/5-95%", "share with ps outside [0.1, 0.9]")), txt)
dC = sub["C"]["d"].to_numpy() == 1
rng_t = f"treated  range/5-95%: [{psC[dC].min():.3f}, "
rng_c = f"controls range/5-95%: [{psC[~dC].min():.3f}, "
check("the printed ranges are those of the treated and of the controls (minimum of each group, set C)",
      rng_t in txt and rng_c in txt and psC[dC].min() != psC[~dC].min(), txt)


def epv_case(n1, n_all=60):
    xx = np.linspace(-1, 1, n_all)
    dd = np.zeros(n_all, int)
    dd[np.linspace(0, n_all - 1, n1).round().astype(int)] = 1
    return pd.DataFrame({"d": dd, "x": xx, "w": np.cos(7 * xx)})


p20, t20 = shown(causal.propensity_score, epv_case(30), "d", ["x", "w"])     # 30 / 3 = 10.0
p29, t29 = shown(causal.propensity_score, epv_case(29), "d", ["x", "w"])     # 29 / 3 = 9.67
check("10 units of the smaller group per parameter: no notice; 9.67: a NOTICE with its action, printed",
      p20.attrs["warnings"] == [] and "NOTICE" not in t20
      and len(p29.attrs["warnings"]) == 1 and p29.attrs["warnings"][0]["level"] == "notice"
      and "9.7 units of the smaller group per logit parameter" in t29 and "it can also say 'fine'" in t29
      and "action: do not lean on the overlap verdict" in t29, (p20.attrs["warnings"], t29[-400:]))
check("per_parameter is the smaller group over the parameters, counted by hand: 30/3 = 10 and 29/3 (60 units, "
      "intercept, x, w)", p20.attrs["used"]["per_parameter"] == 10.0 and p29.attrs["used"]["per_parameter"] == 29 / 3)
p31, _ = shown(causal.propensity_score, epv_case(31), "d", ["x", "w"], show=False)   # 31 treated: controls are 29
check("... the smaller group may be the controls: 31 treated of 60 gives 29/3 and the NOTICE",
      p31.attrs["used"]["per_parameter"] == 29 / 3 and [w["level"] for w in p31.attrs["warnings"]] == ["notice"])

# missing values: NaN where the row was dropped, the other rows aligned with df's (unsorted, repeated) index
rg = np.random.default_rng(77)
dm = pd.DataFrame({"d": (rg.random(40) < 0.5).astype(int), "x": rg.normal(size=40), "w": rg.normal(size=40)},
                  index=rg.permutation(np.r_[np.arange(38), 5, 5]))
dm.iloc[[3, 17], dm.columns.get_loc("x")] = np.nan
dm["d"] = dm["d"].astype(float)
dm.iloc[25, dm.columns.get_loc("d")] = np.nan
pm, tm = shown(causal.propensity_score, dm, "d", ["x", "w"])
import statsmodels.formula.api as smf  # noqa: E402
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    dz = dm.reset_index(drop=True)          # statsmodels' predict itself fails on repeated labels with NaN rows
    old = smf.logit("d ~ x + w", dz).fit(disp=False).predict(dz)
keep_rows = dm[["d", "x"]].notna().all(axis=1).to_numpy()
check("with missing values and an unsorted index with a repeated label: NaN exactly on the rows with a missing "
      "covariate or treatment, the other scores equal statsmodels' predict row by row (1e-12), and show=True runs",
      pm.index.equals(dm.index) and np.array_equal(np.flatnonzero(pm.isna().to_numpy()), [3, 17, 25])
      and np.allclose(pm.to_numpy()[keep_rows], old.to_numpy()[keep_rows], rtol=1e-12, atol=0)
      and "share with ps outside" in tm, (np.flatnonzero(pm.isna().to_numpy()), tm[:80]))
dd_ = pd.DataFrame({"d": rg.integers(0, 2, 60), "x": rg.normal(size=60)}, index=[i // 2 for i in range(60)])
check("a repeated index with show=True (the default) runs (v2.12.5 review A1: IndexError)",
      refusal(causal.propensity_score, dd_, "d", ["x"]) is None)

# the guard WARNING without a constant column and a column far from zero (v2.12.5, decision E8 of review r7)
only_guard = lambda ws: len(ws) == 1 and ws[0]["level"] == "warning" and "far from zero" in ws[0]["message"]  # noqa: E731

# a logit with known parameters: n 20000, P(d = 1) = expit(-0.4 + 0.8 x1 - 0.5 x2)
rg = np.random.default_rng(2125)
Xk = rg.normal(size=(20000, 2))
pk = 1 / (1 + np.exp(-(-0.4 + 0.8 * Xk[:, 0] - 0.5 * Xk[:, 1])))
dk = pd.DataFrame({"d": (rg.random(20000) < pk).astype(int), "x1": Xk[:, 0], "x2": Xk[:, 1]})
psk, _ = shown(causal.propensity_score, dk, "d", ["x1", "x2"], show=False)
# bound from the true parameters, not from the fit: |p_hat - p| <= 0.25·|x_i|·|b_hat - b|, and |b_hat - b|^2 is at
# most the 0.999 quantile of chi2(3) times the largest eigenvalue of V = (X'WX)^-1 at the true b (v2.12.5 review r2,
# B5: the first bound, "about 0.04", was a guess; this one is 0.0955 here, for a largest error of 0.037; review r3, C4)
Xk1 = np.column_stack([np.ones(20000), Xk])
Vk = np.linalg.inv(Xk1.T @ (Xk1 * (pk * (1 - pk))[:, None]))
bound_k = 0.25 * float(np.max(np.linalg.norm(Xk1, axis=1))) * float(np.sqrt(stats.chi2.ppf(0.999, 3) * np.linalg.eigvalsh(Vk).max()))
check("known parameters (n 20000): every score within the bound from the true information matrix, mean absolute "
      "error below 0.01", float(np.max(np.abs(psk - pk))) < bound_k and float(np.mean(np.abs(psk - pk))) < 0.01,
      (float(np.max(np.abs(psk - pk))), bound_k))

# scores at 0 or 1 in floating point without separation (review A2): a WARNING where the score is born
sat = None
for sd_ in range(60):
    rg = np.random.default_rng(sd_)
    xx = rg.normal(size=200)
    D = pd.DataFrame({"d": (rg.random(200) < 1 / (1 + np.exp(-15 * xx))).astype(int), "x": xx,
                      "y": rg.normal(size=200)})
    if refusal(causal.propensity_score, D, "d", ["x"], show=False) is None:
        ps_, _ = shown(causal.propensity_score, D, "d", ["x"], show=False)
        if ((ps_ == 0) | (ps_ == 1)).any():
            sat = (D, ps_)
            break
check("slope 15, no separation, some scores exactly 0 or 1: a WARNING with the action (trim=, or drop those units)",
      sat is not None and any(w["level"] == "warning" and "within about 2e-16 of 0 or 1" in w["message"]
                              and "trim=(0.01, 0.99)" in w["action"] for w in sat[1].attrs["warnings"]))
m_sat = refusal(causal.ipw, sat[0], "y", "d", sat[1]) if sat else None
check("... ipw refuses them without claiming separation and points to trim=; with trim=(0.01, 0.99) it runs",
      m_sat is not None and "no comparison units" in m_sat and "trim=(0.01, 0.99)" in m_sat
      and "separation" not in m_sat and refusal(causal.ipw, sat[0], "y", "d", sat[1], trim=(0.01, 0.99)) is None,
      m_sat)

# the same |x'b| on the side of 0: scores below 1.1e-16 but not 0, the WARNING too (review r2, B3), and ipw runs
low = None
for sd_ in range(60):
    rg = np.random.default_rng(sd_)
    xx = rg.normal(size=200)
    D = pd.DataFrame({"d": (rg.random(200) < 1 / (1 + np.exp(15 * xx))).astype(int), "x": xx, "y": rg.normal(size=200)})
    if refusal(causal.propensity_score, D, "d", ["x"], show=False) is None:
        ps_, _ = shown(causal.propensity_score, D, "d", ["x"], show=False)
        if (ps_ < 1.1e-16).any() and not (ps_ == 1).any() and not (ps_ == 0).any():
            low = (D, ps_)
            break
check("scores within 1.1e-16 of 0 (none exactly 0 or 1): the same WARNING; ipw accepts them (it refuses only 0 and 1)",
      low is not None and any(w["level"] == "warning" and "within about 2e-16 of 0 or 1" in w["message"]
                              for w in low[1].attrs["warnings"])
      and refusal(causal.ipw, low[0], "y", "d", low[1]) is None)
# and no WARNING short of the edge (review r3, C7; r4, D3: the first check saw only 33, and cuts at 34 and 36
# survived): three samples found once by search, with a largest |x'b| near 33, 34.7 and 36.5, pass silently
quiet = []
for slope_, sd_, lo_, hi_ in ((12, 1007, 31, 34), (12, 2014, 34.2, 36), (13, 2044, 36.05, 36.7)):
    rg = np.random.default_rng(sd_)
    xx = rg.normal(size=200)
    D = pd.DataFrame({"d": (rg.random(200) < 1 / (1 + np.exp(-slope_ * xx))).astype(int), "x": xx})
    m_ = refusal(causal.propensity_score, D, "d", ["x"], show=False)
    ps_ = None if m_ else shown(causal.propensity_score, D, "d", ["x"], show=False)[0]
    with np.errstate(divide="ignore"):
        top = None if ps_ is None else float(np.max(np.abs(np.log(ps_) - np.log1p(-ps_))))
    quiet.append((top, lo_, hi_, None if ps_ is None else ps_.attrs["warnings"]))
check("largest |x'b| of about 33, 34.7 and 36.5 without separation: no WARNING about the edges",
      all(t_ is not None and lo_ < t_ < hi_ and not any("of 0 or 1 (|x'b|" in w["message"] for w in w_)
          for t_, lo_, hi_, w_ in quiet), quiet)
# and the WARNING just above the cut (review r5, O1: a cut of 36.75 survived): one unit on the side of 0 placed at
# |x'b| of about 36.743 with the slope of a first fit (a unit at p near 1e-16 barely moves the fit)
rg = np.random.default_rng(4000)
xo = rg.normal(size=200)
do_ = (rg.random(200) < 1 / (1 + np.exp(-4 * xo))).astype(int)
p0o, _ = shown(causal.propensity_score, pd.DataFrame({"d": do_, "x": xo}), "d", ["x"], show=False)
b1o, b0o = np.polyfit(xo, np.log(p0o) - np.log1p(-p0o), 1)
io_ = int(np.argmin(xo))
xo2 = xo.copy()
xo2[io_] = (-36.743 - b0o) / b1o
p1o, _ = shown(causal.propensity_score, pd.DataFrame({"d": do_, "x": xo2}), "d", ["x"], show=False)
topo = float(np.max(-np.log(p1o)))
check("one unit at |x'b| between 36.7368 and 36.75 (side of 0, score about 1.1e-16, not 0): the WARNING",
      do_[io_] == 0 and 36.7368 <= topo < 36.75 and float(np.min(p1o)) > 0
      and any("within about 2e-16 of 0 or 1" in w["message"] for w in p1o.attrs["warnings"]),
      (topo, p1o.attrs["warnings"]))

# the constant in the span without a constant column ("-1 + C(g)") and an offset of 1e9 to 1e12 (review r2, B1)
rg = np.random.default_rng(7)
xg, gg = rg.normal(size=300), rg.choice(list("abc"), 300)
dg = (rg.random(300) < 1 / (1 + np.exp(-(0.9 * xg + 0.5 * (gg == "b"))))).astype(int)
Dg = pd.DataFrame({"d": dg, "g": gg, "xc": xg})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    refg = smf.logit("d ~ C(g) + xc", Dg).fit(disp=False).predict(Dg).to_numpy()
offs = {}
for off in (1e9, 1e12):
    pg_, _ = shown(causal.propensity_score, Dg.assign(xs=xg + off), "d", formula="-1 + C(g) + xs", show=False)
    lost_g = float(np.max(np.abs((xg + off) - off - xg)))
    offs[off] = (float(np.max(np.abs(pg_.to_numpy() - refg) / np.minimum(refg, 1 - refg))), lost_g, pg_.attrs["warnings"])
check("'-1 + C(g) + xs' with xs = x + 1e9 and + 1e12: no column left out (only the WARNING of a column far from zero), the scores those of C(g) + x within 1000 "
      "times what storing x at that offset lost (before: xs dropped and the scores 3.24 off, relative)",
      all(only_guard(w) and dif <= 1e3 * max(lo, 1e-13) for dif, lo, w in offs.values()), offs)
Dm = pd.DataFrame({"d": dg, "x": xg, "x2": rg.normal(size=300), "ga": (gg == "a") * 1.0, "gb": (gg == "b") * 1.0,
                   "gc": (gg == "c") * 1.0})
pmid, _ = shown(causal.propensity_score, Dm, "d", ["x", "ga", "gb", "gc", "x2"], show=False)
rmid, _ = shown(causal.propensity_score, Dm, "d", ["x", "ga", "gb", "x2"], show=False)
check("a redundant column in the middle of the formula (gc before x2): gc left out, the scores those without it "
      "(1e-12; dropping it after a plain QR left x2 partly outside the basis)",
      pmid.attrs["warnings"][0]["message"].startswith("gc left out") and float(np.max(np.abs(pmid - rmid))) < 1e-12)
zz = np.random.default_rng(99).normal(size=300)     # a direction outside the model's columns
Dz = Dm.assign(zero=0.0, w11=Dm["x"] + 1e-11 * zz, w9=Dm["x"] + 1e-9 * zz)
pz, _ = shown(causal.propensity_score, Dz, "d", ["x", "zero", "x2"], show=False)
pw, _ = shown(causal.propensity_score, Dz, "d", ["x", "x2", "w11"], show=False)
p9, _ = shown(causal.propensity_score, Dz, "d", ["x", "x2", "w9"], show=False)
check("the rank cut (1e-10 on unit-norm columns): a column of zeros and one 1e-11 from x along a new direction are "
      "named in the NOTICE; one 1e-9 from x is kept", pz.attrs["warnings"][0]["message"].startswith("zero left out")
      and pw.attrs["warnings"][0]["message"].startswith("w11 left out")
      and not any("left out" in w["message"] for w in p9.attrs["warnings"]),
      (pz.attrs["warnings"], pw.attrs["warnings"], p9.attrs["warnings"]))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rnc = smf.logit("d ~ -1 + x + x2", Dm).fit(disp=False).predict(Dm).to_numpy()
pnc, _ = shown(causal.propensity_score, Dm, "d", formula="-1 + x + x2", show=False)
Done = pd.DataFrame({"d": dg, "g": gg, "one": 1.0})
pone, _ = shown(causal.propensity_score, Done, "d", formula="-1 + C(g) + one", show=False)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rone = smf.logit("d ~ C(g)", Done).fit(disp=False).predict(Done).to_numpy()
check("'-1 + C(g) + one': the NOTICE names the last dummy, as the docstring says, and the scores are those of C(g)",
      pone.attrs["warnings"][0]["message"].startswith("C(g)[c] left out")
      and float(np.max(np.abs(pone.to_numpy() - rone))) < 1e-12, pone.attrs["warnings"])
check("a model without a constant (-1 + x + x2) is fitted as such: the scores equal statsmodels' (1e-12)",
      float(np.max(np.abs(pnc.to_numpy() - rnc))) < 1e-12)
near = {}
for eps in (1e-6, 1e-9):
    rg = np.random.default_rng(11)
    xa, za = rg.normal(size=300), rg.normal(size=300)
    Dn = pd.DataFrame({"d": (rg.random(300) < 1 / (1 + np.exp(-(0.5 * xa + 0.7 * za)))).astype(int), "x": xa,
                       "w": xa + eps * za, "z": za})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rn = smf.logit("d ~ x + z", Dn).fit(disp=False).predict(Dn).to_numpy()
    mn = refusal(causal.propensity_score, Dn, "d", ["x", "w"], show=False)
    pn = shown(causal.propensity_score, Dn, "d", ["x", "w"], show=False)[0].to_numpy() if mn is None else None
    near[eps] = (mn, None if pn is None else float(np.max(np.abs(pn - rn) / np.minimum(rn, 1 - rn))))
check("columns 1e-6 and 1e-9 apart without separation are fitted (review r2, E3), the scores those of x and z within "
      "1e-13/eps (the rounding of storing w, times 1000)",
      all(m_ is None and d_ is not None and d_ <= 1e-13 / e_ for e_, (m_, d_) in near.items()), near)


# review r3: models without a constant. C1: x + c with c far from zero is nearly constant; with the projection cut at
# 1e-8·sqrt(n) the function took the constant as in the span and fitted another model (scores 0.46 off, and with
# 1e9 a refusal for a separation that does not exist). Reference: the one-parameter MLE by Newton on a = b·c, with
# z = xs/c (same model, a well-scaled parameter); statsmodels' own logit stops early here and is not the reference.
def mle_one(z, dd):
    a = 0.0
    for _ in range(100):
        p_ = 1 / (1 + np.exp(-a * z))
        step = float(np.sum(z * (dd - p_)) / np.sum(z * z * p_ * (1 - p_)))
        a += step
        if abs(step) < 1e-15 * max(1.0, abs(a)):
            break
    return 1 / (1 + np.exp(-a * z))


rg = np.random.default_rng(31)
x1c = rg.normal(size=400)
d1c = (rg.random(400) < 1 / (1 + np.exp(-(0.8 * x1c - 0.3)))).astype(int)
c1 = {}
for c_ in (1e8, 1e9, 1e12):
    D1 = pd.DataFrame({"d": d1c, "xs": x1c + c_})
    m1 = refusal(causal.propensity_score, D1, "d", formula="-1 + xs", show=False)
    p1 = None if m1 else shown(causal.propensity_score, D1, "d", formula="-1 + xs", show=False)[0].to_numpy()
    c1[c_] = (m1, None if p1 is None else float(np.max(np.abs(p1 - mle_one(D1["xs"].to_numpy() / c_, d1c)))))
check("'-1 + xs' with xs = x + 1e8, 1e9 and 1e12 (no constant in the model): no refusal, the scores those of the "
      "one-parameter MLE within 1e-6 (review r3, C1: 0.46 off, and a false 'complete separation' with 1e9)",
      all(m_ is None and d_ is not None and d_ < 1e-6 for m_, d_ in c1.values()), c1)
# the tighter cut still finds the constant in the span with many rows and large offsets (review r4, D1: with
# lstsq's default rcond, which grows with n, the constant was lost from an offset of 3e10 and xs dropped, scores
# 7.34 off); tolerance as in the B1 check: 1000 times what storing x at that offset lost
rg = np.random.default_rng(32)
gL = rg.choice(["a", "b", "c"], 100000)
xL = rg.normal(size=100000)
DL = pd.DataFrame({"d": (rg.random(100000) < 1 / (1 + np.exp(-(0.6 * xL + 0.4 * (gL == "b"))))).astype(int),
                   "g": gL, "xc": xL})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rL = smf.logit("d ~ C(g) + xc", DL).fit(disp=False).predict(DL).to_numpy()
bigL = {}
for off in (1e9, 1e11, 1e12):
    pL, _ = shown(causal.propensity_score, DL.assign(xs=xL + off), "d", formula="-1 + C(g) + xs", show=False)
    lostL = float(np.max(np.abs((xL + off) - off - xL)))
    bigL[off] = (float(np.max(np.abs(pL.to_numpy() - rL) / np.minimum(rL, 1 - rL))), lostL, pL.attrs["warnings"])
check("'-1 + C(g) + xs' with n 100000 and xs = x + 1e9, 1e11 and 1e12: the constant is found in the span (no "
      "column left out) and the scores are those of C(g) + x within 1000 times what storing x lost",
      all(only_guard(w) and dif <= 1e3 * max(lo, 1e-13) for dif, lo, w in bigL.values()), bigL)
# the column far from zero before the columns that make up the constant (review r6, G1: the projection's Gram-
# Schmidt in the formula's order cut f, the constant was lost and the scores were 4 to 13 times off)
rg = np.random.default_rng(35)
xm = rg.normal(size=300)
mm = (rg.random(300) < 0.4) * 1.0
Dmf = pd.DataFrame({"d": (rg.random(300) < 1 / (1 + np.exp(-(0.7 * xm + 0.5 * mm - 0.2)))).astype(int), "xc": xm,
                    "m": mm, "f": 1 - mm})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rmf = smf.logit("d ~ xc + m", Dmf).fit(disp=False).predict(Dmf).to_numpy()
mfo = {}
# review r7, H2: the sign and the scale of the key (|mean| of the unit-norm columns) are held by -(x + c) and by
# x + c in another unit
for tag, xs_ in (("1e11", xm + 1e11), ("1e12", xm + 1e12), ("-(x + 1e11)", -(xm + 1e11)),
                 ("(x + 1e11)·1e-15", (xm + 1e11) * 1e-15)):
    pmf, _ = shown(causal.propensity_score, Dmf.assign(xs=xs_), "d", formula="-1 + xs + m + f", show=False)
    sc_ = 1e-15 if "1e-15" in tag else (-1.0 if tag.startswith("-") else 1.0)
    off = 1e12 if tag == "1e12" else 1e11
    lost_mf = float(np.max(np.abs(xs_ / sc_ - off - xm)))
    mfo[tag] = (float(np.max(np.abs(pmf.to_numpy() - rmf) / np.minimum(rmf, 1 - rmf))), lost_mf, pmf.attrs["warnings"])
check("'-1 + xs + m + f' (f = 1 - m) with xs = x + 1e11, 1e12, -(x + 1e11) and (x + 1e11)·1e-15: the constant is "
      "found (no column left out; only the WARNING of a column far from zero) and the "
      "scores are those of d ~ x + m within 1000 times what storing x lost",
      all(only_guard(w) and dif <= 1e3 * max(lo, 1e-13) for dif, lo, w in mfo.values()), mfo)
# a negative constant column is a constant column (review r4, D3: "X[0] > 0" survived)
rg = np.random.default_rng(34)
xn = rg.normal(size=300)
Dneg = pd.DataFrame({"d": (rg.random(300) < 1 / (1 + np.exp(-(0.7 * xn - 0.2)))).astype(int), "x": xn, "neg": -2.0})
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rneg = smf.logit("d ~ x", Dneg).fit(disp=False).predict(Dneg).to_numpy()
pneg, _ = shown(causal.propensity_score, Dneg, "d", formula="-1 + x + neg", show=False)
check("'-1 + x + neg' with neg = -2: no column left out, the scores those of d ~ x with a constant (1e-12)",
      pneg.attrs["warnings"] == [] and float(np.max(np.abs(pneg.to_numpy() - rneg))) < 1e-12, pneg.attrs["warnings"])
pnp, _ = shown(causal.propensity_score, Dneg.assign(pos=3.0), "d", formula="-1 + neg + pos + x", show=False)
check("'-1 + neg + pos + x' (two constant columns): the NOTICE names pos, the later one, not neg (review r5, E2: "
      "with 'X[0] > 0' the negative column was not constant and neg was named)",
      pnp.attrs["warnings"][0]["message"].startswith("pos left out")
      and float(np.max(np.abs(pnp.to_numpy() - rneg))) < 1e-12, pnp.attrs["warnings"])
# review r7, H1: two columns near the constant (N = m + c, xs = x + c); with the key not rounded, which came first
# in the projection was decided by rounding, and the constant was lost or found with the order of the rows
h1_ = []
for k_ in range(10):
    o_ = np.random.default_rng(500 + k_).permutation(300)
    Dh = pd.DataFrame({"d": Dmf["d"].to_numpy()[o_], "xc": xm[o_], "m": mm[o_]})
    Dh["N"], Dh["xs"] = Dh["m"] + 1e11, Dh["xc"] + 1e11
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rh = smf.logit("d ~ xc + m", Dh).fit(disp=False).predict(Dh).to_numpy()
    ph, _ = shown(causal.propensity_score, Dh, "d", formula="-1 + N + m + xs", show=False)
    h1_.append((float(np.max(np.abs(ph.to_numpy() - rh) / np.minimum(rh, 1 - rh))), ph.attrs["warnings"]))
check("'-1 + N + m + xs' (N = m + 1e11, xs = x + 1e11) in 10 orders of the rows: the constant is found every time "
      "(only the WARNING of a column far from zero) and the scores are those of d ~ x + m within 1e-3 (review r7, H1)",
      all(only_guard(w) and e_ < 1e-3 for e_, w in h1_), [e_ for e_, _ in h1_])
# the precision of the key (review r8, J3: rounded to 6 places, xs = x + 1e11 and N = m + 1e3 tied and the
# constant was lost in 20 of 20 orders)
h1k = []
for k_ in range(5):
    o_ = np.random.default_rng(600 + k_).permutation(300)
    Dk = pd.DataFrame({"d": Dmf["d"].to_numpy()[o_], "xc": xm[o_], "m": mm[o_]})
    Dk["xs"], Dk["N"] = Dk["xc"] + 1e11, Dk["m"] + 1e3
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rk = smf.logit("d ~ xc + m", Dk).fit(disp=False).predict(Dk).to_numpy()
    pk_, _ = shown(causal.propensity_score, Dk, "d", formula="-1 + xs + m + N", show=False)
    h1k.append((float(np.max(np.abs(pk_.to_numpy() - rk) / np.minimum(rk, 1 - rk))), pk_.attrs["warnings"]))
check("'-1 + xs + m + N' (xs = x + 1e11, N = m + 1e3) in 5 orders of the rows: the constant is found every time "
      "(only the WARNING of a column far from zero) and the scores are those of d ~ x + m within 1e-3",
      all(only_guard(w) and e_ < 1e-3 for e_, w in h1k), [e_ for e_, _ in h1k])
# the guard WARNING (decision E8 of review r7): without a constant column, from |mean| of 1e4 times the SD; measured
# failures start at 1e5 ("-1 + a + b", b = 1 - a) and 1e7 ("-1 + xs + N + m"); nothing with a constant column
gw = {}
for tag, f_, D_ in (("-1 + C(g) + xs, 1e5", "-1 + C(g) + xs", Dg.assign(xs=xg + 1e5)),
                    ("-1 + C(g) + xs, 1e3", "-1 + C(g) + xs", Dg.assign(xs=xg + 1e3)),
                    ("-1 + C(g) + year", "-1 + C(g) + xs", Dg.assign(xs=np.round(2012 + 7 * xg))),
                    ("xs + m with a constant, 1e10", "xs + m", Dmf.assign(xs=xm + 1e10)),
                    ("-1 + xs + N + m, 1e7", "-1 + xs + N + m", Dmf.assign(xs=xm + 1e7, N=mm + 1e7)),
                    # review r8, J3: the threshold, a negative constant column, and a column of zeros
                    ("-1 + C(g) + xs, 2e4", "-1 + C(g) + xs", Dg.assign(xs=xg + 2e4)),
                    ("-1 + C(g) + xs, 5e3", "-1 + C(g) + xs", Dg.assign(xs=xg + 5e3)),
                    ("-1 + neg + xs, 1e5", "-1 + neg + xs", Dg.assign(xs=xg + 1e5, neg=-2.0)),
                    ("-1 + z0 + C(g) + xs, 1e5", "-1 + z0 + C(g) + xs", Dg.assign(xs=xg + 1e5, z0=0.0))):
    pw_, _ = shown(causal.propensity_score, D_, "d", formula=f_, show=False)
    gw[tag] = [(w["level"], w["message"][:40]) for w in pw_.attrs["warnings"]]
gfar = {t: any(lv == "warning" and "far from zero" in m_ for lv, m_ in w) for t, w in gw.items()}
check("the WARNING of a column far from zero: '-1 + C(g) + xs' with 1e5 and 2e4 names xs; not with 5e3, 1e3, a "
      "year, a constant column with 1e10 or a negative constant column; a column of zeros is not a constant column; "
      "and '-1 + xs + N + m' with 1e7 (scores wrong there, measured) gets it",
      gfar == {"-1 + C(g) + xs, 1e5": True, "-1 + C(g) + xs, 1e3": False, "-1 + C(g) + year": False,
               "xs + m with a constant, 1e10": False, "-1 + xs + N + m, 1e7": True, "-1 + C(g) + xs, 2e4": True,
               "-1 + C(g) + xs, 5e3": False, "-1 + neg + xs, 1e5": False, "-1 + z0 + C(g) + xs, 1e5": True}
      and gw["-1 + C(g) + xs, 1e5"][0][1].startswith("xs far from zero (1e+05"), gw)
# C2: a column of zeros without a constant in the model is not a constant column
rg = np.random.default_rng(33)
xpz = np.abs(rg.normal(size=300)) + 0.5
dpz = (rg.random(300) < 1 / (1 + np.exp(-(0.4 * xpz - 0.3)))).astype(int)
p2z, _ = shown(causal.propensity_score, pd.DataFrame({"d": dpz, "xp": xpz, "zero": 0.0}), "d",
               formula="-1 + xp + zero", show=False)
d2z = float(np.max(np.abs(p2z.to_numpy() - mle_one(xpz, dpz))))
check("'-1 + xp + zero': zero named in the NOTICE and the scores those of the one-parameter logit in xp (1e-10; "
      "review r3, C2: the zero column centred xp and the scores were 0.06 off)",
      p2z.attrs["warnings"][0]["message"].startswith("zero left out") and d2z < 1e-10, (d2z, p2z.attrs["warnings"]))

# ================================================================ 5. ipw and nn_match refuse scores at 0 or 1
dfi = pd.DataFrame({"y": rng.normal(size=50), "t": np.r_[np.ones(25), np.zeros(25)].astype(int)})
e_ok = np.full(50, 0.5)
for f, nm in ((causal.ipw, "ipw"), (causal.nn_match, "nn_match")):
    bad = [refusal(f, dfi, "y", "t", np.r_[e_ok[:-1], v]) for v in (0.0, 1.0, np.nan, 1.2)]
    edge_ok = all(b and b.startswith(nm) and "1 scores are 0 or 1" in b and "no comparison units" in b
                  and "separation" not in b for b in bad[:2] + bad[3:])
    nan_ok = bool(bad[2]) and "1 scores are missing" in bad[2] and "ps.notna()" in bad[2] and "separation" not in bad[2]
    trim_said = all(("trim=" in b) == (nm == "ipw") for b in bad[:2] + bad[3:])
    check(f"{nm}: a score of 0, 1 or above 1 is refused as 'no comparison units', a NaN as a missing row, each with "
          "its action and none claiming separation; only ipw offers trim=", edge_ok and nan_ok and trim_said, bad)
    check(f"{nm}: scores strictly inside (0, 1), even 1e-12 from an edge, are accepted",
          refusal(f, dfi, "y", "t", np.r_[e_ok[:-2], 1e-12, 1 - 1e-12]) is None)
check("ipw: trim= that removes the units at 0 or 1 is legitimate and runs",
      refusal(causal.ipw, dfi, "y", "t", np.r_[e_ok[:-2], 0.0, 1.0], trim=(0.05, 0.95)) is None)
both_ = refusal(causal.ipw, dfi, "y", "t", np.r_[e_ok[:-2], np.nan, 0.0])
check("ipw: a NaN and a 0 together: both messages, joined", both_ is not None and "1 scores are missing" in both_
      and "1 scores are 0 or 1" in both_, both_)
check("ipw: a NaN score is refused even when trim= would have dropped it silently",
      "strictly between 0 and 1" in (refusal(causal.ipw, dfi, "y", "t", np.r_[e_ok[:-1], np.nan], trim=(0.05, 0.95))
                                     or ""))

# ================================================================ 6. aipw warns
xs = rng.normal(size=300)
dfa = pd.DataFrame({"x": xs, "d": (xs > 0).astype(int)})
dfa["y"] = xs + dfa["d"] + rng.normal(size=300)
ra, _ = shown(causal.aipw, dfa, "y", "d", ["x"])
lv = [(w["level"], w["message"][:40]) for w in ra["warnings"]]
check("aipw with complete separation: a WARNING naming x, with the action, plus the clipping warning; "
      "separation True", ra["separation"] is True and ra["warnings"][0]["level"] == "warning"
      and ra["warnings"][0]["message"].startswith("complete separation: x predict(s) the treatment perfectly for "
                                                  "all 300 units")
      and "common support" in ra["warnings"][0]["action"] and len(ra["warnings"]) == 2
      and "were clipped" in ra["warnings"][1]["message"], lv)
dfb = pd.DataFrame({"x": xs, "d": (rng.random(300) < 1 / (1 + np.exp(-0.5 * xs))).astype(int)})
dfb["y"] = xs + dfb["d"] + rng.normal(size=300)
rb, _ = shown(causal.aipw, dfb, "y", "d", ["x"])
check("aipw with good overlap: no warnings, separation False, and the estimate as before (CI covers 1)",
      rb["warnings"] == [] and rb["separation"] is False and rb["ci_low"] < 1 < rb["ci_high"], rb["warnings"])


class FixedScore:
    """A 'classifier' whose score is the column itself: sets exactly how many scores are clipped."""
    def fit(self, X, T):
        return self

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])

    def get_params(self, deep=True):
        return {}


def clip_case(k):
    e = np.full(100, 0.5)
    e[:k] = 0.001
    tt = np.r_[np.ones(50), np.zeros(50)].astype(int)
    rg = np.random.default_rng(k)
    return pd.DataFrame({"e": e, "z": rg.normal(size=100), "d": tt[rg.permutation(100)], "y": rg.normal(size=100)})


def at_clip(k):
    d_ = clip_case(0)
    d_.loc[:k - 1, "e"] = 0.01              # exactly at clip: not moved by clipping, but counted (at or beyond)
    return d_


r6c, _ = shown(causal.aipw, at_clip(6), "y", "d", ["e", "z"], ps_learner=FixedScore())
check("aipw: scores exactly at clip count as clipped (6 of 100 at 0.01 give the warning)",
      abs(r6c["share_ps_clipped"] - 0.06) < 1e-12 and len(r6c["warnings"]) == 1, r6c["warnings"])
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
rf = refusal(causal.aipw, dfb, "y", "d", ["x"], ps_learner=RandomForestClassifier(n_estimators=30, random_state=0),
             outcome_learner=RandomForestRegressor(n_estimators=30, random_state=0), n_folds=2)
check("aipw with unfitted random forests as learners runs (v2.12.5 review A4: AttributeError)", rf is None, rf)
r5, _ = shown(causal.aipw, clip_case(5), "y", "d", ["e", "z"], ps_learner=FixedScore())
r6, _ = shown(causal.aipw, clip_case(6), "y", "d", ["e", "z"], ps_learner=FixedScore())
check("aipw clipping: 5% clipped gives no warning, 6% gives one (> 5%)",
      abs(r5["share_ps_clipped"] - 0.05) < 1e-12 and r5["warnings"] == []
      and abs(r6["share_ps_clipped"] - 0.06) < 1e-12 and len(r6["warnings"]) == 1
      and r6["warnings"][0]["message"].startswith("6% of propensity scores"), (r5["warnings"], r6["warnings"]))

# ================================================================ 7. policy_value
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402


def policy_data(nn, seed, noise=1.0):
    rg = np.random.default_rng(seed)
    X = rg.normal(size=(nn, 2))
    dd = (rg.random(nn) < 1 / (1 + np.exp(-0.5 * X[:, 1]))).astype(int)
    yy = X[:, 1] + dd * 0.5 * X[:, 0] + rg.normal(scale=noise, size=nn)
    return pd.DataFrame({"x1": X[:, 0], "x2": X[:, 1], "d": dd, "y": yy})


def fit_cate(df_, seed=0):
    r, _ = shown(hte.cate_fit, df_, "y", "d", ["x1", "x2"], method="dr", n_folds=5, seed=seed,
                 outcome_learner=LinearRegression(), ps_learner=LogisticRegression(C=1e6, max_iter=2000),
                 final_learner=LinearRegression())
    return r


big = policy_data(20000, 1)
rbig = fit_cate(big)
rule = (big.loc[rbig["_index"], "x1"] > 0).to_numpy()
vb, _ = shown(hte.policy_value, rbig, rule, learned_on=np.array([], int), show=False)
truth = 0.5 * stats.norm.pdf(0)
row = vb.loc["policy vs treat no one"]
check("a rule fixed before the data (treat if x1 > 0) is valued near its known value 0.5·φ(0) = 0.1995 (within 3 SE)",
      abs(row["estimate"] - truth) < 3 * row["se"] and row["n"] == 20000, (row["estimate"], row["se"]))

pdf = policy_data(600, 2)
res = fit_cate(pdf)
tree, ttxt = shown(hte.policy_tree, res, pdf, ["x1", "x2"], depth=1, seed=3)
check("policy_tree prints nothing and returns the assignment of every unit",
      ttxt == "" and len(tree["assignment"]) == 600 and set(np.unique(tree["assignment"])) <= {False, True})
check("policy_tree's value_test records that it left out its training half (no 'origin unknown' notice)",
      tree["value_test"].attrs["warnings"] == [] and tree["value_test"].attrs["used"]["rule_origin"] == "learned_on given"
      and tree["value_test"].attrs["used"]["n_left_out"] == 300, tree["value_test"].attrs)
vd, _ = shown(hte.policy_value, res, tree, show=False)
check("the result of policy_tree as treat: valued on its test half, the same numbers as its value_test",
      np.allclose(vd.to_numpy(float), tree["value_test"].to_numpy(float), rtol=0, atol=0)
      and vd.attrs["used"]["rule_origin"] == "policy_tree"
      and vd.attrs["used"]["n_evaluated"] == len(tree["test_idx"]) and vd.attrs["warnings"] == [])
va, _ = shown(hte.policy_value, res, tree["assignment"], learned_on=tree["train_idx"], show=False)
check("learned_on with idx=None: the training units are left out (same numbers as the test half) with a NOTICE",
      np.allclose(va.to_numpy(float), vd.to_numpy(float), rtol=0, atol=0)
      and [w["level"] for w in va.attrs["warnings"]] == ["notice"]
      and "300 units not used to learn the rule (300 left out)" in va.attrs["warnings"][0]["message"])
mix = np.r_[tree["train_idx"][:10], tree["test_idx"]]
vm, _ = shown(hte.policy_value, res, tree["assignment"], idx=mix, learned_on=tree["train_idx"], show=False)
check("idx that includes 10 training units: they are dropped with a WARNING, the rest valued as the test half",
      np.allclose(vm.to_numpy(float), vd.to_numpy(float), rtol=0, atol=0)
      and [w["level"] for w in vm.attrs["warnings"]] == ["warning"]
      and vm.attrs["warnings"][0]["message"].startswith("10 of the 310 units in idx were used to learn the rule"))
vt_, _ = shown(hte.policy_value, res, tree["assignment"], idx=tree["test_idx"], learned_on=tree["train_idx"],
               show=False)
check("... and idx with no training unit: no warning at all", vt_.attrs["warnings"] == [])
mask_tr = np.zeros(600, bool)
mask_tr[tree["train_idx"]] = True
vk, _ = shown(hte.policy_value, res, tree["assignment"], learned_on=mask_tr, show=False)
check("a boolean mask for learned_on gives the same numbers as the positions",
      np.allclose(vk.to_numpy(float), va.to_numpy(float), rtol=0, atol=0))
vu, utxt = shown(hte.policy_value, res, tree["assignment"])
check("no learned_on: all units are valued, with a NOTICE that the origin is unknown and the measured numbers, "
      "printed with its action", vu.attrs["used"]["n_evaluated"] == 600 and vu.attrs["used"]["rule_origin"] == "unknown"
      and [w["level"] for w in vu.attrs["warnings"]] == ["notice"]
      and all(t in utxt for t in ("Policy value (doubly robust; cost 0 per treated unit", "policy vs treat no one",
                                  "NOTICE: where the rule came from is unknown", "its training half included, was up to 2.4 SD too high",
                                  "action: pass learned_on", "learned_on=[] for a rule fixed before")), utxt)
part = tree["test_idx"][:100]
vp, _ = shown(hte.policy_value, res, tree["assignment"], idx=part, learned_on=tree["train_idx"], show=False)
check("idx with 100 test units: share_treated is the rule's share among those 100, n_left_out 500",
      vp.attrs["share_treated"] == float(np.mean(tree["assignment"][part]))
      and vp.attrs["used"]["n_left_out"] == 500 and vp.attrs["used"]["n_evaluated"] == 100, vp.attrs)
vr, _ = shown(hte.policy_value, res, tree["assignment"], idx=np.r_[part, part[:20]], learned_on=tree["train_idx"],
              show=False)
check("a position repeated in idx counts once (the documented rule)",
      np.allclose(vr.to_numpy(float), vp.to_numpy(float), rtol=0, atol=0))
import _quiet  # noqa: E402  (v2.12.28: with show=False a returned warning is printed, each text once in a process)
_quiet._SHOWN.clear()
_quiet._CAPPED.clear()
vq, qtxt = shown(hte.policy_value, res, tree["assignment"], show=False)
def _lines_of_quiet(func, ws):
    """What a call with show=False prints for these findings since v2.12.28 (scripts/_quiet.py), written from the
    findings: the line of the call, then level and message, and the action, of each."""
    return (f"  {func} (show=False) returned {len(ws)} warning{'s' if len(ws) != 1 else ''}:\n"
            + "".join(f"    {w['level'].upper()}: {w['message']}\n      action: {w['action']}\n" for w in ws))


check("show=False prints the line of the call and the findings the table returns, and no table (v2.12.28; nothing "
      "until v2.12.27)",
      len(vq.attrs["warnings"]) >= 1 and qtxt == _lines_of_quiet("hte.policy_value", vq.attrs["warnings"]), qtxt)
errs = [refusal(hte.policy_value, res, tree["assignment"][:-1]),
        refusal(hte.policy_value, res, np.where(tree["assignment"], 2, 0)),
        refusal(hte.policy_value, res, tree["assignment"], learned_on=[0, 600]),
        refusal(hte.policy_value, res, tree["assignment"], learned_on=[0.5]),
        refusal(hte.policy_value, res, tree["assignment"], learned_on=np.arange(599)),
        refusal(hte.policy_value, res, {"tree": tree["tree"]})]
check("wrong length, values other than 0/1, positions out of range or not integer, fewer than 2 units left, and a "
      "dict that is not a policy_tree result are refused with a message", all(errs), errs)

# ================================================================ 8. documentation and version
import reporting  # noqa: E402
ch = read("CHANGELOG.md")
title = "## v2.12.5 — "
i = ch.find(title)
e = ch[i:ch.index("\n## v", i + 4)] if i >= 0 else ""
check("CHANGELOG: a v2.12.5 entry before v2.12.4 with the measured failures, the R reference, the decisions and the "
      "levels line", 0 <= i < ch.find("## v2.12.4 — ") and all(t in e for t in (
          "1.000", "0.763", "LinAlgError", "detectseparation 0.4.0", "84%", "0.75 to 2.4 SD", "89% to 96%",
          "learned_on", "show=True", "**`SKILL.md`** unchanged", "Levels in `VALIDATION.md` after this release",
          "C → A", "D → B", "2.12.4 or later", "**Independent review r1**", "9.1 s with 1e6", "dummy trap",
          "within about 2e-16 of 0 or 1", "**Independent review r2**", "**Independent review r3**",
          "**Independent review r4**", "**Independent review r5**", "**Independent review r6**", "by |mean|, smallest first", "**Independent review r7**", "far from zero", "**Independent review r8**", "rcond", "Gram-Schmidt", "(E3)", "1e-13"))
      and all(t not in e for t in ("2.77", "7.8 s", "about 0.057", "2.8%", "25% off", "about 1.1e-16")),
      e[:200])
vt = lambda v: tuple(int(x_) for x_ in v.split("."))  # noqa: E731
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
check("version 2.12.5 or later in reporting.SKILL_VERSION, equal to the marketplace's",
      vt(reporting.SKILL_VERSION) >= (2, 12, 5) and mk["version"] == reporting.SKILL_VERSION, reporting.SKILL_VERSION)
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("the entry gives its count of checks and files; README and marketplace give the same number, at least it",
      bool(n_mk and n_rd and n_ch) and "PLACEHOLDER" not in e and int(n_mk.group(1)) == int(n_rd.group(1))
      and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5461
      and len(list((ROOT / "tests").glob("test_*.py"))) >= int(n_ch.group(2)) >= 101 and "`test_v2125.py`" in e)
ir = read("econometrics/references/interpretation-rules.md")
m2 = re.search(r"^## Rules added in v2\.12\.5.*?(?=^## |\Z)", ir, flags=re.S | re.M)
sec = m2.group(0) if m2 else ""
check("interpretation-rules.md: a v2.12.5 section (no score from a separating or non-converged logit; the verdict "
      "reads estimated scores; a learned rule valued on held-out units), after v2.12.4; the v2.0 rule cites learned_on",
      all(t in sec for t in ("No propensity score from a logit that separates or does not converge",
                             "The overlap verdict reads estimated scores", "learned_on", "res[\"tau\"]"))
      and ir.find("## Rules added in v2.12.4") < ir.find("## Rules added in v2.12.5")
      and "`hte.policy_value` leaves out the units in `learned_on`" in ir, sec[:200])
check("causal-inference.md (step 2) and heterogeneous-effects.md say what the functions now do",
      "the units those covariates predict perfectly have no counterpart" in read("econometrics/references/causal-inference.md")
      and "policy_value(res, pt)" in read("econometrics/references/heterogeneous-effects.md"))
check("the docstrings carry the measured numbers the warnings quote",
      "84% of samples of 30 with 8 covariates" in causal.propensity_score.__doc__
      and "the nuisances saw" not in read("econometrics/references/interpretation-rules.md") + hte.policy_value.__doc__
      and "0.75 to 2.4 SD at depth 2" in hte.policy_value.__doc__ and "ATE was 0.76 for a true 1" in causal.aipw.__doc__)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
