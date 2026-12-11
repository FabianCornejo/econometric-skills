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

w_near = x + 1e-6 * z                       # the separating direction z lives in span(x, w) only at the 1e-6 scale
m_near = refusal(causal.propensity_score, pd.DataFrame({"d": d_sep, "x": x, "w": w_near}), "d", ["x", "w"], show=False)
check("a separating direction carried by two nearly collinear columns (w = x + 1e-6·z) is still found",
      m_near is not None and "quasi-complete separation" in m_near, m_near)

# ================================================================ 3. no score from a fit that failed
dfc = pd.DataFrame({"d": [0, 1] * 15, "x": rng.normal(size=30), "c": [2.0] * 30})
m = refusal(causal.propensity_score, dfc, "d", ["x", "c"], show=False)
check("a covariate constant in the sample gives the skill's ValueError (singular information matrix), not numpy's",
      m is not None and "information matrix is singular" in m and "Action:" in m, m)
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
check("a logit that stops before converging (maxiter 1, no separation) is refused with the action, and nothing "
      "is printed first", m is not None and "did not converge" in m and "Action:" in m and shown_txt is None, m)
check("a binary treatment with both values is required",
      "binary" in (refusal(causal.propensity_score, sub["C"].assign(d=1), "d", FORM["C"]) or ""))

# ================================================================ 4. what a successful fit prints and records
psC, txt = shown(causal.propensity_score, sub["C"], "d", FORM["C"])
u = psC.attrs.get("used", {})
k_par = 3
epvC = min(sub["C"]["d"].sum(), 80 - sub["C"]["d"].sum()) / k_par
check("attrs: used with n, formula, converged, separation, per_parameter (smaller group per parameter), version",
      u.get("n") == 80 and u.get("formula") == "d ~ x1 + x2" and u.get("converged") is True
      and u.get("separation") is False and abs(u.get("per_parameter", 0) - epvC) < 1e-12
      and u.get("skill_version") and psC.attrs.get("warnings") == [] and psC.name == "pscore", u)
check("stdout keeps the overlap summary and the verdict", all(t in txt for t in (
    "Propensity score (logit, pseudo-R²", "treated  range/5-95%", "share with ps outside [0.1, 0.9]")), txt)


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
      and "9.7 units of the smaller group per logit parameter" in t29 and "action: read the overlap verdict as an "
      "upper bound" in t29, (p20.attrs["warnings"], t29[-400:]))

# ================================================================ 5. ipw and nn_match refuse scores at 0 or 1
dfi = pd.DataFrame({"y": rng.normal(size=50), "t": np.r_[np.ones(25), np.zeros(25)].astype(int)})
e_ok = np.full(50, 0.5)
for f, nm in ((causal.ipw, "ipw"), (causal.nn_match, "nn_match")):
    bad = [refusal(f, dfi, "y", "t", np.r_[e_ok[:-1], v]) for v in (0.0, 1.0, np.nan, 1.2)]
    check(f"{nm}: a score of 0, 1, NaN or above 1 is refused with the skill's message and the action",
          all(b and "strictly between 0 and 1" in b and "propensity_score" in b and b.startswith(nm) for b in bad), bad)
    check(f"{nm}: scores strictly inside (0, 1), even 1e-12 from an edge, are accepted",
          refusal(f, dfi, "y", "t", np.r_[e_ok[:-2], 1e-12, 1 - 1e-12]) is None)
check("ipw: trim= that removes the units at 0 or 1 is legitimate and runs",
      refusal(causal.ipw, dfi, "y", "t", np.r_[e_ok[:-2], 0.0, 1.0], trim=(0.05, 0.95)) is None)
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
      and ra["warnings"][0]["message"].startswith("complete separation: x predict")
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
                                  "NOTICE: where the rule came from is unknown", "up to 2.4 SD too high",
                                  "action: pass learned_on")), utxt)
_, qtxt = shown(hte.policy_value, res, tree["assignment"], show=False)
check("show=False prints nothing", qtxt == "")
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
          "C → A", "D → B", "2.12.4 or later")), e[:200])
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
      "It refuses (v2.12.5) when a covariate separates the treatment" in read("econometrics/references/causal-inference.md")
      and "policy_value(res, pt)" in read("econometrics/references/heterogeneous-effects.md"))
check("the docstrings carry the measured numbers the warnings quote",
      "84% of samples of 30 with 8 covariates" in causal.propensity_score.__doc__
      and "0.75 to 2.4 SD at depth 2" in hte.policy_value.__doc__ and "ATE was 0.76 for a true 1" in causal.aipw.__doc__)

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
