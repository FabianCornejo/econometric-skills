"""Tests of reporting.py functions added or changed from v2.7.0 on (T4: tests by module): study_card, the study card
and the missing-file notice in run_manifest, and the finding helpers of the v2.7.0 output contract.

The card's hash is recomputed here from the bytes read from disk (json.loads of the file, the content minus the
`sha256` key, serialized with sorted keys and compact separators, then hashlib), not with the module's helper.

Run from the repository root:  python3 tests/test_reporting.py
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import reporting as rp  # noqa: E402

results = []
# v2.12.27: since this release study_card, run_manifest, deliverable_check and cross_check print a line (and the finding)
# also with show=False. Many older checks below make such calls outside any capture, and their lines would come between
# the PASS and FAIL lines of this file (203 of them in the first commit of the release). What a check does not capture
# itself goes to this buffer; the lines of this file (PASS, FAIL, SKIP, the count) go to the real output through say().
# say() flushes each line: at exit Python flushes the stream that sys.stdout names, which is the buffer, and the real
# output only when the object is released. Under `coverage run` it is not, and the last block of the lines of this
# file was lost with exit code 0 (the CI job that measures coverage, second CI of this release's corrections).
_STDOUT = sys.stdout
sys.stdout = io.StringIO()


def say(*a):
    print(*a, file=_STDOUT, flush=True)



def check(name, cond, info=""):
    results.append(bool(cond))
    say(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError as e:
        return str(e)
    return False


def quiet(f, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a, **k)
    return out, buf.getvalue()


def hash_from_disk(path):
    card = json.loads(Path(path).read_bytes().decode("utf-8"))
    body = {k: v for k, v in card.items() if k != "sha256"}
    return card["sha256"], hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False,
                                                     separators=(",", ":")).encode("utf-8")).hexdigest()


CARD = dict(question="Does the training program raise wages?", estimand="ATT on log hourly wage",
            design="selection on observables (AIPW)", W=["age", "educ", "prior wage"], alpha=0.05,
            family_of_tests=["ATT", "ATT by sex"], robustness_plan=["OLS with the same W", "trimmed sample"])
tmp = Path(tempfile.mkdtemp())

# ============================================================ 1. writing and the hash
p = tmp / "card.json"
r = rp.study_card(path=p, show=False, **CARD)
stored, recomputed = hash_from_disk(p)
check("study_card: file written, stored hash equal to the hash recomputed from disk", r["action"] == "written"
      and stored == recomputed == r["sha256"])
on_disk = json.loads(p.read_text(encoding="utf-8"))
check("study_card: fields, UTC time, skill version and an empty amendment list in the file",
      on_disk["fields"] == CARD and on_disk["created_utc"].endswith("+00:00") and on_disk["skill_version"] == rp.SKILL_VERSION
      and on_disk["amendments"] == [])
p_pt = tmp / "cartao.json"
rp.study_card(path=p_pt, show=False, question="Efeito do programa sobre o salário?", estimand="ATT", design="AIPW")
check("study_card: non-ASCII text stored as it is and hashed consistently",
      "salário" in p_pt.read_text(encoding="utf-8") and len(set(hash_from_disk(p_pt))) == 1)

# ============================================================ 2. re-running and changing
before = p.read_bytes()
r = rp.study_card(path=p, show=False, **CARD)
check("study_card: re-running with the same fields leaves the file byte for byte unchanged",
      r["action"] == "unchanged" and p.read_bytes() == before)
msg = raises(rp.study_card, path=p, show=False, **{**CARD, "estimand": "ATE on log hourly wage"})
check("study_card: different fields are refused without amend, and the message names the changed field",
      bool(msg) and "estimand" in msg and "amend=True" in msg and p.read_bytes() == before, msg)
check("study_card: amend without a reason is refused",
      bool(raises(rp.study_card, path=p, amend=True, show=False, **{**CARD, "estimand": "ATE"})))
check("study_card: amend with a blank reason is refused",
      bool(raises(rp.study_card, path=p, amend=True, reason="   ", show=False, **{**CARD, "estimand": "ATE"})))
r = rp.study_card(path=p, amend=True, reason="ATE asked by the client before any estimate", show=False,
                  **{**CARD, "estimand": "ATE on log hourly wage"})
on_disk = json.loads(p.read_text(encoding="utf-8"))
check("study_card: amendment keeps the previous fields, their hash and the reason; creation time unchanged",
      r["action"] == "amended" and len(on_disk["amendments"]) == 1
      and on_disk["amendments"][0]["replaced_fields"]["estimand"] == "ATT on log hourly wage"
      and on_disk["amendments"][0]["replaced_sha256"] == stored
      and on_disk["amendments"][0]["reason"].startswith("ATE asked")
      and on_disk["created_utc"] == json.loads(before)["created_utc"])
s2, rc2 = hash_from_disk(p)
check("study_card: the amended file's hash covers the amendment history", s2 == rc2 != stored)

# ============================================================ 3. required fields, values, extra fields
check("study_card: question, estimand and design are required",
      bool(raises(rp.study_card, path=tmp / "x.json", show=False, question="q", estimand="e")))
check("study_card: an empty required field is refused",
      bool(raises(rp.study_card, path=tmp / "x.json", show=False, question="q", estimand=" ", design="d")))
check("study_card: values that are not JSON are refused",
      bool(raises(rp.study_card, path=tmp / "x.json", show=False, question="q", estimand="e", design="d",
                  data=pd.DataFrame({"a": [1]}))))
r = rp.study_card(path=tmp / "extra.json", show=False, question="q", estimand="e", design="d", contorls=["x"])
check("study_card: a misspelt field is kept and reported as a notice with the standard names",
      [w["level"] for w in r["warnings"]] == ["notice"] and "contorls" in r["warnings"][0]["message"])
r = rp.study_card(path=tmp / "fc.json", show=False, question="Next 12 months of sales", estimand="forecast at h = 1..12",
                  design="ARIMA vs seasonal naive, walk-forward", horizon=12, loss="MAE", benchmarks=["seasonal naive"],
                  window="expanding from 2015")
check("study_card: a short forecast card (horizon, loss, benchmarks, window) has no finding", r["warnings"] == [])

# ============================================================ 4. a card edited by hand
q = tmp / "hand.json"
rp.study_card(path=q, show=False, **CARD)
card = json.loads(q.read_text(encoding="utf-8"))
card["fields"]["alpha"] = 0.10                      # changed by hand, hash left as it was
q.write_text(json.dumps(card), encoding="utf-8")
hand_bytes = q.read_bytes()
r = rp.study_card(path=q, show=False, **{**CARD, "alpha": 0.10})
check("study_card: a card changed by hand is reported (warning) and not rewritten (bytes unchanged)",
      [w["level"] for w in r["warnings"]] == ["warning"] and r["action"] == "unchanged" and q.read_bytes() == hand_bytes)

# ============================================================ 4b. review r1-B: blanks, values, amendments, unreadable cards
for bad in (None, [], {}, "  ", [" "], 0, False):
    check(f"study_card: a blank required field ({bad!r}) is refused",
          bool(raises(rp.study_card, path=tmp / "blank.json", show=False, question=bad, estimand="e", design="d")))
check("study_card: NaN is refused (not valid JSON)", bool(raises(rp.study_card, path=tmp / "nan.json", show=False,
                                                                  question="q", estimand="e", design="d", alpha=float("nan"))))
r = rp.study_card(path=tmp / "np.json", show=False, question="q", estimand="e", design="d", alpha=np.float64(0.05),
                  n=np.int64(500))
check("study_card: numpy numbers are stored as plain numbers", r["fields"]["alpha"] == 0.05 and r["fields"]["n"] == 500
      and type(r["fields"]["n"]) is int)
rp.study_card(path=tmp / "int.json", show=False, question="q", estimand="e", design="d", alpha=1)
msg = raises(rp.study_card, path=tmp / "int.json", show=False, question="q", estimand="e", design="d", alpha=1.0)
check("study_card: 1 then 1.0 is refused and the message names the field", bool(msg) and "differ: alpha" in msg, msg)
check("study_card: the refusal no longer suggests writing the card to another path", "another path" not in msg)
# amend=True with the same fields on an intact card: a notice, nothing recorded
before_same = p.read_bytes()
r = rp.study_card(path=p, amend=True, reason="no change", show=False, **{**CARD, "estimand": "ATE on log hourly wage"})
check("study_card: amend with unchanged fields records nothing and says so (notice)", r["action"] == "unchanged"
      and p.read_bytes() == before_same and any("nothing to amend" in w["message"] for w in r["warnings"]))
# amending a card edited by hand: the amendment notes it, keeps the replaced skill version, and the manifest warns
q2 = tmp / "hand2.json"
rp.study_card(path=q2, show=False, **CARD)
c2 = json.loads(q2.read_text(encoding="utf-8"))
c2["fields"]["design"] = "changed by hand"
q2.write_text(json.dumps(c2), encoding="utf-8")
r = rp.study_card(path=q2, amend=True, reason="restore the plan", show=False, **CARD)
a0 = json.loads(q2.read_text(encoding="utf-8"))["amendments"][0]
check("study_card: amending a hand-edited card records edited_by_hand_before and the replaced skill version",
      r["action"] == "amended" and a0["edited_by_hand_before"] is True and a0["replaced_skill_version"] == rp.SKILL_VERSION
      and a0["replaced_fields"]["design"] == "changed by hand")
m = rp.run_manifest(data={"d": pd.DataFrame({"a": [1]})}, simulated=True, study_card=q2, show=False)
check("run_manifest: a hand edit before an amendment stays a warning after the card is re-sealed",
      m["study_card"]["intact"] and any("changed by hand before the amendment" in w["message"] for w in m["warnings"]))
# unreadable files: study_card refuses with a clear message; run_manifest warns and still returns the manifest
(tmp / "empty.json").write_text("", encoding="utf-8")
(tmp / "notcard.json").write_text('{"a": 1}', encoding="utf-8")
(tmp / "adir").mkdir()
for nm in ("empty.json", "notcard.json", "adir"):
    check(f"study_card: refuses to overwrite {nm} (not a card) with a ValueError",
          bool(raises(rp.study_card, path=tmp / nm, show=False, question="q", estimand="e", design="d")))
    m = rp.run_manifest(study_card=tmp / nm, show=False)
    check(f"run_manifest: an unreadable card ({nm}) is a warning, the manifest is still returned",
          m["study_card"] is None and [w["level"] for w in m["warnings"]] == ["warning"] and "skill_version" in m)
check("run_manifest: a folder passed as the card is reported as not a file",
      "is not a file" in rp.run_manifest(study_card=tmp / "adir", show=False)["warnings"][0]["message"])
check("run_manifest: simulated must be True or False", bool(raises(rp.run_manifest, simulated="no", show=False)))
q3 = tmp / "hand3.json"
rp.study_card(path=q3, show=False, **CARD)
c3 = json.loads(q3.read_text(encoding="utf-8"))
c3["fields"]["design"] = "edited"
q3.write_text(json.dumps(c3), encoding="utf-8")
msg = raises(rp.study_card, path=q3, show=False, **CARD)
check("study_card: re-running the unchanged script on a hand-edited card says the card was edited by hand",
      bool(msg) and "edited by hand" in msg, msg)
stale = tmp / "stale.json"
(tmp / "stale.json.tmp").mkdir()
check("study_card: a stale 'card.json.tmp' folder does not block writing", rp.study_card(path=stale, show=False, **CARD)
      ["action"] == "written")
bom = tmp / "bom.json"
rp.study_card(path=bom, show=False, **CARD)
bom.write_bytes(b"\xef\xbb\xbf" + bom.read_bytes())
m = rp.run_manifest(study_card=bom, show=False)
check("run_manifest: a card saved with a UTF-8 BOM (Windows editors) is read and intact", m["study_card"]["intact"])

# ============================================================ 5. run_manifest
df = pd.DataFrame({"y": np.arange(5.0), "x": np.ones(5)})
src = tmp / "data.csv"
df.to_csv(src, index=False)
m = rp.run_manifest(data={"d": df}, files=[src], seed=1, study_card=p, show=False)
check("run_manifest: study card hash, creation time and amendments recorded; intact",
      m["study_card"]["sha256"] == s2 and m["study_card"]["intact"] and m["study_card"]["amendments"] == 1
      and m["study_card"]["created_utc"] == json.loads(before)["created_utc"])
check("run_manifest: the amendment is a notice with its reason; no other finding when files= is given",
      [w["level"] for w in m["warnings"]] == ["notice"] and "ATE asked" in m["warnings"][0]["message"])
m = rp.run_manifest(data={"d": df}, files=[src], study_card=q, show=False)
check("run_manifest: a card changed by hand is a warning and intact is False",
      m["study_card"]["intact"] is False and [w["level"] for w in m["warnings"]] == ["warning"])
m = rp.run_manifest(data={"d": df}, files=[src], study_card=tmp / "none.json", show=False)
check("run_manifest: a missing study card is a warning", m["study_card"] is None and
      [w["level"] for w in m["warnings"]] == ["warning"])
m = rp.run_manifest(data={"d": df}, show=False)
check("run_manifest: data without files= gives the notice with the files=[DATA_FILE] action",
      [w["level"] for w in m["warnings"]] == ["notice"] and "files=[DATA_FILE]" in m["warnings"][0]["action"])
m = rp.run_manifest(data={"d": df}, files=[src], show=False)
check("run_manifest: data with files= and no card: no finding, study_card None", m["warnings"] == [] and m["study_card"] is None)
m = rp.run_manifest(data={"d": df}, simulated=True, show=False)
check("run_manifest: simulated=True silences the files= notice and is recorded", m["warnings"] == [] and m["simulated"] is True)
m = rp.run_manifest(data={"d": df}, files=[tmp / "nope.csv"], show=False)
check("run_manifest: a file that does not exist is a warning, recorded as 'missing'",
      [w["level"] for w in m["warnings"]] == ["warning"] and list(m["files"].values()) == ["missing"])
m = rp.run_manifest(show=False)
check("run_manifest: nothing passed, no finding", m["warnings"] == [])
keys = {"created_utc", "skill_version", "python", "platform", "packages", "seed", "data", "files", "results", "notes"}
check("run_manifest: every key of earlier versions is still there", keys <= set(m))
out_p = tmp / "manifest.json"
rp.run_manifest(data={"d": df}, files=[src], study_card=p, path=out_p, show=False)
check("run_manifest: the written manifest is valid JSON with the study card", json.loads(out_p.read_text())["study_card"]["intact"])

# ============================================================ 6. findings helpers and what show prints
check("_finding refuses an unknown level", bool(raises(rp._finding, "error", "m", "a")))
_, out = quiet(rp._print_findings, [rp._finding("notice", "m1", "a1"), "old plain text"])
check("_print_findings: level, message and action for dicts; WARNING for plain strings",
      "NOTICE: m1" in out and "action: a1" in out and "WARNING: old plain text" in out, out)
_, out = quiet(rp.study_card, path=tmp / "show.json", question="q", estimand="e", design="d", contorls=1)
check("study_card show: action, hash, fields and the notice with its action",
      "Study card written:" in out and "sha256" in out and "  question: q" in out and "NOTICE: non-standard" in out
      and "action: check that these names are not standard fields spelled another way" in out, out)   # v2.8.1
_, out = quiet(rp.run_manifest, data={"d": df}, study_card=p)
check("run_manifest show: the study card line and the files= notice with its action",
      "study card" in out and "1 amendment(s)" in out and "NOTICE: data were hashed" in out
      and "action: pass the file(s)" in out, out)

# ---------------------------------------------------------------------------------------------------------------
# v2.12.10 (VALIDATION.md levels D/C -> A): coef_table, regression_table and rescale_hint against values written
# here: OLS in numpy ((X'X)^-1 X'y; statsmodels' classical SE with s2 = u'u/(n - k) and t p-values; linearmodels'
# unadjusted SE with s2 = u'u/n and normal p-values), the average marginal effect of a logit (mean of
# p(1 - p) b), stars and number formats from the rules in the docstring, and the rescaling rule.
# Tolerance 1e-10 relative (closed form).
# ---------------------------------------------------------------------------------------------------------------
import math  # noqa: E402
import statsmodels.formula.api as _smf  # noqa: E402
from scipy import stats as _st  # noqa: E402

_g14 = np.random.default_rng(212110)
_n14 = 80
_d14 = pd.DataFrame({"x": _g14.normal(size=_n14), "z": _g14.normal(size=_n14)})
_d14["y"] = 1 + 0.8 * _d14.x - 0.3 * _d14.z + _g14.normal(size=_n14)
_X14 = np.column_stack([np.ones(_n14), _d14.x, _d14.z])
_XtXi = np.linalg.inv(_X14.T @ _X14)
_b14 = _XtXi @ _X14.T @ _d14.y.to_numpy()
_u14 = _d14.y.to_numpy() - _X14 @ _b14
_se14 = np.sqrt(np.diag(_XtXi) * (_u14 @ _u14) / (_n14 - 3))
_p14 = 2 * _st.t.sf(np.abs(_b14 / _se14), _n14 - 3)
_m14 = _smf.ols("y ~ x + z", _d14).fit()
_ct14 = rp.coef_table(_m14)
check("v2.12.10: coef_table of a statsmodels OLS equals OLS in numpy (coef, classical SE, t p-value), in the "
      "model's order", list(_ct14.index) == ["Intercept", "x", "z"] and list(_ct14.columns) == ["coef", "se", "p"]
      and np.allclose(_ct14["coef"], _b14, rtol=1e-10, atol=0) and np.allclose(_ct14["se"], _se14, rtol=1e-10, atol=0)
      and np.allclose(_ct14["p"], _p14, rtol=1e-8, atol=0), _ct14)
from linearmodels.iv import IV2SLS  # noqa: E402
_lm14 = IV2SLS(_d14.y, _X14, None, None).fit(cov_type="unadjusted")
_se_lm = np.sqrt(np.diag(_XtXi) * (_u14 @ _u14) / _n14)
_ct_lm = rp.coef_table(_lm14)
check("v2.12.10: coef_table of a linearmodels result reads std_errors: unadjusted SE with u'u/n and normal p-values "
      "written here", np.allclose(_ct_lm["coef"], _b14, rtol=1e-10, atol=0)
      and np.allclose(_ct_lm["se"], _se_lm, rtol=1e-10, atol=0)
      # linearmodels 6.1 (the minimum job) computes p as 2 (1 - Phi(|t|)), exact only to ~1e-16 absolute (4.4e-16 for
      # 4.9e-16 here); newer versions use the survival function. atol 1e-15 covers that; the p of 1.2e-3 is held at 1e-8
      and np.allclose(_ct_lm["p"], 2 * _st.norm.sf(np.abs(_b14 / _se_lm)), rtol=1e-8, atol=1e-15)
      and 1e-4 < _ct_lm["p"].max() < 0.01, _ct_lm)
_d14["d"] = (_d14.x + _g14.logistic(size=_n14) > 0).astype(int)
with contextlib.redirect_stdout(io.StringIO()):
    _lg = _smf.logit("d ~ x + z", _d14).fit(disp=0)
_me = _lg.get_margeff()
_pr = 1 / (1 + np.exp(-(_X14 @ _lg.params.to_numpy())))
_ame = np.mean(_pr * (1 - _pr)) * _lg.params.to_numpy()[1:]
_ct_me = rp.coef_table(_me)
_sf = _me.summary_frame()
check("v2.12.10: coef_table of logit marginal effects: the average marginal effect mean(p(1 - p)) b written here; SE "
      "and p are the summary frame's 'Std. Err.' and 'Pr(>|z|)' columns",
      np.allclose(_ct_me["coef"], _ame, rtol=1e-10, atol=0) and np.array_equal(_ct_me["se"].to_numpy(), _sf["Std. Err."].to_numpy())
      and np.array_equal(_ct_me["p"].to_numpy(), _sf["Pr(>|z|)"].to_numpy()), _ct_me)
_df14 = pd.DataFrame({"coef": [1.0], "se": [0.5], "p": [0.04], "extra": [9]}, index=["w"])
check("v2.12.10: coef_table of a DataFrame keeps only coef, se and p", rp.coef_table(_df14).equals(_df14[["coef", "se", "p"]]))

# regression_table: p on each side of 0.01, 0.05 and 0.1 (stars are strict: p < level)
_ps = [0.0099, 0.01, 0.0499, 0.05, 0.0999, 0.1, 0.5]
_tb = pd.DataFrame({"coef": [0.123456, -2.5, 1e-5, 2.5e6, 0.5, 0.5, -0.5], "se": [0.01] * 7, "p": _ps},
                   index=[f"v{i}" for i in range(7)])
try:        # review r1 of v2.12.15: a refusal here must be a FAIL line (the call below would stop the file)
    _part = rp.regression_table({"(1)": _tb, "(2)": _tb.iloc[:2]}, digits=3)
    _part_ok = _part.iloc[12]["(1)"] == "-0.500" and _part.iloc[12]["(2)"] == ""
except Exception as _e:  # noqa: BLE001
    _part_ok = f"{type(_e).__name__}: {_e}"
check("regression_table takes models with different sets of coefficients: a row that only one model has is blank in "
      "the other (v2.12.15 r1: guarded)", _part_ok is True, _part_ok)
if _part_ok is not True:
    say("\nthe remaining checks need that table; stopping here")
    sys.exit(1)
_rt = rp.regression_table({"(1)": _tb, "(2)": _tb.iloc[:2]}, digits=3)
_cells = [_rt.iloc[2 * i]["(1)"] for i in range(7)]
check("v2.12.10: regression_table stars: p 0.0099 ***, 0.01 **, 0.0499 **, 0.05 *, 0.0999 *, 0.1 none, 0.5 none; "
      "numbers below 10^-digits and from 1e6 in scientific notation; SE in parentheses",
      _cells == ["0.123***", "-2.500**", "1.00e-05**", "2.50e+06*", "0.500*", "0.500", "-0.500"]
      and _rt.iloc[1]["(1)"] == "(0.010)" and _rt.iloc[4]["(2)"] == "" and _rt.iloc[2]["(2)"] == "-2.500**", _cells)
_tbb = pd.DataFrame({"coef": [1e6, 999999.9, 1e-3], "se": [1.0] * 3, "p": [0.5] * 3}, index=["a", "b", "c"])
_rtb = rp.regression_table({"(1)": _tbb}, digits=3)
check("v2.12.10: regression_table format at the boundaries: 1e6 in scientific notation, 999999.9 not; 10^-3 with "
      "digits 3 stays fixed (scientific only below it)",
      [_rtb.iloc[2 * i]["(1)"] for i in range(3)] == ["1.00e+06", "999999.900", "0.001"], _rtb)
_rt0 = rp.regression_table({"(1)": pd.DataFrame({"coef": [0.0], "se": [0.1], "p": [1.0]}, index=["zero"])}, digits=3)
_rta = rp.regression_table({"(1)": _m14}, keep=["x"])
check("v2.12.10 (review r1 S3-3): a coefficient of exactly 0 prints 0.000 (not in scientific notation); the "
      "Adj. R-squared row is the model's, 3 decimals",
      _rt0.iloc[0]["(1)"] == "0.000" and _rta.loc["Adj. R-squared", "(1)"] == f"{_m14.rsquared_adj:.3f}", _rt0)
_rte = rp.regression_table({"(1)": _m14}, keep=["x"], labels={"x": "Preço"}, exponentiate=True, digits=4)
check("v2.12.10: regression_table with exponentiate: exp(b) and SE exp(b) x se (delta method), the label and only "
      "the kept row; Observations and R-squared rows from the model",
      _rte.index[0] == "Preço" and _rte.iloc[0]["(1)"].rstrip("*") == f"{math.exp(_b14[1]):.4f}"
      and _rte.iloc[1]["(1)"] == f"({math.exp(_b14[1]) * _se14[1]:.4f})"
      and _rte.loc["Observations", "(1)"] == "80" and _rte.loc["R-squared", "(1)"] == f"{_m14.rsquared:.3f}"
      and "z" not in _rte.index, _rte)

# rescale_hint: the rule is on |coef| (< 1e-3 or > 1e4), k = round(-log10 |coef|); effect_of_1sd = coef x SD(x)
_d15 = pd.DataFrame({"renda": _g14.normal(0, 1e5, 200), "idade": _g14.normal(40, 10, 200)})
_d15["y"] = 3e-5 * _d15.renda + 0.2 * _d15.idade + _g14.normal(size=200)
_m15 = _smf.ols("y ~ renda + idade", _d15).fit()
_rh = rp.rescale_hint(_m15, _d15)
_c = _m15.params["renda"]
_k = int(round(-math.log10(abs(_c))))
check("v2.12.10: rescale_hint flags |coef| < 1e-3 only (renda, coef ~3e-5; not idade nor the intercept), suggests "
      "10^k with k = round(-log10 |coef|) and gives coef x SD(x) as the effect of one SD",
      _rh["variable"].tolist() == ["renda"] and _k == 5 and f"10^{_k}" in _rh["suggest"].iloc[0]
      and abs(_rh["effect_of_1sd"].iloc[0] / (_c * _d15.renda.std()) - 1) < 1e-12, _rh)
_big = pd.DataFrame({"coef": [2.5e5, 1e-3, 1e4], "se": [1.0] * 3, "p": [0.1] * 3}, index=["g", "lim_lo", "lim_hi"])
_rhb = rp.rescale_hint(_big)
check("v2.12.10: rescale_hint: |coef| > 1e4 suggests multiplying by 10^-k (k = round(-log10 2.5e5) = -5); exactly "
      "1e-3 and 1e4 are not flagged; without X the SD is NaN",
      _rhb["variable"].tolist() == ["g"] and "multiply g by 10^5" in _rhb["suggest"].iloc[0]
      and np.isnan(_rhb["sd_x"].iloc[0]), _rhb)

# ---------- v2.12.12: the note on the standard errors comes from what each result records ----------
# The expected notes are written here by hand for the covariance asked in each fit (not built from reporting's table
# of words). Before v2.12.12 every one of these printed "Robust standard errors in parentheses".
import warnings as _w
import statsmodels.formula.api as _smf
import statsmodels.api as _sm
from linearmodels import IV2SLS as _IV, PanelOLS as _PO, RandomEffects as _RE, PooledOLS as _PL
import specification as _sp
import survival as _sv

_rg = np.random.default_rng(20261214)
_n = 300
_d = pd.DataFrame({"x": _rg.normal(size=_n), "z": _rg.normal(size=_n), "g": np.repeat(np.arange(30), 10),
                   "t": np.tile(np.arange(10), 30)})
_d["xe"] = _d.x + 0.5 * _d.z + _rg.normal(size=_n)
_d["y"] = 1 + 0.5 * _d.x + 0.3 * _d.xe + _rg.normal(size=_n)
_d["b"] = (_d.y > _d.y.median()).astype(int)
_d["dur"] = _rg.exponential(1 / np.exp(0.4 * _d.x))
_d["ev"] = (_rg.uniform(size=_n) < 0.8).astype(int)
_pd = _d.set_index(["g", "t"])


def _note(models, **kw):
    tab = rp.regression_table(models, **kw)
    return [i for i in tab.index if "tandard errors" in str(i)], tab


with _w.catch_warnings():
    _w.simplefilter("ignore")
    _cases = [
        ("OLS nonrobust", _smf.ols("y ~ x", _d).fit(), "Conventional (non-robust) standard errors in parentheses"),
        ("OLS HC1", _smf.ols("y ~ x", _d).fit(cov_type="HC1"), "Heteroskedasticity-robust (HC1) standard errors in parentheses"),
        ("OLS HC3", _smf.ols("y ~ x", _d).fit(cov_type="HC3"), "Heteroskedasticity-robust (HC3) standard errors in parentheses"),
        ("OLS HAC 4 lags", _smf.ols("y ~ x", _d).fit(cov_type="HAC", cov_kwds={"maxlags": 4}),
         "HAC (4 lags) standard errors in parentheses"),
        ("OLS cluster", _smf.ols("y ~ x", _d).fit(cov_type="cluster", cov_kwds={"groups": _d.g}),
         "Cluster-robust standard errors in parentheses"),
        ("WLS nonrobust", _smf.wls("y ~ x", _d, weights=1 + _d.z ** 2).fit(),
         "Conventional (non-robust) standard errors in parentheses"),
        ("GLM binomial nonrobust", _smf.glm("b ~ x", _d, family=_sm.families.Binomial()).fit(),
         "Conventional (non-robust) standard errors in parentheses"),
        ("Logit cluster", _smf.logit("b ~ x", _d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": _d.g}),
         "Cluster-robust standard errors in parentheses"),
        ("margins of a nonrobust Logit", _smf.logit("b ~ x", _d).fit(disp=0).get_margeff(),
         "Conventional (non-robust) standard errors in parentheses"),
        ("margins of an HC1 Logit (statsmodels computes HC0 there)",
         _smf.logit("b ~ x", _d).fit(disp=0, cov_type="HC1").get_margeff(),
         "Heteroskedasticity-robust (HC0) standard errors in parentheses"),
        ("IV2SLS unadjusted", _IV.from_formula("y ~ 1 + x + [xe ~ z]", _d).fit(cov_type="unadjusted"),
         "Conventional (non-robust) standard errors in parentheses"),
        ("IV2SLS robust", _IV.from_formula("y ~ 1 + x + [xe ~ z]", _d).fit(cov_type="robust"),
         "Heteroskedasticity-robust standard errors in parentheses"),
        ("IV2SLS kernel bandwidth 5", _IV.from_formula("y ~ 1 + x + [xe ~ z]", _d).fit(cov_type="kernel", bandwidth=5),
         "HAC (bartlett kernel, bandwidth 5) standard errors in parentheses"),
        ("IV2SLS clustered", _IV.from_formula("y ~ 1 + x + [xe ~ z]", _d).fit(cov_type="clustered", clusters=_d.g),
         "Cluster-robust standard errors in parentheses"),
        ("PanelOLS unadjusted", _PO.from_formula("y ~ x + EntityEffects", _pd).fit(),
         "Conventional (non-robust) standard errors in parentheses"),
        ("PanelOLS robust", _PO.from_formula("y ~ x + EntityEffects", _pd).fit(cov_type="robust"),
         "Heteroskedasticity-robust standard errors in parentheses"),
        ("PanelOLS clustered", _PO.from_formula("y ~ x + EntityEffects", _pd).fit(cov_type="clustered", cluster_entity=True),
         "Cluster-robust standard errors in parentheses"),
        ("PanelOLS kernel (Driscoll-Kraay)", _PO.from_formula("y ~ x + EntityEffects", _pd).fit(cov_type="kernel"),
         "Driscoll-Kraay standard errors in parentheses"),
        ("RandomEffects unadjusted", _RE.from_formula("y ~ 1 + x", _pd).fit(),
         "Conventional (non-robust) standard errors in parentheses"),
        ("PooledOLS clustered", _PL.from_formula("y ~ 1 + x", _pd).fit(cov_type="clustered", cluster_entity=True),
         "Cluster-robust standard errors in parentheses"),
        ("cox model-based", _sv.cox(_d, "x", "dur", "ev", robust=False, show=False)[0],
         "Model-based standard errors in parentheses"),
        ("cox robust", _sv.cox(_d, "x", "dur", "ev", show=False)[0],
         "Robust (Lin-Wei sandwich) standard errors in parentheses"),
        ("cox clustered by g (hazard-ratio table)", _sv.cox(_d, "x", "dur", "ev", cluster="g", show=False)[1],
         "Cluster-robust by g (Lin-Wei sandwich) standard errors in parentheses"),
        ("standardized coefficients of an HC3 fit", _sp.standardized_coefficients(_smf.ols("y ~ x + z", _d).fit(cov_type="HC3")),
         "Heteroskedasticity-robust (HC3) standard errors in parentheses"),
        ("standardized coefficients of a nonrobust fit", _sp.standardized_coefficients(_smf.ols("y ~ x + z", _d).fit()),
         "Conventional (non-robust) standard errors in parentheses"),
        ("coef/se/p DataFrame from elsewhere", pd.DataFrame({"coef": [0.1], "se": [0.05], "p": [0.04]}, index=["x"]),
         "Standard errors in parentheses (type not recorded: state it in the text)"),
    ]
    for _lab, _res, _want in _cases:
        _got, _t = _note({"(1)": _res}, exponentiate=_lab.startswith("cox"))
        check(f"v2.12.12: se note, {_lab}", _got == [_want], _got)

    _ols, _hc3 = _smf.ols("y ~ x", _d).fit(), _smf.ols("y ~ x", _d).fit(cov_type="HC3")
    _got, _t = _note({"(1)": _ols, "(2)": _hc3})
    check("v2.12.12: se note, two columns of different types: one entry per column (v2.12.15: a heading and one row "
          "per column; the one-row note this check pinned made the table three times as wide)",
          _got == ["Standard errors in parentheses:"]
          and list(_t.index[-4:-1]) == ["Standard errors in parentheses:", "(1): conventional (non-robust)",
                                        "(2): heteroskedasticity-robust (HC3)"], (list(_t.index[-4:]), _got))
    check("v2.12.12: tab.attrs['se_types'] has the type of each column",
          _t.attrs.get("se_types") == {"(1)": "conventional (non-robust)", "(2)": "heteroskedasticity-robust (HC3)"},
          _t.attrs)
    _got, _t2 = _note({"(1)": _hc3, "(2)": pd.DataFrame({"coef": [0.1], "se": [0.05], "p": [0.04]}, index=["x"])})
    check("v2.12.12: se note, a column with no recorded type is named, not hidden (v2.12.15: in its own row)",
          _got == ["Standard errors in parentheses:"]
          and list(_t2.index[-3:-1]) == ["(1): heteroskedasticity-robust (HC3)",
                                         "(2): type not recorded (state it in the text)"], list(_t2.index[-4:]))
    _got, _ = _note({"(1)": _hc3, "(2)": _hc3})
    check("v2.12.12: se note, two columns of the same type: one line", _got ==
          ["Heteroskedasticity-robust (HC3) standard errors in parentheses"], _got)
    _got, _t = _note({"(1)": _ols}, se_note="Standard errors clustered by firm in parentheses")
    check("v2.12.12: a se_note given by hand is printed as it is, and attrs still records the type",
          _got == ["Standard errors clustered by firm in parentheses"]
          and _t.attrs.get("se_types") == {"(1)": "conventional (non-robust)"}, (_got, _t.attrs))

    class _Bare:                                   # a linearmodels panel result whose _cov_type went away
        __module__ = "linearmodels.panel.results"
        params = pd.Series([1.0], index=["x"]); std_errors = pd.Series([0.1], index=["x"])
        pvalues = pd.Series([0.01], index=["x"])
    _Bare.__module__ = "linearmodels.panel.results"
    try:   # an exception here is a FAIL line, not a crash of the file (review r1 S3-4)
        _got = _note({"(1)": _Bare()})[0]
    except Exception as _e:  # noqa: BLE001
        _got = f"{type(_e).__name__}: {_e}"
    check("v2.12.12: a linearmodels result without _cov_type gives the neutral note, no exception",
          _got == ["Standard errors in parentheses (type not recorded: state it in the text)"], _got)

    _sm_hacpanel = _smf.ols("y ~ x", _d).fit(cov_type="hac-panel", cov_kwds={"groups": _d.g, "maxlags": 2})
    _got, _ = _note({"(1)": _sm_hacpanel})
    check("v2.12.12: a statsmodels cov_type the table does not name (hac-panel) gives the neutral note",
          _got == ["Standard errors in parentheses (type not recorded: state it in the text)"], _got)
    # review r1 of v2.12.12: statsmodels classes whose fit() does not honour cov_type give the neutral note
    import linear_models as _lm
    from statsmodels.genmod.generalized_estimating_equations import GEE as _GEE
    from statsmodels.tsa.statespace.sarimax import SARIMAX as _SX
    _neutral = ["Standard errors in parentheses (type not recorded: state it in the text)"]
    _qr = _smf.quantreg("y ~ x", _d)
    for _v in ("robust", "iid"):
        _got, _ = _note({"(1)": _qr.fit(q=0.1, vcov=_v)})
        check(f"v2.12.12 (r1 S1-1): se note, QuantReg vcov={_v} (statsmodels writes cov_type 'nonrobust' for both)",
              _got == _neutral, _got)
    _qf = _lm.quantile_regression(_d, "y ~ x", taus=(0.1, 0.5), B=20, show=False)["fits"]
    _got, _ = _note({"q10": _qf[0.1], "q50": _qf[0.5]})
    check("v2.12.12 (r1 S1-1): se note, the fits of linear_models.quantile_regression", _got == _neutral, _got)
    _got, _ = _note({"(1)": _GEE.from_formula("y ~ x", groups="g", data=_d).fit()})
    check("v2.12.12 (r1 S1-2): se note, GEE with its default 'robust' (a cluster sandwich)", _got == _neutral, _got)
    _got, _ = _note({"(1)": _SX(_d.y.iloc[:120], exog=_d[["x"]].iloc[:120], order=(1, 0, 0)).fit(
        disp=False, cov_type="robust")})
    check("v2.12.12 (r1 S1-2): se note, SARIMAX with cov_type='robust' (a QML sandwich)", _got == _neutral, _got)
    _rr = _lm.robust_regression(_d, "y ~ x")
    try:
        _got = _note({"(1)": _rr["rlm"]})[0]
    except Exception as _e:  # noqa: BLE001
        _got = f"{type(_e).__name__}: {_e}"
    check("v2.12.12 (r1 S3-4): se note, the RLM of linear_models.robust_regression (no cov_type kept)",
          _got == _neutral, _got)
    _got, _ = _note({"(1)": _smf.ols("y ~ x", _d).fit(cov_type="hc1")})
    check("v2.12.12 (r1 S3-4): se note, cov_type written in lower case ('hc1')",
          _got == ["Heteroskedasticity-robust (HC1) standard errors in parentheses"], _got)
    _got, _ = _note({"(1)": _IV.from_formula("y ~ 1 + x + [xe ~ z]", _d).fit(cov_type="homoskedastic")})
    check("v2.12.12 (r1 S3-4): se note, IV2SLS cov_type='homoskedastic'",
          _got == ["Conventional (non-robust) standard errors in parentheses"], _got)
    _got, _ = _note({"(1)": _IV.from_formula("y ~ 1 + x + [xe ~ z]", _d).fit(cov_type="heteroskedastic")})
    check("v2.12.12 (r1 S3-4): se note, IV2SLS cov_type='heteroskedastic'",
          _got == ["Heteroskedasticity-robust standard errors in parentheses"], _got)
    _got, _ = _note({"(1)": _sv.cox(_d, "x", "dur", "ev", robust=False, cluster="g", show=False)[0]})
    check("v2.12.12 (r1 S3-4): se note, cox with robust=False and cluster= (the cluster sandwich is computed)",
          _got == ["Cluster-robust by g (Lin-Wei sandwich) standard errors in parentheses"], _got)
    # review r2 of v2.12.12, S1-1: GLM and the discrete models compute HC0 for any HCk asked; the note says HC0, and the
    # SE itself is checked against the HC0 of the same model (not against the code's table of words)
    for _lab, _mk in (("Logit", lambda ct: _smf.logit("b ~ x", _d).fit(disp=0, cov_type=ct)),
                      ("Probit", lambda ct: _smf.probit("b ~ x", _d).fit(disp=0, cov_type=ct)),
                      ("Poisson", lambda ct: _smf.poisson("ev ~ x", _d).fit(disp=0, cov_type=ct)),
                      ("GLM binomial", lambda ct: _smf.glm("b ~ x", _d, family=_sm.families.Binomial()).fit(cov_type=ct))):
        _h0, _h3 = _mk("HC0"), _mk("HC3")
        _got, _ = _note({"(1)": _h3})
        check(f"v2.12.12 (r2 S1-1): {_lab} asked HC3 has the HC0 standard error and the note says HC0",
              abs(float(_h3.bse.iloc[1]) - float(_h0.bse.iloc[1])) < 1e-12
              and _got == ["Heteroskedasticity-robust (HC0) standard errors in parentheses"],
              (_got, float(_h3.bse.iloc[1]), float(_h0.bse.iloc[1])))
    _o0, _o3 = _smf.ols("y ~ x", _d).fit(cov_type="HC0"), _smf.ols("y ~ x", _d).fit(cov_type="HC3")
    check("v2.12.12 (r2 S1-1): OLS keeps HCk: HC3 differs from HC0 and the note says HC3",
          abs(float(_o3.bse.iloc[1]) - float(_o0.bse.iloc[1])) > 1e-6
          and _note({"(1)": _o3})[0] == ["Heteroskedasticity-robust (HC3) standard errors in parentheses"])
    for _lab, _res in (("GLS", _smf.gls("y ~ x", _d).fit(cov_type="HC3")),
                       ("GLSAR", _sm.GLSAR(_d.y, _sm.add_constant(_d.x), rho=1).fit(cov_type="HC3"))):
        _got, _ = _note({"(1)": _res})
        check(f"v2.12.12 (r2 S3-4): se note, {_lab} HC3",
              _got == ["Heteroskedasticity-robust (HC3) standard errors in parentheses"], _got)
    _got, _ = _note({"(1)": _smf.ols("y ~ x", _d).fit(cov_type="hac", cov_kwds={"maxlags": 3})})
    check("v2.12.12 (r2 S3-1): se note, cov_type 'hac' in lower case", _got == ["HAC (3 lags) standard errors in parentheses"],
          _got)
    _empty = pd.DataFrame({"coef": [0.1], "se": [0.05], "p": [0.04]}, index=["x"])
    _empty.attrs["se_type"] = ""
    try:
        _got = _note({"(1)": _empty})[0]
    except Exception as _e:  # noqa: BLE001
        _got = f"{type(_e).__name__}: {_e}"
    check("v2.12.12 (r1 S3-4): an empty se_type counts as not recorded", _got == _neutral, _got)
    _hc3e = _smf.ols("y ~ x", _d).fit(cov_type="HC3")
    _hc3e.se_type = ""
    try:
        _got = _note({"(1)": _hc3e})[0]
    except Exception as _e:  # noqa: BLE001
        _got = f"{type(_e).__name__}: {_e}"
    check("v2.12.12 (triage r1): an empty se_type attribute is ignored and cov_type is read",
          _got == ["Heteroskedasticity-robust (HC3) standard errors in parentheses"], _got)
    # the label of cox with robust=False and cluster= is right only if the cluster sandwich is computed: its SE is the
    # one of cox(cluster=g) and not the model-based one
    _se_rc = float(_sv.cox(_d, "x", "dur", "ev", robust=False, cluster="g", show=False)[1]["se"].iloc[0])
    _se_c = float(_sv.cox(_d, "x", "dur", "ev", cluster="g", show=False)[1]["se"].iloc[0])
    _se_m = float(_sv.cox(_d, "x", "dur", "ev", robust=False, show=False)[1]["se"].iloc[0])
    check("v2.12.12 (triage r1): cox with robust=False and cluster= computes the cluster sandwich its label names",
          abs(_se_rc - _se_c) < 1e-12 and abs(_se_rc - _se_m) > 1e-4, (_se_rc, _se_c, _se_m))
    _c = _sv.cox(_d, "x", "dur", "ev", cluster="g", show=False)
    check("v2.12.12: cox records the type in res.se_type and tab.attrs['se_type']",
          _c[0].se_type == "cluster-robust by g (Lin-Wei sandwich)" == _c[1].attrs["se_type"], _c[1].attrs)
    check("v2.12.12: the default se_note is None (derived), not the old 'Robust' text",
          __import__("inspect").signature(rp.regression_table).parameters["se_note"].default is None)

# =========================================================================================================
# v2.12.15: what the table takes (TAB-02, TAB-03), the note by column (TAB-01), study card plurals (CARD-01).
# References written here: the cells from each result's own numbers formatted by hand; counts of characters.
# =========================================================================================================
import estimation as _est15  # noqa: E402
from scipy import stats as _st15  # noqa: E402


def _ok15(f):
    """The value of a condition; False when computing it raises (a refusal must be a FAIL line, not a crash)."""
    try:
        return bool(f())
    except Exception as e:  # noqa: BLE001
        say("   raised:", type(e).__name__, str(e)[:200])
        return False


def _try15(f):
    try:
        return f()
    except Exception as e:  # noqa: BLE001
        say("   raised:", type(e).__name__, str(e)[:200])
        return None


def _err15(f, *a, **kw):
    try:
        f(*a, **kw)
    except ValueError as e:
        return str(e)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return "no error"


with _w.catch_warnings():
    _w.simplefilter("ignore")
    _g15 = np.random.default_rng(21215)
    _d15 = pd.DataFrame({"x": _g15.normal(size=300), "w": _g15.normal(size=300), "g": _g15.integers(0, 15, 300)})
    _d15["y"] = 1 + 0.5 * _d15.x + 0.2 * _d15.w + _g15.normal(size=300)
    _m1 = _smf.ols("y ~ x", _d15).fit()
    _m2 = _smf.ols("y ~ x + w", _d15).fit(cov_type="HC3")
    _m3 = _smf.ols("y ~ x + w", _d15).fit(cov_type="cluster", cov_kwds={"groups": _d15.g})
    _m4 = _smf.ols("y ~ x + w", _d15).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    _t3 = rp.regression_table({"(1)": _m1, "(2)": _m2, "(3)": _m3})
    _t4 = rp.regression_table({"(1) Base": _m1, "(2) + controls": _m2, "(3) clustered by firm": _m3, "(4)": _m4})
    _same = rp.regression_table({"(1)": _m2, "(2)": _m2})
    _hand = rp.regression_table({"(1)": _m1, "(2)": _m2}, se_note="SEs clustered by firm")
check("v2.12.15 note with different types: a heading and one row per column, in the columns' order, then the stars; "
      "attrs['se_note'] has the same rows and attrs['se_types'] the types",
      list(_t3.index[-5:]) == ["Standard errors in parentheses:", "(1): conventional (non-robust)",
                               "(2): heteroskedasticity-robust (HC3)", "(3): cluster-robust",
                               "*** p<0.01, ** p<0.05, * p<0.1"]
      and _t3.attrs.get("se_note", ["attrs has no se_note"]) == list(_t3.index[-5:-1])
      and _t3.attrs["se_types"] == {"(1)": "conventional (non-robust)", "(2)": "heteroskedasticity-robust (HC3)",
                                    "(3)": "cluster-robust"}
      and (_t3.iloc[-5:] == "").all().all(), list(_t3.index[-6:]))
_w3 = max(len(ln) for ln in _t3.to_markdown().splitlines())
_w4 = max(len(ln) for ln in _t4.to_markdown().splitlines())
check("v2.12.15: no note row is longer than 60 characters with four columns of long titles (it was one row of 121 to "
      "155), and the Markdown table of three columns is under 80 characters wide (it was 158)",
      max(len(r) for r in _t4.attrs.get("se_note", ["attrs has no se_note"])) <= 60 and len(_t4.attrs.get("se_note", ["attrs has no se_note"])) == 5
      and _t4.attrs.get("se_note", ["attrs has no se_note"])[4] == "(4): HAC (4 lags)" and _w3 < 80 and _w4 < 140, (_w3, _w4, _t4.attrs.get("se_note", ["attrs has no se_note"])))
check("v2.12.15: one type for every column stays one row; a note written by hand stays one row, as given",
      _same.attrs.get("se_note", ["attrs has no se_note"]) == ["Heteroskedasticity-robust (HC3) standard errors in parentheses"]
      and list(_same.index[-2:]) == _same.attrs.get("se_note", ["attrs has no se_note"]) + ["*** p<0.01, ** p<0.05, * p<0.1"]
      and _hand.attrs.get("se_note", ["attrs has no se_note"]) == ["SEs clustered by firm"] and _hand.index[-2] == "SEs clustered by firm",
      (_same.attrs, _hand.attrs))

with _w.catch_warnings():
    _w.simplefilter("ignore")
    _y15 = _g15.normal(1, 2, 200)
    _ml = _est15.mle(lambda t, y: _st15.norm.logpdf(y, t[0], np.exp(t[1])), [0.0, 0.0], args=(_y15,), names=["mu", "lns"])
    _nl = _est15.nls(lambda t, x: t[0] + t[1] * x, [0.0, 0.0], _d15.y.to_numpy(), args=(_d15.x.to_numpy(),),
                     names=["a", "b"], cov_type="classical")
    _dm = _est15.delta_method(lambda t: [np.exp(t[0])], _ml["params"].to_numpy(), _ml["cov"].to_numpy(), names=["exp_mu"])
    _own = _try15(lambda: rp.regression_table({"mle": _ml, "mle table": _ml["table"], "nls": _nl, "delta": _dm}))


def _cell(v, p):
    return f"{v:.3f}" + ("***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else "")


_mt, _nt = _ml["table"], _nl["table"]
check("v2.12.15: the results of the skill go into the table (they gave KeyError 'coef'): the dict of mle and its "
      "table give the same column; each cell is the estimate with stars and the se in parentheses, written here",
      _ok15(lambda: _own.loc["mu", "mle"] == _cell(_mt.loc["mu", "estimate"], _mt.loc["mu", "p"]) == _own.loc["mu", "mle table"]
            and _own.iloc[list(_own.index).index("mu") + 1]["mle"] == f"({_mt.loc['mu', 'se']:.3f})"
            and _own.loc["b", "nls"] == _cell(_nt.loc["b", "estimate"], _nt.loc["b", "p"])
            and _own.loc["exp_mu", "delta"] == _cell(_dm.loc["exp_mu", "estimate"], _dm.loc["exp_mu", "p"])
            and _own.loc["mu", "nls"] == "" and _own.loc["Observations", "mle"] == "200"
            and _own.loc["Observations", "nls"] == "300" and _own.loc["Observations", "mle table"] == ""), _own)
check("v2.12.15: their kind of standard error is in the note (mle: inverse Hessian; nls classical: conventional), and "
      "delta_method, which cannot know it, is 'not recorded'",
      _ok15(lambda: _own.attrs["se_types"] == {"mle": "model-based (inverse Hessian)",
                                               "mle table": "model-based (inverse Hessian)",
                                               "nls": "conventional (non-robust)", "delta": None}
            and "delta: type not recorded (state it in the text)" in _own.attrs.get("se_note", ["attrs has no se_note"])), getattr(_own, "attrs", None))
check("v2.12.15 coef_table: a DataFrame with estimate, se, p is read as coef, se, p; one with coef still is; one "
      "without se is refused with the columns it has and what is accepted",
      _ok15(lambda: list(rp.coef_table(_mt).columns) == ["coef", "se", "p"]
            and rp.coef_table(_mt)["coef"].equals(_mt["estimate"].rename("coef"))
            and list(rp.coef_table(pd.DataFrame({"coef": [1.0], "se": [0.5], "p": [0.04], "z": [2.0]})).columns) == ["coef", "se", "p"]
            and "has no column se" in _err15(rp.coef_table, pd.DataFrame({"estimate": [1.0], "p": [0.5]}))
            and rp.COEF_TABLE_ACCEPTS in _err15(rp.coef_table, pd.DataFrame({"estimate": [1.0], "p": [0.5]}))),
      _err15(rp.coef_table, pd.DataFrame({"estimate": [1.0], "p": [0.5]})))

with _w.catch_warnings():
    _w.simplefilter("ignore")
    import statsmodels.api as _sm15
    from arch import arch_model as _am15
    _ar = _am15(100 * _g15.normal(0, 0.01, 500), vol="GARCH", p=1, q=1).fit(disp="off")
    _arc = _am15(100 * _g15.normal(0, 0.01, 500), vol="GARCH", p=1, q=1).fit(disp="off", cov_type="classic")
    _ts = _g15.normal(size=200)
    _sx = _sm15.tsa.SARIMAX(_ts, order=(1, 0, 0)).fit(disp=False)
    _ax = _sm15.tsa.ARIMA(_ts, order=(1, 0, 0)).fit()
    _sxp = _sm15.tsa.SARIMAX(pd.Series(_ts), order=(1, 0, 0)).fit(disp=False)
    _on = _sm15.OLS(_d15.y.to_numpy(), _sm15.add_constant(_d15[["x", "w"]].to_numpy())).fit()
    _reg = _smf.ols("y ~ x + w", _d15).fit_regularized(alpha=0.1)
_ca = _try15(lambda: rp.coef_table(_ar))
check("v2.12.15 coef_table of an arch result (it raised AttributeError 'bse'): params, std_err and pvalues with the "
      "parameter names; the note says which covariance arch used (robust: Bollerslev-Wooldridge; classic)",
      _ok15(lambda: list(_ca.index) == list(_ar.params.index) and np.allclose(_ca["se"], _ar.std_err)
            and np.allclose(_ca["p"], _ar.pvalues) and np.allclose(_ca["coef"], _ar.params)
            and rp.regression_table({"g": _ar}).attrs["se_types"] == {"g": "robust (Bollerslev-Wooldridge sandwich)"}
            and rp.regression_table({"g": _arc}).attrs["se_types"]
            == {"g": "model-based (information matrix equality assumed)"}), _ca)
check("v2.12.15 coef_table of models fitted on numpy arrays: SARIMAX has its parameter names (the rows were 0 and 1), "
      "ARIMA works (it raised a pandas length error), both with the numbers of the pandas fit; OLS keeps const, x1, x2",
      _ok15(lambda: list(rp.coef_table(_sx).index) == ["ar.L1", "sigma2"]
            and list(rp.coef_table(_ax).index) == ["const", "ar.L1", "sigma2"]
            and np.allclose(rp.coef_table(_sx).to_numpy(), rp.coef_table(_sxp).to_numpy(), rtol=1e-10)
            and np.allclose(rp.coef_table(_ax)["coef"], np.asarray(_ax.params))
            and np.allclose(rp.coef_table(_ax)["se"], np.asarray(_ax.bse))
            and list(rp.coef_table(_on).index) == ["const", "x1", "x2"]), _try15(lambda: rp.coef_table(_sx)))
_refused = {"None": None, "text": "model", "list": [_m1], "dict without table": {"params": [1.0]},
            "fit_regularized": _reg, "number": 3.0}
_msgs = {k: _err15(rp.regression_table, {"(1)": v}) for k, v in _refused.items()}
check("v2.12.15 regression_table refuses what it cannot read with the column, the type and what it accepts (6 objects; "
      "before: AttributeError); a penalised fit is told it has no standard errors",
      all(m.startswith("column '(1)': cannot make a coefficient table from ") and rp.COEF_TABLE_ACCEPTS in m
          for m in _msgs.values()) and "a penalised fit (fit_regularized) has no standard errors" in _msgs["fit_regularized"]
      and "from NoneType" in _msgs["None"] and "from dict" in _msgs["dict without table"], _msgs)
# a raw lifelines fitter has no .params (it raises AttributeError); lifelines is not a dependency of the suite, so the
# check uses an object of a class that says it comes from lifelines and behaves the same way: the count of checks
# does not depend on what is installed
_Raw15 = type("CoxPHFitter", (), {"__module__": "lifelines.fitters.coxph_fitter",
                                  "__getattr__": lambda self, name: (_ for _ in ()).throw(
                                      AttributeError(f"CoxPHFitter has no attribute '{name}'"))})
_lm = _err15(rp.coef_table, _Raw15())
check("v2.12.15 coef_table of a raw lifelines fitter (no .params): refused, pointing to survival.cox, with what is "
      "accepted", "cannot make a coefficient table from CoxPHFitter" in _lm
      and "for a lifelines fitter use survival.cox" in _lm and rp.COEF_TABLE_ACCEPTS in _lm, _lm)
_arg = {"empty": _err15(rp.regression_table, {}), "list": _err15(rp.regression_table, [_m1, _m2]),
        "keep": _err15(rp.regression_table, {"(1)": _m1}, keep=["x", "zz"]),
        "fe short": _err15(rp.regression_table, {"(1)": _m1, "(2)": _m2}, fe_rows={"Year FE": ["YES"]}),
        "extra long": _err15(rp.regression_table, {"(1)": _m1}, extra_rows={"Mean of y": ["1", "2"]}),
        "fe text": _err15(rp.regression_table, {"(1)": _m1, "(2)": _m2}, fe_rows={"Year FE": "NO"})}
check("v2.12.15 regression_table refuses with its own message: no model, a list for models, a name in keep that no "
      "model has (it names it and lists the names there are), fe_rows and extra_rows with another number of values",
      _arg["empty"].startswith("models must be a dict") and _arg["list"].startswith("models must be a dict")
      and "no model has: ['zz']" in _arg["keep"] and "['Intercept', 'x']" in _arg["keep"]
      and _arg["fe short"].startswith("the row 'Year FE' needs a list with one value per model (2)")
      and _arg["extra long"].startswith("the row 'Mean of y' needs a list with one value per model (1)")
      and _arg["fe text"].startswith("the row 'Year FE' needs a list with one value per model (2)"), _arg)
_kt = _try15(lambda: rp.regression_table({"(1)": _m1, "(2)": _m2}, keep=["w", "x"], fe_rows={"Year FE": ["NO", "YES"]}))
check("v2.12.15: keep with a name only one model has, and fe_rows of the right length, still work",
      _ok15(lambda: list(_kt.index[:4]) == ["w", "", "x", ""] and _kt.loc["w", "(1)"] == ""
            and list(_kt.loc["Year FE"]) == ["NO", "YES"]), _kt)

# ---- review r1 of v2.12.15 ---------------------------------------------------------------------------------
_fs = {"scalar": _err15(rp.regression_table, {"(1)": _m1}, fe_rows={"Firm FE": True}),
       "generator": _err15(rp.regression_table, {"(1)": _m1}, fe_rows={"Firm FE": (v for v in ["YES"])}),
       "extra number": _err15(rp.regression_table, {"(1)": _m1}, extra_rows={"Mean of y": 1.5})}
check("v2.12.15 (r1) regression_table: fe_rows or extra_rows given as True, a generator or a number is refused with "
      "the skill's message (it was TypeError: object of type 'bool' has no len())",
      all(v.startswith("the row ") and "needs a list with one value per model (1)" in v for v in _fs.values()), _fs)
with _w.catch_warnings():
    _w.simplefilter("ignore")
    _dn = _try15(lambda: _est15.delta_method(lambda t: [np.exp(t[0]), 3.0], _ml["params"].to_numpy(), _ml["cov"].to_numpy(),
                                              names=["exp_mu", "const"], show=False))
_tn = _try15(lambda: rp.regression_table({"delta": _dn, "mle": _ml}))
check("v2.12.15 (r1) regression_table: a coefficient without a standard error (NaN in the estimator's table) shows "
      "'(n/a)' under it (it was '()'), and one note row before the stars says what that means; it is in "
      "attrs['se_note']; a table where every coefficient has one has no such row",
      _ok15(lambda: bool(np.isnan(_dn.loc["const", "se"])) and _tn.loc["const", "delta"] == "3.000"
            and _tn.iloc[list(_tn.index).index("const") + 1]["delta"] == "(n/a)"
            and _tn.iloc[list(_tn.index).index("exp_mu") + 1]["delta"].startswith("(0.")
            and _tn.index[-2] == "(n/a): no standard error; the warnings of that estimate say why"
            and _tn.attrs.get("se_note", [])[-1] == _tn.index[-2]
            and not any("n/a" in str(i) for i in _own.index) and "(n/a)" not in _own.to_string()),
      None if _tn is None else _tn.to_string())
_nl2 = _try15(lambda: rp.regression_table({"(1)": _m1}, se_note=["SEs clustered by firm", "40 clusters"]))
check("v2.12.15 (r1) regression_table: se_note given as a list writes one row per text (it printed the list's repr)",
      _ok15(lambda: list(_nl2.index[-3:-1]) == ["SEs clustered by firm", "40 clusters"]
            and _nl2.attrs.get("se_note") == ["SEs clustered by firm", "40 clusters"]), _nl2)
with _w.catch_warnings():
    _w.simplefilter("ignore")
    import statsmodels.api as _sm15
    from statsmodels.tsa.api import VAR as _VAR15
    _Xa = _sm15.add_constant(_g15.normal(size=(300, 2)))
    _mn = _sm15.MNLogit(_g15.integers(0, 3, 300), _Xa).fit(disp=0)
    _mnp = _sm15.MNLogit(pd.Series(_g15.integers(0, 3, 300), name="y"), pd.DataFrame(_Xa, columns=["c", "a", "b"])).fit(disp=0)
    _var = _VAR15(_g15.normal(size=(200, 2))).fit(1)
    _mxa = _sm15.MixedLM(_Xa @ [1.0, 0.5, -0.5] + _g15.normal(size=300), _Xa, groups=np.repeat(np.arange(30), 10)).fit()
_2d = {"MNLogit arrays": _err15(rp.coef_table, _mn), "MNLogit pandas": _err15(rp.coef_table, _mnp),
       "VAR": _err15(rp.coef_table, _var)}
_mxe = _err15(rp.coef_table, _mxa)
check("v2.12.15 (r1) coef_table refuses a result with one set of coefficients per equation or outcome (MNLogit on "
      "arrays and on pandas, VAR: they came out as rows 0 to 5) and says how to pass one equation; MixedLM fitted on "
      "arrays (4 parameters, 3 names: rows 0 to 3) is refused too; regression_table names the column; a tuple (what "
      "survival.cox returns) is told to pass one of its two elements",
      all(v.startswith("cannot make a coefficient table from ") and "one set of coefficients per equation or outcome "
          "(params is 3 x 2)" in v and "one column of res.params, res.bse and res.pvalues" in v for v in _2d.values())
      and "it has 4 parameters and the model fitted on arrays names 3 of them" in _mxe
      and _err15(rp.regression_table, {"(1) logit": _mn}).startswith("column '(1) logit': cannot make a coefficient table")
      and "returns (result, table): pass one of the two" in _err15(rp.coef_table, (_m1, rp.coef_table(_m1))),
      (_2d, _mxe))
_both = pd.DataFrame({"estimate": [9.0, 9.0], "coef": [1.0, 2.0], "se": [0.1, 0.2], "p": [0.01, 0.5]}, index=["a", "b"])
_M15 = type("M", (), {"param_names": ["a", "b"], "exog_names": ["c0", "c1", "c2"]})
_F15 = type("FakeResult", (), {"params": np.array([1.0, 2.0, 3.0]), "bse": np.array([0.1, 0.2, 0.3]),
                               "pvalues": np.array([0.01, 0.2, 0.5]), "model": _M15()})
_F15b = type("FakeResult", (), {"params": np.array([1.0, 2.0, 3.0]), "bse": np.array([0.1, 0.2, 0.3]),
                                "pvalues": np.array([0.01, 0.2, 0.5])})
check("v2.12.15 (r1) coef_table: a frame with both coef and estimate is read by coef; names for a fit on arrays come "
      "from the list that has one name per parameter (param_names of 2 is skipped for exog_names of 3), and a result "
      "without a model keeps rows 0, 1, 2",
      _ok15(lambda: list(rp.coef_table(_both)["coef"]) == [1.0, 2.0]
            and list(rp.coef_table(_F15()).index) == ["c0", "c1", "c2"]
            and list(rp.coef_table(_F15()).coef) == [1.0, 2.0, 3.0]
            and list(rp.coef_table(_F15b()).index) == [0, 1, 2]), _try15(lambda: rp.coef_table(_F15())))

# ---- review r2 of v2.12.15 ---------------------------------------------------------------------------------
_d2 = pd.DataFrame({"coef": [1.0, 2.0, 0.5], "se": [np.inf, 0.2, 0.3], "p": [0.5, np.nan, 0.2]}, index=["a", "b", "c"])
_t2 = _try15(lambda: rp.regression_table({"m": _d2, "n": _d2}, fe_rows={"FE": pd.Index(["Y", "N"]), "Rng": range(2),
                                                                      "Arr": np.array(["u", "v"]),
                                                                      "Ser": pd.Series(["s1", "s2"], index=[7, 3])},
                                         extra_rows={"Vals": {"x": 1, "y": 2}.values()}, se_note=("note 1", "note 2")))
check("v2.12.15 (r2) regression_table: an infinite se prints '(inf)' (it was '()') and a NaN p with a finite se "
      "prints the se, neither with the '(n/a)' note; fe_rows and extra_rows as an Index, a range, an array, a Series "
      "(by position) and dict values give one cell per model; se_note as a tuple gives one row per text",
      _ok15(lambda: _t2.iloc[1]["m"] == "(inf)" and _t2.iloc[3]["m"] == "(0.200)" and "n/a" not in _t2.to_string()
            and list(_t2.loc["FE"]) == ["Y", "N"] and list(_t2.loc["Rng"]) == [0, 1] and list(_t2.loc["Arr"]) == ["u", "v"]
            and list(_t2.loc["Ser"]) == ["s1", "s2"] and list(_t2.loc["Vals"]) == [1, 2]
            and list(_t2.index[-3:-1]) == ["note 1", "note 2"]
            and "read by position" in " ".join(rp.regression_table.__doc__.split())),
      None if _t2 is None else _t2.to_string())
_d3 = pd.DataFrame({"coef": [0.0, np.nan], "se": [np.nan, 0.3], "p": [np.nan, 0.2]}, index=["a", "c"])
_t3 = _try15(lambda: rp.regression_table({"m": _d3}, exponentiate=True))
check("v2.12.15 (r2) regression_table with exponentiate: '(n/a)' and its note go by the standard error as estimated "
      "(row a: exp(0) = 1.000 over '(n/a)'); a NaN coefficient with a standard error (row c) is blank, not '(n/a)'",
      _ok15(lambda: _t3.iloc[0]["m"] == "1.000" and _t3.iloc[1]["m"] == "(n/a)" and _t3.iloc[2]["m"] == ""
            and _t3.iloc[3]["m"] == "" and _t3.to_string().count("(n/a)") == 2),
      None if _t3 is None else _t3.to_string())
with _w.catch_warnings():
    _w.simplefilter("ignore")
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel as _ETS15
    _yb2 = _g15.integers(0, 2, 300)
    _mb = _sm15.MNLogit(_yb2, _Xa).fit(disp=0)
    _mbp = _sm15.MNLogit(pd.Series(_yb2, name="y"), pd.DataFrame(_Xa, columns=["c", "a", "b"])).fit(disp=0)
    _lg = _sm15.Logit(_yb2, _Xa).fit(disp=0)
    _ets = _ETS15(pd.Series(np.cumsum(_g15.normal(size=120)) + 50.0), trend="add").fit(disp=0)
check("v2.12.15 (r2) coef_table: a binary MNLogit (params with one column) gives its three rows with their names and "
      "the coefficients of the Logit on the same data (1e-6; it was refused as 'one set per equation'); an ETSModel "
      "fitted on a Series has its parameter names (the rows were 0 to 3); a params that is a number is refused",
      _ok15(lambda: list(rp.coef_table(_mb).index) == ["const", "x1", "x2"]
            and list(rp.coef_table(_mbp).index) == ["c", "a", "b"]
            and np.allclose(rp.coef_table(_mb)["coef"], np.asarray(_lg.params), atol=1e-6)
            and np.allclose(rp.coef_table(_mb)["se"], np.asarray(_lg.bse), atol=1e-6)
            and list(rp.coef_table(_ets).index) == list(_ets.model.param_names)
            and np.allclose(rp.coef_table(_ets)["coef"], np.asarray(_ets.params))
            and "(params is a single number)" in _err15(rp.coef_table, type("One", (), {"params": 1.0, "bse": 0.1, "pvalues": 0.5})())),
      _try15(lambda: rp.coef_table(_ets)))

import card_names_v282 as _cn15  # noqa: E402
_sug = {n: rp._card_target(n) for n in _cn15.EXPECT_V21215}
check("v2.12.15 study card: the six plain plurals mean their field, and x_var, w_vars, z_var, mdes, windows and "
      "losses stay without a suggestion (tests/card_names_v282.py, EXPECT_V21215: 6 and 6)",
      _sug == _cn15.EXPECT_V21215 and sum(v is not None for v in _cn15.EXPECT_V21215.values()) == 6
      and sum(v is None for v in _cn15.EXPECT_V21215.values()) == 6, _sug)
import tempfile as _tf15  # noqa: E402
with _tf15.TemporaryDirectory() as _td:
    _c = rp.study_card(str(Path(_td) / "c.json"), show=False, question="q", estimand="ATT", design="DiD", treatments="D")
check("v2.12.15 study card: 'treatments' is kept as given and the notice asks 'did you mean treatment?'",
      "treatments (did you mean treatment?)" in _c["warnings"][0]["message"] and _c["fields"]["treatments"] == "D", _c["warnings"])

# ================================================================ v2.12.17: cross_check returns findings (RESP-05)
_k = {}
_k["one"], _t1 = quiet(rp.cross_check, {"a": 1.0}, se=0.2)
_k["disagree"], _t2 = quiet(rp.cross_check, {"a": 1.0, "b": 3.0}, se=0.2)
_k["null"], _t3 = quiet(rp.cross_check, {"a": 0.10, "b": 0.12}, se=0.2)
_k["weak"], _t4 = quiet(rp.cross_check, {"a": 1.0, "b": 1.3}, se=0.5)
_k["tight"], _t5 = quiet(rp.cross_check, {"a": 1.0, "b": 1.03}, se=0.1)
_heads = {"one": "nothing was verified", "disagree": "Independent routes disagree", "null": "uninformative agreement",
          "weak": "weak check"}
_codes17 = {"one": "routes_not_checked", "disagree": "routes_disagree", "null": "agreement_uninformative",
            "weak": "check_weak"}
check("v2.12.17 cross_check: every entry of 'warnings' is a finding (level 'warning', message, action and, since "
      "v2.12.27, the code of its kind as the fourth key), one per case, with the message of its kind; a tight "
      "agreement has none",
      all(len(_k[c]["warnings"]) == 1 and list(_k[c]["warnings"][0]) == ["level", "message", "action", "code"]
          and _k[c]["warnings"][0]["level"] == "warning" and _heads[c] in _k[c]["warnings"][0]["message"]
          and _k[c]["warnings"][0]["code"] == _codes17[c]
          for c in _heads) and _k["tight"]["warnings"] == [], {c: _k[c]["warnings"] for c in _k})
_acts = {"one": "do not report an agreement", "disagree": "do not pick the most convenient number",
         "null": "do not report the agreement as a confirmation", "weak": "report the spread, not the agreement"}
check("v2.12.17 cross_check: each finding has the action of its kind, and the printed output has 'WARNING:' and "
      "'action:' for each",
      all(_acts[c] in _k[c]["warnings"][0]["action"] for c in _acts)
      and all(("WARNING: " + _k[c]["warnings"][0]["message"]) in tx and ("action: " + _k[c]["warnings"][0]["action"]) in tx
              for c, tx in (("one", _t1), ("disagree", _t2), ("null", _t3), ("weak", _t4))), _t4)
check("v2.12.17 cross_check: the weak check gives the spread in the action and the tolerance's share in the message",
      "(0.3)" in _k["weak"]["warnings"][0]["action"] and "43%" in _k["weak"]["warnings"][0]["message"],
      _k["weak"]["warnings"])
check("v2.12.17 (review r1) the disagreement's message gives the spread and the required criterion",
      "(spread 2, required " in _k["disagree"]["warnings"][0]["message"], _k["disagree"]["warnings"][0]["message"])
_ki, _ti = quiet(rp.cross_check, {"a": 1.0, "b": 1.1})
check("v2.12.17 (review r1, S3-3) cross_check without se (kind 'implementation') that disagrees: the action looks for a "
      "coding or data difference and does not speak of methods or assumptions",
      _ki["kind"] == "implementation" and len(_ki["warnings"]) == 1
      and "coding or data difference" in _ki["warnings"][0]["action"]
      and "assumption" not in _ki["warnings"][0]["action"]
      and ("action: " + _ki["warnings"][0]["action"]) in _ti
      and "find the assumption that separates them" in _k["disagree"]["warnings"][0]["action"], _ki["warnings"])
check("v2.12.17 cross_check docstring: 'warnings' is a list of findings since v2.12.17",
      "list of findings, each {\"level\", \"message\", \"action\"} (since v2.12.17" in rp.cross_check.__doc__)


# ---------------------------------------------------------------------------------------------------------------
# v2.12.26: deliverable_check (PRA-07, the layer that reads a script with no judgment) and the code of a finding
# (PRA-09). The function is not a statistic, so its "known truth" is a set of minimal pairs: a script with the
# violation planted and its twin without it, with the expected line, kind and text written here (the paths are the
# ones seen in a Claude cloud session and in the Claude Code scratchpad on Windows, and the folder section 4 of
# SKILL.md names). Its comparison with another route (the transcript detector of the development repository, on the
# scripts of 38 saved sessions) is in claude/medicoes-v2.12.26.md there; it cannot run here.
# ---------------------------------------------------------------------------------------------------------------
import ast as _ast  # noqa: E402
import os as _os  # noqa: E402


def _r26(f):
    """(result, detail) of a condition written as a function, for check(name, *_r26(f)): an exception is a FAIL line,
    not a crash of the file (a crash is not a caught mutant)."""
    try:
        r = f()
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
    return (bool(r[0]), r[1]) if isinstance(r, tuple) else (bool(r), "")


_d26 = Path(tempfile.mkdtemp()) / "pasta com espaco"     # a folder with a space in its name, as on the user's machine
_d26.mkdir()
_n26 = [0]


def _w26(text, name=None, raw=None):
    _n26[0] += 1
    q = _d26 / (name or f"s{_n26[0]:03d}.py")
    q.write_bytes(raw if raw is not None else text.encode("utf-8"))
    return q


def _dc26(*paths, **kw):
    return rp.deliverable_check(paths[0] if len(paths) == 1 else list(paths), show=kw.pop("show", False), **kw)


def _codes26(r):
    return [w.get("code") for w in r["warnings"]]


_TAIL = "import reporting\nreporting.run_manifest(simulated=True)\n"
_SAND, _CACHE = "a Claude sandbox path", "the versioned plugin cache folder"

# ---- the code of a finding
check("v2.12.26 _finding: without a code the dict has the three keys of every earlier version, in order; with one, "
     "'code' is the fourth",
     *_r26(lambda: (list(rp._finding("notice", "m", "a")) == ["level", "message", "action"]
              and list(rp._finding("warning", "m", "a", code="card_missing")) == ["level", "message", "action", "code"]
              and rp._finding("warning", "m", "a", code="card_missing")["code"] == "card_missing")))
for _bad in ("Card", "a__b", "_a", "a_", "1a", "a b", "a-b", "", 3, ["a"]):
    check(f"v2.12.26 _finding refuses the code {_bad!r} (lower case, digits and single underscores, starting with a letter)",
         *_r26(lambda b=_bad: bool(raises(rp._finding, "notice", "m", "a", code=b))))
check("v2.12.26 _finding refuses a code that is not text, even when its text form looks like a code",
     *_r26(lambda: bool(raises(rp._finding, "notice", "m", "a", code=type("C", (), {"__str__": lambda self: "abc"})()))))
check("v2.12.26 _finding accepts 'a', 'a1' and 'no_run_manifest'",
     *_r26(lambda: [rp._finding("notice", "m", "a", code=c)["code"] for c in ("a", "a1", "no_run_manifest")]
     == ["a", "a1", "no_run_manifest"]))
check("v2.12.26 _print_findings: the code is a third line, and the two lines of earlier versions are unchanged; a "
     "finding without a code and a plain string print as before",
     *_r26(lambda: (quiet(rp._print_findings, [rp._finding("notice", "m1", "a1", code="k1"), rp._finding("warning", "m2", "a2"),
                                         "old"])[1]
              == "  NOTICE: m1\n    action: a1\n    code: k1\n  WARNING: m2\n    action: a2\n  WARNING: old\n")))

# ---- the codes of study_card and run_manifest: each finding produced, each with its code
_t26 = Path(tempfile.mkdtemp())
_df26 = pd.DataFrame({"y": [1.0, 2.0], "x": [0.0, 1.0]})
_k26 = dict(question="q", estimand="e", design="d")


def _sc_codes():
    out = {}
    out["nonstandard"] = rp.study_card(_t26 / "a.json", show=False, contorls=1, **_k26)["warnings"]
    rp.study_card(_t26 / "b.json", show=False, **_k26)
    out["amend_same"] = rp.study_card(_t26 / "b.json", show=False, amend=True, reason="r", **_k26)["warnings"]
    card = json.loads((_t26 / "b.json").read_text(encoding="utf-8"))
    card["fields"]["design"] = "changed by hand"
    (_t26 / "b.json").write_text(json.dumps(card), encoding="utf-8")
    out["by_hand"] = rp.study_card(_t26 / "b.json", show=False, amend=True, reason="r2", question="q", estimand="e",
                                   design="d3")["warnings"]
    return out


def _rm_codes():
    out = {}
    out["missing"] = rp.run_manifest(simulated=True, study_card=_t26 / "none.json", show=False)["warnings"]
    out["folder"] = rp.run_manifest(simulated=True, study_card=_t26, show=False)["warnings"]
    (_t26 / "junk.json").write_text("not a card", encoding="utf-8")
    out["unreadable"] = rp.run_manifest(simulated=True, study_card=_t26 / "junk.json", show=False)["warnings"]
    out["amended_after_hand_edit"] = rp.run_manifest(simulated=True, study_card=_t26 / "b.json", show=False)["warnings"]
    rp.study_card(_t26 / "c.json", show=False, **_k26)
    card = json.loads((_t26 / "c.json").read_text(encoding="utf-8"))
    card["fields"]["design"] = "changed by hand"
    (_t26 / "c.json").write_text(json.dumps(card), encoding="utf-8")
    out["by_hand"] = rp.run_manifest(simulated=True, study_card=_t26 / "c.json", show=False)["warnings"]
    out["file_missing"] = rp.run_manifest(files=[_t26 / "nope.csv"], show=False)["warnings"]
    out["no_source"] = rp.run_manifest(data={"d": _df26}, show=False)["warnings"]
    return out


_sc26, _rm26 = {}, {}
check("v2.12.26: the cases that produce each finding of study_card and run_manifest run", *_r26(lambda: (
    _sc26.update(_sc_codes()) or _rm26.update(_rm_codes()) or (len(_sc26) == 3 and len(_rm26) == 7))))
_want_sc = {"nonstandard": ["card_nonstandard_fields"], "amend_same": ["card_amend_without_change"],
            "by_hand": ["card_changed_by_hand"]}
_want_rm = {"missing": ["card_missing"], "folder": ["card_missing"], "unreadable": ["card_unreadable"],
            "amended_after_hand_edit": ["card_hand_edit_before_amendment", "card_amended"],
            "by_hand": ["card_changed_by_hand"], "file_missing": ["file_missing"], "no_source": ["no_source_file"]}
for _fn, _got, _want in (("study_card", _sc26, _want_sc), ("run_manifest", _rm26, _want_rm)):
    for _case, _w in _want.items():
        check(f"v2.12.26 {_fn}, {_case}: code(s) {_w}, each finding with the four keys in order",
             *_r26(lambda g=_got, c=_case, w=_w: ([x.get("code") for x in g[c]] == w
                                            and all(list(x) == ["level", "message", "action", "code"] for x in g[c]),
                                            g.get(c))))


def _finding_calls(func):
    """(calls to _finding in the function, how many of them pass code= as a text written in the source)."""
    src = Path(rp.__file__).read_text(encoding="utf-8")
    node = [n for n in _ast.parse(src).body if isinstance(n, _ast.FunctionDef) and n.name == func][0]
    calls = [n for n in _ast.walk(node) if isinstance(n, _ast.Call) and getattr(n.func, "id", None) == "_finding"]
    coded = [k.value.value for n in calls for k in n.keywords
             if k.arg == "code" and isinstance(k.value, _ast.Constant) and isinstance(k.value.value, str)]
    return len(calls), coded


for _fn, _n, _set in (("study_card", 3, {"card_nonstandard_fields", "card_changed_by_hand", "card_amend_without_change"}),
                      ("run_manifest", 7, {"card_missing", "card_unreadable", "card_changed_by_hand",
                                           "card_hand_edit_before_amendment", "card_amended", "file_missing",
                                           "no_source_file"}),
                      ("deliverable_check", 3, {"forbidden_path", "no_run_manifest", "script_not_parsed"})):
    check(f"v2.12.26 {_fn}: every finding in the source has a code, the codes are the ones its docstring names, and each "
         "was produced above or below (a code is part of the result: renaming one fails here)",
         *_r26(lambda f=_fn, n=_n, st=_set: (_finding_calls(f)[0] == len(_finding_calls(f)[1]) >= n
                                       and set(_finding_calls(f)[1]) == st
                                       and all(f'"{c}"' in getattr(rp, f).__doc__ for c in st), _finding_calls(f))))

# ---- a sandbox path or the versioned cache folder: pairs
_FORB = [
    ("a sandbox home folder in a string", 'D = "/home/claude/dados.csv"\n', [(1, _SAND, "/home/claude")]),
    ("its twins: other users' homes (a longer name, a dot, a hyphen after claude)",
     'D = "/home/claudia/dados.csv"\nE = "/home/claude.bak/x"\nF = "/home/claudette/x"\nG = "/home/claude-old/x"\n', []),
    ("the home folder after file://, and after a space in a comment",
     'U = "file:///home/claude/x.csv"\n# saved in /home/claude/x.csv\n', [(1, _SAND, "/home/claude"), (2, _SAND, "/home/claude")]),
    ("its twins: a longer path, two URLs and a relative path that only contain /home/claude (a letter, a digit or a "
     "dot before it)",
     'D = "/data/home/claude/x.csv"\nU = "https://example.com/home/claude/x"\nV = "http://127.0.0.1/home/claude/x"\n'
     'W = "./home/claude/x"\n', []),
    ("the uploads folder in a comment, on the second line", "x = 1\n# saved in /mnt/user-data/outputs/a.csv\n",
     [(2, _SAND, "/mnt/user-data")]),
    ("its twins: /mnt/user-database, /mnt/user-data-old, /mnt/data and /mnt/projects",
     'A = "/mnt/user-database/a"\nB = "/mnt/data/b"\nC = "/mnt/user-data-old/c"\nD = "/mnt/projects/d"\n', []),
    ("the skills folder of a cloud session", 'S = "/mnt/skills/user/econometrics"\n', [(1, _SAND, "/mnt/skills")]),
    ("the project folder of a cloud session", 'S = "/mnt/project/a.csv"\n', [(1, _SAND, "/mnt/project")]),
    ("the attachments folder of a cloud session", 'S = "/mnt/attach/a.csv"\n', [(1, _SAND, "/mnt/attach")]),
    ("the session's temporary folder", 'T = "/tmp/claude-0/x.csv"\n', [(1, _SAND, "/tmp/claude-0")]),
    ("the temporary folder with no suffix", 'T = "/tmp/claude/x.csv"\n', [(1, _SAND, "/tmp/claude")]),
    ("its twin: /tmp/claudette and /tmp/dados", 'T = "/tmp/claudette/x.csv"\nU = "/tmp/dados/x.csv"\n', []),
    ("the temporary folder with another number", 'T = "/tmp/claude-501/x.csv"\n', [(1, _SAND, "/tmp/claude-501")]),
    ("its twins: a folder of the user's own whose name starts with claude- (the tail is a number and no more)",
     'T = "/tmp/claude-notes/x.csv"\nU = "/tmp/claude-0a/x"\nV = "/tmp/claude-code-test/y"\n', []),
    ("a path after =, after ( and after a hyphen (what the left side excludes is a letter, a digit, a dot, ~ and })",
     'A = "--out=/home/claude/x"\nB = "(/mnt/skills/a)"\nC = "x-/tmp/claude/y"\n',
     [(1, _SAND, "/home/claude"), (2, _SAND, "/mnt/skills"), (3, _SAND, "/tmp/claude")]),
    ("its twins: a path after the closing brace of an interpolated piece, which makes it a longer path",
     'base = "."\nA = f"{base}/mnt/user-data/a.csv"\nB = "{}/home/claude".format(base)\nC = "${HOME}/tmp/claude/x"\n'
     'D = f"{base}/root/.claude/x"\n', []),
    ("the Claude Code scratchpad on Windows, raw string",
     'P = r"C:\\Users\\FABIAN~1\\AppData\\Local\\Temp\\claude\\75177abc64f8c5b9\\x\\scratchpad\\a.py"\n',
     [(1, _SAND, "AppData\\Local\\Temp\\claude")]),
    ("the scratchpad with doubled backslashes",
     'P = "C:\\\\Users\\\\x\\\\AppData\\\\Local\\\\Temp\\\\claude\\\\s\\\\271647874190\\\\scratchpad"\n',
     [(1, _SAND, "AppData\\\\Local\\\\Temp\\\\claude")]),
    ("the scratchpad as Git Bash writes it", 'P = "/c/Users/FABIAN~1/AppData/Local/Temp/claude/7/scratchpad"\n',
     [(1, _SAND, "AppData/Local/Temp/claude")]),
    ("the scratchpad in lower case (Windows does not tell the case)", 'P = r"c:\\users\\x\\appdata\\local\\temp\\claude\\a"\n',
     [(1, _SAND, "appdata\\local\\temp\\claude")]),
    ("its twin: another folder of Temp, and a name that only starts with claude",
     'P = r"C:\\Users\\x\\AppData\\Local\\Temp\\dados\\a.csv"\nQ = r"C:\\Users\\x\\AppData\\Local\\Temp\\claude_backup\\a.csv"\n', []),
    ("the versioned cache folder, backslashes",
     'S = r"C:\\Users\\x\\.claude\\plugins\\cache\\econometric-skills\\econometrics\\2.12.25\\scripts"\n',
     [(1, _CACHE, "plugins\\cache\\econometric-skills\\econometrics\\2.12.25")]),
    ("the versioned cache folder in a comment, slashes",
     "x = 1\ny = 2\n# ~/.claude/plugins/cache/econometric-skills/econometrics/2.12.9/scripts\n",
     [(3, _CACHE, "plugins/cache/econometric-skills/econometrics/2.12.9")]),
    ("the versioned cache folder of a marketplace of another name",
     'S = "~/.claude/plugins/cache/minha-copia/econometrics/2.0.0"\n',
     [(1, _CACHE, "plugins/cache/minha-copia/econometrics/2.0.0")]),
    ("the versioned cache folder with doubled backslashes",
     'S = "C:\\\\Users\\\\x\\\\.claude\\\\plugins\\\\cache\\\\econometric-skills\\\\econometrics\\\\2.12.25"\n',
     [(1, _CACHE, "plugins\\\\cache\\\\econometric-skills\\\\econometrics\\\\2.12.25")]),
    ("the Claude folder under the home of a cloud session, where the skill is there",
     'S = "/root/.claude/skills/synced/abc_def/econometrics/scripts"\n', [(1, _SAND, "/root/.claude")]),
    ("its twins: another file of a root user, the same folder written with ~, a longer path, a longer name, a "
     "folder whose name has another character where the dot is",
     'D = "/root/dados.csv"\nS = "~/.claude/skills"\nT = "/backup/root/.claude/x"\nU = "/root/.claudette/x"\n'
     'V = "/root/xclaude/y"\n', []),
    ("the link form of the Claude app (sandbox:/mnt/...)", 'L = "sandbox:/mnt/user-data/outputs/a.csv"\n',
     [(1, _SAND, "/mnt/user-data")]),
    ("twins on the left of /mnt and /tmp: a longer path, a relative path, a folder under ~, two URLs",
     'A = "/media/disk/mnt/project/a.csv"\nB = "./tmp/claude/dados.csv"\nC = "~/tmp/claude-test/x"\nE = "~/tmp/claude/y"\n'
     'D = "/home/fabian/tmp/claude/dados.csv"\nU = "https://x.org/mnt/skills/a"\nV = "https://x.org/tmp/claude-notes"\n', []),
    ("twins on the right: a file claude.csv in /tmp, /tmp/claude_x, /tmp/claude2024, a file /tmp/claude-notes.txt, "
     "/mnt/user-data.bak",
     'A = "/tmp/claude.csv"\nB = "/tmp/claude_x/a"\nC = "/tmp/claude2024/a"\nE = "/tmp/claude-notes.txt"\n'
     'D = "/mnt/user-data.bak/x"\n', []),
    ("a path that ends a string, a line and a sentence",
     'import os\nos.chdir("/home/claude")\n# files are in /mnt/user-data\n# saved in /tmp/claude-0.\n# and in /home/claude.\n',
     [(2, _SAND, "/home/claude"), (3, _SAND, "/mnt/user-data"), (4, _SAND, "/tmp/claude-0"), (5, _SAND, "/home/claude")]),
    ("a path written whole inside an f-string", 'n = 1\nD = f"/home/claude/saida_{n}.csv"\n', [(2, _SAND, "/home/claude")]),
    ("its twin: the same path joined at run time (os.path.join, two literals, a piece interpolated)",
     'import os\nD = os.path.join("/home", "claude", "a.csv")\nE = "/home/" + "claude/x"\nbase = "claude"\n'
     'F = f"/home/{base}/x"\n', []),
    ("the versioned cache folder in upper case, as Windows allows",
     'S = r"C:\\USERS\\X\\.CLAUDE\\PLUGINS\\CACHE\\ECONOMETRIC-SKILLS\\ECONOMETRICS\\2.12.25"\n',
     [(1, _CACHE, "PLUGINS\\CACHE\\ECONOMETRIC-SKILLS\\ECONOMETRICS\\2.12.25")]),
    ("its twins, each different in one thing: another plugin of the same marketplace; the plugin's cache folder "
     "with no version after it",
     'T = "~/.claude/plugins/cache/econometric-skills/outroplugin/2.12.25"\n'
     'U = "~/.claude/plugins/cache/econometric-skills/econometrics/scripts"\n', []),
    ("its twins: the marketplace folder the skeleton uses (also with a version written after it), the rule quoted "
     "with <version>, another plugin's cache",
     'S = "~/.claude/plugins/marketplaces/econometric-skills/econometrics"\n'
     "# never plugins/cache/econometric-skills/econometrics/<version>/ in a script\n"
     'T = "~/.claude/plugins/cache/outro/outroplugin/1.0"\n'
     'U = "~/.claude/plugins/marketplaces/econometric-skills/econometrics/2.12.25"\n', []),
    ("two kinds in one file with Windows line ends: lines counted, and the findings in line order (the sandbox path "
     "comes first in the file)",
     'A = 1\r\nD = "/home/claude/d.csv"\r\nB = 2\r\nS = "x/plugins/cache/econometric-skills/econometrics/2.1/scripts"\r\n',
     [(2, _SAND, "/home/claude"), (4, _CACHE, "plugins/cache/econometric-skills/econometrics/2.1")]),
]
for _lab, _src, _exp in _FORB:
    def _one(src=_src, exp=_exp):
        r = _dc26(_w26(src + _TAIL))
        got = [(h["line"], h["kind"], h["text"]) for h in r["scripts"][0]["forbidden_paths"]]
        return (got == exp and r["passed"] == (not exp) and _codes26(r) == (["forbidden_path"] if exp else [])
                and r["scripts"][0]["run_manifest_calls"] == 1, (got, _codes26(r)))
    check(f"v2.12.26 deliverable_check, path: {_lab}", *_r26(_one))


def _six26():
    r = _dc26(_w26("".join(f'P{i} = "/home/claude/{i}"\n' for i in range(6)) + _TAIL))
    m = r["warnings"][0]["message"]
    return (len(r["scripts"][0]["forbidden_paths"]) == 6 and _codes26(r) == ["forbidden_path"]
            and m.count("/home/claude") == 5 and m.endswith("; and 1 more") and "line 5," in m and "line 6," not in m, m)


check("v2.12.26 deliverable_check, path: six in one script are one finding that shows five and says 'and 1 more'; the "
     "result keeps the six", *_r26(_six26))
check("v2.12.26 deliverable_check, path: exactly five in one script are shown, the five, with no 'more' after them",
     *_r26(lambda: (lambda m: (m.count("/home/claude") == 5 and "more" not in m and m.endswith("(/home/claude)"), m))(
         _dc26(_w26("".join(f'P{i} = "/home/claude/{i}"\n' for i in range(5)) + _TAIL))["warnings"][0]["message"])))
check("v2.12.26 deliverable_check, path: the message names the file (not its folder), the line, the kind and the text found",
     *_r26(lambda: (_dc26(_w26('x = 1\nD = "/mnt/skills/a"\n' + _TAIL, "nomeado.py"))["warnings"][0]["message"]
              == "nomeado.py names a path that a delivered script must not carry: line 2, a Claude sandbox path "
                 "(/mnt/skills)")))

# ---- a call to run_manifest: pairs
_MAN = [
    ("reporting.run_manifest(...)", "import reporting\nreporting.run_manifest(simulated=True)\n", 1),
    ("the module under another name", "import reporting as rp\nrp.run_manifest(simulated=True)\n", 1),
    ("the function imported", "from reporting import run_manifest\nrun_manifest(simulated=True)\n", 1),
    ("the function imported under another name", "from reporting import run_manifest as rm\nrm(simulated=True)\n", 1),
    ("from reporting import *", "from reporting import *\nrun_manifest(simulated=True)\n", 1),
    ("the function passed on by a helper module", "from pecas import reporting, run_manifest\nrun_manifest()\n", 1),
    ("the module passed on by a helper module", "from pecas import reporting\nreporting.run_manifest()\n", 1),
    ("the function bound to a name by an assignment", "import reporting\nrm = reporting.run_manifest\nrm()\n", 1),
    ("two calls", "import reporting\nreporting.run_manifest()\nif True:\n    reporting.run_manifest()\n", 2),
    ("a call inside a function", "import reporting\ndef fim():\n    reporting.run_manifest()\nfim()\n", 1),
    ("twin: the name only in a comment", "import reporting\n# reporting.run_manifest(simulated=True)\n", 0),
    ("twin: the name only in a string", 'import reporting\nx = "reporting.run_manifest(simulated=True)"\n', 0),
    ("twin: imported and never called", "from reporting import run_manifest\nx = 1\n", 0),
    ("twin: the attribute read and never called", "import reporting\nf = reporting.run_manifest\n", 0),
    ("twin: a function of that name defined in the script", "def run_manifest():\n    pass\nrun_manifest()\n", 0),
    ("twin: the name brought by * from another module", "from pecas import *\nrun_manifest()\n", 0),
    ("twin: run_manifest_old is another name", "import reporting\nreporting.run_manifest_old()\n", 0),
    ("twin: a name bound to run_manifest_old by an assignment", "import reporting\nf = reporting.run_manifest_old\nf()\n", 0),
    # stated in the docstring: whose function it is cannot be told, and the place of the call is not read
    ("a method of that name on another object (counted: whose function it is cannot be told)",
     "class A:\n    def run_manifest(self):\n        pass\nA().run_manifest()\n", 1),
    ("the name imported and then defined again in the script (counted, for the same reason)",
     "from reporting import run_manifest\ndef run_manifest():\n    pass\nrun_manifest()\n", 1),
    ("a call after sys.exit (counted: the place of the call is not read)",
     "import sys, reporting\nsys.exit(0)\nreporting.run_manifest()\n", 1),
    ("a call inside a function that is never called (counted)", "import reporting\ndef fim():\n    reporting.run_manifest()\n", 1),
    ("a call under a condition that never holds (counted)", "import reporting\nif False:\n    reporting.run_manifest()\n", 1),
    # stated in the docstring: a call made in another way is not seen, and the finding is then a false alarm
    ("not seen: called through getattr", 'import reporting\ngetattr(reporting, "run_manifest")(simulated=True)\n', 0),
    ("not seen: called through functools.partial",
     "import functools, reporting\nfunctools.partial(reporting.run_manifest, simulated=True)()\n", 0),
    ("not seen: a name bound by unpacking", "import reporting\nf, g = reporting.run_manifest, 1\nf(simulated=True)\n", 0),
    ("not seen: a name bound by an annotated assignment",
     "import reporting\nf: object = reporting.run_manifest\nf(simulated=True)\n", 0),
    ("not seen: a name bound from another name", "import reporting\nrm = reporting.run_manifest\nrm2 = rm\nrm2()\n", 0),
]
for _lab, _src, _n in _MAN:
    def _one(src=_src, n=_n):
        r = _dc26(_w26(src))
        return (r["scripts"][0]["run_manifest_calls"] == n and r["passed"] == (n > 0)
                and _codes26(r) == ([] if n else ["no_run_manifest"]) and r["scripts"][0]["forbidden_paths"] == [],
                (r["scripts"][0], _codes26(r)))
    check(f"v2.12.26 deliverable_check, manifest: {_lab} ({_n} call(s))", *_r26(_one))


def _delivery26():
    main = _w26("import pecas\nfrom pecas import reporting\nreporting.run_manifest()\n", "principal.py")
    mod = _w26("import reporting\ndef f():\n    return 1\n", "pecas.py")
    side = _w26("import numpy as np\nprint(np.mean([1.0, 2.0]))\n", "conferencia.py")   # a second script with a number
    both, alone, three, two = _dc26(main, mod), _dc26(mod), _dc26(main, mod, side), _dc26(mod, side)
    own = _dc26(_w26("import sozinho\nx = 1\n", "sozinho.py"), main)        # a script that names itself in an import
    twice = _dc26(_d26 / "sozinho.py", _d26 / "sozinho.py")                  # and the same file given twice
    return (both["passed"] and [r["run_manifest_calls"] for r in both["scripts"]] == [1, 0]
            and [r["imported_by"] for r in both["scripts"]] == [[], ["principal.py"]]
            and _codes26(alone) == ["no_run_manifest"]
            and alone["warnings"][0]["message"] == "no call to run_manifest was found in pecas.py"
            and _codes26(three) == ["no_run_manifest"] and not three["passed"]
            and three["warnings"][0]["message"] == ("no call to run_manifest was found in conferencia.py, and no import "
                                                    "of it was found in the other scripts of this call")
            and two["warnings"][0]["message"] == ("no call to run_manifest was found in pecas.py, and no import of it "
                                                  "was found in the other scripts of this call")
            and [r["imported_by"] for r in three["scripts"]] == [[], ["principal.py"], []]
            and _codes26(two) == ["no_run_manifest", "no_run_manifest"]
            and [w["message"].split(" found in ")[1].split(",")[0] for w in two["warnings"]] == ["pecas.py", "conferencia.py"]
            and _codes26(own) == ["no_run_manifest"] and own["scripts"][0]["imported_by"] == []
            and _codes26(twice) == ["no_run_manifest"] * 2 and [r["imported_by"] for r in twice["scripts"]] == [[], []],
            (_codes26(both), alone["warnings"], three["warnings"], two["warnings"], _codes26(own), twice["scripts"]))


check("v2.12.26 deliverable_check, manifest: it is asked of each script that no other script of the call imports. A "
     "script and the module it imports pass together; the module alone does not; a second script with no call that "
     "nobody imports is the finding, though the first script has the manifest; two scripts without it are two "
     "findings, and the message says that no import was found, with one script it does not; a script is not its "
     "own importer, given once or twice",
     *_r26(_delivery26))

_IMP = [  # (how the script with the manifest names a module, where that module is among the scripts of the call, seen)
    ("import pecas", "import pecas\n", "pecas.py", True),
    ("import pecas as p", "import pecas as p\n", "pecas.py", True),
    ("from pecas import f", "from pecas import f\n", "pecas.py", True),
    ("from . import pecas", "from . import pecas\n", "pecas.py", True),
    ("from .pecas import f", "from .pecas import f\n", "pecas.py", True),
    ("an import inside a function", "def g():\n    import pecas\n    return pecas\n", "pecas.py", True),
    ("import pecas, the module in another folder (the folders the interpreter searches are not known)",
     "import pecas\n", "pacote/pecas.py", True),
    ("import pacote.pecas, the module in the folder pacote", "import pacote.pecas\n", "pacote/pecas.py", True),
    ("from pacote.pecas import f, the module in the folder pacote", "from pacote.pecas import f\n", "pacote/pecas.py", True),
    ("from pacote import pecas, the module in the folder pacote", "from pacote import pecas\n", "pacote/pecas.py", True),
    ("import pacote, the __init__.py of the folder pacote", "import pacote\n", "pacote/__init__.py", True),
    ("import pacote.pecas, the __init__.py of the folder pacote (it runs too)", "import pacote.pecas\n",
     "pacote/__init__.py", True),
    ("from pacote import pecas, the __init__.py of the folder pacote", "from pacote import pecas\n",
     "pacote/__init__.py", True),
    ("from pacote.pecas import f, the __init__.py of the folder pacote (it runs too)", "from pacote.pecas import f\n",
     "pacote/__init__.py", True),
    ("import pacote.sub.pecas, the module in the folders pacote/sub", "import pacote.sub.pecas\n", "pacote/sub/pecas.py", True),
    ("from pacote import pecas as p, the module in the folder pacote", "from pacote import pecas as p\n",
     "pacote/pecas.py", True),
    ("an import that never runs, under `if False:` (where an import is written is not read)",
     "if False:\n    import pecas\n", "pecas.py", True),
    ("a delivered script with the name of a module of the skill that another script imports (taken for it)",
     "import inference\n", "inference.py", True),
    ("twin: the import only in a comment", "# import pecas\n", "pecas.py", False),
    ("twin: another module whose name starts the same", "import pecas2\n", "pecas.py", False),
    ("twin: the same name in another case", "import Pecas\n", "pecas.py", False),
    ("twin: a name called pecas imported from another module", "from outro import pecas\n", "pecas.py", False),
    ("twin: import pacote.pecas, the module beside the script and not in a folder pacote", "import pacote.pecas\n",
     "pecas.py", False),
    ("twin: import pacote.pecas, the module in a folder of another name", "import pacote.pecas\n", "outro/pecas.py", False),
    ("twin: import pacote alone, the module in the folder pacote (what __init__.py imports is its own line)",
     "import pacote\n", "pacote/pecas.py", False),
    ("twin: import pacote, an __init__.py in a folder of another name", "import pacote\n", "outro/__init__.py", False),
    ("twin: the folder's name in another case", "import Pacote.pecas\n", "pacote/pecas.py", False),
    ("twin: import pacote.sub.pecas, the module in the folder pacote and not in pacote/sub", "import pacote.sub.pecas\n",
     "pacote/pecas.py", False),
    ("twin: import outro.sub.pecas, the module in the folders pacote/sub", "import outro.sub.pecas\n",
     "pacote/sub/pecas.py", False),
    ("twin: import scipy.stats, a delivered stats.py", "import scipy.stats\n", "stats.py", False),
    ("twin: from scipy import stats, a delivered stats.py", "from scipy import stats\n", "stats.py", False),
    ("twin: from scipy.stats import norm, a delivered stats.py", "from scipy.stats import norm\n", "stats.py", False),
    ("twin: import statsmodels.api as sm, a delivered api.py", "import statsmodels.api as sm\n", "api.py", False),
    ("twin: importlib.import_module with the name in a string (not seen)",
     'import importlib\nm = importlib.import_module("pecas")\n', "pecas.py", False),
]


def _mod26(rel):
    q = _d26.joinpath(*rel.split("/"))
    q.parent.mkdir(parents=True, exist_ok=True)
    q.write_text("def f():\n    return 1\n", encoding="utf-8")
    return q


for _lab, _src, _where, _seen in _IMP:
    def _one(src=_src, where=_where, seen=_seen):
        r = _dc26(_w26(src + _TAIL), _mod26(where))
        return (r["scripts"][1]["imported_by"] == ([Path(r["scripts"][0]["script"]).name] if seen else [])
                and _codes26(r) == ([] if seen else ["no_run_manifest"]) and r["passed"] is seen,
                (r["scripts"][1]["imported_by"], _codes26(r)))
    check(f"v2.12.26 deliverable_check, manifest, the module of the call: {_lab} ({'seen' if _seen else 'not an import of it'})",
         *_r26(_one))


def _implimits26():
    main = _w26("import conferencia\n" + _TAIL, "principal.py")
    side = _w26("import numpy as np\nprint(np.mean([1.0, 2.0]))\n", "conferencia.py")
    a, b = _w26("import ciclo_b\nprint(1.5)\n", "ciclo_a.py"), _w26("import ciclo_a\nprint(2.5)\n", "ciclo_b.py")
    r, c = _dc26(main, side), _dc26(a, b)
    three = [_w26(f"import roda_{nxt}\nprint({k}.5)\n", f"roda_{me}.py") for k, (me, nxt) in enumerate(["ab", "bc", "ca"])]
    c3 = _dc26(*three)
    return (r["passed"] and r["scripts"][1]["imported_by"] == ["principal.py"] and r["scripts"][1]["run_manifest_calls"] == 0
            and c["passed"] and [x["imported_by"] for x in c["scripts"]] == [["ciclo_b.py"], ["ciclo_a.py"]]
            and [x["run_manifest_calls"] for x in c["scripts"]] == [0, 0]
            and _codes26(_dc26(a)) == ["no_run_manifest"]
            and c3["passed"] and [x["imported_by"] for x in c3["scripts"]] == [["roda_c.py"], ["roda_a.py"], ["roda_b.py"]],
            (r["scripts"], _codes26(r), c["scripts"], _codes26(c), c3["scripts"]))


check("v2.12.26 deliverable_check, manifest, stated in the docstring: a script that another one imports is taken for a "
     "module also when it prints numbers of its own, and scripts that import each other in a circle, of two or of "
     "three, pass with no call in any (one of them alone gets the finding)", *_r26(_implimits26))


def _samename26():
    a, b = _mod26("pasta_a/util.py"), _mod26("pasta_b/util.py")
    r, out = quiet(rp.deliverable_check, [a, b, _w26("from pasta_a import util\n" + _TAIL, "usa_util.py")])
    return (_codes26(r) == ["no_run_manifest"] and r["warnings"][0]["message"].startswith(
                f"no call to run_manifest was found in {b}, and no import of it")
            and [x["imported_by"] for x in r["scripts"]] == [["usa_util.py"], [], []]
            and f"  {a}: none of the listed paths; 0 call(s) to run_manifest; imported by usa_util.py, so not asked" in out
            and f"  {b}: none of the listed paths; 0 call(s) to run_manifest\n" in out
            and [x["script"] for x in r["scripts"]][:2] == [str(a), str(b)], (r["warnings"], out))


check("v2.12.26 deliverable_check: two scripts of one file name in two folders are named by the path as given, in the "
     "finding and on the printed lines (the one that another script imports by its folder is not asked; the other "
     "gets the finding)", *_r26(_samename26))


def _wrapper26():
    mod = _w26("import reporting\ndef fecha():\n    return reporting.run_manifest(simulated=True)\n", "comum.py")
    a = _w26("import comum\nx = 1\ncomum.fecha()\n", "estimar.py")
    b = _w26("from comum import fecha\ny = 2\nfecha()\n", "mc.py")
    r = _dc26(a, b, mod)
    return (_codes26(r) == ["no_run_manifest", "no_run_manifest"]
            and [x["run_manifest_calls"] for x in r["scripts"]] == [0, 0, 1]
            and r["scripts"][2]["imported_by"] == ["estimar.py", "mc.py"]
            and [w["message"].split(",")[0] for w in r["warnings"]] == ["no call to run_manifest was found in estimar.py",
                                                                        "no call to run_manifest was found in mc.py"]
            and _dc26(b, a, mod)["scripts"][2]["imported_by"] == ["mc.py", "estimar.py"],
            (r["scripts"], r["warnings"]))


check("v2.12.26 deliverable_check, manifest, stated in the docstring: a call made through a function of a module the "
     "script imports is not seen in the script (two scripts that end with the module's own function get the "
     "finding); the module's row names its two importers, in the order the scripts were given", *_r26(_wrapper26))


def _relimp26():
    main, mod = _w26("import pacote.pecas\n" + _TAIL), _mod26("pacote/pecas.py")
    here = _os.getcwd()
    try:                                       # the folder of a script named by a relative path is still read
        _os.chdir(mod.parent)
        r = _dc26(_os.path.join("..", main.name), "pecas.py")
        _os.chdir(_d26)
        r2 = _dc26(main.name, _os.path.join("pacote", "pecas.py"))
    finally:
        _os.chdir(here)
    return (r["passed"] and r["scripts"][1]["imported_by"] == [main.name] and r["scripts"][1]["script"] == "pecas.py"
            and r2["passed"] and r2["scripts"][1]["imported_by"] == [main.name],
            (r["scripts"], _codes26(r), r2["scripts"], _codes26(r2)))


check("v2.12.26 deliverable_check, manifest, the module of the call: with the scripts named by relative paths the "
     "folder of the module is the one it is in (import pacote.pecas, run from inside pacote and from above it); the "
     "path is returned as it was given", *_r26(_relimp26))

# ---- a script that does not compile; encodings
_PY = f"Python {sys.version_info[0]}.{sys.version_info[1]}"


def _broken26():
    bad = _w26("x = 1\ndef f(:\n    pass\n", "quebrado.py")
    nocall = _w26("x = 1\n", "semchamada.py")
    good = _w26(_TAIL, "bom.py")
    r1, r2, r3 = _dc26(bad), _dc26(nocall, bad), _dc26(good, bad)
    m = r1["warnings"][0]["message"]
    return (_codes26(r1) == ["script_not_parsed"] and r1["scripts"][0]["parsed"] is False
            and r1["scripts"][0]["run_manifest_calls"] is None and not r1["passed"]
            and m.startswith(f"quebrado.py does not compile under {_PY} (SyntaxError: ") and "line 2" in m
            and _codes26(r2) == ["script_not_parsed"] and _codes26(r3) == ["script_not_parsed"] and not r3["passed"],
            (r1["warnings"], _codes26(r2), _codes26(r3)))


check("v2.12.26 deliverable_check: a script that does not compile is 'script_not_parsed', with the Python version and the "
     "line; the manifest is then not looked for, with a script that lacks it or with one that has it", *_r26(_broken26))
check("v2.12.26 deliverable_check: a path is still found in a script that does not compile (the text is read either way)",
     *_r26(lambda: (_codes26(_dc26(_w26('D = "/home/claude/x"\ndef f(:\n'))) == ["forbidden_path", "script_not_parsed"])))


_FIXB26 = "save the script as UTF-8 without that byte, with no encoding declaration that says otherwise, and check it again"
_FIXC26 = "correct the script so that it compiles, run it, and check it again"


def _enc26():
    msg = lambda r: [w["message"] for w in r["warnings"] if w["code"] == "script_not_parsed"]      # noqa: E731
    act = lambda r: [w["action"] for w in r["warnings"] if w["code"] == "script_not_parsed"]       # noqa: E731
    bom = _dc26(_w26(None, raw=b"\xef\xbb\xbf" + ("# média\n" + _TAIL).encode("utf-8")))
    cookie = _dc26(_w26(None, raw=("# -*- coding: cp1252 -*-\n# média em /home/claude/x\n" + _TAIL).encode("cp1252")))
    cases = {  # a file that is not parsed: (its bytes, the words of the finding after the file name, the other codes, the action)
        "a cp1252 byte in a comment on line 3, no declaration":
            (("x = 1\ny = 2\n# média\n" + _TAIL).encode("cp1252"), "has a byte that is not valid utf-8 on line 3", [], _FIXB26),
        "the same byte on line 1, where the search for a declaration stops":
            (b"# m\xe9dia\nx = 1\n", "has a byte that is not valid utf-8 on line 1", [], _FIXB26),
        "a BOM and such a byte at the start of line 3 (the line is counted with the BOM)":
            (b"\xef\xbb\xbfx = 1\ny = 2\n\xe9 = 3\n", "has a byte that is not valid utf-8 on line 3", [], _FIXB26),
        "coding: utf-8 declared and such a byte in a comment on line 3":
            (b"# -*- coding: utf-8 -*-\nx = 1\n# m\xe9dia\n", "has a byte that is not valid utf-8 on line 3", [], _FIXB26),
        "UTF-8 declared under another spelling (utf8) and such a byte on line 3: the encoding is said as utf-8":
            (b"# coding: utf8\nx = 1\n# m\xe9dia\n", "has a byte that is not valid utf-8 on line 3", [], _FIXB26),
        "coding: ascii declared and a byte outside it on line 2":
            (b"# coding: ascii\nx = '\xc3\xa9'\n", "has a byte that is not valid ascii on line 2", [], _FIXB26),
        "a null byte on line 2": (b"x = 1\ny = 2\x00\n", "has a null byte on line 2", [], _FIXB26),
        "a null byte on line 1, where Python 3.14 stops reading the declaration":
            (b"x = 1\x00\ny = 2\n", "has a null byte on line 1", [], _FIXB26),
        "a null byte on line 2, after a comment": (b"# a\nx = 1\x00\n", "has a null byte on line 2", [], _FIXB26),
        "a null byte after a sandbox path (the path is still found)":
            (b"D = '/home/claude/x'\ny = 2\x00\n", "has a null byte on line 2", ["forbidden_path"], _FIXB26),
        "a file saved as UTF-16 with no BOM (every other byte is null)":
            ("x = 1\n".encode("utf-16-le"), "has a null byte on line 1", [], _FIXB26),
        "such a byte on line 2, after a line of code with a sandbox path (the path is still found)":
            (b"D = '/home/claude/x'\n# m\xe9dia\n", "has a byte that is not valid utf-8 on line 2", ["forbidden_path"], _FIXB26),
        "such a byte on line 2, after a comment with a sandbox path: the declaration is still looked for there (the path "
        "is still found)":
            (b"# em /home/claude/x\n# m\xe9dia\nx = 1\n", "has a byte that is not valid utf-8 on line 2",
             ["forbidden_path"], _FIXB26),
        "such a byte after a sandbox path, after the first two lines (the path is still found)":
            (b"D = '/home/claude/x'\ny = 2\n# m\xe9dia\n", "has a byte that is not valid utf-8 on line 3",
             ["forbidden_path"], _FIXB26),
        "an encoding Python does not know, after a sandbox path":
            (b"# -*- coding: nao-existe -*-\nD = '/home/claude/x'\n",
             f"does not compile under {_PY} (SyntaxError: unknown encoding: nao-existe)", ["forbidden_path"], _FIXC26),
        "an encoding Python does not know and a byte that is not UTF-8: the declaration is what is said":
            (b"# coding: nao-existe\n# m\xe9dia\nx = 1\n",
             f"does not compile under {_PY} (SyntaxError: unknown encoding: nao-existe)", [], _FIXC26),
        "a declared codec that is not a text encoding, before a sandbox path (the path is still found)":
            (b"# coding: rot13\nD = '/home/claude/x'\n",
             f"does not compile under {_PY} (it declares the encoding rot13, which is not a text encoding)",
             ["forbidden_path"], _FIXC26),
        "the same codec declared on line 2, after a first line of 600 characters":
            (b"#" + b"a" * 600 + b"\n# coding: rot13\nx = 1\n",
             f"does not compile under {_PY} (it declares the encoding rot13, which is not a text encoding)", [], _FIXC26),
        "the codec named undefined, which decodes nothing":
            (b"# coding: undefined\nx = 1\n",
             f"does not compile under {_PY} (it declares the encoding undefined, which could not decode it)", [], _FIXC26),
    }
    bad = []
    for what, (raw, words, others, action) in cases.items():
        q = _w26(None, raw=raw)
        r = _dc26(q)
        if not (msg(r) == [f"{q.name} {words}, so its calls were not read, and the call to run_manifest was asked of no script of this call"] and _codes26(r) == others + ["script_not_parsed"]
                and act(r) == [action] and r["scripts"][0]["parsed"] is False
                and r["scripts"][0]["run_manifest_calls"] is None and r["scripts"][0]["imported_by"] is None):
            bad.append((what, msg(r), _codes26(r), act(r)))
    # a declared encoding that decodes to a lone surrogate: the compiler's own error is a ValueError, and it is the finding
    sur = _dc26(_w26(None, raw=b"# coding: unicode_escape\nx = '\\ud800'\n"))
    ok_sur = (_codes26(sur) == ["script_not_parsed"] and act(sur) == [_FIXC26]
              and msg(sur)[0].split(" ", 1)[1].startswith(f"does not compile under {_PY} (UnicodeEncodeError: ")
              and msg(sur)[0].endswith("), so its calls were not read, and the call to run_manifest was asked of no script of this call"))
    return (bom["passed"] and _codes26(cookie) == ["forbidden_path"] and cookie["scripts"][0]["forbidden_paths"][0]["line"] == 2
            and cookie["scripts"][0]["run_manifest_calls"] == 1 and bad == [] and ok_sur,
            bad or (_codes26(bom), _codes26(cookie), sur["warnings"]))


check("v2.12.26 deliverable_check decodes the file strictly in its declared encoding: UTF-8 with a BOM and cp1252 with "
     "its declaration are read (a path on the second line is found); a byte outside the encoding or a null byte is "
     "said as that, with its line, in fourteen files, and the words do not say 'does not compile', which depends on "
     "the Python version; an unknown encoding (also next to such a byte), a codec that is not text and a text that "
     "decodes to a lone surrogate do not compile; each file gets the action of its kind, and a path is found either "
     "way", *_r26(_enc26))


def _runs26():
    """The same cp1252 file given to the interpreter: it refuses to run it (the reference for the check above)."""
    import subprocess
    q = _w26(None, raw=("x = 1\ny = 2\n# média\n").encode("cp1252"))
    pr = subprocess.run([sys.executable, str(q)], capture_output=True)
    r = _dc26(q, _good26)
    return (pr.returncode != 0 and b"Non-UTF-8 code" in pr.stderr and _codes26(r) == ["script_not_parsed"]
            and "has a byte that is not valid utf-8 on line 3" in r["warnings"][0]["message"],
            (pr.returncode, pr.stderr[-200:]))

# ---- what it accepts and refuses; keys; what show prints; it never runs the script
_good26 = _w26(_TAIL, "entrega.py")
check("v2.12.26 deliverable_check: the interpreter itself refuses to run the cp1252 file with no declaration that the "
     "function calls 'script_not_parsed' (another route: the file is run by the Python of this test)", *_r26(_runs26))


def _bomruns26():
    """A file with a BOM and a byte that is not UTF-8 in a comment: Python 3.10 to 3.13 run it and Python 3.14 does
    not (measured on 3.10.20, 3.11.18, 3.12.3, 3.13.18 and 3.14.6). The function says the byte and its line under
    every version and makes no statement about compiling, so its words are true whichever the interpreter does."""
    import subprocess
    out = []
    for raw in (b"\xef\xbb\xbfx = 1\ny = 2\n# m\xe9dia\n", b"# -*- coding: utf-8 -*-\nx = 1\n# m\xe9dia\n"):
        q = _w26(None, raw=raw)
        pr = subprocess.run([sys.executable, str(q)], capture_output=True)
        m = _dc26(q)["warnings"][0]["message"]
        out.append((m == f"{q.name} has a byte that is not valid utf-8 on line 3, so its calls were not read, and the call to run_manifest was asked of no script of this call",
                    "compile" not in m, pr.returncode in (0, 1), pr.returncode))
    return all(a and b and c for a, b, c, _ in out), out


check("v2.12.26 deliverable_check: for a file with a BOM, or with coding: utf-8 declared, and a byte that is not UTF-8 "
     "in a comment, the finding says the byte and the line and nothing about compiling (the interpreter of this "
     "test is asked to run both files: whether it does depends on its version, and either answer leaves the words "
     "true)", *_r26(_bomruns26))
# ---- the errors the parser leaves to the compiler, code nested too deep, line ends, warnings of the script
_COMPILE26 = [  # (what, a script the interpreter refuses, the line of its error, its twin that compiles)
    ("'return' outside a function", "x = 1\nreturn x\n", 2, "def f(x):\n    return x\n"),
    ("'break' outside a loop", "break\n", 1, "for i in range(2):\n    break\n"),
    ("the same argument twice", "def f(a, a):\n    pass\n", 1, "def f(a, b):\n    pass\n"),
    ("'nonlocal' at module level", "y = 1\n\nnonlocal x\n", 3,
     "def f():\n    x = 1\n    def g():\n        nonlocal x\n    return g\n"),
    ("a __future__ import after a statement", "x = 1\nfrom __future__ import annotations\n", 2,
     "from __future__ import annotations\nx = 1\n"),
    ("an unexpected indent (an IndentationError)", "x = 1\n  y = 2\n", 2, "x = 1\ny = 2\n"),
    ("tabs and spaces mixed (a TabError)", "if True:\n\tx = 1\n        y = 2\n", 3, "if True:\n    x = 1\n    y = 2\n"),
]


def _compiles26(q, words=False):
    """The interpreter's own answer, by another route: `compile` of the file's bytes in a new process (nothing runs).
    With words=True: (it compiles, the last line of what the process wrote to stderr)."""
    import subprocess
    pr = subprocess.run([sys.executable, "-W", "ignore", "-c",
                         "import sys; compile(open(sys.argv[1], 'rb').read(), sys.argv[1], 'exec')", str(q)],
                        capture_output=True)
    last = (pr.stderr.decode("utf-8", "replace").strip().splitlines() or [""])[-1]
    return (pr.returncode == 0, last) if words else pr.returncode == 0


def _compiler26():
    bad = []
    for what, src, line, twin in _COMPILE26:
        q, q2 = _w26(src + _TAIL), _w26(twin + _TAIL)
        r, r2 = _dc26(q), _dc26(q2)
        m = r["warnings"][0]["message"] if r["warnings"] else ""
        runs, said = _compiles26(q, words=True)          # "SyntaxError: <the compiler's words>"
        if not (_codes26(r) == ["script_not_parsed"] and r["scripts"][0]["run_manifest_calls"] is None
                and runs is False and said.split(": ")[0] in ("SyntaxError", "IndentationError", "TabError") and len(said) > 20
                and m == f"{q.name} does not compile under {_PY} ({said}, line {line}), so its calls were not read, and the call to run_manifest was asked of no script of this call"
                and r2["passed"] and r2["scripts"][0]["run_manifest_calls"] == 1 and _compiles26(q2) is True):
            bad.append((what, m, said, _codes26(r2)))
    return bad == [] and len(_COMPILE26) == 7, bad


check("v2.12.26 deliverable_check: a script the interpreter does not compile is 'script_not_parsed', in seven scripts "
     "(five with an error the parser accepts and the compiler refuses, an IndentationError and a TabError), with "
     "the class and the words the interpreter of this test gives for the same file (another route: compile of the "
     "bytes in a new process) and the line written here; the twin of each compiles and passes", *_r26(_compiler26))


def _verdict26():
    """Scripts whose answer depends on the Python version: the function must give the interpreter's, whichever it is."""
    cases = {"a sum of 200,000 terms (deeper than the compiler goes)": "x = " + "+".join(["1"] * 200000) + "\n",
             "a sum of 1,500 terms (Python 3.10 and 3.11 compile the text and not the tree built from it)":
                 "x = " + "+".join(["1"] * 1500) + "\n",
             "an attribute chain of 100,000 names": "x = a" + ".b" * 100000 + "\n",
             "an assignment expression in an annotation": "x: (y := 1) = 2\n",
             "150 nested lists": "x = " + "[" * 150 + "]" * 150 + "\n",
             "500 nested parentheses": "x = " + "(" * 500 + "1" + ")" * 500 + "\n"}
    out = {}
    for what, src in cases.items():
        q = _w26(src + _TAIL)
        r = _dc26(q)                                    # an exception here is a FAIL line (_r26)
        out[what] = (_compiles26(q), r["scripts"][0]["parsed"], _codes26(r))
    return (all(c == p and codes == ([] if c else ["script_not_parsed"]) for c, p, codes in out.values())
            and len({c for c, _, _ in out.values()}) == 2, out)


check("v2.12.26 deliverable_check: code nested deeper than the compiler goes is 'script_not_parsed' and not an "
     "exception of the function; in six scripts whose answer may change with the Python version the function "
     "gives the interpreter's answer, and both answers occur", *_r26(_verdict26))


def _lineends26():
    tail = _TAIL.encode("utf-8")
    cr = _w26(None, raw=b"a = 1\rD = '/home/claude/x.csv'\r" + tail.replace(b"\n", b"\r"))
    crlf = _w26(None, raw=b"a = 1\r\nD = '/home/claude/x.csv'\r\n" + tail.replace(b"\n", b"\r\n"))
    mixed = _w26(None, raw=b"a = 1\r\nb = 2\rc = 3\nD = '/home/claude/x.csv'\n" + tail)
    lf = _w26(None, raw=b"a = 1\nD = '/home/claude/x.csv'\n" + tail)
    ff = _w26(None, raw=b"a = 1\n\x0cD = '/home/claude/x.csv'\n" + tail)             # a form feed is not a line end
    byte = _w26(None, raw=b"a = 1\rb = 2\r# m\xe9dia\r" + tail.replace(b"\n", b"\r"))
    r = [_dc26(q) for q in (cr, crlf, mixed, lf, ff)]
    rb = _dc26(byte)
    return ([x["scripts"][0]["forbidden_paths"][0]["line"] for x in r] == [2, 2, 4, 2, 2]
            and [x["scripts"][0]["run_manifest_calls"] for x in r] == [1, 1, 1, 1, 1]
            and [_codes26(x) for x in r] == [["forbidden_path"]] * 5 and all(_compiles26(q) for q in (cr, crlf, mixed, lf, ff))
            and _codes26(rb) == ["script_not_parsed"]
            and rb["warnings"][0]["message"] == f"{byte.name} has a byte that is not valid utf-8 on line 3, so its calls were not read, and the call to run_manifest was asked of no script of this call",
            ([x["scripts"][0]["forbidden_paths"] for x in r], rb["warnings"]))


check("v2.12.26 deliverable_check counts lines as Python does: a path on the second line is on line 2 with line ends "
     "CR alone, CRLF and LF, and after a form feed, which is not a line end; on line 4 after one of each (the "
     "interpreter compiles the five files); a cp1252 byte on the third line of a file with CR alone is on line 3",
     *_r26(_lineends26))


def _crdecl26():
    """Where an encoding declaration counts in a file whose lines end with CR alone: on the first two lines, counted
    with CR, as the interpreter does when it runs the file (tried on 3.10.20, 3.11.18, 3.12.3, 3.13.18 and 3.14.6;
    compile() of the bytes reads such a file as one line and differs)."""
    import subprocess
    run = lambda q: subprocess.run([sys.executable, str(q)], capture_output=True)                 # noqa: E731
    second = _w26(None, raw=b"\r# coding: cp1252\rD = '/home/claude/m\xe9dia.csv'\rx = 1\r")      # blank line, then declared
    third = _w26(None, raw=b"# a\r# b\r# coding: cp1252\r# m\xe9dia\rx = 1\r")                    # declared too late
    r2, r3, p2, p3 = _dc26(second), _dc26(third), run(second), run(third)
    return (r2["scripts"][0]["parsed"] is True and [h["line"] for h in r2["scripts"][0]["forbidden_paths"]] == [3]
            and p2.returncode == 0
            and r3["warnings"][0]["message"] == f"{third.name} has a byte that is not valid utf-8 on line 4, so its calls were not read, and the call to run_manifest was asked of no script of this call"
            and p3.returncode != 0 and b"Non-UTF-8 code" in p3.stderr,
            (_codes26(r2), r2["scripts"][0]["forbidden_paths"], p2.returncode, r3["warnings"], p3.returncode, p3.stderr[-120:]))


check("v2.12.26 deliverable_check reads an encoding declaration where the interpreter does when it runs the file, also "
     "with line ends CR alone: on the second line after a blank one it is used (the file is parsed, a path on the "
     "third line is found, and the interpreter of this test runs the file); on the third line it is too late (the "
     "byte is said, on line 4, and the interpreter refuses to run the file)", *_r26(_crdecl26))


def _quiet26():
    import warnings
    q = _w26('import re\nP = re.compile("\\d+")\n' + _TAIL)                 # "\d" in a plain string: a SyntaxWarning
    twin = _w26('import re\nP = re.compile(r"\\d+")\n' + _TAIL)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        r1, r2 = _dc26(q), _dc26(twin)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                          # as under python -W error
        r3 = _dc26(q)
    with warnings.catch_warnings(record=True) as own:
        warnings.simplefilter("always")
        compile(q.read_text(encoding="utf-8"), str(q), "exec")                  # the reference: the script does warn
    return (r1["passed"] and r2["passed"] and r3["passed"] and len(seen) == 0
            and [w.category.__name__ for w in own] in (["SyntaxWarning"], ["DeprecationWarning"]),
            (_codes26(r1), _codes26(r3), [str(w.message) for w in seen], [w.category.__name__ for w in own]))


check("v2.12.26 deliverable_check: a warning of the script is not a finding and is not let out: a script with an "
     "invalid escape passes, with no warning raised, also with warnings turned into errors (compiling it here does "
     "give one warning, the reference: a SyntaxWarning from Python 3.12 on, a DeprecationWarning before)", *_r26(_quiet26))
for _lab, _arg in (("a folder", _d26), ("a notebook", _d26 / "a.ipynb"), ("a text file", _d26 / "a.txt"),
                   ("a script that does not exist", _d26 / "nao_existe.py"), ("an empty list", []), ("a number", 3),
                   ("a list with a folder in it", [_good26, _d26])):
    check(f"v2.12.26 deliverable_check refuses {_lab} with a ValueError of the function",
         *_r26(lambda a=_arg: bool(raises(rp.deliverable_check, a, show=False))))
check("v2.12.26 deliverable_check: the refusal of a folder says why (it does not guess which files are delivered), "
     "the one of a notebook says what it reads, and the one of a script that does not exist says it was not found",
     *_r26(lambda: ("does not guess which ones are delivered" in raises(rp.deliverable_check, _d26)
              and "reads .py scripts only" in raises(rp.deliverable_check, _d26 / "a.ipynb")
              and raises(rp.deliverable_check, _d26 / "nao_existe.py").endswith("nao_existe.py not found"))))
def _oserror26():
    """A file the system does not let the function read: the refusal is the function's own ValueError. The first case
    is a name of 5,000 characters; the second is a script whose read is made to fail here (Path.read_bytes replaced
    for the call), because a file without read permission cannot be made in the same way on every system."""
    long = raises(rp.deliverable_check, "a" * 5000 + ".py", show=False)
    q = _w26(_TAIL, "semleitura.py")
    old = Path.read_bytes

    def denied(self):
        raise PermissionError(13, "Permission denied")
    try:
        Path.read_bytes = denied
        msg = raises(rp.deliverable_check, q, show=False)
    finally:
        Path.read_bytes = old
    other = raises(rp.deliverable_check, "b" * 5000 + ".txt", show=False)
    return (long.startswith("a" * 40) and len(long) < 300 and (" could not be read (" in long or long.endswith(" not found"))
            and other.startswith("b" * 40) and len(other) < 300
            and (" could not be read (" in other or other.endswith(": deliverable_check reads .py scripts only"))
            and msg == "semleitura.py could not be read (PermissionError: Permission denied)"
            and _dc26(q)["passed"], (long[:60], len(long), other[-60:], len(other), msg))


check("v2.12.26 deliverable_check: a file the system does not let it read is refused with the function's ValueError, "
     "which names the file and the system's error (a script whose read fails with PermissionError); a name of "
     "5,000 characters is refused in fewer than 300, as not read or as not found (which of the two depends on the "
     "Python version and on the system), and so is such a name that does not end in .py", *_r26(_oserror26))
check("v2.12.26 deliverable_check accepts a script whose extension is written .PY",
     *_r26(lambda: rp.deliverable_check(_w26(_TAIL, "MAIUSC.PY"), show=False)["passed"] is True))
check("v2.12.26 deliverable_check accepts a text path, a Path, a list and a tuple, and gives the same result",
     *_r26(lambda: (rp.deliverable_check(str(_good26), show=False)["scripts"]
              == rp.deliverable_check(_good26, show=False)["scripts"]
              == rp.deliverable_check([_good26], show=False)["scripts"]
              == rp.deliverable_check((_good26,), show=False)["scripts"]
              and rp.deliverable_check(str(_good26), show=False)["passed"] is True)))


def _keys26():
    q = _w26('D = "/home/claude/x"\n', "relativo.py")
    r = _dc26(q)
    here = _os.getcwd()
    try:                                       # the same script named by a relative path: kept as it was given
        _os.chdir(_d26)
        rel = rp.deliverable_check("relativo.py", show=False)
    finally:
        _os.chdir(here)
    return (list(r) == ["passed", "scripts", "used", "warnings"]
            and list(r["scripts"][0]) == ["script", "parsed", "forbidden_paths", "run_manifest_calls", "imported_by"]
            and list(r["scripts"][0]["forbidden_paths"][0]) == ["line", "kind", "text"]
            and list(r["used"]) == ["scripts", "python", "skill_version"]
            and r["used"]["skill_version"] == rp.SKILL_VERSION and r["used"]["python"] == sys.version.split()[0]
            and r["used"]["scripts"] == [r["scripts"][0]["script"]] == [str(q)] and Path(r["used"]["scripts"][0]).parent == _d26
            and rel["scripts"][0]["script"] == "relativo.py" and rel["used"]["scripts"] == ["relativo.py"]
            and rel["warnings"] == r["warnings"]
            and all(list(w) == ["level", "message", "action", "code"] and w["level"] == "warning" for w in r["warnings"])
            and _codes26(r) == ["forbidden_path", "no_run_manifest"] and r["passed"] is False, (r, rel["scripts"]))


check("v2.12.26 deliverable_check: the keys of the result, of each script's row, of a path and of `used` are the "
     "documented ones, in order; every finding is a warning with a code; the path is kept as given, absolute with a "
     "space in it or relative", *_r26(_keys26))


_LISTED26 = ("/mnt/user-data, /mnt/skills, /mnt/project, /mnt/attach, /home/claude, /root/.claude, /tmp/claude[-N], "
             "AppData\\Local\\Temp\\claude\\, plugins/cache/<marketplace>/econometrics/<version>")
_READ26 = (" on the two items read (the listed paths; a call to run_manifest in each script that no other imports). "
           "Not read: the study card, the numbers, the answer\n")
_NOTASKED26 = (" on the listed paths; the call to run_manifest was asked of no script, because one was not parsed. "
               "Not read: the study card, the numbers, the answer\n")


def _show26():
    r, out = quiet(rp.deliverable_check, _good26)
    bad = _w26('x = 1\n# em /home/claude/x\n', "ruim.py")
    _, out2 = quiet(rp.deliverable_check, [bad, _w26("def f(:\n# /tmp/claude-0/x\n", "naocompila.py")])
    _, out3 = quiet(rp.deliverable_check, _good26, show=False)
    _, out4 = quiet(rp.deliverable_check, [_w26("import pecas\n" + _TAIL, "chama.py"), _mod26("pecas.py")])
    _, out5 = quiet(rp.deliverable_check, [_w26('A = "/home/claude/a"\nB = "/home/claude/b"\n# /home/claude\n' + _TAIL, "tres.py"),
                                           _w26("import entrega\nx = 1\n", "usa.py")])
    head = f"\nDeliverable check (skill {rp.SKILL_VERSION}): "
    want = (head + "1 script(s) read, none run\n" + f"  paths looked for: {_LISTED26}\n"
            "  entrega.py: none of the listed paths; 1 call(s) to run_manifest\n" + "  PASSED" + _READ26)
    want4 = (head + "2 script(s) read, none run\n" + f"  paths looked for: {_LISTED26}\n"
             "  chama.py: none of the listed paths; 1 call(s) to run_manifest\n"
             "  pecas.py: none of the listed paths; 0 call(s) to run_manifest; imported by chama.py, so not asked for "
             "the call\n" + "  PASSED" + _READ26)
    return (out == want and out3 == "" and out4 == want4
            and out2.startswith(head + "2 script(s) read, none run\n" + f"  paths looked for: {_LISTED26}\n"
                                "  ruim.py: a listed path in 1 place(s); 0 call(s) to run_manifest\n"
                                "  naocompila.py: a listed path in 1 place(s); not parsed\n"
                                "  FAILED: 3 finding(s)" + _NOTASKED26)
            and "two items read" not in out2
            and "  tres.py: a listed path in 3 place(s); 1 call(s) to run_manifest\n" in out5
            and "  FAILED: 2 finding(s)" + _READ26 in out5
            and out2.count("  WARNING: ") == 3 and out2.count("    action: ") == 3 and out2.count("    code: ") == 3
            and out2.count("    code: forbidden_path\n") == 2 and out2.count("    code: script_not_parsed\n") == 1
            and "PASSED" not in out2, (out, out2, out3, out4))


check("v2.12.26 deliverable_check show: the exact lines of a delivery that passes, with the list of the paths looked "
     "for and what was not read, and of a script with the module it imports (its line says it was not asked for the "
     "call); with findings, the exact lines up to FAILED with the count (3 in 2 scripts), where one script was not "
     "parsed and the last line says the call was asked of no script; each finding with WARNING, action and code; a "
     "path on three lines is counted as three places; nothing with show=False when there is no finding", *_r26(_show26))


def _notasked26():
    main, mod = _w26("import pecas\n" + _TAIL, "chama.py"), _mod26("pecas.py")
    side, bad = _w26("print(1.5)\n", "semchamada.py"), _w26("def f(:\n", "quebrado2.py")
    r, out = quiet(rp.deliverable_check, [main, mod, side, bad])
    ok = _dc26(main, mod, side)
    own, out2 = quiet(rp.deliverable_check, [_w26("import entrega\nx = 1\n" + _TAIL, "usa2.py"), _good26])
    return (_codes26(r) == ["script_not_parsed"] and [x["imported_by"] for x in r["scripts"]] == [None] * 4
            and [x["run_manifest_calls"] for x in r["scripts"]] == [1, 0, 0, None]
            and "  pecas.py: none of the listed paths; 0 call(s) to run_manifest\n" in out
            and "  FAILED: 1 finding(s)" + _NOTASKED26 in out and "imported by" not in out
            and [x["imported_by"] for x in ok["scripts"]] == [[], ["chama.py"], []] and _codes26(ok) == ["no_run_manifest"]
            and own["passed"] and "  entrega.py: none of the listed paths; 1 call(s) to run_manifest; imported by usa2.py\n" in out2,
            (r["scripts"], out, ok["scripts"], out2))


check("v2.12.26 deliverable_check: with a script that was not parsed the call is asked of no script, 'imported_by' is "
     "None in every row (it was not computed) and the last line says so; with the same scripts and without that "
     "one, the module is the one imported and the script nobody imports gets the finding; an imported script that "
     "has the call of its own is not said to be 'not asked'", *_r26(_notasked26))
check("v2.12.26 deliverable_check: every path of the list it prints is found when written in a script (the tail [-N] "
     "as -0, the two placeholders as a marketplace and a version)",
     *_r26(lambda: (lambda bad: (bad == [] and _LISTED26.count(", ") == 8, bad))(
         [p for p in _LISTED26.replace("[-N]", "-0").replace("<marketplace>", "mk").replace("<version>", "2.1").split(", ")
          if _codes26(_dc26(_w26((f"D = r'{p}x/y'\n" if p.endswith("\\") else f"D = r'{p}/y'\n") + _TAIL))) != ["forbidden_path"]])))


def _notrun26():
    marker = _d26 / "rodou.txt"                # named in the script by a relative path: the temporary folder may itself
    q = _w26("open('rodou.txt', 'w').write('x')\nimport sys\nsys.exit(3)\n" + _TAIL)      # be under a listed path
    here = _os.getcwd()
    try:
        _os.chdir(_d26)
        r = _dc26(q)
    finally:
        _os.chdir(here)
    return (r["passed"] and not marker.exists(), (marker.exists(), _codes26(r)))


check("v2.12.26 deliverable_check reads the script and does not run it (a script that would write a file and exit)",
     *_r26(_notrun26))


_ACT26 = {
    "forbidden_path": (
        "take it out of the script, comments included (SKILL.md, section 4, \"Deliver code\"): a data or output file "
        "is named by a path that exists where the user runs the script, and the skill is found by the locator block "
        "of references/interpretation-rules.md (\"Script skeleton\"); in your own environment ECONOMETRICS_SKILL_DIR "
        "names the skill folder. Then check the script again"),
    "no_run_manifest": (
        "if the script produces numbers for a report, end it with reporting.run_manifest, with the data file in "
        "files= (or simulated=True) and the study card in study_card= (SKILL.md, section 4); a module that only "
        "holds functions needs none when the script that imports it is in the same call"),
    "not compiled": "correct the script so that it compiles, run it, and check it again",
    "bytes": "save the script as UTF-8 without that byte, with no encoding declaration that says otherwise, and check it again",
}


def _locator26():
    rules = (ROOT / "econometrics" / "references" / "interpretation-rules.md").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    return rules.split("Script skeleton for every deliverable", 1)[1].split("```python\n", 1)[1].split("```", 1)[0]


def _actions26():
    # forbidden_path: a skill folder, a data file, an output file and a comment, each with a sandbox path
    q = _w26('import sys\nsys.path.insert(0, "/mnt/skills/user/econometrics/scripts")\nimport reporting\n'
             'DATA = "/mnt/user-data/uploads/vendas.csv"\nOUT = "/mnt/user-data/outputs/saida.csv"\n# saved in /home/claude\n'
             "reporting.run_manifest(files=[DATA])\n", "segue.py")
    r0 = _dc26(q)
    q.write_text(_locator26() + 'DATA = Path(__file__).resolve().parent / "vendas.csv"\n'      # the action, to the letter:
                 'OUT = Path(__file__).resolve().parent / "saida.csv"\n'                        # paths that exist where the
                 "reporting.run_manifest(files=[DATA])\n", encoding="utf-8")                    # user runs it; the locator
    r1 = _dc26(q)
    # no_run_manifest: the script is ended with the call the action names; the module goes with the script that imports it
    s = _w26("import pecas\nimport reporting\nx = pecas.f()\nprint(x)\n", "numeros.py")
    r2 = _dc26(s)
    s.write_text("import pecas\nimport reporting\nx = pecas.f()\nprint(x)\n"
                 'reporting.run_manifest(simulated=True, study_card="study_card.json")\n', encoding="utf-8")
    r3, r4, r5 = _dc26(s), _dc26(_mod26("pecas.py")), _dc26(s, _mod26("pecas.py"))
    # script_not_parsed: the two actions
    b = _w26("def f(:\n", "conserta.py")
    r6 = _dc26(b)
    b.write_text("def f():\n    pass\n" + _TAIL, encoding="utf-8")
    r7 = _dc26(b)
    c = _w26(None, "bytes.py", raw=("# média\n" + _TAIL).encode("cp1252"))
    r8 = _dc26(c)
    c.write_bytes(("# média\n" + _TAIL).encode("utf-8"))                             # saved as UTF-8, no declaration
    r9 = _dc26(c)
    act = lambda r: [w["action"] for w in r["warnings"]]                              # noqa: E731
    return (_codes26(r0) == ["forbidden_path"] and len(r0["scripts"][0]["forbidden_paths"]) == 4
            and act(r0) == [_ACT26["forbidden_path"]] and r1["passed"]
            and _codes26(r2) == ["no_run_manifest"] and act(r2) == [_ACT26["no_run_manifest"]] and r3["passed"]
            and _codes26(r4) == ["no_run_manifest"] and r5["passed"]
            and _codes26(r6) == ["script_not_parsed"] and act(r6) == [_ACT26["not compiled"]] and r7["passed"]
            and _codes26(r8) == ["script_not_parsed"] and act(r8) == [_ACT26["bytes"]] and r9["passed"],
            ([_codes26(x) for x in (r0, r1, r2, r3, r4, r5, r6, r7, r8, r9)], act(r0), act(r2), act(r6), act(r8)))


check("v2.12.26 deliverable_check: each action is the text written here, whole, and followed to the letter it removes "
     "its finding: four sandbox paths (the skill folder, a data file, an output file, a comment) replaced by the "
     "locator block of the reference and by paths next to the script; the script ended with run_manifest, and the "
     "module passed with the script that imports it; the syntax corrected; the file saved as UTF-8",
     *_r26(_actions26))


def _skeleton26():
    rules = (ROOT / "econometrics" / "references" / "interpretation-rules.md").read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    blk = rules.split("Script skeleton for every deliverable", 1)[1].split("```python\n", 1)[1].split("```", 1)[0]
    alone = _dc26(_w26(blk, "esqueleto.py"))
    ended = _dc26(_w26(blk + "reporting.run_manifest(simulated=True)\n", "esqueleto_fim.py"))
    return ("def _skill_dir():" in blk and "plugins/marketplaces/econometric-skills/econometrics" in blk
            and alone["scripts"][0]["forbidden_paths"] == [] and _codes26(alone) == ["no_run_manifest"]
            and ended["passed"], (_codes26(alone), _codes26(ended)))


check("v2.12.26 deliverable_check agrees with the script skeleton of interpretation-rules.md: the locator block has no "
     "path it refuses, and with run_manifest at the end it passes (alone it lacks only the manifest)", *_r26(_skeleton26))


def _examples26():
    ex = sorted((ROOT / "examples").glob("*.py"))
    rows = [rp.deliverable_check(q, show=False)["scripts"][0] for q in ex]
    return (len(ex) >= 7 and all(r["parsed"] and r["forbidden_paths"] == [] for r in rows),
            [(Path(r["script"]).name, r["forbidden_paths"]) for r in rows if r["forbidden_paths"] or not r["parsed"]])


check("v2.12.26 deliverable_check on the repository's own examples: each compiles and none names a sandbox or "
     "versioned-cache path", *_r26(_examples26))
check("v2.12.26: deliverable_check is listed in the module's docstring (until v2.12.26 this check also fixed that "
     "cross_check's findings had three keys; they have a code since v2.12.27, checked below)",
     *_r26(lambda: "deliverable_check(scripts)" in rp.__doc__))

# ---------------------------------------------------------------------------------------------------------------
# v2.12.27: a finding is not silent with show=False (ENT-13), a line the output cannot encode does not stop the
# function (ENT-06), and the findings of cross_check have a code (PRA-09). Until v2.12.26 study_card, run_manifest,
# deliverable_check and cross_check printed nothing with show=False. The expected lines are written here from the
# returned finding (level, message, action, code), in the three-line form the v2.12.26 block above fixes literally;
# what saved sessions do with show=False is in claude/medicoes-v2.12.27.md of the development repository.
# ---------------------------------------------------------------------------------------------------------------
import subprocess as _sp27  # noqa: E402
import warnings as _warnings27  # noqa: E402

_t27 = Path(tempfile.mkdtemp())
_n27 = [0]


def _p27(ext=".json"):
    _n27[0] += 1
    return _t27 / f"f{_n27[0]:03d}{ext}"


def _both27(f, *a, **k):
    """(result, what was printed, how many Python warnings were emitted) of one call."""
    buf = io.StringIO()
    with _warnings27.catch_warnings(record=True) as w, contextlib.redirect_stdout(buf):
        _warnings27.simplefilter("always")
        out = f(*a, **k)
    return out, buf.getvalue(), len(w)


def _full27(ws):
    return "".join(f"  {w['level'].upper()}: {w['message']}\n    action: {w['action']}\n"
                   + (f"    code: {w['code']}\n" if w.get("code") else "") for w in ws)


_CASES27 = {   # function: (a call with one finding, the code of that finding, a call with none)
    "study_card": (lambda show: rp.study_card(_p27(), show=show, contorls=1, **_k26), "card_nonstandard_fields",
                   lambda show: rp.study_card(_p27(), show=show, **_k26)),
    "run_manifest": (lambda show: rp.run_manifest(files=[_t27 / "nope.csv"], show=show), "file_missing",
                     lambda show: rp.run_manifest(simulated=True, show=show)),
    "deliverable_check": (lambda show: rp.deliverable_check(_w26("print(1.5)\n", "fixo27.py"), show=show), "no_run_manifest",
                          lambda show: rp.deliverable_check(_w26(_TAIL), show=show)),
    "cross_check": (lambda show: rp.cross_check({"a": 1.0, "b": 3.0}, se=0.2, show=show), "routes_disagree",
                    lambda show: rp.cross_check({"a": 1.0, "b": 1.03}, se=0.1, show=show)),
}


# The two marks of the line and the two ends of a line with a mark, written here once (corrections of the second review:
# the level is in the mark, "same text" is what the first mark claims, and the end says what holds in every case).
_EARLIER27 = " (WARNING, same text in full earlier in this process)"
_EARLIER_N27 = " (NOTICE, same text in full earlier in this process)"
_NOTFULL27 = " (WARNING, not in full)"
_PAST27 = "; not in full: past the 5 texts of one code that a function prints in full in a process"
_TAIL27 = "; a finding not in full here is in the returned warnings, and a call with show=True prints it"
_NOTICES27 = ("card_nonstandard_fields", "card_amend_without_change", "card_amended", "no_source_file")   # the rest: warning


def _earlier27(code):
    """The code with the mark of a finding whose text was already printed, the level written here for each code."""
    return code + (_EARLIER_N27 if code in _NOTICES27 else _EARLIER27)


def _line27(fn, parts, end=""):
    return f"  {fn} (show=False): {len(parts)} finding(s): " + ", ".join(parts) + end + "\n"


def _hand27(p):
    card = json.loads(p.read_text(encoding="utf-8"))
    card["fields"]["design"] = "changed by hand"
    p.write_text(json.dumps(card), encoding="utf-8")


def _rows27():
    """One call for each (function, code) of the module, with a message that is the same every time it is made."""
    k3 = dict(question="q", estimand="e", design="d3")
    same, by_hand_sc = _p27(), _p27()
    rp.study_card(same, show=False, **_k26)

    def sc_by_hand(show):                       # the call amends the card, so the card changed by hand is made again
        if by_hand_sc.exists():
            by_hand_sc.unlink()
        rp.study_card(by_hand_sc, show=False, **_k26)
        _hand27(by_hand_sc)
        return rp.study_card(by_hand_sc, show=show, amend=True, reason="r", **k3)

    bad, hand, amended, both = _p27(), _p27(), _p27(), _p27()
    bad.write_text("{not json", encoding="utf-8")
    rp.study_card(hand, show=False, **_k26)
    _hand27(hand)
    rp.study_card(amended, show=False, **_k26)
    rp.study_card(amended, show=False, amend=True, reason="r1", **k3)
    rp.study_card(both, show=False, **_k26)
    _hand27(both)
    rp.study_card(both, show=False, amend=True, reason="r2", **k3)
    path = _w26("open('/mnt/user-data/a.csv')\n" + _TAIL, "caminho27.py")
    bare, broken = _w26("print(1.5)\n", "sem27.py"), _w26("def f(:\n", "ruim27.py")
    df = pd.DataFrame({"a": [1.0, 2.0]})
    return [
        ("study_card", "card_nonstandard_fields", lambda show: rp.study_card(_p27(), show=show, contorls=1, **_k26)),
        ("study_card", "card_amend_without_change", lambda show: rp.study_card(same, show=show, amend=True, reason="r", **_k26)),
        ("study_card", "card_changed_by_hand", sc_by_hand),
        ("run_manifest", "card_missing", lambda show: rp.run_manifest(simulated=True, study_card=_t27 / "nao27.json", show=show)),
        ("run_manifest", "card_unreadable", lambda show: rp.run_manifest(simulated=True, study_card=bad, show=show)),
        ("run_manifest", "card_changed_by_hand", lambda show: rp.run_manifest(simulated=True, study_card=hand, show=show)),
        ("run_manifest", "card_amended", lambda show: rp.run_manifest(simulated=True, study_card=amended, show=show)),
        ("run_manifest", "card_hand_edit_before_amendment", lambda show: rp.run_manifest(simulated=True, study_card=both, show=show)),
        ("run_manifest", "file_missing", lambda show: rp.run_manifest(files=[_t27 / "nope.csv"], show=show)),
        ("run_manifest", "no_source_file", lambda show: rp.run_manifest(data=df, seed=1, show=show)),
        ("deliverable_check", "forbidden_path", lambda show: rp.deliverable_check(path, show=show)),
        ("deliverable_check", "no_run_manifest", lambda show: rp.deliverable_check(bare, show=show)),
        ("deliverable_check", "script_not_parsed", lambda show: rp.deliverable_check([broken, bare], show=show)),
        ("cross_check", "routes_not_checked", lambda show: rp.cross_check({"a": 1.0}, se=0.2, show=show)),
        ("cross_check", "routes_disagree", lambda show: rp.cross_check({"a": 1.0, "b": 3.0}, se=0.2, show=show)),
        ("cross_check", "agreement_uninformative", lambda show: rp.cross_check({"a": 0.10, "b": 0.12}, se=0.2, show=show)),
        ("cross_check", "check_weak", lambda show: rp.cross_check({"a": 1.0, "b": 1.3}, se=0.5, show=show)),
        ("cross_check", "routes_disagree", lambda show: rp.cross_check({"a": 1.0, "b": 1.1}, show=show)),     # without se
    ]


def _row27(fn, code, call):
    rp._QUIET_SHOWN.clear()
    r1, out1, nw1 = _both27(call, False)
    r2, out2, nw2 = _both27(call, False)
    r3, out3, _ = _both27(call, True)
    codes = _codes26(r1)
    return (code in codes and codes == _codes26(r2) and nw1 == nw2 == 0
            and [w["message"] for w in r1["warnings"]] == [w["message"] for w in r2["warnings"]]
            and out1 == _line27(fn, codes) + _full27(r1["warnings"])
            and out2 == _line27(fn, [_earlier27(c) for c in codes], _TAIL27)
            and {w["code"]: w["level"] for w in r1["warnings"]} == {c: "notice" if c in _NOTICES27 else "warning" for c in codes}
            and out3.endswith(_full27(r3["warnings"])) and "(show=False)" not in out3 and _codes26(r3) == codes, (out1, out2))


_ROWS27 = _rows27()
for _fn, _code, _call in _ROWS27:
    check(f"v2.12.27 {_fn}, show=False, {_code}" + (" without se" if _call is _ROWS27[-1][2] else "") + ": the first call "
         "prints the line with the function, the count and the code of each finding, and each finding in full under "
         "it; the same call again prints the line with each code marked with its level (written in this file for each "
         "code) and 'same text in full earlier in this process', the end that says where the finding is, and nothing "
         "under it; with show=True the finding in full again; no Python warning is emitted",
         *_r26(lambda f=_fn, c=_code, k=_call: _row27(f, c, k)))
check("v2.12.27: the table above has a call for every code the source of each of the four functions passes (17 pairs "
     "of function and code: the code card_changed_by_hand is in two functions)",
     *_r26(lambda: (sorted({(f, c) for f, c, _ in _ROWS27})
               == sorted((f, c) for f in ("study_card", "run_manifest", "deliverable_check", "cross_check")
                         for c in set(_finding_calls(f)[1])) and len({(f, c) for f, c, _ in _ROWS27}) == 17,
               sorted({(f, c) for f, c, _ in _ROWS27}))))


def _none27(fn):
    _, _, none = _CASES27[fn]
    rp._QUIET_SHOWN.clear()
    r, out, nw = _both27(none, False)
    return (out == "" and r["warnings"] == [] and nw == 0 and rp._QUIET_SHOWN == {}, (out, r["warnings"]))


def _true27(fn):
    finding, code, _ = _CASES27[fn]
    rp._QUIET_SHOWN.clear()
    r0, out0, _ = _both27(finding, True)                 # show=True does not count as "already printed"
    kept = rp._QUIET_SHOWN == {}
    r1, out1, _ = _both27(finding, False)
    r2, out2, _ = _both27(finding, True)                 # and it prints in full after a quiet call had
    r3, out3, _ = _both27(finding, True)
    _, out4, _ = _both27(finding, False)                 # and it leaves what the quiet call recorded
    return (kept and all(o.endswith(_full27(r["warnings"])) and "(show=False)" not in o and len(o.splitlines()) > 4
                         for o, r in ((out0, r0), (out2, r2), (out3, r3)))
            and out1 == _line27(fn, [code]) + _full27(r1["warnings"]) and out4 == _line27(fn, [_earlier27(code)], _TAIL27)
            and [(w["level"], w["code"]) for w in r1["warnings"]] == [(w["level"], w["code"]) for w in r2["warnings"]],
            (kept, out1, out2))


for _fn in _CASES27:
    check(f"v2.12.27 {_fn}, show=False with no finding: nothing is printed and nothing is recorded as shown",
         *_r26(lambda f=_fn: _none27(f)))
    check(f"v2.12.27 {_fn}, show=True: the finding in full every time, also after a call with show=False printed it, "
         "and never the line of show=False; a call with show=True does not count as the first time, and does not undo "
         "the record either: a call with show=False after it is marked as printed earlier",
         *_r26(lambda f=_fn: _true27(f)))


def _exact_true27():
    p = _p27()
    r, out, _ = _both27(rp.study_card, p, contorls=1, **_k26)
    want = (f"\nStudy card written: {p} (created {r['created_utc']}, sha256 {r['sha256'][:16]}…, 0 amendment(s))\n"
            + "".join(f"  {k}: {v}\n" for k, v in r["fields"].items()) + _full27(r["warnings"]))
    f = _t27 / "nope.csv"
    m, out2, _ = _both27(rp.run_manifest, files=[f], seed=7)
    want2 = (f"\nRun manifest (skill {rp.SKILL_VERSION}, Python {sys.version.split()[0]}, seed 7)\n"
             f"  file {f}: sha256 missing…\n  packages: "
             + ", ".join(f"{k} {v}" for k, v in m["packages"].items() if v) + "\n" + _full27(m["warnings"]))
    return (out == want and out2 == want2 and list(r["fields"]) == ["contorls", "question", "estimand", "design"]
            and "    code: card_nonstandard_fields\n" in out and "    code: file_missing\n" in out2, (out, out2))


check("v2.12.27 study_card and run_manifest with show=True print the lines of v2.12.26, written here one by one: the "
     "head, the fields or the file and the packages, and the finding with its code", *_r26(_exact_true27))


def _several27():
    a, b, c = _w26("print(1.5)\n", "um27.py"), _w26("print(2.5)\n", "dois27.py"), _w26("print(3.5)\n", "tres27.py")
    rp._QUIET_SHOWN.clear()
    r, out, _ = _both27(rp.deliverable_check, [a, b], show=False)
    r2, out2, _ = _both27(rp.deliverable_check, c, show=False)
    r3, out3, _ = _both27(rp.deliverable_check, [a, b], show=False)
    return (out == _line27("deliverable_check", ["no_run_manifest"] * 2) + _full27(r["warnings"])
            and out.count("um27.py") == 1 and out.count("dois27.py") == 1 and out.count("  WARNING: ") == 2
            and out2 == _line27("deliverable_check", ["no_run_manifest"]) + _full27(r2["warnings"]) and out2.count("tres27.py") == 1
            and out3 == _line27("deliverable_check", ["no_run_manifest" + _EARLIER27] * 2, _TAIL27)
            and [w["message"] for w in r3["warnings"]] == [w["message"] for w in r["warnings"]], (out, out2, out3))


check("v2.12.27 show=False, two findings of one call with the same new code (two scripts without the manifest): both "
     "in full, each script named once; another script in the next call is a new message of that code and comes in "
     "full too, named on the screen; the first call made again prints the line only, each code marked as in full "
     "earlier", *_r26(_several27))


def _subjects27():
    rp._QUIET_SHOWN.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rp.cross_check({"ols": 1.0, "iv": 3.0}, se=0.2, label="price elasticity", show=False)
        rp.cross_check({"ols": 0.5, "iv": 2.0}, se=0.1, label="income elasticity", show=False)
        rp.cross_check({"dr": 0.1, "ipw": 0.9}, se=0.1, label="ATT", show=False)
        rp.run_manifest(files=[_t27 / "vendas27.csv"], show=False)
        rp.run_manifest(files=[_t27 / "clientes27.csv"], show=False)
    out = buf.getvalue()
    return ([out.count(s) for s in ("on the price elasticity:", "on the income elasticity:", "on the ATT:", "vendas27.csv", "clientes27.csv")]
            == [1] * 5 and out.count("  WARNING: ") == 5 and out.count("(show=False)") == 5 and len(out.splitlines()) == 20
            and "same text" not in out and "not in full" not in out and _TAIL27 not in out, out)


check("v2.12.27 show=False, the same code with another subject: three checks that disagree on three estimates and two "
     "manifests with two missing files print five findings in full, each estimate and each file named once (20 "
     "lines); with the form of the first commit of this release the second and the third estimate and the second "
     "file were not on the screen", *_r26(_subjects27))


def _cap27():
    rp._QUIET_SHOWN.clear()
    got = [_both27(rp.run_manifest, files=[_t27 / f"falta{i}.csv"], show=False) for i in range(7)]
    again = _both27(rp.run_manifest, files=[_t27 / "falta1.csv"], show=False)
    other_code = _both27(rp.run_manifest, simulated=True, study_card=_t27 / "nao27.json", show=False)
    other_fn = _both27(rp.cross_check, {"a": 1.0, "b": 3.0}, se=0.2, show=False)
    past = "  run_manifest (show=False): 1 finding(s): file_missing (WARNING, not in full)" + _PAST27 + _TAIL27 + "\n"
    return (all(o == _line27("run_manifest", ["file_missing"]) + _full27(r["warnings"]) for r, o, _ in got[:5])
            and got[5][1] == got[6][1] == past and "falta6.csv" in got[6][0]["warnings"][0]["message"]
            and again[1] == _line27("run_manifest", ["file_missing" + _EARLIER27], _TAIL27)
            and other_code[1] == _line27("run_manifest", ["card_missing"]) + _full27(other_code[0]["warnings"])
            and other_fn[1] == _line27("cross_check", ["routes_disagree"]) + _full27(other_fn[0]["warnings"])
            and rp._QUIET_MAX == 5 and len(rp._QUIET_SHOWN[("run_manifest", "file_missing")]) == 5, (got[5][1], again[1]))


check("v2.12.27 show=False, more than five messages of one code from one function: the first five missing files come "
     "in full; the sixth and the seventh are in the line only, marked with the level and 'not in full', and the line "
     "ends with the limit and with where the finding is (the returned warnings, where its message is) and what "
     "prints it; one of the five again is marked as printed "
     "earlier; another code of the function and the same count in another function are not affected", *_r26(_cap27))


def _mixed27():
    rp._QUIET_SHOWN.clear()
    f = _t27 / "nope.csv"
    r1, out1, _ = _both27(rp.run_manifest, files=[f], show=False)
    r2, out2, _ = _both27(rp.run_manifest, files=[f], study_card=_t27 / "nao27.json", show=False)
    codes = _codes26(r2)
    return (_codes26(r1) == ["file_missing"] and sorted(codes) == ["card_missing", "file_missing"]
            and out2 == _line27("run_manifest", [c + (_EARLIER27 if c == "file_missing" else "") for c in codes], _TAIL27)
            + _full27([w for w in r2["warnings"] if w["code"] == "card_missing"]) and out2.count("  WARNING: ") == 1, (out1, out2))


check("v2.12.27 show=False, a call with a finding already printed and a new one: the line names both, in the order of "
     "'warnings', the one already printed marked as in full earlier, and only the new one comes in full",
     *_r26(_mixed27))


def _synthetic27():
    f3, f4, old = rp._finding("notice", "m", "a"), rp._finding("warning", "m2", "a2", code="k"), "old text"
    rep = lambda fn, ws, show=False: quiet(rp._report_findings, fn, ws, show)[1]
    rp._QUIET_SHOWN.clear()
    outs = [rep("f", [f3, f4, old]) for _ in range(2)]
    no_code = (outs[0] == "  f (show=False): 3 finding(s): no code, k, no code\n  NOTICE: m\n    action: a\n  WARNING: m2\n"
                          "    action: a2\n    code: k\n  WARNING: old text\n"
               and outs[1] == "  f (show=False): 3 finding(s): no code, k" + _EARLIER27 + ", no code" + _TAIL27 + "\n  NOTICE: m\n    action: a\n"
                              "  WARNING: old text\n"
               and rep("f", [f3, f4, old], True) == quiet(rp._print_findings, [f3, f4, old])[1]
               and rep("f", []) == "" and rep("f", [], True) == "")
    by_function = rep("g", [f4]) == "  g (show=False): 1 finding(s): k\n" + _full27([f4])        # f printed this very message
    rp._QUIET_SHOWN.clear()
    ks = [rp._finding("notice", f"n{i}", "a", code="k") for i in range(7)]
    twice = rep("f", [ks[0], ks[0]]) == "  f (show=False): 2 finding(s): k, k\n" + _full27([ks[0], ks[0]])
    six = rep("f", ks[:7])                       # ks[0] was printed; four more fit; ks[5] and ks[6] are past the five
    in_one_call = (six == "  f (show=False): 7 finding(s): k" + _EARLIER_N27 + ", k, k, k, k, k (NOTICE, not in full), "
                          "k (NOTICE, not in full)" + _PAST27 + _TAIL27 + "\n" + _full27(ks[1:5])
                   and six.count(_PAST27) == 1 and six.count(_TAIL27) == 1)
    rp._QUIET_SHOWN.clear()
    alone = rep("f", ks[:7])                     # nothing printed before: the five come under the line that names the limit
    born_here = (alone == "  f (show=False): 7 finding(s): k, k, k, k, k, k (NOTICE, not in full), k (NOTICE, not in full)"
                 + _PAST27 + _TAIL27 + "\n" + _full27(ks[:5]) and "already" not in alone)
    rp._QUIET_SHOWN.clear()
    js = [rp._finding("warning", f"w{i}", "a", code="j") for i in range(6)]
    rep("f", ks[:5] + js[:5])
    levels = (rep("f", [ks[5], js[5]]) == "  f (show=False): 2 finding(s): k (NOTICE, not in full), j (WARNING, not in full)"
              + _PAST27 + _TAIL27 + "\n"
              and rep("f", [js[5], ks[5], ks[0]]) == "  f (show=False): 3 finding(s): j (WARNING, not in full), k (NOTICE, not in full), k"
              + _EARLIER_N27 + _PAST27 + _TAIL27 + "\n")
    rp._QUIET_SHOWN.clear()
    a1, a2 = rp._finding("warning", "m", "act 1", code="k"), rp._finding("warning", "m", "act 2", code="k")
    by_action = (rep("f", [a1]) == "  f (show=False): 1 finding(s): k\n" + _full27([a1])
                 and rep("f", [a2]) == "  f (show=False): 1 finding(s): k\n" + _full27([a2])        # the same message, another action
                 and rep("f", [a1, a2]) == "  f (show=False): 2 finding(s): k" + _EARLIER27 + ", k" + _EARLIER27 + _TAIL27 + "\n"
                 and list(rp._QUIET_SHOWN[("f", "k")]) == [("m", "act 1"), ("m", "act 2")])
    rp._QUIET_SHOWN.clear()
    rep("f", ks[:4])
    at_five = (rep("f", [ks[4], ks[4]]) == "  f (show=False): 2 finding(s): k, k\n" + _full27([ks[4], ks[4]])    # the fifth, twice
               and list(rp._QUIET_SHOWN[("f", "k")]) == [(f"n{i}", "a") for i in range(5)])
    rp._QUIET_SHOWN.clear()
    a, b = rp._finding("warning", "ma", "a", code="ka"), rp._finding("warning", "mb", "a", code="kb")
    two_codes = (rep("f", [a, b]) == "  f (show=False): 2 finding(s): ka, kb\n" + _full27([a, b])
                 and rep("f", [a, b]) == "  f (show=False): 2 finding(s): ka" + _EARLIER27 + ", kb" + _EARLIER27 + _TAIL27 + "\n")
    rp._QUIET_SHOWN.clear()
    as_bool = (all(rep("f", [f4], s) == _full27([f4]) for s in (1, np.True_, "yes"))
               and rp._QUIET_SHOWN == {} and rep("f", [f4], 0) == "  f (show=False): 1 finding(s): k\n" + _full27([f4])
               and all(rep("f", [f4], s) == "  f (show=False): 1 finding(s): k" + _EARLIER27 + _TAIL27 + "\n" for s in (None, np.False_, 0)))
    return (no_code and by_function and twice and in_one_call and born_here and levels and by_action and at_five and two_codes
            and as_bool, (no_code, by_function, twice, in_one_call, born_here, levels, by_action, at_five, two_codes, as_bool, six))


check("v2.12.27 _report_findings on findings made here: one without a code, or a plain string of an older function, "
     "is printed in full every time and named 'no code'; the same message from another function is printed in full "
     "(the record is by function); the same text twice in one call comes twice and is recorded once, also when it is "
     "the fifth; seven texts of a code in one call print five and mark the two past them with the level of each, "
     "with the limit and what to do once at the end, in words that hold when the five come under that very line "
     "(nothing printed before); a notice and a warning past the five in one call carry each its own level, in "
     "either order; the same message with another action is another text and comes in full, and the record holds "
     "the two pairs in the order they were printed; two new codes of one call are both recorded; show is read as a truth value (1, 0, None, a numpy "
     "bool); with show=True it prints what _print_findings prints, and with no finding nothing either way",
     *_r26(_synthetic27))


def _not_parsed27():
    broken, bare = _w26("def f(:\n", "ruim27b.py"), _w26("print(1.5)\n", "sem27b.py")
    clause = ", and the call to run_manifest was asked of no script of this call"
    rp._QUIET_SHOWN.clear()
    r, out, _ = _both27(rp.deliverable_check, [broken, bare], show=False)
    one, out1, _ = _both27(rp.deliverable_check, broken, show=True)
    two, out2, _ = _both27(rp.deliverable_check, [broken, _w26("x = (\n", "ruim27c.py"), bare], show=False)
    return (_codes26(r) == ["script_not_parsed"] and r["warnings"][0]["message"].endswith("so its calls were not read" + clause)
            and out.count(clause) == 1 and "sem27b.py" not in out and r["scripts"][1]["run_manifest_calls"] == 0
            and _codes26(two) == ["script_not_parsed"] * 2 and all(w["message"].endswith(clause) for w in two["warnings"])
            and "ruim27c.py" in two["warnings"][1]["message"] and out2.count(clause) == 1 and out2.count("ruim27c.py") >= 1
            and one["warnings"][0]["message"].endswith(clause)
            and "the call to run_manifest was asked of no script, because one was not parsed." in out1, (out, out1))


check("v2.12.27 deliverable_check: the message of script_not_parsed ends by saying that the call to run_manifest was "
     "asked of no script of this call (until v2.12.26 only the last line printed with show=True said it): with "
     "show=False, a script that does not compile and another without the manifest give that one finding, and the "
     "second script is not named; with two scripts that do not compile in one call, the message of each ends that way",
     *_r26(_not_parsed27))


class _Fails27(io.StringIO):
    """A stream that takes `n` writes and then refuses."""
    def __init__(self, n):
        super().__init__()
        self.left = n

    def write(self, text):
        if self.left <= 0:
            raise RuntimeError("the stream is closed")
        self.left -= 1
        return super().write(text)


def _after_print27():
    f4 = rp._finding("warning", "m2", "a2", code="k")
    state = []
    for n in (0, 2, 4):                   # refused at the line, at the first line of the finding, at its second line
        rp._QUIET_SHOWN.clear()
        try:
            with contextlib.redirect_stdout(_Fails27(n)):
                rp._report_findings("f", [f4], False)
            state.append("no error")
        except RuntimeError:
            state.append(dict(rp._QUIET_SHOWN))
    out = quiet(rp._report_findings, "f", [f4], False)[1]
    return state == [{}, {}, {}] and out == "  f (show=False): 1 finding(s): k\n" + _full27([f4]), (state, out)


check("v2.12.27 _report_findings records a message as printed only after it was printed: on a stream that refuses at "
     "the line, or in the middle of the finding, nothing is recorded, and the next call prints the finding in full",
     *_r26(_after_print27))


def _loop27():
    def run(vary):
        rp._QUIET_SHOWN.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rs = [rp.cross_check({"a": 1.0, "b": 3.0 + (i / 100 if vary else 0)}, se=0.2, show=False) for i in range(50)]
        return buf.getvalue().splitlines(), rs
    lines, rs = run(True)
    same, rs2 = run(False)
    plain = "  cross_check (show=False): 1 finding(s): routes_disagree"
    return (len(lines) == 65 and lines.count(plain) == 5 and lines.count(plain + _NOTFULL27 + _PAST27 + _TAIL27) == 45
            and sum(l.startswith("  WARNING: ") for l in lines) == 5 and len({r["warnings"][0]["message"] for r in rs}) == 50
            and len(same) == 53 and same.count(plain) == 1 and same.count(plain + _EARLIER27 + _TAIL27) == 49
            and sum(l.startswith("  WARNING: ") for l in same) == 1 and len({r["warnings"][0]["message"] for r in rs2}) == 1,
            (len(lines), len(same), lines[:2], same[-1]))


check("v2.12.27 show=False in a loop: 50 calls of cross_check that disagree, each with other numbers in its message, "
     "print 50 lines and the first five findings (65 lines), the other 45 marked 'not in full' with what to do; the "
     "same 50 calls with one message print 50 lines and the finding once (53 lines), the other 49 marked as in full "
     "earlier; the 50 messages are in the 50 results either way", *_r26(_loop27))


def _xc_codes27():
    rp._QUIET_SHOWN.clear()
    got = {c: _both27(rp.cross_check, show=True, **kw) for c, kw in (
        ("routes_not_checked", dict(estimates={"a": 1.0}, se=0.2)), ("routes_disagree", dict(estimates={"a": 1.0, "b": 3.0}, se=0.2)),
        ("agreement_uninformative", dict(estimates={"a": 0.10, "b": 0.12}, se=0.2)),
        ("check_weak", dict(estimates={"a": 1.0, "b": 1.3}, se=0.5)))}
    one_q = _both27(rp.cross_check, {"a": 1.0}, se=0.2, show=False)
    return (all(_codes26(r) == [c] and out.endswith(_full27(r["warnings"])) and f"    code: {c}\n" in out
                and list(r["warnings"][0]) == ["level", "message", "action", "code"] for c, (r, out, _) in got.items())
            and got["routes_not_checked"][1].startswith("\n  WARNING: cross_check received 1 route(s)")
            and one_q[1] == "  cross_check (show=False): 1 finding(s): routes_not_checked\n" + _full27(one_q[0]["warnings"])
            and _finding_calls("cross_check")[0] == len(_finding_calls("cross_check")[1]) == 4
            and set(_finding_calls("cross_check")[1]) == set(got)
            and all(f'"{c}"' in rp.cross_check.__doc__ for c in got), {c: v[1] for c, v in got.items()})


check("v2.12.27 cross_check: each of its four findings has a code, the four the docstring names and the source "
     "passes, printed on a third line with show=True; with one route the finding comes after a blank line with "
     "show=True and as the line and the finding with show=False", *_r26(_xc_codes27))


class _Boom27(io.StringIO):
    def write(self, text):
        raise RuntimeError("the stream is closed")


def _file_first27():
    p, raised = _p27(), False
    rp._QUIET_SHOWN.clear()
    try:
        with contextlib.redirect_stdout(_Boom27()):
            rp.run_manifest(files=[_t27 / "nope.csv"], path=str(p), show=False)
    except RuntimeError:
        raised = True
    with contextlib.redirect_stdout(_Boom27()):
        quietly = rp.run_manifest(simulated=True, show=False)        # no finding: nothing is written to the stream
    return (raised and [w["code"] for w in json.loads(p.read_text(encoding="utf-8"))["warnings"]] == ["file_missing"]
            and quietly["warnings"] == [], raised)


check("v2.12.27 run_manifest with show=False and a finding writes to the output (a stream that refuses every write "
     "stops it) after the file of path= is written, with the finding in it; with no finding nothing is written to "
     "the stream", *_r26(_file_first27))


class _Plain27:
    """A stream that is not a TextIOWrapper: it refuses a lone surrogate as a UTF-8 file does, and has the `encoding`
    it is given, or none."""
    def __init__(self, *encoding):
        self.got = []
        if encoding:
            self.encoding = encoding[0]

    def write(self, text):
        text.encode("utf-8")
        self.got.append(text)

    def flush(self):
        pass


class _Never27(_Plain27):
    def write(self, text):
        raise UnicodeEncodeError("x", "y", 0, 1, "this stream takes nothing")


def _out27():
    raw = io.BytesIO()
    strict = io.TextIOWrapper(raw, encoding="ascii", errors="strict", newline="\n")
    with contextlib.redirect_stdout(strict):
        rp._out("pre\xe7o \u2192 an\udce1lise")
        rp._out("plain")
        rp._out()
        strict.flush()
    utf = io.BytesIO()
    strict8 = io.TextIOWrapper(utf, encoding="utf-8", errors="strict", newline="\n")
    with contextlib.redirect_stdout(strict8):
        rp._out("pre\xe7o \u2192 an\udce1lise")
        strict8.flush()
    return (raw.getvalue() == b"pre\\xe7o \\u2192 an\\udce1lise\nplain\n\n"
            and utf.getvalue() == "pre\xe7o \u2192 an".encode("utf-8") + b"\\udce1lise\n", (raw.getvalue(), utf.getvalue()))


check("v2.12.27 _out: on a stream that raises, the characters it cannot encode come as escapes and the rest as "
     "written (ASCII: the accent, the arrow and the lone surrogate; UTF-8: only the lone surrogate); a line it can "
     "encode and an empty line print as print() prints them", *_r26(_out27))


def _out_streams27():
    got = {}
    for name, stream in (("none", _Plain27()), ("None", _Plain27(None)), ("not a codec", _Plain27("not-a-codec")),
                         ("not a str", _Plain27(7))):
        with contextlib.redirect_stdout(stream):
            rp._out("pre\xe7o an\udce1lise")
        got[name] = "".join(stream.got)
    try:
        with contextlib.redirect_stdout(_Never27("utf-8")):
            rp._out("an\udce1lise")
        second = "no error"
    except UnicodeEncodeError:
        second = "raised"
    return (got == {"none": "pre\xe7o an\\udce1lise\n", "None": "pre\xe7o an\\udce1lise\n",
                    "not a codec": "pre\\xe7o an\\udce1lise\n", "not a str": "pre\\xe7o an\\udce1lise\n"}
            and second == "raised", (got, second))


check("v2.12.27 _out on a stream that is not a text file of Python: with no `encoding`, or None, the escapes are those "
     "of UTF-8 (the accent stays); with an `encoding` that is not the name of a codec, or not a str, those of ASCII, "
     "where the first commit of this release raised LookupError or TypeError; a line that cannot be printed even "
     "escaped still raises UnicodeEncodeError", *_r26(_out_streams27))

_HEAD27 = f"import sys\nsys.path.insert(0, {str(ROOT / 'econometrics' / 'scripts')!r})\nimport reporting as rp\n"


def _sub27(code, enc, to_file=False):
    """(exit code, stdout bytes, stderr bytes) of the code run in a new interpreter with PYTHONIOENCODING=enc, with
    stdout in a pipe or in a file."""
    env = {k: v for k, v in _os.environ.items() if k not in ("PYTHONUTF8", "PYTHONWARNINGS")}
    env["PYTHONIOENCODING"] = enc
    cmd = [sys.executable, "-B", "-c", _HEAD27 + code]
    if not to_file:
        p = _sp27.run(cmd, capture_output=True, env=env)
        return p.returncode, p.stdout.replace(b"\r\n", b"\n"), p.stderr
    f = _p27(".txt")
    with open(f, "wb") as fo:
        p = _sp27.run(cmd, stdout=fo, stderr=_sp27.PIPE, env=env)
    return p.returncode, f.read_bytes().replace(b"\r\n", b"\n"), p.stderr


_SURR27 = ('rp.run_manifest(files=["n\\udce3o.csv"], show=True)\nrp.run_manifest(files=["n\\udce3o.csv"], show=False)\n'
           'rp.cross_check({"an\\udce1": 1.0, "b": 3.0}, se=0.2)\nrp.cross_check({"an\\udce1": 1.0, "b": 3.0}, se=0.2, show=False)\n'
           'print("END")\n')


def _strict27():
    rc0, _, err0 = _sub27('print("n\\udce3o.csv")\n', "utf-8")              # the stream is the one where print() raises
    rc, out, err = _sub27(_SURR27, "utf-8")
    return (rc0 != 0 and b"UnicodeEncodeError" in err0 and rc == 0 and out.endswith(b"END\n")
            and out.count(b"n\\udce3o.csv") == 3 and out.count(b"an\\udce1 1") == 3
            and b"  run_manifest (show=False): 1 finding(s): file_missing\n" in out
            and b"  cross_check (show=False): 1 finding(s): routes_disagree\n" in out, (rc0, rc, out[-300:], err[-300:]))


check("v2.12.27 a name the output cannot encode (a lone surrogate, which is how Python holds a file name with a byte "
     "that is not UTF-8) on a strict UTF-8 output, where print() of it raises: run_manifest and cross_check, with "
     "show=True and with show=False, print it with the escape and reach the end (run in a new interpreter)",
     *_r26(_strict27))


def _badname27():
    d = Path(tempfile.mkdtemp())
    raw = _os.fsencode(str(d)) + _os.sep.encode() + b"an\xe1lise.py"
    try:
        with open(raw, "wb") as fh:
            fh.write(b"print(1.5)\n")
        name = _os.fsdecode(raw)
    except (OSError, UnicodeError):
        return None
    card = _os.fsencode(str(d)) + _os.sep.encode() + b"fich\xe1.json"
    code = (f"import os\nq = os.fsdecode({raw!r})\nr1 = rp.deliverable_check(q)\nr2 = rp.deliverable_check(q, show=False)\n"
            "print('SAME', r1['scripts'][0]['script'] == q == r2['used']['scripts'][0], r1['passed'], r2['passed'])\n"
            f"c = rp.study_card(os.fsdecode({card!r}), question='q', estimand='e', design='d')\n"
            f"print('CARD', c['action'], c['path'] == os.fsdecode({card!r}), os.path.isfile({card!r}))\n"
            f"m = rp.run_manifest(simulated=True, study_card=os.fsdecode({card!r}))\n"
            f"print('MANIFEST', m['study_card']['path'] == os.fsdecode({card!r}), m['warnings'])\n")
    rc, out, err = _sub27(code, "utf-8")
    return (rc == 0 and out.count(b"an\\udce1lise.py") >= 3 and b"\nSAME True False False\n" in out
            and b"  deliverable_check (show=False): 1 finding(s): no_run_manifest\n" in out and "\udce1" in name
            and b"fich\\udce1.json (created " in out and b"\nCARD written True True\n" in out
            and out.count(b"fich\\udce1.json") == 2 and out.endswith(b"MANIFEST True []\n"),
            (rc, out[-500:], err[-300:]))


_bn27 = _badname27()
if _bn27 is None:
    say("SKIP v2.12.27 deliverable_check on a script whose file name has a byte that is not UTF-8: this file system "
          "does not take such a name (the check runs where it does: Linux)")
else:
    check("v2.12.27 deliverable_check on a script whose file name has a byte that is not UTF-8, on a strict UTF-8 "
         "output: with show=True and with show=False the name is printed with the escape and the call returns (it "
         "raised UnicodeEncodeError with show=True until v2.12.26); the result keeps the path as given; study_card "
         "writes a card at such a path and prints its head with the escape, and run_manifest with that card prints "
         "the line of the card with it too",
         *_r26(lambda: _bn27))

_ACC27 = ('rp.cross_check({"f\\xf3rmula": 1.0, "simula\\xe7\\xe3o": 3.0}, se=0.2, label="elasticidade \\u2192 pre\\xe7o", '
          'show=False)\nprint("END")\n')
_LINE27 = b"  cross_check (show=False): 1 finding(s): routes_disagree\n"
for _enc, _dest, _want in (
        ("cp1252", "pipe", (b"elasticidade ? pre\xe7o", b"f\xf3rmula 1")), ("ascii", "pipe", (b"elasticidade ? pre?o", b"f?rmula 1")),
        ("cp1252", "file", ("elasticidade \u2192 pre\xe7o".encode("utf-8"), "f\xf3rmula 1".encode("utf-8")))):
    check(f"v2.12.27 show=False with a finding, output in {_enc} to a {_dest} (a new interpreter): the line of "
         "show=False and the finding are written and the run reaches the end; "
         + ("the file is in UTF-8, accents and arrow whole" if _dest == "file" else
            "what the encoding lacks is '?', as in every line this module prints"),
         *_r26(lambda e=_enc, d=_dest, w=_want: (lambda rc, out, err: (
             rc == 0 and out.startswith(_LINE27) and out.endswith(b"END\n") and all(x in out for x in w)
             and out.count(b"\n") == 5, (rc, out, err[-200:])))(*_sub27(_ACC27, e, d == "file"))))


_SHORT27 = ("show=False does not silence a finding (v2.12.27): the call prints one line with the code of each finding, and "
            "in full each finding whose message and action it had not printed yet, up to 5 of a code in a process; the rest "
            "is in `warnings`.")


def _doc27(fn, what, verb):
    doc = " ".join(getattr(rp, fn).__doc__.split())
    finding, code, _ = _CASES27[fn]
    rp._QUIET_SHOWN.clear()
    _, out, _ = _both27(finding, False)
    said = f"`{fn} (show=False): N finding(s): <codes>`"
    return (doc.count("show (v2.12.27): True prints " + what + " and each finding. With show=False " + what + " " + verb
                      + " not printed and a finding is still not silent: the call prints one line, " + said) == 1
            and doc.count("each finding whose text (message and action) this function had not yet printed in full with "
                          "show=False in the process, up to 5 different texts of one code. In the line, a finding whose "
                          "text was already printed is marked with its level and \"same text in full earlier in this "
                          "process\" (the same words: the mark does not tell two files of one name apart), and one past "
                          "the 5 with its level and \"not in full\"; the line then ends by saying that such a finding is "
                          "in the returned `warnings` and that a call with show=True prints it, as it prints every finding "
                          "every time. Every finding is in `warnings` either way, and a call with no finding prints "
                          "nothing. A process started by fork starts its own count. Until v2.12.26 show=False printed "
                          "nothing.") == 1
            and out.splitlines()[0] == "  " + said.strip("`").replace("N", "1").replace("<codes>", code), (out, said))


for _fn, _what, _verb in (("study_card", "the card", "is"), ("run_manifest", "the manifest", "is"),
                          ("deliverable_check", "the lines of the check", "are"), ("cross_check", "the line of the check", "is")):
    check(f"v2.12.27 {_fn}: the docstring says what show does, once, with the line of show=False in the form the "
         "function prints it (the line of a call is the docstring's with the count and the code filled in), the two "
         "marks of the line as the function writes them, what the first mark does not tell apart, and how to see a "
         "finding again",
         *_r26(lambda f=_fn, w=_what, v=_verb: _doc27(f, w, v)))


def _doc_head27():
    tree = _ast.parse((ROOT / "econometrics" / "scripts" / "reporting.py").read_text(encoding="utf-8"))
    raw = {n.name: _ast.get_docstring(n, clean=False) for n in tree.body if isinstance(n, _ast.FunctionDef)}
    ends = {}
    for fn in _CASES27:
        flat = " ".join(raw[fn].split())
        k = raw[fn].find("show=False does not silence a finding (v2.12.27)")
        k2 = raw[fn].find("the rest is in `warnings`.", k)
        ends[fn] = (flat.count(_SHORT27), k, k2 + len("the rest is in `warnings`."),
                    getattr(rp, fn).__doc__.find("the rest is in `warnings`."))
    return (all(n == 1 and 0 < k < e <= 1000 and 0 < d <= 1000 for n, k, e, d in ends.values())
            and _SHORT27.count(" 5 ") == 1 and rp._QUIET_MAX == 5
            and all(c in _EARLIER27 + _NOTFULL27 for c in ("same text in full earlier in this process", "not in full")), ends)


check("v2.12.27 the four docstrings say in one sentence, before the Returns block, that show=False does not silence a "
     "finding and where the rest is; the sentence ends within the first 1,000 characters of the docstring as written "
     "in the source and as the interpreter gives it (a session reads the first 2,500; the paragraph on show is "
     "further down); its 5 is the number the function uses", *_r26(_doc_head27))
check("v2.12.27 docstrings: run_manifest says the file of path= is written before anything is printed, "
     "deliverable_check says a name the output cannot encode is printed with an escape and the result keeps the "
     "path, and cross_check names 'code' in the Returns block",
     *_r26(lambda: ("The file of path= is written either way, before anything is printed." in " ".join(rp.run_manifest.__doc__.split())
              and "is printed with that byte as an escape, where the call raised UnicodeEncodeError before v2.12.27; the "
                  "result keeps the path as given." in " ".join(rp.deliverable_check.__doc__.split())
              and 'and "code" since v2.12.27: "routes_not_checked" (fewer than two routes), "routes_disagree", '
                  '"agreement_uninformative" or "check_weak"' in " ".join(rp.cross_check.__doc__.split()))))


# ---- corrections of the second review (r2): what its mutants and its cases showed the checks above did not fix
def _many27():
    k3 = dict(question="q", estimand="e", design="d3")
    two, three = _p27(), _p27()
    rp.study_card(two, show=False, **_k26)
    _hand27(two)
    rp.study_card(three, show=False, **_k26)
    rp.study_card(three, show=False, amend=True, reason="r1", **k3)
    _hand27(three)
    s1 = _w26("open('/mnt/user-data/a.csv')\nprint(1.5)\n", "quatro27a.py")
    s2 = _w26("open('/mnt/user-data/b.csv')\nprint(2.5)\n", "quatro27b.py")
    want = {"study_card": ["card_nonstandard_fields", "card_changed_by_hand"],
            "run_manifest": ["card_changed_by_hand", "card_amended", "file_missing"],
            "deliverable_check": ["forbidden_path", "forbidden_path", "no_run_manifest", "no_run_manifest"]}
    calls = {"study_card": lambda: rp.study_card(two, show=False, amend=True, reason="r", contorls=1, **k3),
             "run_manifest": lambda: rp.run_manifest(simulated=True, study_card=three, files=[_t27 / "nope.csv"], show=False),
             "deliverable_check": lambda: rp.deliverable_check([s1, s2], show=False)}
    got = {}
    for fn, call in calls.items():
        rp._QUIET_SHOWN.clear()
        r, out, _ = _both27(call)
        got[fn] = (_codes26(r) == want[fn] and out == _line27(fn, want[fn]) + _full27(r["warnings"])
                   and out.count("    code: ") == len(want[fn]), out)
    return all(v[0] for v in got.values()), {k: v[1] for k, v in got.items() if not v[0]}


check("v2.12.27 show=False, a call that returns several findings (two of study_card, three of run_manifest, four of "
     "deliverable_check; cross_check returns one at most): the line counts them all and names the code of each, in "
     "the order of 'warnings', and each comes in full under it (the checks above gave one finding per call to "
     "study_card: a function that reported only its first finding passed them)", *_r26(_many27))


def _per_function27():
    k3 = dict(question="q", estimand="e", design="d3")
    rp._QUIET_SHOWN.clear()
    outs = []
    for _ in range(6):
        card = _p27()
        rp.study_card(card, show=False, **_k26)
        _hand27(card)
        outs.append(_both27(rp.study_card, card, show=False, amend=True, reason="r", **k3))
    card = _p27()
    rp.study_card(card, show=False, **_k26)
    _hand27(card)
    m, out_m, _ = _both27(rp.run_manifest, simulated=True, study_card=card, show=False)
    return (all(o == _line27("study_card", ["card_changed_by_hand"]) + _full27(r["warnings"]) for r, o, _ in outs[:5])
            and outs[5][1] == _line27("study_card", ["card_changed_by_hand" + _NOTFULL27], _PAST27 + _TAIL27)
            and out_m == _line27("run_manifest", ["card_changed_by_hand"]) + _full27(m["warnings"])
            and {k: len(v) for k, v in rp._QUIET_SHOWN.items()}
            == {("study_card", "card_changed_by_hand"): 5, ("run_manifest", "card_changed_by_hand"): 1}, (outs[5][1], out_m))


check("v2.12.27 show=False, the five are counted for each function: after study_card printed five cards changed by "
     "hand (the sixth is marked 'not in full'), the same code from run_manifest, with another card, comes in full",
     *_r26(_per_function27))


def _weak27():
    rp._QUIET_SHOWN.clear()
    r1, out1, _ = _both27(rp.cross_check, {"ols": 0.300, "iv": 0.305}, se=0.1, label="elasticity", show=False)
    r2, out2, _ = _both27(rp.cross_check, {"ols": 0.300, "iv": 0.310}, se=0.1, label="elasticity", show=False)
    r3, out3, _ = _both27(rp.cross_check, {"ols": 0.300, "iv": 0.310}, se=0.1, label="elasticity", show=False)
    w1, w2 = r1["warnings"][0], r2["warnings"][0]
    da, db = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    for d in (da, db):
        (d / "analise27.py").write_text("print(1.5)\n", encoding="utf-8")
    fa, out_a, _ = _both27(rp.deliverable_check, da / "analise27.py", show=False)
    fb, out_b, _ = _both27(rp.deliverable_check, db / "analise27.py", show=False)
    return (_codes26(r1) == _codes26(r2) == ["check_weak"] and w1["message"] == w2["message"] and w1["action"] != w2["action"]
            and "spread (0.005)" in w1["action"] and "spread (0.01)" in w2["action"]
            and out1 == _line27("cross_check", ["check_weak"]) + _full27([w1]) and out2 == _line27("cross_check", ["check_weak"]) + _full27([w2])
            and (out1 + out2).count("spread (0.005)") == 1 and (out1 + out2).count("spread (0.01)") == 1
            and out3 == _line27("cross_check", ["check_weak" + _EARLIER27], _TAIL27)
            and out_a == _line27("deliverable_check", ["no_run_manifest"]) + _full27(fa["warnings"])
            and out_b == _line27("deliverable_check", ["no_run_manifest" + _EARLIER27], _TAIL27)
            and fa["warnings"][0]["message"] == fb["warnings"][0]["message"] and fa["scripts"][0]["script"] != fb["scripts"][0]["script"],
            (out2, out3, out_b))


check("v2.12.27 show=False, a finding is the same text when its message and its action are the same: two weak checks "
     "of one estimate with one message and two spreads (the spread is in the action) both come in full, each spread on "
     "the screen once, where the second was marked as printed earlier before the second review; the second check "
     "again is marked. A script of the same name in another folder gives the same words and is marked too: the mark "
     "is about the text, as the docstring says", *_r26(_weak27))


class _Again27(io.StringIO):
    """A stream that, at its first write, makes the same call again, as another thread would between the moment a
    call decides what to print and the moment it records it."""
    def __init__(self, again):
        super().__init__()
        self.again, self.done = again, False

    def write(self, text):
        if not self.done:
            self.done = True
            self.again()
        return super().write(text)


def _once27():
    ks = [rp._finding("warning", f"m{i}", "a", code="k") for i in range(6)]
    rp._QUIET_SHOWN.clear()
    stream = _Again27(lambda: rp._report_findings("f", [ks[0]], False))
    with contextlib.redirect_stdout(stream):
        rp._report_findings("f", [ks[0]], False)
    twice = stream.getvalue().count("  WARNING: m0\n") == 2            # both calls printed it: neither had recorded it yet
    held = list(rp._QUIET_SHOWN[("f", "k")])
    outs = [quiet(rp._report_findings, "f", [k], False)[1] for k in ks[1:]]
    return (twice and held == [("m0", "a")]
            and all(o == "  f (show=False): 1 finding(s): k\n" + _full27([k]) for o, k in zip(outs[:4], ks[1:5]))
            and outs[4] == "  f (show=False): 1 finding(s): k" + _NOTFULL27 + _PAST27 + _TAIL27 + "\n"
            and isinstance(rp._QUIET_SHOWN[("f", "k")], dict), (twice, held, outs[3:]))


check("v2.12.27 _report_findings records a text once: when the same call is made again while the first is printing "
     "(a stream that calls it at its first write, in the place of a second thread), both print the finding and the "
     "record holds it once, so four more texts of the code still come in full and the one after them is the first "
     "marked 'not in full' (with a list, as it was before the second review, 8 threads on an unbuffered output "
     "recorded one text more than once in 125 of 200 runs, and five times or more in 37)", *_r26(_once27))


def _codes_in_reach27():
    tree = _ast.parse((ROOT / "econometrics" / "scripts" / "reporting.py").read_text(encoding="utf-8"))
    raw = {n.name: _ast.get_docstring(n, clean=False) for n in tree.body if isinstance(n, _ast.FunctionDef)}
    out = {fn: sorted(c for c in set(_finding_calls(fn)[1]) if f'"{c}"' not in raw[fn][:2500]) for fn in _CASES27}
    block = {fn: sorted(c for c in set(_finding_calls(fn)[1])
                        if f'"{c}"' not in raw[fn].split("Returns a dict (v", 1)[1].split("\n\n", 1)[0]) for fn in _CASES27}
    return (out == {fn: [] for fn in _CASES27} and block == out
            and sum(len(set(_finding_calls(fn)[1])) for fn in _CASES27) == 17, (out, block))


check("v2.12.27 the four docstrings name every code their function passes (17 in all) in the Returns block, within "
     "the first 2,500 characters of the docstring as written in the source, which is what a session reads: the "
     "sentence added before the block had pushed the seven codes of run_manifest past them (second review)",
     *_r26(_codes_in_reach27))
_FORK27 = ("import os\nrp.cross_check({'a': 1.0, 'b': 3.0}, se=0.2, show=False)\nsys.stdout.flush()\npid = os.fork()\nif pid == 0:\n"
           "    rp.cross_check({'a': 1.0, 'b': 3.0}, se=0.2, show=False)\n    sys.stdout.flush()\n    os._exit(0)\nos.waitpid(pid, 0)\n"
           "rp.cross_check({'a': 1.0, 'b': 3.0}, se=0.2, show=False)\nprint(len(rp._QUIET_SHOWN[('cross_check', 'routes_disagree')]))\n")
if hasattr(_os, "fork"):
    check("v2.12.27 show=False in a process started by fork: the child starts with an empty record, as a new interpreter "
         "does, and prints in full the finding its parent had printed (the line says 'earlier in this process' only of "
         "what this process printed); the parent keeps its record, and its next call is marked (run in a new "
         "interpreter: parent, child, parent)",
         *_r26(lambda: (lambda rc, out, err: (
             rc == 0 and out.count(b"  WARNING: ") == 2
             and [x for x in out.decode("utf-8").splitlines() if "(show=False)" in x]
             == ["  cross_check (show=False): 1 finding(s): routes_disagree"] * 2
             + ["  cross_check (show=False): 1 finding(s): routes_disagree" + _EARLIER27 + _TAIL27]
             and out.endswith(b"\n1\n"), (rc, out[-400:], err[-200:])))(*_sub27(_FORK27, "utf-8"))))
else:
    say("SKIP v2.12.27 show=False in a process started by fork: this system has no fork (Windows)")
rp._QUIET_SHOWN.clear()


# ---------------------------------------------------------------------------------------------------------------
# v2.12.30: values= in run_manifest (numbers the user typed: ENT-29, RESP-30) and the spread located in cross_check
# (ENT-28). The hashes are checked against JSON texts written here by hand, not against the module's helper.
def _ok30(f):
    """f() run with every exception turned into False, so a mutant that raises is a FAIL line, not a crash."""
    try:
        return bool(f())
    except Exception:  # noqa: BLE001
        return False


def _err30(f):
    """The message of the ValueError raised by f(), or None (any other exception is not the skill's message)."""
    try:
        f()
    except ValueError as e:
        return str(e)
    except Exception:  # noqa: BLE001
        return None
    return None


def _h30(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_v30, _o30 = quiet(rp.run_manifest, values={"visits": 40, "rates": [0.25, 0.3], "by_store": {"b": 2, "a": 1.5}},
                   results={"k": 12})
check("v2.12.30: values= keeps each value as given, with the sha256 of its JSON with sorted keys and no spaces "
      "(hashes of '40', '[0.25,0.3]' and '{\"a\":1.5,\"b\":2}' computed here)",
      _ok30(lambda: _v30["values"] == {"visits": {"value": 40, "sha256": _h30("40")},
                                       "rates": {"value": [0.25, 0.3], "sha256": _h30("[0.25,0.3]")},
                                       "by_store": {"value": {"b": 2, "a": 1.5}, "sha256": _h30('{"a":1.5,"b":2}')}}),
      _v30.get("values"))
check("v2.12.30: values= is a source: no finding at all with values only (no no_source_file, no file asked)",
      _ok30(lambda: _v30["warnings"] == [] and _v30["simulated"] is False and _v30["data"] == {}
            and _v30["files"] == {}), _v30.get("warnings"))
check("v2.12.30: show=True prints each value with its name and the start of its hash",
      _ok30(lambda: "  values visits: 40, sha256 " + _h30("40")[:16] + "…" in _o30.splitlines()
            and "  values by_store: {\"b\": 2, \"a\": 1.5}, sha256 " + _h30('{"a":1.5,"b":2}')[:16] + "…"
            in _o30.splitlines()), _o30)
check("v2.12.30: the same numbers give the same hash with the keys in another order, and numpy scalars and arrays "
      "give the hash of the plain numbers",
      _ok30(lambda: rp.run_manifest(values={"by_store": {"a": 1.5, "b": 2}}, show=False)["values"]["by_store"]["sha256"]
            == _h30('{"a":1.5,"b":2}')
            and rp.run_manifest(values={"v": np.int64(40)}, show=False)["values"]["v"] == {"value": 40, "sha256": _h30("40")}
            and rp.run_manifest(values={"r": np.array([0.25, 0.3])}, show=False)["values"]["r"]["sha256"]
            == _h30("[0.25,0.3]")
            and type(rp.run_manifest(values={"v": np.float64(0.5)}, show=False)["values"]["v"]["value"]) is float))
check("v2.12.30: one number changed changes the hash",
      _ok30(lambda: rp.run_manifest(values={"visits": 41}, show=False)["values"]["visits"]["sha256"] == _h30("41")
            != _h30("40")))
with tempfile.TemporaryDirectory() as _d30:
    _p30 = Path(_d30) / "m.json"
    quiet(rp.run_manifest, values={"visits": 40}, path=str(_p30))
    check("v2.12.30: the values are in the file written by path=, as given",
          _ok30(lambda: json.loads(_p30.read_text(encoding="utf-8"))["values"]
                == {"visits": {"value": 40, "sha256": _h30("40")}}))
_df30 = pd.DataFrame({"conversions": [12], "visits": [40]})
_n30 = rp.run_manifest(data={"counts": _df30}, show=False)
check("v2.12.30: a DataFrame without files= still gets no_source_file, with the action of v2.12.29, word for word "
      "(decision D after the review r1: the measured sentence about values= did not go in)",
      _ok30(lambda: [w["code"] for w in _n30["warnings"]] == ["no_source_file"]
            and _n30["warnings"][0]["action"] == "pass the file(s) the data were read from, files=[DATA_FILE], so the "
            "raw input can be checked (simulated=True when the data were simulated in the script)"),
      _n30.get("warnings"))
check("v2.12.30: values= does not silence no_source_file for a DataFrame passed next to it; simulated=True still does",
      _ok30(lambda: [w["code"] for w in rp.run_manifest(data={"c": _df30}, values={"v": 1}, show=False)["warnings"]]
            == ["no_source_file"]
            and rp.run_manifest(data={"c": _df30}, simulated=True, show=False)["warnings"] == []
            and rp.run_manifest(data={"c": _df30}, values={"v": 1}, simulated=True, show=False)["warnings"] == []))
for _lab30, _bad30 in (("a dict", {"conversions": 12, "visits": 40}), ("a list", [12, 40]), ("a number", 12),
                       ("None", None), ("a Series", pd.Series([12, 40]))):
    _m30 = _err30(lambda: rp.run_manifest(data={"counts": _bad30}, show=False))
    check(f"v2.12.30: {_lab30} as a value of data= is the skill's ValueError, which names the entry and points to values=",
          _m30 is not None and "data['counts']" in _m30 and "not a DataFrame" in _m30 and "values=" in _m30, _m30)
_m30 = _err30(lambda: rp.run_manifest(data=[12, 40], show=False))
check("v2.12.30: data= that is neither a DataFrame nor a dict is the skill's ValueError, pointing to values=",
      _m30 is not None and "data must be a DataFrame or a dict of DataFrames" in _m30 and "values=" in _m30, _m30)
# review r1 S2-1: a Series or an array stopped with the error of pandas or numpy, and [], 0, "" and False passed in
# silence (as on main); now each is the skill's error, with its type named
for _lab30, _bad30, _ty30 in (("a Series", pd.Series([12, 40]), "Series"), ("an array", np.array([12, 40]), "ndarray"),
                              ("an empty list", [], "list"), ("0", 0, "int"), ("an empty text", "", "str"),
                              ("False", False, "bool")):
    _m30 = _err30(lambda: rp.run_manifest(data=_bad30, show=False))
    check(f"v2.12.30 (r1 S2-1): {_lab30} as data= is the skill's ValueError, naming the type `{_ty30}`",
          _m30 is not None and "data must be a DataFrame or a dict of DataFrames" in _m30
          and f"not of type `{_ty30}`" in _m30, _m30)
check("v2.12.30 (r1 S2-1): data=None and data={} are still accepted, with no data recorded",
      _ok30(lambda: rp.run_manifest(data=None, show=False)["data"] == {}
            and rp.run_manifest(data={}, show=False)["data"] == {}))
_m30 = _err30(lambda: rp.run_manifest(data={"n": None}, show=False))
check("v2.12.30 (r1 S3-2): the message for a value of data= names its type in backticks",
      _m30 is not None and "data['n'] is of type `NoneType`, not a DataFrame" in _m30, _m30)
check("v2.12.30: a DataFrame alone and a dict of DataFrames are still accepted (no error, the hash recorded)",
      _ok30(lambda: rp.run_manifest(data=_df30, simulated=True, show=False)["data"]["data"]["rows"] == 1
            and rp.run_manifest(data={"c": _df30}, simulated=True, show=False)["data"]["c"]["cols"] == 2))
for _lab30, _vals30, _word30 in (("NaN", {"x": float("nan")}, "only finite numbers"),
                                 ("inf in a list", {"x": [1.0, float("inf")]}, "only finite numbers"),
                                 ("-inf in a dict", {"x": {"a": -np.inf}}, "only finite numbers"),
                                 ("a text", {"x": "12"}, "must be a number"),
                                 ("a bool", {"x": True}, "must be a number"),
                                 ("a nested list", {"x": [[1, 2]]}, "must be a number"),
                                 ("None", {"x": None}, "must be a number"),
                                 ("a 2-d array", {"x": np.ones((2, 2))}, "one-dimensional")):
    _m30 = _err30(lambda: rp.run_manifest(values=_vals30, show=False))
    check(f"v2.12.30: {_lab30} in values= is the skill's ValueError ('{_word30}', naming values[...])",
          _m30 is not None and _word30 in _m30 and "values[" in _m30, _m30)
_m30 = _err30(lambda: rp.run_manifest(values=[12, 40], show=False))
check("v2.12.30: values= that is not a dict is the skill's ValueError",
      _m30 is not None and "values must be a dict" in _m30, _m30)
# review r1 S3-1, S3-2, S3-3: a Series with labels keeps them; a tuple, a Series with the default index and a 0-d array;
# names that are the same as text; the type is part of what is kept (hashes of the JSON texts written here)
check("v2.12.30 (r1 S3-1): a Series with labels is kept as a dict of them, and the order of the labels does not "
      "change the hash",
      _ok30(lambda: rp.run_manifest(values={"s": pd.Series({"B": 120, "A": 100})}, show=False)["values"]["s"]
            == {"value": {"B": 120, "A": 100}, "sha256": _h30('{"A":100,"B":120}')}
            and rp.run_manifest(values={"s": pd.Series({"A": 100, "B": 120})}, show=False)["values"]["s"]["sha256"]
            == _h30('{"A":100,"B":120}')))
check("v2.12.30 (r1 S3-1): a tuple and a Series with the default index are kept as lists; a 0-d array as a number",
      _ok30(lambda: rp.run_manifest(values={"t": (12, 40)}, show=False)["values"]["t"]
            == {"value": [12, 40], "sha256": _h30("[12,40]")}
            and rp.run_manifest(values={"s": pd.Series([12, 40])}, show=False)["values"]["s"]
            == {"value": [12, 40], "sha256": _h30("[12,40]")}
            and rp.run_manifest(values={"z": np.array(12)}, show=False)["values"]["z"]
            == {"value": 12, "sha256": _h30("12")}))
for _lab30, _vals30, _where30b in (("at the top", {1: 5, "1": 6}, "values has two names"),
                                   ("inside a dict", {"a": {1: 5, "1": 6}}, "values['a'] has two names")):
    _m30 = _err30(lambda: rp.run_manifest(values=_vals30, show=False))
    check(f"v2.12.30 (r1 S3-2): two names that are the same as text {_lab30} are the skill's ValueError",
          _m30 is not None and _where30b in _m30 and "the same as text" in _m30, _m30)
_m30 = _err30(lambda: rp.run_manifest(values={"x": None}, show=False))
check("v2.12.30 (r1 S3-2): the message for a value of values= that is not a number names its type in backticks",
      _m30 is not None and "not of type `NoneType`" in _m30, _m30)
check("v2.12.30 (r1 S3-3): the type is kept: 12 and 12.0 are recorded as given, with the hashes of '12' and '12.0'",
      _ok30(lambda: rp.run_manifest(values={"v": 12}, show=False)["values"]["v"]["sha256"] == _h30("12")
            and rp.run_manifest(values={"v": 12.0}, show=False)["values"]["v"] == {"value": 12.0, "sha256": _h30("12.0")}))
_l30, _lo30 = quiet(rp.run_manifest, values={"long": list(range(40))})
_line30 = [l for l in _lo30.splitlines() if l.startswith("  values long: ")]
check("v2.12.30 (r1 S3-6): a long value is shortened in the printed line (at most 60 characters, with '...'), not in the "
      "manifest",
      _ok30(lambda: len(_line30) == 1 and "..." in _line30[0]
            and len(_line30[0].split("  values long: ", 1)[1].split(", sha256 ")[0]) <= 60
            and _l30["values"]["long"]["value"] == list(range(40))), _line30)

# cross_check: the case of the v2.12.28 validation (the two checks disagree with each other, each within 1 SE of the
# headline number). Distances worked here: -1.12126 - (-1.155) = 0.03374, 0.03374 / 0.06127 = 0.551;
# -1.2135 - (-1.155) = -0.0585, -0.0585 / 0.06127 = -0.955.
_cc30, _co30 = quiet(rp.cross_check, {"FE principal": -1.155, "FD": -1.12126, "DML": -1.2135}, se=0.06127,
                     label="elasticity")
_where30 = ("the spread is between DML and FD; distance to the first route (FE principal): FD +0.03374 (+0.55 SE), "
            "DML -0.0585 (-0.95 SE)")
check("v2.12.30: with three routes the pair that makes the spread is returned (smallest, largest), here two routes "
      "that are not the first", _ok30(lambda: _cc30["spread_pair"] == ("DML", "FD")), _cc30.get("spread_pair"))
check("v2.12.30: to_first is each route minus the first (0, +0.03374, -0.0585), named by label",
      _ok30(lambda: list(_cc30["to_first"].index) == ["FE principal", "FD", "DML"]
            and np.allclose(_cc30["to_first"].to_numpy(), [0.0, 0.03374, -0.0585], rtol=0, atol=1e-12)
            and _cc30["to_first"].name == "elasticity"), _cc30.get("to_first"))
check("v2.12.30: the printed line under the check names the pair and gives each distance, in SE with se",
      _ok30(lambda: "  " + _where30 in _co30.splitlines()), _co30)
check("v2.12.30: the routes_disagree message ends with the same pair and distances",
      _ok30(lambda: _cc30["warnings"][0]["message"].endswith("(spread 0.09224, required within 1 SE (0.06127); "
                                                              + _where30 + ")")), _cc30.get("warnings"))
check("v2.12.30: what cross_check decides did not change (disagree, method, not null, not weak)",
      _ok30(lambda: (_cc30["agree"], _cc30["kind"], _cc30["null"], _cc30["weak"]) == (False, "method", False, False)))
_c4, _c4o = quiet(rp.cross_check, {"a": 2.0, "b": 1.0, "c": 1.5, "d": 1.9}, se=10.0)
check("v2.12.30: with four routes that agree the line still names the pair (b, a) and the distances, first at the top",
      _ok30(lambda: _c4["spread_pair"] == ("b", "a") and _c4["agree"] is True
            and "  the spread is between b and a; distance to the first route (a): b -1 (-0.10 SE), c -0.5 (-0.05 SE), "
                "d -0.1 (-0.01 SE)" in _c4o.splitlines()), _c4o)
_ci30, _cio30 = quiet(rp.cross_check, {"a": 1.0, "b": 1.0, "c": 1.2})
check("v2.12.30: without se (implementation check) the distances are given without SE",
      _ok30(lambda: "  the spread is between a and c; distance to the first route (a): b +0, c +0.2" in _cio30.splitlines()
            and "SE)" not in _cio30.split("WARNING")[0]), _cio30)
_cn30 = rp.cross_check({"a": np.nan, "b": 1.0, "c": 2.0, "d": 4.0}, se=1.0, show=False)
check("v2.12.30: a route with no number is dropped before the first route is taken (b is the first), and the line "
      "says that the first route had no number (r1 S3-4)",
      _ok30(lambda: list(_cn30["to_first"].index) == ["b", "c", "d"] and _cn30["to_first"].tolist() == [0.0, 1.0, 3.0]
            and "the first route (a) has no number; distance to the first route with one (b): c +1 (+1.00 SE), "
                "d +3 (+3.00 SE)" in _cn30["warnings"][0]["message"]))
_cn2 = rp.cross_check({"a": np.nan, "b": 1.0, "c": 1.5}, se=0.2, show=False)
_cn2r = rp.cross_check({"b": 1.0, "c": 1.5}, se=0.2, show=False)
check("v2.12.30 (r1 S3-6): three routes with one NaN are two routes: the message is the one of the two routes, with no "
      "pair and no distances",
      _ok30(lambda: _cn2["warnings"][0]["message"] == _cn2r["warnings"][0]["message"]
            and "distance" not in _cn2["warnings"][0]["message"]))
_ct30 = rp.cross_check({"a": 1.0, "b": 1.4, "c": 1.2}, se=0.1, tol_se=2.0, show=False)
check("v2.12.30 (r1 S3-6): the distances in SE are divided by se, not by tol_se * se (tol_se 2: +0.4 is +4.00 SE)",
      _ok30(lambda: "distance to the first route (a): b +0.4 (+4.00 SE), c +0.2 (+2.00 SE)"
            in _ct30["warnings"][0]["message"]))
check("v2.12.30 (r1 S3-6): with se = 0 the check is of the implementation and the distances carry no SE",
      _ok30(lambda: (lambda r: r["kind"] == "implementation" and "distance to the first route (a): b +0.3, c +0.2"
                     in r["warnings"][0]["message"] and "SE)" not in r["warnings"][0]["message"])(
          rp.cross_check({"a": 1.0, "b": 1.3, "c": 1.2}, se=0.0, show=False))))
_cy30 = rp.cross_check({"a": 1.0, "b": 1.3, "c": 1.3}, se=0.1, show=False)
check("v2.12.30 (r1 S3-6): on a tie the first route in order is named (b, not c, for the largest)",
      _ok30(lambda: _cy30["spread_pair"] == ("a", "b") and "the spread is between a and b;"
            in _cy30["warnings"][0]["message"]))
_ce30, _ceo30 = quiet(rp.cross_check, {"a": 1.0, "b": 1.0, "c": 1.0}, se=0.1)
check("v2.12.30 (r1 S3-5): with three equal routes there is no pair (None), and the line says that the routes are equal",
      _ok30(lambda: _ce30["spread_pair"] is None and "  the routes are equal; distance to the first route (a): b +0 "
            "(+0.00 SE), c +0 (+0.00 SE)" in _ceo30.splitlines() and "between a and a" not in _ceo30), _ceo30)
_c2, _c2o = quiet(rp.cross_check, {"OLS": 1.0, "robust": 1.3}, se=0.2)
check("v2.12.30: with two routes the output is as before (the line, then the finding; no line of distances) and the "
      "message has no pair", _ok30(lambda: _c2o.splitlines()[:2] == [
          "", "Independent check (different methods) of the estimate: OLS 1, robust 1.3 → DISAGREE (within 1 SE (0.2); "
              "spread 0.3)"]
          and "distance to the first route" not in _c2o and "spread is between" not in _c2o
          and _c2["warnings"][0]["message"].endswith("(spread 0.3, required within 1 SE (0.2))")
          and _c2["spread_pair"] == ("OLS", "robust") and _c2["to_first"].iloc[0] == 0.0
          and abs(_c2["to_first"].iloc[1] - 0.3) < 1e-12), _c2o)
_c1 = rp.cross_check({"only": 1.0}, se=0.1, show=False)
check("v2.12.30: with one route spread_pair and to_first are None (the keys are there, nothing was checked)",
      _ok30(lambda: _c1["spread_pair"] is None and _c1["to_first"] is None and _c1["agree"] is None))
rp._QUIET_SHOWN.clear()
_cq30, _cqo30 = quiet(rp.cross_check, {"FE principal": -1.155, "FD": -1.12126, "DML": -1.2135}, se=0.06127,
                      label="elasticity", show=False)
check("v2.12.30: with show=False the finding printed in full carries the pair and the distances",
      _ok30(lambda: _cqo30.splitlines()[0] == "  cross_check (show=False): 1 finding(s): routes_disagree"
            and any(l.endswith(_where30 + ")") for l in _cqo30.splitlines())
            and "  " + _where30 not in _cqo30.splitlines()), _cqo30)
rp._QUIET_SHOWN.clear()

sys.stdout = _STDOUT          # at exit Python flushes the stream sys.stdout names: the real one again
say(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
