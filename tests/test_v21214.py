"""v2.12.14: risk.var_garch (the fitted distribution's quantile, several starts per refit, convergence read) and
risk.dq_test (p simulated under H0, the rank as df): the texts, the version and the rest of the package.

The functions are tested in tests/test_risk.py and tests/test_volatility.py (T4: tests by module). This file holds the
checks that belong to the release: every measured number written in a docstring, a rule, a reference or the CHANGELOG is
there once (the measurements are in claude/scripts/v21214 of the development repository), the three filters of
tests/test_volatility.py that failed with arch 8.0 ask for the "WARNING" prefix, the CI has its arch 8.0 job, and while
2.12.14 is the current version every other file of econometrics/ equals v2.12.13's (SKILL.md included: no routing round).

Run from the repository root:  python3 tests/test_v21214.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402
import risk  # noqa: E402
import volatility as vol  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def once(text, words):
    return [w for w in words if text.count(w) != 1]


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.14 — ", 1)[1].split("\n## v2.12.13 — ", 1)[0] if "## v2.12.14 — " in cl else ""
check("version 2.12.14 or later in reporting.py and the marketplace; the v2.12.14 entry of the CHANGELOG exists, before "
      "v2.12.13's", tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 14)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 14) and entry != ""
      and cl.index("## v2.12.14 — ") < cl.index("## v2.12.13 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("250 violations against 173", "a VaR 12% lower, an ES 27% lower", "gave 398 (VaR 30% lower, ES 41% lower)",
       "gave 265", "in 56 windows", "36 of the 800", "14 of the 800", "none of the 800 of 1,000", "up to 140%",
       "517 of 48,000 days", "559 against 562", "in 2 windows", "the 2,352 windows", "left 11", "2.1 to 2.9 times",
       "8% to 40% of windows", "0 to 33 of 100", "4.9% to 17.5%", "9.4% at the 1% level", "999 null draws",
       "3.1% to 6.4%", "4.0% to 5.8%", "3.97% against 4%", "34% with 500 days and 62% with 1,000", "60% and 80%",
       "6 where the rank is 5", "18 at this release", "16 of 1,380 refits", "4.7% to 5.9%", "7.4% to 7.9%",
       "no S1, 2 S2, 9 S3", "four starts at the first refit", "95% against 25%", "97% against 23%", "A replicated against a fixed "
       "reference: 151; B known truth: 148")
check("the CHANGELOG entry gives the measured numbers, each once (the quantile, the starts, the convergence, the DQ's "
      "size and power, the levels)", once(entry, _cw) == [] and entry.count("10.0%") == 2, once(entry, _cw))
vdoc = " ".join(risk.var_garch.__doc__.split())
_vw = ("dist (v2.12.14)", "250 violations against 173", "a VaR 12% lower and an "
       "ES 27% lower", "gave 398 (VaR 30% lower, ES 41% lower)", "gave 265 (VaR 12% lower)", "Several starts (v2.12.14",
       "tried in 56 (36 of the 800", "14 of the 800", "none of the 800 of 1,000", "up to 140%", "517 of 48,000 days",
       "559 against 562", "now 2 stayed more than 0.05 below", "16 of 1,380 refits and the one start in 50",
       "four starts at the first refit, five after", "0 of 540 refits failed", "the 2,352 windows", "left 11", "2.1 to 2.9 times as long",
       "no look-ahead), but it makes a refit depend on the one before", "Convergence (v2.12.14)",
       "8% to 40% of windows", "0 to 33 of 100", "show=True prints the findings")
check("var_garch's docstring: the returns block with attrs, the fitted distribution's quantile with the measured "
      "violations, the five starts with their measurement and cost, the dependence on the previous refit, convergence",
      once(vdoc, _vw) == [] and "__" not in vdoc and 'attrs["warnings"] list of dicts' in vdoc
      and 'attrs["used"] dict with keys' in vdoc, once(vdoc, _vw))
ddoc = " ".join(risk.dq_test.__doc__.split())
_dw = ('["DQ", "df", "p_dq", "p_dq_chi2", "n", "lags", "n_sim", "seed", "warnings"]', "p_dq (v2.12.14) is simulated "
       "under H0", "(1 + the number of draws with a DQ at least as large) / (n_sim + 1)", "4.9% to 17.5%",
       "10.0% with 250 days at alpha 1%", "3.1% to 6.4%", "4.0% to 5.8%", "4.7% to 5.9%", "7.4% to 7.9%",
       "until n_sim draws are testable", "3.2% to 4.5%", "where it is exact",
       "is an approximation", "34% (n 500) and 62% (n 1000)", "60% and 80%", "up to 0.28 s with n 2500",
       "p_dq and p_dq_chi2 are NaN")
check("dq_test's docstring: the keys, the simulated p and its formula, the measured sizes of the chi2 p and of the "
      "simulated p, where it is exact and where an approximation, the power, the cost, the NaN case",
      once(ddoc, _dw) == [] and "__" not in ddoc, once(ddoc, _dw))
check("the scale WARNING of var_garch carries its measured number, and the module header names the two changes",
      "can still be another optimum; v2.12.14)" in Path(risk.__file__).read_text(encoding="utf-8")
      and risk._SCALE_OK == (0.8, 30.0) and risk._SCALE_FAR == (0.1, 100.0)
      and "several starts per refit and convergence read, v2.12.14" in risk.__doc__
      and "p simulated under H0 (v2.12.14)" in risk.__doc__)
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.12.14\n", 1)[1].split("\n## ", 1)[0] if "## Rules added in v2.12.14\n" in ir else ""
_iw = ("**A GARCH VaR uses the quantile of the distribution that was fitted.**", "12% too low", "30% too low",
       "(ES 41% too low; 398 violations in 15,000 days where 150 were expected)", "is not to be used: compute it again",
       "**Days without a VaR are reported, not filled.**", "0 to 33 of 100", "**A short window can have two optima.**",
       "4.5% and 1.8% of windows", "up to 140%", "559 against 562", "2.1 to 2.9 times",
       "**Quote the DQ test by `p_dq`, which is simulated under H0 since v2.12.14.**", "17.5% with 500",
       "9.4% at the 1% level", "3.1% to 6.4%", "34% with 500 days and 62% with 1,000, against 60% and 80%",
       "is checked again before it is repeated", "5 degrees of freedom, not 6", "16 of 1,380 refits",
       "11% to 28% of 500-day samples", "says how many in a NOTICE")
check("interpretation-rules.md has the section of v2.12.14 with its four rules and their numbers, each once",
      once(sec, _iw) == [] and ir.count("## Rules added in v2.12.14\n") == 1, once(sec, _iw))
rv = read("econometrics/references/risk-var.md")
check("risk-var.md no longer says the returns are scaled by 100, says how the scale is chosen and what v2.12.14 changed "
      "in var_garch, and gives the DQ's power measured with the simulated p (95% vs 25%, not 97% vs 23%)",
      "scaled by 100 internally" not in rv and rv.count("the power of ten that puts each window's SD in [1, 10)") == 1
      and rv.count("95% vs 25%") == 1 and "97% vs 23%" not in rv and rv.count("`p_dq_chi2`") == 1
      and rv.count("a VaR 12% to 30% too low") == 1 and rv.count("11% to 28% of 500-day samples") == 1)
va = read("VALIDATION.md")
rows = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[1:-1]] for ln in va.split("\n")
        if ln.startswith("| `risk.var_garch`") or ln.startswith("| `risk.dq_test`")}
check("VALIDATION.md: var_garch and dq_test are level A with their references written in the test and cite "
      "test_risk.py; its CHANGELOG entry counts 151 A and 148 B",
      len(rows) == 2 and all(r[1] == "A" and len(r) == 7 and "test_risk.py" in r[5] and "v2.12.14" in r[6]
                             for r in rows.values())
      # v2.12.15: the summary of VALIDATION.md is the current one; this release's counts are those of its own entry
      and "A replicated against a fixed reference: 151; B known truth: 148" in entry, rows)
tv = read("tests/test_volatility.py")
bare = re.findall(r'any\("constant-variance model" in str\(w\) for w in', tv) \
    + re.findall(r'\[str\(w\) for w in \w+\["warnings"\] if "constant-variance model" in str\(w\)\]', tv)
check("tests/test_volatility.py: no filter of warnings by 'constant-variance model' alone is left (with arch 8.0 it "
      "caught the NOTICE of the start kept below the nested model); the four ask for the WARNING prefix",
      bare == [] and tv.count('str(w).startswith("WARNING") and "constant-variance model" in str(w)') == 4, bare)
wf = read(".github/workflows/tests.yml")
check("the CI has a job with arch 8.0.0 that runs the test files importing volatility or risk",
      wf.count("\n  arch-8:\n") == 1 and wf.count('"arch==8.0.0"') == 1
      and "assert arch.__version__ == '8.0.0'" in wf and "import (volatility|risk)" in wf
      and wf.count('test "$(echo "$files" | wc -w)" -ge 17') == 1)
check("_dist_name is what garch_fit and var_garch call, and the old lower-casing is gone from garch_fit",
      "dist = _dist_name(dist)" in Path(vol.__file__).read_text(encoding="utf-8")
      and "dist = str(dist).lower()      # arch takes" not in Path(vol.__file__).read_text(encoding="utf-8")
      and "dist = _dist_name(dist)" in Path(risk.__file__).read_text(encoding="utf-8"))

# every file of econometrics/ but the five changed equals v2.12.13's (3bea259; hashed from git there, LF)
CHANGED = {"econometrics/scripts/risk.py", "econometrics/scripts/volatility.py", "econometrics/scripts/reporting.py",
           "econometrics/references/interpretation-rules.md", "econometrics/references/risk-var.md"}
if reporting.SKILL_VERSION == "2.12.14":
    import subprocess  # noqa: E402
    try:
        ls = subprocess.run(["git", "ls-files", "econometrics"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        files = [f for f in ls.stdout.split("\n") if f] if ls.returncode == 0 and ls.stdout.strip() else None
    except (OSError, subprocess.SubprocessError):
        files = None
    if files is None:
        files = [p.relative_to(ROOT).as_posix() for p in (ROOT / "econometrics").rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts and "results" not in p.parts]
    files = sorted(f for f in files if f not in CHANGED)
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode() + b"\0" + hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).digest())
    check("every file of econometrics/ but risk.py, volatility.py, reporting.py, interpretation-rules.md and risk-var.md "
          "(172) equals v2.12.13's (SKILL.md included: no routing round)",
          len(files) == 172 and h.hexdigest() == "a70099e0571499b32edc87ff7cb58e5ed6c950906f140f99f6d798dc622a1420",
          (len(files), h.hexdigest()))
else:
    print("SKIP the econometrics/ tree check: it holds only while 2.12.14 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
