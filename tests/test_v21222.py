"""v2.12.22: finance_empirics.efficient_frontier with long-only weights that are the optimum in any units: the release's
own checks.

The function is tested in the file of its module (T4): tests/test_finance_empirics.py. This file holds what belongs
to the release: the version, the CHANGELOG entry with each measured number once (the measurements are in
claude/medicoes-v2.12.22.md and claude/scripts/v21222 of the development repository), the sentences that carry
measured numbers in the docstring and in the reference, the row of VALIDATION.md with its measured difference, the R
reference files, and that SKILL.md is the one of v2.12.18 to v2.12.21 (no routing round).

Run from the repository root:  python3 tests/test_v21222.py
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import finance_empirics as fe  # noqa: E402
import reporting  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def flat(text):
    return " ".join((text or "").split())


def missing(text, words, n=1):
    return [w for w in words if text.count(w) != n]


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.22 — ", 1)[1].split("\n## v2.12.21 — ", 1)[0] if "## v2.12.22 — " in cl else ""
check("version 2.12.22 or later in reporting.py and the marketplace; the v2.12.22 entry of the CHANGELOG exists, before "
      "v2.12.21's, with no placeholder left in it",
      tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 22)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 22) and entry != "" and "@@" not in entry
      and cl.index("## v2.12.22 — ") < cl.index("## v2.12.21 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("800 covariances of 2 to 50 assets", "each in nine units",
       "had a median of 0.143 and was above 0.01 in 519 of 520 portfolios with a unique solution",
       "With annualized inputs it was above 0.01 in 215 of 520",
       "Of the 65541 frontier points the function returned (72000 were requested",
       "34994 had a volatility more than 1e-6 above the least volatility for their return",
       "in daily units 5622 of 7970 were more than 1% above",
       "more than 1e-4 off in 761 of 1292 cases in daily units and in 429 with annualized inputs",
       "a relative gap of 1e-10 or less",
       "the gap of the reference solutions was at most 1.099e-13 and that of the wrong ones (weights more than 1e-4 "
       "off) at least 1.067e-07, 5.99 orders of magnitude apart",
       "gaps of right solutions up to 5.8e-11", "0.08 and 0.51 times (annualized and daily inputs)",
       "48, 61 and 290 without one between 1e-8 and 1",
       "of 279 that were not positive semi-definite, 268 got a certificate and 14 of those were not the minimum "
       "(variance up to 1.375 times the least, by enumeration)",
       "smallest eigenvalue below −1e-10 times the largest",
       "in 5500 covariances that are positive semi-definite by construction",
       "the ratio was at most 1.326e-15, and the wrongly certified matrices had 8.733e-07 or more",
       "173 perturbed matrices of that kind were measured, and none of the 171 certified had a wrong "
       "minimum-variance portfolio (the second review judged 4731 more: none more than 6.8e-10 above the minimum)",
       "(40 of 40 in each of the three cases)", "right to 1e-11",
       "off by 2.76 in relative terms with 30 assets and 10 observations",
       "200 of 200 covariances flagged in each of three designs with fewer observations than assets (30 and 10, 100 "
       "and 60, 50 and 50)", "within 8 × n × eps of zero relative to the largest",
       "in 0.5% to 2.5% of covariances of 3 assets, half of them with a minimum variance more than 1% wrong",
       "in 120600 covariances with a repeated asset or an asset that combines others the ratio was at most 2.083 "
       "times n × eps (573 of them above 1)", "it was at least 4.504e+04",
       "290 of 300 calls with equal means and 200 of 200 with a cash column of 1e-4 in the review",
       "(600 of 600 calls)", "(200 of 200 with the cash column of 1e-4)",
       "(1500 of 1500 calls; 4857 of 4857 in the second review)",
       "(200 of 200 calls with a cash column of 0.0001234567)", "reached 9.8e3 times eps² of the largest variance",
       "peaked at 617 MB of process memory and took 3.3 s (the review measured 4071 MB with 1000 assets)",
       "141 MB and 0.2 s with 500 assets (135 MB before the call), 182 MB and 0.9 s with 1000 (165 MB before the call)",
       "in the three calls the review tried, `main` returned that asset as the minimum-variance portfolio in two",
       "(981 of 4680 minimum-variance portfolios certified)", "took 3.02 to 19.06 times the time of `main`",
       "took 0.07 to 0.43 times", "7200 of 7200 minimum-variance portfolios and 72000 of 72000 frontier points certified",
       "weights within 9.44e-16 of the enumeration (3240 cases) and tangency weights within 4.11e-15 (8028 cases)",
       "in 800 of 800 covariances; at most 6.76e-14 apart between the other units",
       "5 of 300 minimum-variance portfolios and 30 of 1800 frontier points had no certificate", "between 1e-6 and 1, 59 and 357",
       "(and 1 of 300 tangency portfolios without a certificate between 1e-6 and 1)",
       "35 of 300 minimum-variance portfolios, 55 tangency portfolios and 210 of 1800 frontier points still have no "
       "certificate",
       "in 10917 of 10917 calls", "in 5736 of them a portfolio found by brute force had a better one",
       "in 2340 of 2340 calls with `rf` 0.001 above", "in 2340 of 2340 with `rf` 0.05 above, 1035 of these with no "
       "warning at all", "a median largest absolute value of 4.12e+14",
       "took 0.277 s summed over 5 covariances, against 3.446 s on `main`",
       "(quadprog 1.5.8, R 4.6.2; `tools/r_reference/frontier_v21222_reference.R`)",
       "within 9.992e-16 of R's, and within 6.321e-09 of R's tangency portfolio found by a scan of the frontier "
       "(tolerance 1e-6)", "(scipy 1.14.1, numpy 2.1.3)")
check("CHANGELOG v2.12.22: each measured number once, in its sentence (the numbers are those of the logs in "
      "claude/scripts/v21222 of the development repository)", missing(flat(entry), _cw) == [], missing(flat(entry), _cw))
check("CHANGELOG v2.12.22: the entry names the rule of SKILL.md the function now keeps, says that SKILL.md is unchanged "
      "(no routing round), what the independent review found, what changes for a user, what was not measured or "
      "done, the checks and the levels",
      missing(flat(entry), ("\"No number from an estimator that did not converge\"", "`SKILL.md` is unchanged",
                            "**What changes for a user.**", "**Not measured, not done.**", "**Checks:**",
                            "**Inputs that give no portfolio (from the independent review).**",
                            "the closed form itself is not verified", "All three are in the backlog",
                            "**The frontier with short sales when the closed form cancels (from the second "
                            "review).**",
                            "**Levels in `VALIDATION.md` after this release**",
                            "The function no longer calls SLSQP")) == [], entry[:200])
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_rd = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
if tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) == (2, 12, 22):
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), and the number of test files is the one on disk",
          _m is not None and _rd is not None and _md is not None and _m.group(1) == _rd.group(1) == _md.group(1)
          and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py"))),
          (_m and _m.groups(), _rd and _rd.group(1), _md and _md.group(1), len(list((ROOT / "tests").glob("test_*.py")))))
else:
    print("SKIP the count of checks: it compared this entry with the current README (v2.12.23: it holds only while "
          "2.12.22 is the current version)")

_doc = flat(fe.efficient_frontier.__doc__)
check("docstring of efficient_frontier: the numbers measured on the old weights, each once, the tolerance of the "
      "certificate (the constant is 1e-10) and the two cases with no tangency portfolio",
      missing(_doc, ("a relative gap of 1e-10 or less", "(the largest error in a weight had a median of 0.14 and was "
                     "above 0.01 in 519 of 520 portfolios of 2 to 50 assets; annualized inputs, above 0.01 in 215 of "
                     "520)", "for the tangency portfolio, a bound on the Sharpe ratio",
                     "smallest eigenvalue of its correlation matrix below -1e-10 times the largest",
                     "put a riskless asset in rf, never in cov",       # v2.12.23 verifies the closed form: the
                     "cov is replaced by its symmetric part",          # sentence that it was not verified left
                     "long-only, when no asset has mu above rf; with short sales, when rf is at or above the GMV's "
                     "expected return", "a NOTICE says so whenever tangency weights are returned",
                     "With an exactly singular covariance (a repeated asset) the minimum variance is unique and the "
                     "weights are not", "Measured with volatilities up to 6 orders of magnitude apart across the "
                     "assets (1 tangency portfolio of 300 not verified at 6 orders); 8 orders apart, part of the "
                     "portfolios cannot be verified")) == []
      and fe._KKT_TOL == 1e-10 and fe._PSD_TOL == 1e-10 and not hasattr(fe, "optimize"),
      (missing(_doc, ("a relative gap of 1e-10 or less",)), fe._KKT_TOL))
_src = read("econometrics/scripts/finance_empirics.py")
check("the comments next to the two tolerances give the measured values each sits between, as in the CHANGELOG (gap: "
      "1.1e-13 and 1.07e-7, and 5.8e-11 with volatilities 6 orders apart; eigenvalue ratio: 1.33e-15 and 8.7e-7; the "
      "margin of the singular test: 2.1 and 4.5e4), and the module no longer imports scipy.optimize",
      missing(flat(_src.replace("#", " ")), (
          "_KKT_TOL = 1e-10 relative gap; measured for v2.12.22 on 800 covariances of 2 to 50 assets: reference "
          "solutions at most 1.1e-13, wrong ones at least 1.07e-7 (right ones reach 5.8e-11 with volatilities 6 orders "
          "apart)", "_PSD_TOL = 1e-10 smallest eigenvalue of the correlation matrix over the largest; measured for "
          "v2.12.22: positive semi-definite covariances at most 1.33e-15 below zero, wrongly verified ones at least "
          "8.7e-7", "_RANK_TOL = 8 times n eps: singular below it; measured for v2.12.22: collinear assets at most 2.1, "
          "covariances of full rank at least 4.5e4 (119 in the independent review, 500 assets from 501 observations)"))
      == [] and fe._RANK_TOL == 8 and "from scipy import stats\n" in _src and "optimize." not in _src
      and "import optimize" not in _src, _src.count("optimize."))
_ref = flat(read("econometrics/references/empirical-finance.md"))
check("empirical-finance.md, section 6: how the long-only weights are obtained and verified, 'converged' and "
      "'warnings', and when there is no tangency portfolio",
      missing(_ref, ("long-only (`short=False`) by an active-set quadratic programme, each portfolio returned only when "
                     "its optimality conditions hold, in any period units (v2.12.22",
                     "Read `converged` and relay every entry of `warnings`",
                     "when `cov` is not positive semi-definite (a covariance computed pair by pair on returns with "
                     "missing values can be) or, with short sales, singular (fewer observations than assets: use "
                     "`shrink_cov`)",
                     "long-only: no asset with mu above rf; with short sales: rf at or above the minimum-variance "
                     "portfolio's expected return", "Check first that rf is per period, in the units of mu")) == [],
      missing(_ref, ("Read `converged` and relay every entry of `warnings`",)))

_vr = [r for r in read("VALIDATION.md").splitlines() if r.startswith("| `finance_empirics.efficient_frontier` |")]
_vd = json.loads(read("tools/validation_diffs.json"))["functions"].get("finance_empirics.efficient_frontier", {})
check("VALIDATION.md: one row for efficient_frontier, at level A, with R's quadprog and its script as the long-only "
      "reference and the measured difference of tools/validation_diffs.json (15 comparisons in v2.12.22, more since "
      "v2.12.23, all within tolerance); "
      "tools/validation_diffs.py measures it from the test",
      len(_vr) == 1 and _vr[0].split(" | ")[1] == "A" and "R: quadprog::solve.QP (quadprog 1.5.8)" in _vr[0]
      and "tools/r_reference/frontier_v21222_reference.R" in _vr[0] and " | 6.3e-09 of 1e-06 | " in _vr[0]
      and _vd.get("comparisons", 0) >= 15 and _vd.get("all_within_tolerance") is True and _vd.get("tolerance") == 1e-06
      and '"test_finance_empirics.py": ("close", {' in read("tools/validation_diffs.py"), (_vr, _vd))
_rt = read("tools/r_reference/output/frontier_v21222_reference.txt")
_rj = json.loads(read("tools/r_reference/output/frontier_v21222_reference.json"))
_rs = read("tools/r_reference/frontier_v21222_reference.R")
check("the R reference: the .txt records R 4.6.2 and quadprog 1.5.8 and the one programme solve.QP refused (daily "
      "units); the .json has both units with five frontier points each; the script calls solve.QP and says that only "
      "numbers of the GPL package are kept",
      "R version 4.6.2" in _rt and "quadprog 1.5.8" in _rt and _rt.count("solve.QP refused the frontier point") == 1
      and "constraints are inconsistent" in _rt and _rj["annual"]["scale"] == 1 and abs(_rj["daily"]["scale"] * 252 - 1) < 1e-15
      and len(_rj["annual"]["points"]) == len(_rj["daily"]["points"]) == 5 and "solve.QP(" in _rs
      and "only the numbers it returns go to the output" in flat(_rs.replace("#", " ")), _rt[:80])
_pend = read("tests/returns_block_pending.txt").split()
check("efficient_frontier has a Returns block and left tests/returns_block_pending.txt (the list only shrinks)",
      "finance_empirics.efficient_frontier" not in _pend and "finance_empirics.shrink_cov" in _pend
      and "Returns a dict (v2.12.22: keys exact):" in fe.efficient_frontier.__doc__)
_sk = hashlib.sha256(read("econometrics/SKILL.md").replace("\r\n", "\n").encode("utf-8")).hexdigest()
if tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) == (2, 12, 22):
    check("SKILL.md is the file of v2.12.18 to v2.12.21 (SHA-256 with line ends normalized): no routing round",
          _sk == "a3fb1bcc5db7ceecff9d507e168484e054fca4c3b4bf8486b648c72f0c4b793e", _sk)
else:
    print("SKIP the SKILL.md check: it holds only while 2.12.22 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
