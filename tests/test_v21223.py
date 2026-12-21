"""v2.12.23: finance_empirics.efficient_frontier with short sales returns each closed-form portfolio only with an
estimated relative error of 5e-08 or less: the release's own checks.

The function is tested in the file of its module (T4): tests/test_finance_empirics.py. This file holds what belongs
to the release: the version, the CHANGELOG entry with each measured number once (the measurements are in
claude/medicoes-v2.12.23.md and claude/scripts/v21223 of the development repository), the sentences that carry
measured numbers in the docstring and in the reference, the row of VALIDATION.md, the R reference files, and that
SKILL.md is the one of v2.12.18 to v2.12.22 (no routing round).

Run from the repository root:  python3 tests/test_v21223.py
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
entry = cl.split("## v2.12.23 — ", 1)[1].split("\n## v2.12.22 — ", 1)[0] if "## v2.12.23 — " in cl else ""
check("version 2.12.23 or later in reporting.py and the marketplace; the v2.12.23 entry of the CHANGELOG exists, before "
      "v2.12.22's, with no placeholder left in it",
      tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 23)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 23) and entry != "" and "@@" not in entry
      and cl.index("## v2.12.23 — ") < cl.index("## v2.12.22 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("On 60840 covariances of 2 to 50 assets in nine units",
       "`main` returned 228078 portfolios with no warning, and 66219 of them were wrong by more than 1e-6",
       "40800 of 40800 frontier points were wrong, with each of eight constants",
       "16988 of 22385 frontier points were wrong",
       "997 of 4015 minimum-variance portfolios and 7415 of 20075 frontier points",
       "0 of 21600 frontier points; from about as many observations as assets, 5 of 16200",
       "10072 wrong portfolios had a residual below the largest residual of a right one",
       "among 489943 portfolios, the smallest estimate of a portfolio wrong by more than 1e-6 was 3.741e-07 "
       "(5.786e-07 on the grid where the tolerance was chosen)",
       "Of 498498 portfolios, `main` returned 420178 and the function now returns 240484, each bit for bit the one of "
       "`main`; of the 235054 with an exact reference, none is wrong by more than 1e-6 and the largest error is 7.337e-08",
       "Well-behaved covariances: 5 of 30240 portfolios", "28 of 7560; from 2n: none", "489 of 7560 (6.5%",
       "2181 of 7560 (29%", "8 orders: 2980 of 7560; 2 and 4 orders: none",
       "12 of 1260 with 2 assets and 306 of 1260 (24.3%) with 50", "none with 2 or 3 assets and 717 of 1260 (56.9%) with 50",
       "144 of the 61903 tangency portfolios returned were wrong by more than 1e-6 (the largest by 3.479e-05)",
       "none of the 33525 returned is wrong and the largest error is 6.765e-08",
       "23153 tangency portfolios that were right", "4791 designs", "wrong by 1.2388e-06",
       "4221 of 4900 have a sum of absolute weights below 100", "1352 of 3500",
       "none of 1600 is below 1e6 and the smallest is 1.42e+08", "more than 99.9% of its exact weight in the cash-like column",
       "a tangency portfolio is returned in 163 and in 55 the answer is that none exists",
       "it returns a tangency portfolio in 103 and cannot verify one in 115",
       "returned 760 tangency portfolios before the guard and refuses 218 of them now, all 218 right",
       "the second review found two more (1.17e-06)",
       "100625 frontier points returned, none above 1e-6, the largest error 8.556e-07",
       "2.65 times as long with 10 assets (0.0022 s) and 1.22 times with 1000 (0.2681 s against 0.2191 s)",
       "(300 calls of each)", "within 3.331e-15 of R's (tolerance 1e-9)", "quadprog 1.5.8, R 4.6.2")
check("CHANGELOG v2.12.23: each measured number once, in its sentence (the numbers are those of the logs in "
      "claude/scripts/v21223 of the development repository)", missing(flat(entry), _cw) == [], missing(flat(entry), _cw))
check("CHANGELOG v2.12.23: the entry says what was wrong, what does not detect it (the two measurements whose rule "
      "failed), what the function does now and that the estimate is not a bound, what is refused though right, what "
      "changes for a user, what was not measured or done, that SKILL.md is unchanged, the checks and the levels",
      missing(flat(entry), ("**What was wrong.**", "**What does not detect it (two measurements whose rule failed).**",
                            "**What the function does now.**", "It is an estimate measured against exact arithmetic, "
                            "not a bound.", "**What the independent review found, and what was done.**",
                            "`converged` True with short sales means that the estimate is within the tolerance, not "
                            "that the portfolio is proven", "**What is refused that was right (declared).**",
                            "**Long-only with an asset of zero variance.**", "**What changes for a user.**",
                            "**Not measured, not done.**", "`SKILL.md` is unchanged (no routing round)", "**Checks:**",
                            "**Levels in `VALIDATION.md` after this release**")) == [], entry[:200])
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_rd = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
if tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) == (2, 12, 23):
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), and the number of test files is the one on disk",
          _m is not None and _rd is not None and _md is not None and _m.group(1) == _rd.group(1) == _md.group(1)
          and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py"))),
          (_m and _m.groups(), _rd and _rd.group(1), _md and _md.group(1), len(list((ROOT / "tests").glob("test_*.py")))))
else:
    print("SKIP the count of checks: it holds only while 2.12.23 is the current version")

_doc = flat(fe.efficient_frontier.__doc__)
check("docstring of efficient_frontier: what 'converged' means with short sales, the estimate and its tolerance (the "
      "constant is 5e-08), that it is not a bound, the measured numbers each once, what is refused, and the "
      "zero-variance asset long-only",
      missing(_doc, ("with short sales (v2.12.23) it means that the estimated relative error of the closed form is 5e-08 "
                     "or less", "returned only if its estimated relative error is 5e-08 or less",
                     "the residual of the portfolio's first-order conditions, not below machine epsilon, times the sum "
                     "of the absolute weights, over the smallest eigenvalue of the correlation matrix",
                     "It is an estimate measured against exact rational arithmetic, not a bound",
                     "of 235054 portfolios of 2 to 50 assets that were returned and compared, none was wrong by more "
                     "than 1e-6 (in a weight or in the volatility) and the largest error was 7.3e-08",
                     "outside those designs two independent reviews found frontier points wrong by 1.2e-06",
                     "218 of 760 right tangency portfolios were refused, each with more than 99.9% in that asset",
                     "Without an asset of much lower volatility its positions are enormous",
                     "`converged` True says that the estimate is within the tolerance, not that the portfolio is proven",
                     "an input near the tolerance can be returned on one machine and refused on another",
                     "1e-09 of the largest |mu - rf| (unchecked:",
                     "144 of 61903 tangency portfolios returned were wrong by more than 1e-6, up to 3.5e-05",
                     "with 1e-09, none of 33525, largest error 6.8e-08",
                     "The frontier table starts above it",
                     "every frontier point when the returns behind cov have a constant column, such as cash",
                     "put a riskless asset in rf, never in cov",
                     "at rates that are those of the designs measured and grow with the number of assets",
                     "1.0% of the portfolios with 2 assets and 24.3% with 50 (from n + 2: none up to 10 assets, 1.7% "
                     "with 50; from 2n: none)", "none with 2 or 3 assets and 56.9% with 50, all of them frontier points",
                     "Without a minimum-variance portfolio there is no frontier and no tangency portfolio",
                     "an asset of zero variance in a positive semi-definite cov is the minimum-variance portfolio "
                     "(v2.12.23; with several, the one of largest mean), with a NOTICE")) == []
      and fe._ERR_TOL == 5e-8 and fe._TAN_TOL == 1e-9 and "the closed form itself is not verified" not in _doc,
      (missing(_doc, ("returned only if its estimated relative error is 5e-08 or less",)), fe._ERR_TOL))
_src = read("econometrics/scripts/finance_empirics.py")
check("the comment next to the tolerance of the estimate gives the measured values it sits between (wrong portfolios "
      "at least 3.7e-7, the largest error returned 7.3e-8, and what the review found outside those designs), the "
      "comment of the tangency guard gives its measurement, and the docstring of the estimate says why it has a "
      "floor of eps and that it is not a bound",
      missing(flat(_src.replace("#", " ")), (
          "_ERR_TOL = 5e-8 estimated relative error of a closed-form portfolio (`_short_error`); measured for v2.12.23 "
          "against exact rational arithmetic: portfolios wrong by more than 1e-6 had an estimate of 3.7e-7 or more "
          "(489943 portfolios of fresh seeds); the largest error among those returned was 7.3e-8. Not a bound: outside "
          "those designs two independent reviews found frontier points wrong by 1.2e-6 next to a cash-like column",
          "with 1e-12, 144 of 61903 tangency portfolios returned were wrong by more than 1e-6 (the largest by 3.5e-5); "
          "with 1e-9, none of 33525 (the largest error 6.8e-8), in 4791 designs measured against exact rational "
          "arithmetic")) == []
      and "the residual can be exactly zero in a wrong portfolio" in flat(fe._short_error.__doc__)
      and "not a bound" in flat(fe._short_error.__doc__), fe._short_error.__doc__[:120])
_ref = flat(read("econometrics/references/empirical-finance.md"))
check("empirical-finance.md, section 6: with short sales each closed-form portfolio comes with an estimated error of "
      "5e-08 or less, what gives NaN and the action; the sentences of v2.12.22 are still there",
      missing(_ref, ("with short sales (v2.12.23) each portfolio of the closed form is returned only with an estimated "
                     "relative error of 5e-08 or less (before, nothing was checked: with a cash column in the returns "
                     "every frontier point was wrong, with no warning)",
                     "whose action is to remove the cause (a nearly riskless asset goes in `rf`, not in `cov`) or use "
                     "`short=False`",
                     "Read `converged` and relay every entry of `warnings`",
                     "a riskless asset goes in `rf`, never as a constant column in the returns behind `cov`")) == [],
      missing(_ref, ("whose action is to remove the cause (a nearly riskless asset goes in `rf`, not in `cov`) or "
                     "use `short=False`",)))
_vr = [r for r in read("VALIDATION.md").splitlines() if r.startswith("| `finance_empirics.efficient_frontier` |")]
_vd = json.loads(read("tools/validation_diffs.json"))["functions"].get("finance_empirics.efficient_frontier", {})
check("VALIDATION.md: one row for efficient_frontier, at level A, with R's quadprog and its script as the reference of "
      "the short-sales branch too, and the check of this version; tools/validation_diffs.json has its 23 comparisons "
      "(8 of them of this version), all within tolerance, and tools/validation_diffs.py measures them from the test",
      len(_vr) == 1 and _vr[0].split(" | ")[1] == "A"
      and "Short sales (v2.12.23): R: quadprog::solve.QP with equality constraints only" in _vr[0]
      and "tools/r_reference/frontier_v21223_reference.R" in _vr[0] and " | 6.3e-09 of 1e-06 | " in _vr[0]
      and "test_finance_empirics.py: v2.12.23: with short sales, GMV and tangency weights equal R quadprog's" in _vr[0]
      and _vd.get("comparisons", 0) >= 23 and _vd.get("all_within_tolerance") is True
      and "\"v2.12.23: with short sales, GMV and tangency weights equal R quadprog's\"" in read("tools/validation_diffs.py"),
      (_vr, _vd))
_rt = read("tools/r_reference/output/frontier_v21223_reference.txt")
_rj = json.loads(read("tools/r_reference/output/frontier_v21223_reference.json"))
_rs = read("tools/r_reference/frontier_v21223_reference.R")
check("the R reference of the short-sales branch: the .txt records R 4.6.2 and quadprog 1.5.8; the .json has both units "
      "with the GMV, the tangency portfolio and five frontier points each, weights that sum to 1 and some of them "
      "short; the script calls solve.QP with equality constraints only and says that only numbers of the GPL package "
      "are kept",
      "R version 4.6.2" in _rt and "quadprog 1.5.8" in _rt and _rj["annual"]["scale"] == 1
      and abs(_rj["daily"]["scale"] * 252 - 1) < 1e-14
      and all(len(_rj[u]["targets"]) == len(_rj[u]["point_volatility"]) == len(_rj[u]["points"]) == 5
              and abs(sum(_rj[u]["gmv"]) - 1) < 1e-12 and abs(sum(_rj[u]["tangency"]) - 1) < 1e-12
              and min(_rj[u]["gmv"]) < 0 and min(_rj[u]["tangency"]) < -0.5 for u in ("annual", "daily"))
      and _rs.count("meq = 1)") == 2 and _rs.count("meq = 2)") == 1 and "diag(k)" not in _rs
      and "only the numbers it returns go to the output" in flat(_rs.replace("#", " ")), _rt[:80])
check("the Returns block of efficient_frontier still starts with the line of v2.12.22 (the keys did not change) and "
      "says what 'converged' means with short sales since v2.12.23; shrink_cov is still in the list of functions "
      "without a Returns block (the list only shrinks)",
      "Returns a dict (v2.12.22: keys exact):" in fe.efficient_frontier.__doc__
      and fe.efficient_frontier.__doc__.index("with short sales (v2.12.23) it means") < 2500
      and "finance_empirics.shrink_cov" in read("tests/returns_block_pending.txt").split()
      and "finance_empirics.efficient_frontier" not in read("tests/returns_block_pending.txt").split())
_sk = hashlib.sha256(read("econometrics/SKILL.md").replace("\r\n", "\n").encode("utf-8")).hexdigest()
if tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) == (2, 12, 23):
    check("SKILL.md is the file of v2.12.18 to v2.12.22 (SHA-256 with line ends normalized): no routing round",
          _sk == "a3fb1bcc5db7ceecff9d507e168484e054fca4c3b4bf8486b648c72f0c4b793e", _sk)
else:
    print("SKIP the SKILL.md check: it holds only while 2.12.23 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
