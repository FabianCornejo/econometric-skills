"""v2.12.18: estimation.mle by cluster gives no standard error to a parameter of single clusters; emm and
indirect_inference carry what was measured; gmm names what it takes as hac_lags and notes an interval past a bound: the
release's own checks.

The functions are tested in the files of their module (T4): tests/test_estimation.py, section "v2.12.18", and
tests/test_estimation_simulated_edges.py. This file holds what belongs to the release: the version, the CHANGELOG entry
with each measured number once (the measurements are in claude/scripts/v21218 of the development repository), the
constant, the sentences that carry measured numbers in the docstrings, the rules and the reference, the VALIDATION.md
row, and that SKILL.md is the one of v2.12.17 (no routing round).

Run from the repository root:  python3 tests/test_v21218.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import estimation as est  # noqa: E402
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
entry = cl.split("## v2.12.18 — ", 1)[1].split("\n## v2.12.17 — ", 1)[0] if "## v2.12.18 — " in cl else ""
check("version 2.12.18 or later in reporting.py and the marketplace; the v2.12.18 entry of the CHANGELOG exists, before "
      "v2.12.17's, with no placeholder left in it",
      tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 18)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 18) and entry != "" and "@@" not in entry
      and cl.index("## v2.12.18 — ") < cl.index("## v2.12.17 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("0.071, 0.060 and 0.020 against a spread of the estimates of 0.210, 0.320 and 0.054",
       "the 95% interval covered 47%, 29% and 51%", "it covered 94.5%, 93.5% and 94.9%",
       "1.8e-10 at most", "2.5e-3 at least", "0.07 at least without within-cluster correlation",
       "9.1e-14 to 6.4e-3", "1,520 fits on GitHub Actions, none failed",
       "covered 83% (n 1,000), 87% (n 2,000) and 90% (n 20,000;", "82% with it and 84% without, 86% and 87%, 92% and 86%",
       "-0.099, -0.103, -0.101 at n 1,000", "from the true ones: -0.100", "correlation 0.23, 0.40, 0.77",
       "0.85 to 1.21 of the spread", "0.58 to 0.92 with the outer product", "1,000 samples per cell, 24 cells",
       "the 95% interval covered 93% to 96%", "0.96 to 1.04 of the spread of the estimates", "J rejected 3.8% to 6.6% at 5%",
       "here 1.018 and 6.1%, and 0.971 and 5.0% with n 2,000", "60% to 70% of the time",
       # review r1: the numbers behind the sentences that said more than was measured
       "6 of them without a standard error", "54 of 60 samples", "70% against 92% and 72% against 99%",
       "67%, 67% and 75% against 97%, 97% and 100%", "J rejected 5.5% (1,311 of 24,000)", "covered 94.0%",
       "ratio 4.6e-7", "a standard error of 1e-4 against a spread of 0.2",
       # review r2: the other numbers and sentences the fixes added
       "73% against 92% and 81% against 94%", "74% against 89% and 72% against 97%", "the interval covered 94.6%",
       "0.86 to 0.90 against a true 0.90", "92%, 76% and 82%", "7,524 of 8,000", "0.065 with a slope in the model",
       "kept numbers for 3 of 8 effects", "a standard error of 0.0346 for 0.0364",
       "raises a ValueError; a categorical label with unused categories gives the number of clusters that have rows",
       "With these exceptions, estimates, standard errors, J and every other number are the same as in v2.12.17",
       # review r3: sentences and numbers the second round of fixes added
       "6 clusters counted for 4", "180 searches from ordinary starts ended at a step of about 2e-9 or less",
       "is no longer counted as a cluster", "a constant function then gets the warning \"is zero or negative\"",
       "in 1,253 fits that did not converge", "as in the rule of `diagnostics.newey_west_lags`",
       "gives an infinite standard error with no warning to those that do",
       "A label written as a tuple with a missing component")
check("CHANGELOG v2.12.18: each of these numbers and sentences is there once (48 phrases; not every sentence of the "
      "entry is read)", missing(entry, _cw) == [], missing(entry, _cw))
check("CHANGELOG v2.12.18 has the sections 'What changes for a script written before', 'Levels in `VALIDATION.md` after "
      "this release', 'Checks' and 'Not done (backlog)', and says that no warning was added to emm",
      missing(entry, ("**What changes for a script written before:**", "**Levels in `VALIDATION.md` after this release**",
                      "**Checks:**", "**Not done (backlog):**", "so no warning was added")) == [], entry[:200])
check("the cut of the rule is 1e-6 and the comment above it carries the two measured sides",
      est.CLUSTER_OWN_RATIO == 1e-6
      and missing(read("econometrics/scripts/estimation.py"),
                  ("cluster fixed effects in converged fits 1.8e-10", "CLUSTER_OWN_RATIO = 1e-6")) == [],
      est.CLUSTER_OWN_RATIO)
_dm = flat(est.mle.__doc__)
check("mle's docstring says what cov_type='cluster' does with a parameter of single clusters, with the measured coverage",
      missing(_dm, ("a parameter whose scores add to zero within every cluster", "NaN in the table and in its rows and "
                    "columns of \"cov\"", "the 95% interval covered 29% to 51% in three designs, 200 samples each, "
                    "against 94% to 95% with \"hessian\"",
                    # review r2: the sentences added after the first review
                    "delta_method on a function of the others only still has its standard error",
                    "One cluster gives no standard error at all, and a missing label in `cluster` is refused",
                    "searches from ordinary starts end far inside the limit")) == []
      and missing(flat(est.delta_method.__doc__),
                  ("makes NaN only the functions whose derivative with respect to that parameter is not zero",
                   "counts as not using it", "is symmetric around it (a kink or an extremum there)",
                   "an infinite variance still makes NaN the functions that do not use that parameter (0 x inf), and "
                   "gives an infinite standard error with no warning to those that do")) == [], _dm[:300])
_de = flat(est.emm.__doc__)
check("emm's docstring: the numbers of v2.12.1 that other tests read are still there, the median standard error is "
      "called a median against a standard deviation, and the per-sample numbers of v2.12.18 are there once each",
      missing(_de, ("77% to 87%", "67% to 80%", "90% to 97%", "was not established", "a median against a standard deviation",
                    "82% of the samples with the warning about the scores and 84% of those without at n = 1000, 86% and "
                    "87% at n = 2000, 92% and 86% at n = 20000", "-0.099, -0.103 and -0.101 at n = 1000",
                    "from the true ones: -0.100", "correlation 0.23, 0.40 and 0.77",
                    "165 of 198 and 173 of 200 samples", "54 of 60, which alone does not establish a shortfall")) == []
      # v2.12.20 removed "there is no function for it yet, so write the loop and say so" (sim_bootstrap is that
      # function; test_v21220.py checks that the sentence is gone)
      and "about half the spread" not in _de, missing(_de, ("a median against a standard deviation",)))
_di = flat(est.indirect_inference.__doc__)
check("indirect_inference's docstring carries the measurement from the size of the warning up",
      missing(_di, ("covered 93% to 96%", "0.96 to 1.04 of the spread of the estimates", "3.8% to 6.6% at 5%",
                    "B at the size of the warning, twice it and 1000", "over the 24 cells J rejected 5.5%",
                    "the interval covered 94.0% with a mean standard error 0.97 of the spread")) == []
      and "within the simulation error (v2.12.18" not in _di, _di[:200])
_dg = flat(est.gmm.__doc__)
check("gmm's docstring says that hac_lags is a number only and names the notice for an interval past a bound",
      missing(_dg, ('the rules "auto" and "andrews" of emm and indirect_inference do not exist here',
                    "an interval that passes a bound the estimate is not near (a notice, v2.12.18")) == [], _dg[:200])
ir = read("econometrics/references/interpretation-rules.md")
sec = ir.split("## Rules added in v2.12.18\n", 1)[1].split("\n## ", 1)[0] if "## Rules added in v2.12.18\n" in ir else ""
check("interpretation-rules.md has the section of v2.12.18, before v2.12.17's, with its three rules and their numbers",
      sec != "" and ir.index("## Rules added in v2.12.18\n") < ir.index("## Rules added in v2.12.17\n")
      and sec.count("\n- **") + sec.startswith("\n- **") + sec.lstrip().startswith("- **") >= 3
      and missing(sec, ("the 95% interval covered 29% to 51%, against 94% to 95% with `cov_type=\"hessian\"`",
                        "covered 83%, 87% and 90% with 1,000, 2,000 and 20,000 observations",
                        "J rejected 3% to 8%", "there is no function for that loop yet",
                        "`gmm` refuses a name", "Report the number used and that reason",
                        # review r1: the fact, the effect of interest, the bound on the lags
                        "a parameter fixed by a constraint that holds inside every cluster",
                        "say that this fit has no cluster-robust inference for it",
                        "keep them few relative to n", "4 (n / 100)^(2/9), `diagnostics.newey_west_lags(n)`",
                        "`gmm` has no check that the lags are enough for the standard errors (in `emm` and `indirect_inference` "
                        "the warning about serially correlated scores names the lags and is checked again after each "
                        "change)")) == []
      and "stop changing" not in sec and "belongs to single clusters" not in sec, sec[:300])
th = read("econometrics/references/estimation-theory.md")
check("estimation-theory.md: section 1 says why a parameter of single clusters has no clustered standard error, with the "
      "two sides of the cut; section 9.1 has the per-sample numbers of emm, before section 9.2",
      missing(th, ("1.8e-10 at most for cluster effects in converged fits, 2.5e-3 at least for common parameters",
                   "|x̄_g| times the slope's standard error: 0.06 to 0.07 against a spread of 0.21 to 0.32",
                   "82% and 84%, 86% and 87%, 92% and 86%: the warning does not separate the intervals that miss")) == []
      and th.index("the warning does not separate the intervals that miss") < th.index("### 9.2 Matching statistics"),
      missing(th, ("1.8e-10 at most for cluster effects in converged fits, 2.5e-3 at least for common parameters",)))
va = read("VALIDATION.md")
row = next((ln for ln in va.splitlines() if ln.startswith("| `estimation.mle` |")), "")
check("VALIDATION.md: the row of estimation.mle is level A and names the reference and the check of v2.12.18",
      row.startswith("| `estimation.mle` | A |") and "the within estimator of least squares with its cluster-robust variance" in row
      and "test_estimation.py: v2.12.18 mle, cluster means and a common slope" in row, row[:120])
te = read("tests/test_estimation.py")
check("the check named in that row exists in tests/test_estimation.py",
      te.count('check("v2.12.18 mle, cluster means and a common slope') == 1)
# changed in v2.12.19: the count is read from the newest entry that declares one (the entry of v2.12.18 against the
# current README held only while v2.12.18 was the last version)
_n = cl.split("**Checks:** ", 1)[1].split(" in ", 1)[0] if "**Checks:** " in cl else "?"
check("the count of checks of the newest CHANGELOG entry is the one of the README and of the marketplace",
      _n.isdigit() and f"**{_n} checks**" in read("README.md") and f"{_n} tested checks" in mk["description"], _n)
# no routing round: SKILL.md is byte for byte (line ends apart) the file of v2.12.17
_sk = hashlib.sha256(read("econometrics/SKILL.md").replace("\r\n", "\n").encode("utf-8")).hexdigest()
if tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) == (2, 12, 18):
    check("SKILL.md is the file of v2.12.17 (SHA-256 with line ends normalized): the description and the routing did "
          "not change in this version", _sk == "a3fb1bcc5db7ceecff9d507e168484e054fca4c3b4bf8486b648c72f0c4b793e", _sk)
else:
    print("SKIP the SKILL.md check: it holds only while 2.12.18 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
