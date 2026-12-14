"""v2.12.10: version, CHANGELOG and counts; the docstring sentences of this release (each says what the code already
does, and its numbers come from the measurements in the CHANGELOG entry); SKILL.md unchanged since v2.12.9.

The checks of the 25 functions are in the module files (tests/test_backtest.py, test_dependence.py,
test_diagnostics.py, test_finance_empirics.py, test_forecasting.py, test_reporting.py, test_regimes.py, test_causal.py).
That the code changed only in docstrings was checked on the release's diff (abstract syntax trees without docstrings,
claude/scripts/v21210/sem_mudanca.py in the development notes), not here: ast.dump differs between Python versions.

Run from the repository root:  python3 tests/test_v21210.py
"""
import inspect
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401
import dependence  # noqa: E402
import forecasting  # noqa: E402
import diagnostics  # noqa: E402
import finance_empirics  # noqa: E402
import regimes  # noqa: E402
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8").replace("\r\n", "\n")


# ------------------------------------------------------------------ 1. version, CHANGELOG, counts
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
title = "## v2.12.10 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)] if title in ch else ""
vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.12.10 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.12.10 CHANGELOG entry "
      "comes before v2.12.9",
      vt(reporting.SKILL_VERSION) >= (2, 12, 10) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.12.9 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("no placeholder left in the entry, the README or the marketplace; the entry gives its count of checks and files",
      "PLACEHOLDER" not in e + read("README.md") + read(".claude-plugin/marketplace.json") and bool(n_ch), e[-300:])
check("README and marketplace give the same number of checks, at least the one this entry states (more than v2.12.9's)",
      bool(n_mk and n_rd and n_ch) and n_mk.group(1) == n_rd.group(1) and int(n_rd.group(1)) >= int(n_ch.group(1)) > 5881,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.group(1)))
n_files = len(list((ROOT / "tests").glob("test_*.py")))
check("the entry names test_v21210.py and the two new module files, and its file count is not above the number of "
      "test files", all(f"`{f}`" in e for f in ("test_v21210.py", "test_regimes.py", "test_causal.py"))
      and bool(n_ch) and int(n_ch.group(2)) <= n_files, (n_ch and n_ch.group(2), n_files))
check("the entry says the one behaviour change (empirical_tail_dependence with missing values, review r1 S1-1), no "
      "routing round, and lists what the tests and the review found and left unchanged",
      "One behaviour change" in e and "no routing round" in e and "**Not changed" in e and "se_note" in e
      and "infinite Sharpe" in e and "drops the pairs with a missing value" in e and "**Independent review r1 of v2.12.10**" in e
      and "**Independent review r2 of v2.12.10**" in e and "a pair (−inf, −inf) counts in the lower tail" in e
      and "`hac_lags=0`" not in e.split("**Not changed")[1].split("\n- **")[0])
lv = re.search(r"\*\*Levels in `VALIDATION.md` after this release\*\* \((\d+)\): A replicated against a fixed "
               r"reference: (\d+); B known truth: (\d+); C execution only: (\d+); D no test: (\d+)", e)
vm = re.search(r"(\d+) public functions: level A (\d+), level B (\d+), level C (\d+), level D (\d+)\.", read("VALIDATION.md"))
check("the entry's levels are those VALIDATION.md had in this release (A 149, B 150, C 9, D 7 of 315)",
      bool(lv) and lv.groups() == ("315", "149", "150", "9", "7") and bool(vm), lv and lv.groups())

# ------------------------------------------------------------------ 2. SKILL.md unchanged since v2.12.9
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.9")
import hashlib  # noqa: E402
check("SKILL.md minus the documented pairs of later versions is the v2.12.9 file, byte for byte (this release adds "
      "none)", not bad and hashlib.sha256(undone.encode("utf-8")).hexdigest()
      == "985ab05f05e8074e75f9eb7b8f7b044223c495f3603e55a095bfff20ec817f46", bad)

# ------------------------------------------------------------------ 3. the docstring sentences
doc = lambda f: " ".join(inspect.getdoc(f).split())  # noqa: E731
sent = {
    reporting.rescale_hint: ["the rule is on |coef| alone, not on |coef × SD(x)|", "k = round(-log10 |coef|)",
                             '"effect_of_1sd" is coef × SD(x) (ddof 1)'],
    finance_empirics.shrink_cov: ["divided by n, not n - 1", "(1.3% with n = 80; v2.12.10)",
                                  'attrs["shrinkage"] is the weight on it'],
    diagnostics.compare_standard_errors: ["classical p-values from t(n - k), HC3 and HAC from the normal",
                                          "no small-sample factor n/(n - k)", "1.3% with n = 120 and k = 3",
                                          "hac_lags=None or 0 gives no HAC column", "that is White's HC0"],
    dependence.mutual_information_matrix: ["the coefficient is 0 in about half the samples",
                                           "in 2000 samples of independent normals it averaged about 0.10 with n = 500 and 0.07 with n = 2000",
                                           "5% of samples were above about 0.32 and 0.23", "A small value is not evidence of dependence",
                                           "Rows with a NaN in any column are dropped first"],
    dependence.distance_correlation: ["V-statistic", "does not change with the units of x or y",
                                      "subsample of 5000 pairs drawn with a fixed seed (0)"],
    regimes.regime_features: ["ret_20 and vol_ratio use fixed windows that do not follow vol_window",
                              "the first row is the max(61, vol_window + 1, trend_window)-th price (the 61st with the defaults)",
                              "rows with NaN or +-inf anywhere", "are dropped too, without a warning",
                              "(a zero or missing price; 60 days without a price change, where vol_ratio is 0/0)",
                              "removes every row whose windows contain it (61 rows with the defaults)",
                              "vol_window must be at least 2"],
    dependence.empirical_tail_dependence: ["Pairs where x or y is NaN are dropped first, as fit_copulas does",
                                           "+-inf are kept and rank first or last",
                                           "a pair (-inf, -inf) counts in the lower tail",
                                           "floor(q(n + 1))/(nq) and (n - floor((1 - q)(n + 1)))/(nq)",
                                           "1.05 and 0 with n = 19 and q = 0.05", "a one-column array works"],
}
sent[forecasting.rolling_origin] = ["With a window every origin is re-estimated, and refit_every is ignored"]
miss = [(f.__name__, s_) for f, ss in sent.items() for s_ in ss if s_ not in doc(f)]
check("the docstrings of this release carry their sentences and numbers (six, the docstring of "
      "empirical_tail_dependence and the line of rolling_origin)", not miss, miss)
check("the mutual information and regime_features docstrings no longer carry the numbers and the sentence review r1 "
      "found without a log or false (0.107, 0.077, 'the first row is the 61st price')",
      "0.107" not in doc(dependence.mutual_information_matrix) and "0.077" not in doc(dependence.mutual_information_matrix)
      and "the first row is the 61st price" not in doc(regimes.regime_features))
check("rescale_hint's docstring no longer says the rule is on |coef × SD(x)| (the v2.12.9 sentence)",
      "brings |coef × SD(x)| to a readable range" not in doc(reporting.rescale_hint))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if sum(ok) == len(ok) else 1)
