"""v2.11.3: version, CHANGELOG and the texts that state this release's rules.

The functions changed in this release are tested in files of their modules: test_setup_env_synced.py (the doctor and
workspace.py), test_estimation_units.py (mle, nls, delta_method, trinity_test), test_event_study_window.py,
test_did_sensitivity_vertices.py and test_usage_evals.py. Here: the version in its three places, the CHANGELOG entry,
the counts, and that the constants the texts quote are the ones in the code.

Run from the repository root:  python3 tests/test_v2113.py
"""
import json
import re
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401  (non-ASCII text on a Windows console)

import did_sensitivity  # noqa: E402
import estimation  # noqa: E402
import reporting  # noqa: E402
import setup_env  # noqa: E402
import workspace  # noqa: E402

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
ch = read("CHANGELOG.md")
title = "## v2.11.3 — "
i = ch.index(title) if title in ch else 0
e = ch[i:ch.index("\n## v", i + 4)]
vt = lambda v: tuple(int(x) for x in v.split("."))  # noqa: E731
check("version 2.11.3 or later in reporting.SKILL_VERSION, equal to the marketplace's; the v2.11.3 CHANGELOG entry "
      "comes before v2.11.2",
      vt(reporting.SKILL_VERSION) >= (2, 11, 3) and mk["version"] == reporting.SKILL_VERSION
      and e.startswith(title) and i < ch.index("## v2.11.2 — "), (reporting.SKILL_VERSION, mk["version"]))
n_mk = re.search(r"(\d+) tested checks", mk["description"])
n_rd = re.search(r"\*\*(\d+) checks\*\*", read("README.md"))
n_ch = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", e)
check("no placeholder left in the entry, the README or the marketplace; the entry gives its count of checks and files",
      "PLACEHOLDER" not in e + read("README.md") + read(".claude-plugin/marketplace.json") and bool(n_ch), e[-300:])
check("README and marketplace give the same number of checks, at least the one this entry states",
      bool(n_mk and n_rd and n_ch) and n_mk.group(1) == n_rd.group(1) and int(n_rd.group(1)) >= int(n_ch.group(1)) > 4745,
      (n_mk and n_mk.group(1), n_rd and n_rd.group(1), n_ch and n_ch.group(1)))
_c = e[e.index("**Checks:**"):]
new_tests = re.findall(r"`(test_\w+\.py)`", _c[_c.index("new:"):_c.index("`test_v2113.py`") + 20])
check("the entry names the six new test files and each exists",
      sorted(new_tests) == sorted(["test_setup_env_synced.py", "test_estimation_units.py", "test_event_study_window.py",
                                   "test_did_sensitivity_vertices.py", "test_usage_evals.py", "test_v2113.py"])
      and all((ROOT / "tests" / t).exists() for t in new_tests), new_tests)
check("the entry's file count is the number of tests/test_*.py when it was written, and no later release removed one",
      bool(n_ch) and len(list((ROOT / "tests").glob("test_*.py"))) >= int(n_ch.group(2)),
      (n_ch and n_ch.group(2), len(list((ROOT / "tests").glob("test_*.py")))))

# the constants the texts quote
doc = estimation.mle.__doc__
theory = read("econometrics/references/estimation-theory.md")
check("convergence thresholds: 1e-4 and 1e-3 in the code, in mle's docstring, in estimation-theory.md and in the entry",
      estimation.STEP_SE_DONE == 1e-4 and estimation.STEP_SE_WARN == 1e-3
      and "converged below 1e-4, a warning above 1e-3" in " ".join(doc.split())
      and "`converged` is True below 1e-4, and above 1e-3 a warning" in theory
      and "`converged` is `step_se < 1e-4`; the gradient warning comes above 1e-3" in e)
check("estimation-theory.md shows fit[\"step_se\"] in the example and says when it is NaN",
      'fit["step_se"]' in theory and "It is NaN when the Hessian at the solution is not negative definite" in theory)
check("the old step is still eps^(1/3) max(|theta|, 1), as the entry says, and _gmm_steps is _stable_steps",
      float(estimation._steps([1e-4])[0]) == float(2.220446049250313e-16 ** (1 / 3))
      and estimation._gmm_steps is estimation._stable_steps and "eps^(1/3) max(|theta|, 1)" in e)
check("honest_did: the cap of 200,000 subsets puts the switch to linear programs at 11 post periods (comb(20, 10) "
      "below it, comb(22, 11) above), as the entry and the docstring say",
      did_sensitivity._MAX_SUBSETS == 200_000 and comb(20, 10) <= 200_000 < comb(22, 11)
      and "With 11 post periods or more" in e and "11 post periods or more" in " ".join(did_sensitivity.honest_did.__doc__.split()))
pending = read("tests/returns_block_pending.txt").split()
check("setup_env: signed_in_copy became signed_in_synced (the pending list of Returns blocks follows), and the "
      "layout helpers are private", hasattr(setup_env, "signed_in_synced") and not hasattr(setup_env, "signed_in_copy")
      and "setup_env.signed_in_synced" in pending and "setup_env.signed_in_copy" not in pending
      and hasattr(setup_env, "_synced_plugin_copies"))
check("the doctor's header and workspace.py's header say what they do with the copy synced from the Claude app",
      "does not" in " ".join(setup_env.__doc__.split()) and "load because the plugin takes precedence" in " ".join(setup_env.__doc__.split())
      and "econometrics@synced" in workspace.__doc__ and "turned back on" in " ".join(workspace.__doc__.split()))
readme = read("README.md")
check("README names tools/usage_evals.py in the tree and describes the usage evals; the tool and its cases exist "
      "and are not in the package", "usage_evals.py: sessions graded" in readme and "**Usage evals**" in readme
      and (ROOT / "tools" / "usage_evals.py").exists() and (ROOT / "tools" / "usage_cases.json").exists()
      and not (ROOT / "econometrics" / "usage_evals.py").exists())
check("VALIDATION.md cites the new test files in the rows of the functions this release changed",
      all(re.search(rf"^\| `{re.escape(fn)}` \|.*{re.escape(tf)}", read("VALIDATION.md"), re.M)
          for fn, tf in (("estimation.mle", "test_estimation_units.py"), ("estimation.nls", "test_estimation_units.py"),
                         ("estimation.delta_method", "test_estimation_units.py"),
                         ("estimation.trinity_test", "test_estimation_units.py"),
                         ("causal.event_study", "test_event_study_window.py"))))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
