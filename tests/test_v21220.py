"""v2.12.20: estimation.sim_bootstrap, a bootstrap from the simulator for emm and indirect_inference, and the notice of
emm on its asymptotic intervals: the release's own checks.

The function is tested in the file of its module (T4): tests/test_estimation_simboot.py. This file holds what
belongs to the release: the version, the CHANGELOG entry with each measured number once (the measurements are in
claude/medicoes-v2.12.20.md and claude/scripts/v21220 of the development repository), the sentences that carry
measured numbers in the docstrings, the notice, the rules and the reference, the row of VALIDATION.md, and that
SKILL.md is the one of v2.12.18 and v2.12.19 (no routing round).

Run from the repository root:  python3 tests/test_v21220.py
"""
import hashlib
import json
import re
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
entry = cl.split("## v2.12.20 — ", 1)[1].split("\n## v2.12.19 — ", 1)[0] if "## v2.12.20 — " in cl else ""
check("version 2.12.20 or later in reporting.py and the marketplace; the v2.12.20 entry of the CHANGELOG exists, before "
      "v2.12.19's, with no placeholder left in it",
      tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 20)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 20) and entry != "" and "@@" not in entry
      and cl.index("## v2.12.20 — ") < cl.index("## v2.12.19 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("covered s_y 89.4% (n = 1000) and 91.0% (n = 2000), where the asymptotic one covered 84.1% and 86.8%, and a and "
       "s_w 96.2% to 98.3%", "where the asymptotic interval is right, 93.8% to 96.5%",
       "covered s_y only 43.5% to 71.2%", "with B = 199 the AR(1) designs got 92.5% to 95.3%",
       "a median of 1.0 s (n = 1000) and 1.8 s (n = 2000) on a GitHub Actions runner, so B = 399 is about 7 and 12 minutes", "The plan's rule asked for 92% on s_y at n = 1000",
       "the decision to ship the studentized one as a partial remedy was the user's",
       "83% to 90% coverage in v2.12.18", "(85% to 90% of the time of a fit)",
       "(band fixed before from 600 others: 0.922 and 0.920)", "covered s_y 91.2% and 93.8% in the same records",
       "the public signature did not change", "the notice is unconditional")
check(f"CHANGELOG v2.12.20: each of these numbers and sentences is there once ({len(_cw)} phrases)",
      missing(entry, _cw) == [], missing(entry, _cw))
check("CHANGELOG v2.12.20 has 'What changes for a script written before', 'Levels in `VALIDATION.md` after this "
      "release', 'Checks' and 'Not done (backlog)', and says that SKILL.md did not change",
      missing(entry, ("**What changes for a script written before:**", "**Levels in `VALIDATION.md` after this release**",
                      "**Checks:**", "**Not done (backlog):**", "`SKILL.md` did not change")) == [], entry[:200])
_ds = flat(est.sim_bootstrap.__doc__)
check("sim_bootstrap's docstring: the interval, the measured coverages, B, the time and the seeding, once each",
      missing(_ds, ('"studentized" (the default) is estimate - q(t) * se',
                    "the studentized interval covered a and s_w 96.2% to 98.3%, s_y 89.4% (n = 1000) and 91.0% (n = 2000)", "396 samples at n = 1000 and 400 at n = 2000",
                    "the asymptotic one of emm covered s_y 84.1% and 86.8%",
                    "the percentile, basic and normal ones covered s_y only 43.5% to 71.2%",
                    "the studentized one covered 93.8% to 96.5%", "B = 399 by default",
                    "92.5% to 95.3% in those AR(1) designs and s_y 88.6% and 89.7%",
                    "92.5% to 94.5% and 87.9% and 90.2%", "so B = 399 is about 7 and 12 minutes",
                    "np.random.SeedSequence(seed).spawn(B), one per refit",
                    "draw_data is called first, then draw_sim, then draw_data again for the sets of cov_shocks")) == [],
      missing(_ds, ('"studentized" (the default)',)))
_de = flat(est.emm.__doc__)
check("emm's docstring: the notice and sim_bootstrap with the measured coverage; the old 'write the loop' is gone",
      missing(_de, ("Since v2.12.20 every fit with standard errors carries a notice",
                    "its studentized interval covered s_y 89.4% (n = 1000) and 91.0% (n = 2000) where this one covered "
                    "84.1% and 86.8%", "covered s_y less than this one (43.5% to 71.2%)")) == []
      and "there is no function for it yet" not in _de, "")
check("the notice of emm: the measured coverage and the call, no placeholder",
      missing(est._EMM_ASYM_TEXT, ("covered 84.1% of the samples at n = 1000 and 86.8% at n = 2000 (v2.12.20; 396 and 400 "
                                   "samples)",)) == []
      and missing(est._EMM_ASYM_ACTION, ("estimation.sim_bootstrap(estimation.emm, args, draw_data, draw_sim)",
                                         "covered the scale 89.4% and 91.0% there, which is better and still short",
                                         "and 93.8% to 96.5% in an AR(1)")) == []
      and "@@" not in est._EMM_ASYM_TEXT + est._EMM_ASYM_ACTION, (est._EMM_ASYM_TEXT, est._EMM_ASYM_ACTION))
_ir = read("econometrics/references/interpretation-rules.md")
_sec = _ir.split("## Rules added in v2.12.20", 1)[1].split("\n## ", 1)[0] if "## Rules added in v2.12.20" in _ir else ""
check("interpretation-rules: section v2.12.20 with its three rules and the numbers, once each",
      _sec != "" and missing(flat(_sec), ("covered 84.1% at n = 1000 and 86.8% at n = 2000",
                                          "covered s_y only 43.5% to 71.2%",
                                          "the studentized one covered 89.4% and 91.0%, and 93.8% to 96.5%",
                                          "**Relay the findings of the bootstrap.**",
                                          "**Report the studentized interval of `sim_bootstrap` (the default)")) == [],
      _sec[:200])
_et = flat(read("econometrics/references/estimation-theory.md"))
check("estimation-theory §9: the paragraph of v2.12.18 says where the check now is, with the numbers and an example",
      missing(_et, ("`estimation.sim_bootstrap` does the check",
                    "its studentized interval covered s_y 89.4% (n 1,000) and 91.0% (n 2,000), against 84.1% and 86.8%",
                    "bs = estimation.sim_bootstrap(estimation.emm, args,")) == []
      and "the skill has no function for it yet" not in _et, "")
_vr = [r for r in read("VALIDATION.md").splitlines() if r.startswith("| `estimation.sim_bootstrap` |")]
check("VALIDATION.md: one row for sim_bootstrap at level A, with the closed form and the measured coverage",
      len(_vr) == 1 and _vr[0].split(" | ")[1] == "A" and "closed form computed in the test" in _vr[0]
      and "0.894 (n = 1000) and 0.910 (n = 2000) against 0.841 and 0.868 asymptotic" in _vr[0], _vr)
_nf = re.search(r"one row per public function \((\d+)\)", read("README.md"))
check("README: 316 public functions or more in the validation diary (316 with sim_bootstrap; later releases add rows, "
      "and tests/test_v267.py holds the number to that of VALIDATION.md)",
      _nf is not None and int(_nf.group(1)) >= 316, _nf and _nf.group(0))
_sk = hashlib.sha256(read("econometrics/SKILL.md").replace("\r\n", "\n").encode("utf-8")).hexdigest()
if tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) == (2, 12, 20):
    check("SKILL.md is the file of v2.12.18 and v2.12.19 (SHA-256 with line ends normalized): no routing round",
          _sk == "a3fb1bcc5db7ceecff9d507e168484e054fca4c3b4bf8486b648c72f0c4b793e", _sk)
else:
    print("SKIP the SKILL.md check: it holds only while 2.12.20 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
