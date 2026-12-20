"""v2.12.21: causal.did_single_treated reads the serial correlation left in the gap from a robust Ljung-Box: the
release's own checks.

The function is tested in the file of its module (T4): tests/test_causal.py. This file holds what belongs to the
release: the version, the CHANGELOG entry with each measured number once (the measurements are in
claude/medicoes-v2.12.21.md and claude/scripts/v21221 of the development repository), the sentences that carry
measured numbers in the docstring and in the rules, the row of VALIDATION.md, and that SKILL.md is the one of
v2.12.18 to v2.12.20 (no routing round).

Run from the repository root:  python3 tests/test_v21221.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
import _console  # noqa: E402,F401
import causal as ca  # noqa: E402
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
entry = cl.split("## v2.12.21 — ", 1)[1].split("\n## v2.12.20 — ", 1)[0] if "## v2.12.21 — " in cl else ""
check("version 2.12.21 or later in reporting.py and the marketplace; the v2.12.21 entry of the CHANGELOG exists, before "
      "v2.12.20's, with no placeholder left in it",
      tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) >= (2, 12, 21)
      and tuple(int(v) for v in mk["version"].split(".")) >= (2, 12, 21) and entry != "" and "@@" not in entry
      and cl.index("## v2.12.21 — ") < cl.index("## v2.12.20 — "), (reporting.SKILL_VERSION, mk["version"]))
_cw = ("878 cells, 2000 gaps per cell for size and 1000 for power, all at level 5%",
       "rejected in up to 26.1% of gaps whose variance changes", "up to 23.4% when the standard deviation is 2 or 3 "
       "times larger, or 3 times smaller, after the treatment date", "With one variance it rejected 1.5% to 6.0%",
       "In the same gaps it rejected 2.7% to 7.5% (with lognormal errors, 2.0% to 9.5%)",
       "4.7% for chi2(lags), 7.45% for chi2(lags − 1)", "(13.2% against 7.5% on average over 200 cells)",
       "With 12 and 16 periods it rejected 4.3% to 9.7% (the classical one 2.5% to 13.7%)",
       "in up to 20.9% of series with 20 to 60 periods and up to 79.5% with 120 and 240",
       "(0.4% to 8.3% of those series)", "stayed at 6.5% to 9.5%", "costs at most 1.6 points of power",
       "in up to 12.3% of normal gaps with 20 periods or more",
       "It came in 0.3% to 21.0% of gaps whose variance changes and in 0.6% to 3.1% with one variance",
       "in 12% to 13% of series with 20 and 24 periods and in 15% to 28% with 36 to 60 (classical: 8% to 10% and 13% "
       "to 27%)", "with an AR(2) (0.3, 0.2) and 240 periods, 57.8%",
       "the rule that chose the reference distribution and the caution was written before the measurement")
check(f"CHANGELOG v2.12.21: each of these numbers and sentences is there once ({len(_cw)} phrases)",
      missing(entry, _cw) == [], missing(entry, _cw))
check("CHANGELOG v2.12.21 has 'What changes for a script written before', 'Levels in `VALIDATION.md` after this "
      "release', 'Checks' and 'Not done (backlog)', and says that SKILL.md did not change",
      missing(entry, ("**What changes for a script written before:**", "**Levels in `VALIDATION.md` after this release**",
                      "**Checks:**", "**Not done (backlog):**", "`SKILL.md` did not change")) == [], entry[:200])
_dd = flat(ca.did_single_treated.__doc__)
_dw = ('the warning comes from "ljung_box"["robust_p"]', "products inside each segment only, chi2(lags − 1)",
       "Measured at level 5% with nothing beyond AR(1) in the gap (2000 series per cell; 20 to 240 periods",
       "the classical one rejected in up to 26% of gaps whose variance changes (up to 23%",
       "and 1.5% to 6.0% with one variance; the robust one 2.7% to 7.5% in both (lognormal errors apart: 2.0% to 9.5%)",
       "with 12 and 16 periods, 4.3% to 9.7% and the classical one 2.5% to 13.7%",
       "in 12% to 13% of series with 20 and 24 periods and in 15% to 28% with 36 to 60 (classical: 8% to 10% and 13% "
       "to 27%)", "in up to 21% of such series with 20 to 60 periods and up to 79% with 120 and 240",
       "(then it came in 0.4% to 8.3% of those series)",
       "(up to 12% of normal gaps with 20 periods or more, 14% to 24% with 12 and 16), at a measured cost of at most "
       "1.6 points of power", "robust_q, robust_p, df, robust_caution since v2.12.21",
       '"notices" (v2.12.21: findings that are not warnings, a list of texts)')
check(f"did_single_treated's docstring: the statistic, the measured rates with their level and range, the caution "
      f"and the new keys, once each ({len(_dw)} phrases); did_falsification's says that it passes the notices on",
      missing(_dd, _dw) == [] and "notices (v2.12.21: the notices of did_single_treated in the gap-series branch, "
      "passed on" in flat(ca.did_falsification.__doc__), missing(_dd, _dw))
_ir = read("econometrics/references/interpretation-rules.md")
_sec = ""
for _ln in _ir.splitlines():
    if _ln.strip() == "## Rules added in v2.12.21":
        _sec = _ir.split("\n## Rules added in v2.12.21\n", 1)[1].split("\n## ", 1)[0]
check("interpretation-rules: section v2.12.21 before v2.12.20's, with its three rules and the numbers, once each; the "
      "rule of v2.5.1 points to it",
      _sec != "" and _ir.index("## Rules added in v2.12.21\n") < _ir.index("## Rules added in v2.12.20\n")
      and missing(flat(_sec), ("**Serial correlation left in the gap of `did_single_treated` is read from the robust "
                               "statistic.**", "**A notice that only the classical statistic rejects is about the "
                               "variance, not the dynamics.**", "**Under caution, a rejection of the robust statistic "
                               "alone needs confirmation.**", "in up to 26% of gaps whose variance changes",
                               "and the robust one in 2.7% to 7.5%",
                               "in 12% to 13% of series with 20 and 24 periods and in 15% to 28% with 36 to 60",
                               "in up to 21% of series with 20 to 60 periods and up to 79% with 120 and 240",
                               "the two statistics together in 0.4% to 8.3%",
                               "These rates are those of level 5%")) == []
      and _ir.count("the function also returns notices: section v2.12.21") == 1, _sec[:200])
_vr = [r for r in read("VALIDATION.md").splitlines() if r.startswith("| `causal.did_single_treated` |")]
check("VALIDATION.md: one row for did_single_treated, still at level B, with the tests of v2.12.21",
      len(_vr) == 1 and _vr[0].split(" | ")[1] == "B" and "test_causal.py (v2.12.21): the robust Ljung-Box of the AR(1) "
      "residuals against its closed form (1e-12)" in _vr[0] and "[0.027, 0.054]" in _vr[0] and "[0.135, 0.184]" in _vr[0]
      and "[0.237, 0.323]" in _vr[0], _vr)
check("the level the notices were measured at is 5%, and the note for another alpha names that alpha",
      ca._STS_LB_LEVEL == 0.05 and ca._sts_lb_level_note(0.05) == ""
      and ca._sts_lb_level_note(0.01) == " These rates were measured at level 5%; at alpha = 0.01 they were not "
      "measured.", ca._sts_lb_level_note(0.01))
_sk = hashlib.sha256(read("econometrics/SKILL.md").replace("\r\n", "\n").encode("utf-8")).hexdigest()
if tuple(int(v) for v in reporting.SKILL_VERSION.split(".")) == (2, 12, 21):
    check("SKILL.md is the file of v2.12.18 to v2.12.20 (SHA-256 with line ends normalized): no routing round",
          _sk == "a3fb1bcc5db7ceecff9d507e168484e054fca4c3b4bf8486b648c72f0c4b793e", _sk)
else:
    print("SKIP the SKILL.md check: it holds only while 2.12.21 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
