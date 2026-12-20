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
       "(66 more cells of counts here; the reviewer's own 352 cells)",
       "rejected in up to 26.1% of gaps whose standard deviation changes by a factor of 2 or 3",
       "up to 23.4% when it changes at the treatment date", "the review measured maxima of 35% to 60%",
       "With one variance it rejected 1.5% to 6.0%",
       "In the same gaps it rejected 2.7% to 7.5% (with lognormal errors, 2.0% to 9.5%)",
       "was applied to the 405 cells of 20 to 60 periods with no repeated value",
       "4.7% for chi2(lags), 7.45% for chi2(lags − 1)", "(13.2% against 7.5% on average over 200 cells)",
       "with ρ of 0.7 to 0.9 the review measured 5.4% to 7.6% (normal shocks, 20000 gaps per cell), and with ρ of 0.7 "
       "and shocks of lighter tails (20 to 60 periods) 7.4% to 10.1%", "came in 1.3% to 2.2% of those",
       "With 12 and 16 periods it rejected 4.3% to 9.7% (the classical one 2.5% to 13.7%)",
       "in up to 20.9% of series with 20 to 60 periods and up to 79.5% with 120 and 240",
       "(0.4% to 8.9% of count and intermittent gaps with nothing beyond AR(1)", "stayed at 6.5% to 9.5%",
       "costs at most 1.6 points of power", "in up to 12.3% of normal gaps with 20 periods or more",
       "the warning came in 2.9% to 65.7% of gaps, where the classical statistic rejected in 7.7% to 86.7%",
       "that rule warned in 5.4% to 17.1% of counts with no dynamics whose rate only changed at the treatment date",
       "(the classical statistic itself rejected in 8.2% to 17.1% of them)",
       "it came in 0.2% to 5.6% of gaps with a constant rate and the date in the middle, up to 7.1% with the date 6 "
       "periods from one end, in 3.0% to 11.3% when only the rate changed at the date, and in 2.0% to 54.0% with real "
       "dynamics", "of 12 and 16 periods: 5.6% to 14.7% and 3.9% to 14.0%",
       "came in 0.3% to 21.0% of gaps whose variance changes and in 0.6% to 3.1% with one variance",
       "in 12% to 13% of series with 20 and 24 periods and in 15% to 28% with 36 to 60 (classical: 8% to 10% and 13% "
       "to 27%), and in 5% to 11% and 9% to 26% when the standard deviation is also 3 times larger after the date",
       "with an AR(2) (0.3, 0.2) and 240 periods, 57.8%", 'as texts that start with "NOTICE: "',
       "the rule that chose the reference distribution and the caution was written before the measurement")
check(f"CHANGELOG v2.12.21: each of these numbers and sentences is there once ({len(_cw)} phrases)",
      missing(entry, _cw) == [], missing(entry, _cw))
check("CHANGELOG v2.12.21 has 'What changes for a script written before', 'Levels in `VALIDATION.md` after this "
      "release', 'Checks' and 'Not done (backlog)', and says that SKILL.md did not change",
      missing(entry, ("**What changes for a script written before:**", "**Levels in `VALIDATION.md` after this release**",
                      "**Checks:**", "**Not done (backlog):**", "`SKILL.md` did not change")) == [], entry[:200])
_dd = flat(ca.did_single_treated.__doc__)
_dw = ('the warning comes from "ljung_box"["robust_p"]', "products inside each segment only, chi2(lags − 1)",
       "20 to 60 periods with the break in the middle or 6 periods on one side and ρ from 0 to 0.7; 120 and 240 "
       "periods with the break in the middle and ρ of 0 and 0.4",
       "the classical one rejected in up to 26% of gaps whose standard deviation changes by a factor of 2 or 3 (up to "
       "23% when it changes at the treatment date", "the review measured maxima of 35% to 60%",
       "and 1.5% to 6.0% with one variance; the robust one 2.7% to 7.5% in both (lognormal errors apart: 2.0% to 9.5%)",
       "with 12 and 16 periods, 4.3% to 9.7% and the classical one 2.5% to 13.7%",
       "with ρ of 0.7 to 0.9 the review measured 5.4% to 7.6% (normal shocks, 20000 gaps per cell), and with ρ of 0.7 "
       "and shocks of lighter tails (uniform, two values; 20 to 60 periods) 7.4% to 10.1%",
       "if the gap is mostly one value the warning then says that it needs confirmation",
       "in 12% to 13% of series with 20 and 24 periods and in 15% to 28% with 36 to 60 (classical: 8% to 10% and 13% "
       "to 27%), and in 5% to 11% and 9% to 26% when the standard deviation is also 3 times larger after the date",
       "in up to 21% of such series with 20 to 60 periods and up to 79% with 120 and 240",
       "when robust_p is NaN, where the classical statistic decides alone and the caution is not used",
       "(it then came in at most 9% of count and intermittent gaps with nothing beyond AR(1), also when the rate of "
       "the count changes at the date)",
       "the warning came in 2.9% to 65.7% of gaps, where the classical statistic rejected in 7.7% to 86.7%",
       "the classical statistic rejected in 8.2% to 17.1% of counts with no dynamics whose rate only changed at the "
       "treatment date (a rule where it decides on such gaps warned in 5.4% to 17.1% of them)",
       "(up to 12% of normal gaps with 20 periods or more, 14% to 24% with 12 and 16), at a measured cost of at most "
       "1.6 points of power", "robust_q, robust_p, df, robust_caution since v2.12.21",
       'each is also in "warnings" with "NOTICE: " in front')
check(f"did_single_treated's docstring: the statistic, the measured rates with their level and range, the caution "
      f"and the new keys, once each ({len(_dw)} phrases); did_falsification's says that it passes the notices on",
      missing(_dd, _dw) == [] and "notices (v2.12.21: the notices of did_single_treated in the gap-series branch, "
      'passed on, each also in warnings with "NOTICE: " in front' in flat(ca.did_falsification.__doc__), missing(_dd, _dw))
_ir = read("econometrics/references/interpretation-rules.md")
_sec = ""
for _ln in _ir.splitlines():
    if _ln.strip() == "## Rules added in v2.12.21":
        _sec = _ir.split("\n## Rules added in v2.12.21\n", 1)[1].split("\n## ", 1)[0]
check("interpretation-rules: section v2.12.21 before v2.12.20's, with its three rules and the numbers, once each; the "
      "rule of v2.5.1 points to it",
      _sec != "" and _ir.index("## Rules added in v2.12.21\n") < _ir.index("## Rules added in v2.12.20\n")
      and missing(flat(_sec), ("**Serial correlation left in the gap of `did_single_treated` is read from the robust "
                               "statistic.**", '**Relay the notices: they are in `warnings` too, marked "NOTICE: ".**',
                               "**On a count or an intermittent gap neither statistic settles it; say so.**",
                               "in up to 26% of gaps whose standard deviation changes by a factor of 2 or 3 (more with "
                               "larger changes: 35% to 60% in the largest cases of the review)",
                               "and the robust one in 2.7% to 7.5%",
                               "was found by the robust test in 5% to 28% of gaps",
                               "in up to 21% of series with 20 to 60 periods and up to 79% with 120 and 240",
                               "(at most 9% of gaps with nothing beyond AR(1))",
                               "it came in 0.2% to 5.6% of gaps with a constant rate (up to 7.1% with the date 6 periods "
                               "from one end), in 3.0% to 11.3% when only the rate changed at the treatment date, and in "
                               "2.0% to 54.0% with real dynamics",
                               "the classical one decides alone and the warning says that it needs confirmation",
                               "the warning came in 2.9% to 65.7% of gaps (24 to 240 periods)",
                               "These rates are those of level 5% and of 20 to 240 periods")) == []
      and _ir.count('`warnings` also holds notices, marked "NOTICE: ": section v2.12.21') == 1, _sec[:200])
_vr = [r for r in read("VALIDATION.md").splitlines() if r.startswith("| `causal.did_single_treated` |")]
check("VALIDATION.md: one row for did_single_treated, still at level B, with the tests of v2.12.21",
      len(_vr) == 1 and _vr[0].split(" | ")[1] == "B" and "test_causal.py (v2.12.21): the robust Ljung-Box of the AR(1) "
      "residuals against its closed form (1e-12)" in _vr[0] and "[0.027, 0.054]" in _vr[0] and "[0.135, 0.184]" in _vr[0]
      and "[0.237, 0.323]" in _vr[0], _vr)
check("the level the notices were measured at is 5%, and the note for another alpha names that alpha; the range "
      "note is empty from 20 to 240 periods",
      ca._STS_LB_LEVEL == 0.05 and ca._sts_lb_level_note(0.05) == "" and ca._sts_lb_range_note(20) == ""
      and ca._sts_lb_range_note(240) == "" and ca._sts_lb_range_note(19) != "" and ca._sts_lb_range_note(241) != ""
      and ca._sts_lb_range_note(20, counts=True) == "" and ca._sts_lb_range_note(19, counts=True) != ca._sts_lb_range_note(19)
      and ca._sts_lb_range_note(241, counts=True) == ca._sts_lb_range_note(241)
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
