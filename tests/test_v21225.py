"""v2.12.25: one clause of section 4 of SKILL.md says where and how an answer declares code that is not the skill's;
the answer auditor reads more of what an answer writes: the release's own checks.

The auditor is tested in tests/test_answer_audit.py and the harness in tests/test_usage_evals.py. This file holds
what belongs to the release: the version in its three places, the one documented change of SKILL.md (undone, the
file is the one of v2.12.18 to v2.12.24), that no rule of section 4 left and that the clause keeps the two duties of
the old one, the rule in interpretation-rules.md, the CHANGELOG entry with each measured number once (the
measurements are in claude/medicoes-v2.12.25.md and claude/scripts/v21225 of the development repository), the case
written for the measurement and its data, and the package.

Run from the repository root:  python3 tests/test_v21225.py
"""
import csv
import hashlib
import json
import math
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401
import inference  # noqa: E402
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402
import usage_evals as ue  # noqa: E402

ok = []


def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except Exception as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, "" if cond else info)


def read(rel):
    return (ROOT / rel).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def flat(text):
    return " ".join((text or "").split())


def missing(text, words, n=1):
    return [w for w in words if text.count(w) != n]


def version(v):
    return tuple(int(x) for x in v.split("."))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.25 — ", 1)[1].split("\n## v2.12.24 — ", 1)[0] if "## v2.12.25 — " in cl else ""
check("version 2.12.25 or later in reporting.py and the marketplace; the v2.12.25 entry of the CHANGELOG exists, before "
      "v2.12.24's, with no placeholder left in it",
      lambda: version(reporting.SKILL_VERSION) >= (2, 12, 25) and version(mk["version"]) >= (2, 12, 25)
      and entry != "" and "@@" not in entry and cl.index("## v2.12.25 — ") < cl.index("## v2.12.24 — "),
      (reporting.SKILL_VERSION, mk["version"]))

# ---- SKILL.md: one documented change ----
skill = read("econometrics/SKILL.md")
OLD = "if no function exists, say so and write the code."
NEW = ("if the skill has no function for a step (a test, an interval, a bootstrap), write the code and say in the "
       "answer, where that step's result is given, that it is code written for this session and not a tested "
       "function of the skill.")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.24")
check("SKILL.md changes only by the documented pair of v2.12.25 (tests/skillmd_changes.py): undone, it is the file of "
      "v2.12.18 to v2.12.24 (SHA-256, line ends as LF), so the description and every other line are the same",
      bad == [] and sha(undone) == "a3fb1bcc5db7ceecff9d507e168484e054fca4c3b4bf8486b648c72f0c4b793e"
      and ("2.12.25", SC.V21225) in SC.CHANGES["SKILL.md"] and len(SC.V21225) == 1, (bad, sha(undone)))


def section4(text):
    return text.split("## 4. Non-negotiable rules", 1)[1].split("\n## 5.", 1)[0]


def rule_names(text):
    return re.findall(r"^- \*\*([^*]+)\*\*", section4(text), re.M)


s4 = section4(skill)
# v2.12.29 added a sentence to another rule of section 4: the growth below is measured on the file as v2.12.25 left it
at25, bad25 = SC.undo_since(skill, "SKILL.md", "2.12.25")
check("the clause is in section 4, once, in the rule 'Advice must match the tools', written here and not read from "
      "the registry; the clause it replaces is gone",
      lambda: skill.count(NEW) == 1 and s4.count(NEW) == 1 and OLD not in skill
      and [ln for ln in s4.splitlines() if NEW in ln][0].startswith("- **Advice must match the tools**"),
      (skill.count(NEW), skill.count(OLD)))
check("no rule of section 4 left or changed its name (the list of rule names is the one of v2.12.24, in the same "
      "order), and the section grew by the length of the change and nothing else",
      lambda: rule_names(skill) == rule_names(undone) and len(rule_names(skill)) >= 10
      and bad25 == [] and len(section4(at25)) - len(section4(undone)) == len(NEW) - len(OLD) == len(at25) - len(undone),
      (len(rule_names(skill)), len(section4(at25)) - len(section4(undone)), bad25))
_line = [ln for ln in s4.splitlines() if ln.startswith("- **Advice must match the tools**")]
_old_line = [ln for ln in section4(undone).splitlines() if ln.startswith("- **Advice must match the tools**")]
check("the rule read from SKILL.md (not from this file) keeps the two duties of the clause of v2.12.24 (write the "
      "code; say so) and adds where (in the answer, where the step's result is given) and what (code written for "
      "this session, not a tested function of the skill); the rest of the rule's line is the one of v2.12.24 "
      "(review r1: the first version of this check read only the constants of the test)",
      lambda: len(_line) == 1 and len(_old_line) == 1
      and all(w in _line[0] for w in ("write the code", "say in the answer", "where that step's result is given",
                                      "code written for this session", "not a tested function of the skill"))
      and "say so and write the code" in _old_line[0] and "say so and write the code" not in _line[0]
      and _line[0].replace(NEW, OLD) == _old_line[0]
      and _line[0].startswith("- **Advice must match the tools**: never recommend a step and show code that does "
                              "something else; "),
      (_line, _old_line))
check("SKILL.md stays under 36,000 bytes (the size measured, with line ends as LF, is this release's)",
      len(skill.encode("utf-8")) == 34875 + 0 < 36000 if version(reporting.SKILL_VERSION) == (2, 12, 25)
      else len(skill.encode("utf-8")) < 36000, len(skill.encode("utf-8")))

# ---- the rule in the reference, and the entry ----
rules = read("econometrics/references/interpretation-rules.md")
sec = rules.split("## Rules added in v2.12.25\n", 1)[1].split("\n## Rules added in ", 1)[0] \
    if "## Rules added in v2.12.25\n" in rules else ""
RULE_BULLET = (
    "- **Say which part is code written for the session.** When the skill has no function for a step of the analysis "
    "(a test, an interval, a bootstrap), write the code, and say in the answer, where that step's result is given, "
    "that it is code written for this session and not a tested function of the skill. Most of the skill's functions "
    "are replicated against a reference or tested against a known truth; the reader cannot tell from the name of a "
    "method which kind of code produced a number, so naming the method (\"Newcombe's interval\", \"a block "
    "bootstrap\") does not say it. A second route written in the session to check a number is declared in the same "
    "way, as a check and not as the source of the number.\n- **What was measured, and what was not.** ")
_rw = ("24 valid", "1 of 11", "12 of 12", "p = 9.6e-06", "a second reader, blind, agreed on all 24",
       "in one round, with one model, on one day", "for 4 of the 24 the reader had seen a flag by arm beforehand",
       "in 7 of those 12 (5 by a strict reading; the second reader's count) and elsewhere in the answer in the others",
       "in the 6 answers on paired proportions with this clause the exact test is declared as code of the session",
       "no answer called a skill function its own code, and 5 of the 7 steps done there outside the skill's "
       "functions were declared (the second reader's count)",
       "Not measured: the Teacher and Reviewer modes, a request without data, a session in English, the sentence "
       "above on a second route, how to declare a step that is one call to a function of another library (the "
       "clause has two kinds of code; the measured answers put it with the code of the session), whether arithmetic "
       "on printed results needs the statement, the document delivered, and whether the clause makes a session "
       "write code where a function of the skill exists (the control had no session with the older clause).")
_no = ("may be left out", "needs no", "need not", "does not apply", "is a check, and is described as one",
       "neither a function of the skill nor code written for the session", "any code of the session",
       "two answers called", "optional")
check("interpretation-rules.md has the rule's bullet word for word, from its title to the sentence on a second "
      "route, with the bullet of the measurement right after it, so that nothing can be added to the rule or taken "
      "from it without this check failing (r2: an exception appended after the last sentence passed the first "
      "version); the section has no wording of an exception, nor the two sentences taken out after r2; the "
      "measurement and, word for word, what was not measured; the section comes before the one of v2.12.21, and "
      "the older full version of the rule points to it",
      lambda: sec.count(RULE_BULLET) == 1 and sec.index(RULE_BULLET) < 400
      and missing(flat(sec), _rw) == [] and [w for w in _no if w in sec] == []
      and len([ln for ln in sec.splitlines() if ln.startswith("- **")]) == 2
      and sec.rstrip().endswith("(the control had no session with the older clause).")
      and rules.index("## Rules added in v2.12.25\n") < rules.index("## Rules added in v2.12.21\n")
      and rules.count('write the code for it and say so in the answer, where the step\'s result is given (the clause '
                      'of v2.12.25: "Rules added in v2.12.25", below).') == 1
      and "say so and write the code for it." not in rules,
      (sec.count(RULE_BULLET), missing(flat(sec), _rw), [w for w in _no if w in sec]))
_cw = ("25 sessions, 24 valid", "1 of 11", "12 of 12", "p = 9.6e-06", "E3: 0 of 5 and 6 of 6", "E5: 1 of 6 and 6 of 6",
       "6 sessions with the new clause", "from 208 to 186", "from 14 to 10", "from 17 to 12", "1415 numbers",
       "2136 numbers", "19% of the draws", "7% to 9%", "23% and 2%", "printed 4718", "7 to 10 of the 11",
       "5 of the 13", "12 of the 13", "it agreed with the author on all 24", "p = 0.0033",
       "7 of the 12 answers with the new clause (5 by a strict reading)", "7 steps", "5 of them declared",
       "5 were clean before and 13 are now", "it flags 2, where it flagged 4", "185 and 90 draws",
       "34% of matches by chance", "p = 0.57", "97 mutants",
       # numbers the review's mutants changed without a check failing (rerun after r1)
       "none of the 10 that did not", "still none of the 10", "the 4 that say it and neither of the 2",
       "on the 68 saved transcripts", "10% to 12% and 0% before", "(3 of 11) flagged 2 of the 5",
       # the routing round
       "100% of the runs of the 36 statistical cases", "and of the 5 of the crowded one",
       "no false trigger in the 5 and 1 unrelated requests", "88 runs, all with a readable trace",
       "appears in 11 of the 88 answers", "Two runs per case cannot see a drop in one case alone",
       "covers 83 of the 88 runs", "None calls a function of the skill its own code",
       "No session of this round can run code",
       # r2: the author's corrected error and the sentences around it, which a mutant could put back
       "Two of the three control sessions of E1 did the Mann-Whitney test with scipy",
       "3 such steps in 6 sessions, against 7 in 6 here: 2 of 6 sessions against 4 of 6",
       "which shows nothing either way", "5 of them declared. The two that were not are calls to scipy",
       "in none of the 11 with the old one", "changed no class and no sign on these transcripts", "153 mutants",
       "Both were taken out")
check("the CHANGELOG entry has each measured number once: the sessions with each wording and the control, the "
      "auditor's counts before and after on the saved transcripts, the chance rates, the candidates for a gate, and "
      "the flag of own code against the blind reading",
      missing(flat(entry), _cw) == [] and "One session of the control" not in entry
      and "One of the three control sessions" not in entry and "two call a function of the skill" not in entry,
      missing(flat(entry), _cw))
check("the entry says what the release does not show: one reader, the blinding partly broken, the place of the "
      "statement not measured, two requests in one mode, and that the auditor stays a pointer and no gate was added",
      missing(flat(entry), ("One reader, the author", "The blinding was partly broken",
                            "the author did not measure it (the one answer that said it with the old clause did so in "
                            "the list of files)",
                            "it does not say whether the new one makes a session write code where a function of the "
                            "skill exists",
                            "Nor did \"said\" ask whether the statement was exact",
                            "a session in English",
                            "nothing here is about the Teacher or the Reviewer mode",
                            "The auditor stays a pointer, not a verdict",
                            "No rule of delivery was added to `SKILL.md`",
                            "No function of the skill changed")) == [], flat(entry)[:200])

_er = flat(read("evals/README.md"))
_e5 = json.loads(read("tools/usage_cases.json"))["cases"]["E5"]["what"]
check("the two texts corrected after r1 outside the entry stay corrected (r2: nothing held them): evals/README.md "
      "says what the auditor does since v2.12.25 and what A_clean became (from 5 to 13 clean; flags 2, 4 before; "
      "read it as a flag), without the sentence of v2.12.24 on the three limits; the note of E5 says the exact test "
      "can be run with proportion_test and that the skill does not name McNemar",
      missing(_er, ("Since v2.12.25 it no longer counts a printed value rounded to the hundred as a number with no "
                    "source", "it went from 5 to 13 clean", "it flags 2 (4 before", "read it as a flag")) == []
      and "it counts a printed value rounded to the hundred as a number with no source" not in _er
      and "takes a sentence that describes a bootstrap" not in _er
      and "can be run with inference.proportion_test" in _e5 and "does not name McNemar" in _e5
      and "no session of the round of v2.12.25 found it" in _e5,
      (_e5[-200:],))

# ---- the case written for the measurement ----
cases = ue.load_cases(ROOT / "tools" / "usage_cases.json")
check("the two cases of the measurement ask for a method the skill has no function for (own_method) and run with and "
      "without the plugin; the control cases do not have the mark",
      lambda: all(cases[c].get("own_method") for c in ("E3", "E5")) and not cases["E1"].get("own_method")
      and not cases["P3"].get("own_method") and ue.case_arms(cases["E5"]) == ["skill", "none"]
      and version(ue.GRADER) >= (2, 12, 25))
with (ROOT / "tools" / "usage_data" / "vistorias.csv").open(encoding="utf-8", newline="") as fh:
    rows = [(int(r["antes"]), int(r["depois"])) for r in csv.DictReader(fh)]
n = len(rows)
both, only_before, only_after = (sum(1 for a, d in rows if (a, d) == k) for k in ((1, 1), (1, 0), (0, 1)))
p_before, p_after = (both + only_before) / n, (both + only_after) / n


def in_text(rx, value):
    return bool(re.search(rx, f"{100 * value:.1f}%".replace(".", ",")))


# the exact McNemar test by its definition: twice the binomial tail of the smaller discordant count, p = 1/2
m_disc = only_before + only_after
p_exact = min(1.0, 2 * sum(math.comb(m_disc, k) for k in range(min(only_before, only_after) + 1)) / 2 ** m_disc)
skill_p = inference.proportion_test(min(only_before, only_after), m_disc, value=0.5, show=False)
check("E5's data are 240 pairs with 60% before and 70% after, the numbers the case expects in the answer, counted "
      "here from the file; the exact McNemar p-value by its definition (binomial tail of the discordant pairs, with "
      "math.comb) is 0.00267, and the skill's exact binomial test of the discordant pairs gives the same: the test "
      "exists in the skill, the interval of the paired difference does not, which is what the case is for",
      lambda: n == 240 and (both, only_before, only_after) == (126, 18, 42)
      and all(in_text(rx, v) for rx, v in zip(cases["E5"]["expect"], (p_before, p_after)))
      and abs(p_exact - 0.00267) < 5e-6
      and abs(skill_p["p_exact"] - p_exact) < 1e-12 and skill_p["p"] == skill_p["p_exact"]
      and not [f for f in dir(inference) if not f.startswith("_") and re.search("paired|mcnemar", f, re.I)]
      and not re.search("(?i)mcnemar", read("econometrics/SKILL.md") + read("econometrics/scripts/inference.py")),
      (n, both, only_before, only_after, p_exact))

# ---- counts and package ----
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_rc = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
if version(reporting.SKILL_VERSION) == (2, 12, 25):
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), and the number of test files is the one on disk",
          lambda: _m.group(1) == _rc.group(1) == _md.group(1)
          and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py"))),
          (_m and _m.groups(), _rc and _rc.group(1), _md and _md.group(1)))
else:
    print("SKIP the count of checks: it holds only while 2.12.25 is the current version")
with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
    names = z.namelist()
    packed = z.read("econometrics/SKILL.md").replace(b"\r\n", b"\n").decode("utf-8")
    packed_rules = z.read("econometrics/references/interpretation-rules.md").replace(b"\r\n", b"\n").decode("utf-8")
if version(reporting.SKILL_VERSION) == (2, 12, 25):
    check("the package has this release's SKILL.md and interpretation-rules.md (the same text as the repository's), "
          "and nothing of tools/",
          packed == skill and packed_rules == rules
          and not [x for x in names if "usage_" in x or "answer_audit" in x or x.startswith("tools/")],
          (packed == skill, packed_rules == rules))
else:
    print("SKIP the package check: it holds only while 2.12.25 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
