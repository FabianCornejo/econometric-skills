"""v2.12.29: one sentence of section 4 of SKILL.md tells the session to run the delivery check of v2.12.26 after the
last edit of its scripts and says of which scripts the run manifest is asked: the release's own checks.

`reporting.deliverable_check` is tested in tests/test_reporting.py and the harness in tests/test_usage_evals.py.
This file holds what belongs to the release: the version in its three places, the one documented change of SKILL.md
(undone, the file is the one of v2.12.25 to v2.12.28), that the sentence is the measured text and sits where it was
measured, that no rule of section 4 left, the bounds on the size of the section and of the delivery rule (which two
older tests held until this release), that the function does what the reference says of it, the section of
interpretation-rules.md and the CHANGELOG entry with each measured number (the measurements are in
claude/medicoes-v2.12.29.md and claude/scripts/v21229 of the development repository), and the package.

Run from the repository root:  python3 tests/test_v21229.py
"""
import contextlib
import hashlib
import io
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "econometrics" / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import _console  # noqa: E402,F401
import reporting  # noqa: E402
import skillmd_changes as SC  # noqa: E402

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


CURRENT = version(reporting.SKILL_VERSION) == (2, 12, 29)
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.29 — ", 1)[1].split("\n## v2.12.28 — ", 1)[0] if "## v2.12.29 — " in cl else ""
check("version 2.12.29 or later in reporting.py and the marketplace; the v2.12.29 entry of the CHANGELOG exists, before "
      "v2.12.28's, with no placeholder left in it",
      lambda: version(reporting.SKILL_VERSION) >= (2, 12, 29) and version(mk["version"]) >= (2, 12, 29)
      and entry != "" and "@@" not in entry and cl.index("## v2.12.29 — ") < cl.index("## v2.12.28 — "),
      (reporting.SKILL_VERSION, mk["version"], "@@" in entry))

# ---- SKILL.md: one documented change ----
skill = read("econometrics/SKILL.md")
ANCHOR = "Test the script on data that include the awkward cases (skipped events, missing values, repeated units)."
SENTENCE = (" After its last edit and before the answer, run `reporting.deliverable_check` on all the scripts of the "
            "delivery in one call and fix each finding; the manifest is asked of every script whose numbers answer a "
            "question about the user's data, a quick calculation included, and not of a teaching example.")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.28")
check("SKILL.md changes only by the documented pair of v2.12.29 (tests/skillmd_changes.py): undone, it is the file of "
      "v2.12.25 to v2.12.28 (SHA-256, line ends as LF), so the description and every other line are the same",
      bad == [] and sha(undone) == "6bb6110d0b4c398ebbfaabbe6b4787ca14fe457fac88bca1c9f426b8a5c35b82"
      and ("2.12.29", SC.V21229) in SC.CHANGES["SKILL.md"] and len(SC.V21229) == 1, (bad, sha(undone)))
check("the sentence is the measured text: the one written in this file, the one of the registry and the one the "
      "sessions of the measurement ran (SHA-256 of the sentence, and of SKILL.md with it, which is the file of the "
      "changed copy of the plugin in claude/scripts/v21229 of the development repository); 300 bytes",
      SENTENCE == SC.GATE_SENTENCE and ANCHOR == SC.GATE_ANCHOR and len(SENTENCE.encode("utf-8")) == 300
      and sha(SENTENCE) == "e6ade6550959ca5e40f374cbadcd8b99123ab90d6f342344bd80314324bdf1e0"
      and sha(undone.replace(ANCHOR, ANCHOR + SENTENCE)) == "9bbbef4744252fec0bf22579a426003bd7c5c987000cfb224dc8d8b073707500",
      (sha(SENTENCE), len(SENTENCE.encode("utf-8"))))


def section4(text):
    return text.split("## 4. Non-negotiable rules", 1)[1].split("\n## 5.", 1)[0]


def rule_names(text):
    return re.findall(r"^- \*\*([^*]+)\*\*", section4(text), re.M)


def delivery(text):
    return [ln for ln in section4(text).splitlines() if ln.startswith("- **Deliver code, not only a plan.**")]


s4 = section4(skill)
check("the sentence is in SKILL.md once, in section 4, as the last sentence of the rule 'Deliver code, not only a "
      "plan', right after the sentence on the awkward cases (where the measured copy had it)",
      lambda: skill.count(SENTENCE) == 1 and s4.count(SENTENCE) == 1 and skill.count("deliverable_check") == 1
      and len(delivery(skill)) == 1 and delivery(skill)[0].endswith(ANCHOR + SENTENCE),
      (skill.count(SENTENCE), skill.count("deliverable_check")))
check("no rule of section 4 left or changed its name (the list of rule names is the one of v2.12.28, in the same "
      "order, 19 rules), the section grew by the sentence and nothing else, and the delivery rule minus the sentence "
      "is the rule of v2.12.28, word for word",
      lambda: rule_names(skill) == rule_names(undone) and len(rule_names(skill)) == 19
      and len(s4) - len(section4(undone)) == len(SENTENCE) == len(skill) - len(undone)
      and delivery(skill)[0].replace(SENTENCE, "") == delivery(undone)[0]
      and [a for a, b in zip(s4.splitlines(), section4(undone).splitlines()) if a != b] == delivery(skill),
      (len(rule_names(skill)), len(s4) - len(section4(undone))))
check("the sentence keeps what was decided and measured: when (after the last edit, before the answer), what (the "
      "function, on all the scripts of the delivery in one call), what to do with a finding, and of which scripts "
      "the manifest is asked (a quick calculation on the user's data is, a teaching example is not); read from "
      "SKILL.md, not from this file",
      lambda: all(w in delivery(skill)[0].split(ANCHOR, 1)[1] for w in (
          "After its last edit and before the answer", "`reporting.deliverable_check`",
          "on all the scripts of the delivery in one call", "fix each finding",
          "every script whose numbers answer a question about the user's data", "a quick calculation included",
          "not of a teaching example")))
# section 4 from its heading to the heading of section 5, as tests/test_v2129.py measures it
n4 = len(skill[skill.index("## 4. Non-negotiable rules"):skill.index("## 5. Output contract")].encode("utf-8"))
nd, nf = len(delivery(skill)[0].split()), len(skill.encode("utf-8"))
check("the bounds on the file as it is now (until this release tests/test_v2129.py and tests/test_v2610.py held the "
      "first two on the current file; they now measure the file as their release left it): section 4 has at most "
      "10201 bytes, the delivery rule at most 279 words, SKILL.md is below 36000 bytes"
      + (" and has the 35175 bytes of this release" if CURRENT else ""),
      n4 <= 10201 and nd <= 279 and nf < 36000 and (nf == 35175 and n4 == 10201 and nd == 279 if CURRENT else True),
      (n4, nd, nf))
t2129, t2610 = read("tests/test_v2129.py"), read("tests/test_v2610.py")
check("the two older size checks undo the later documented changes before they measure, and say where the bound on "
      "the current file is",
      'SC.undo_since(skill, "SKILL.md", "2.12.9")' in t2129 and "9000 < len(sec4_at9.encode" in t2129
      and 'SC.undo_since(skill_md, "SKILL.md", "2.12.28")' in t2610 and "len(deliver_2128.split()) < 259" in t2610
      and "tests/test_v21229.py" in t2129 and "tests/test_v21229.py" in t2610)

# ---- the function does what the reference says of it ----
SK = ("import os, sys\nsys.path.insert(0, os.environ.get('ECONOMETRICS_SKILL_DIR', '.'))\nimport reporting\n")
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    (d / "analysis.py").write_text(SK + "x = 1 / 0\nreporting.run_manifest(simulated=True)\n", encoding="utf-8")
    (d / "class_example.py").write_text("import numpy as np\nprint(np.random.default_rng(1).normal(size=3).mean())\n",
                                        encoding="utf-8")
    (d / "helpers.py").write_text("def twice(x):\n    return 2 * x\n", encoding="utf-8")
    (d / "quick.py").write_text(SK + "import helpers\nprint(helpers.twice(21))\nreporting.run_manifest(simulated=True)\n",
                                encoding="utf-8")

    def run(*names, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = reporting.deliverable_check([str(d / n) for n in names], **kw)
        return r, buf.getvalue()

    r_err, o_err = run("analysis.py")
    r_cls, o_cls = run("class_example.py")
    r_two, o_two = run("quick.py", "helpers.py")
    r_alone, _ = run("helpers.py")
check("the function reads and runs nothing: a script that would stop with ZeroDivisionError before its run_manifest "
      "call passes, and the first printed line says that no script was run (the reference of this release says so)",
      r_err["passed"] is True and r_err["warnings"] == [] and "1 script(s) read, none run" in o_err
      and "PASSED on the two items read" in o_err, o_err[-300:])
check("the function cannot tell a teaching example: a simulated example with no run_manifest call gets "
      "no_run_manifest and 'FAILED', which the sentence of section 4 puts outside the rule of the manifest",
      r_cls["passed"] is False and [w["code"] for w in r_cls["warnings"]] == ["no_run_manifest"]
      and "FAILED: 1 finding" in o_cls, o_cls[-300:])
check("'all the scripts of the delivery in one call': a module of functions passes when the script that imports it "
      "is in the call, and gets the finding when it is checked alone",
      r_two["passed"] is True and [w["code"] for w in r_alone["warnings"]] == ["no_run_manifest"],
      (r_two["passed"], r_alone["warnings"]))
doc = flat(reporting.deliverable_check.__doc__)
check("the docstring of the function still says the two things the reference of this release repeats (without "
      "running them; a teaching example included)",
      "without running them" in doc and "a teaching example included" in doc)

# ---- the rule in the reference, and the entry ----
rules = read("econometrics/references/interpretation-rules.md")
sec = rules.split("## Rules added in v2.12.29\n", 1)[1].split("\n## Rules added in ", 1)[0] \
    if "## Rules added in v2.12.29\n" in rules else ""
_rw = ("0 of 12 sessions without the sentence and in 11 of 12 with it", "p = 0.00001", "6 of 6 and 5 of 6 by request",
       "the twelfth called it, then edited the script to repair an error and did not call it again",
       "the expected intervals in 6 of 6 sessions either way", "USD 0.02 higher per session",
       "No call returned a finding", "the 24 scripts ended with `run_manifest` in both versions",
       "run on 49 deliveries of earlier rounds, the function gave one finding", "8 valid sessions per version in two batches",
       "the 8 with the sentence called the function, 7 of them after the last edit",
       "4 of the 5 of the second batch got `no_run_manifest`", "added no manifest and no study card",
       "in 7 of 8 sessions without the sentence and in 4 of 8 with it",
       "none numbered the eleven blocks of the method card (3 of 3 without it)",
       "2 of 5 answers number the eleven blocks in each version", "7447 and 7328 characters on average",
       "in 5 of 5 answers without the sentence and in 3 of 5 with it, 10 in the other two",
       "the blinding was broken for 4 of the 10 answers", "Five sessions per version cannot see a small effect",
       "Not measured: what a session does with a finding in a Consultant delivery (none occurred); a delivery of "
       "several scripts; the Reviewer mode; sessions of the Claude app; a request in English; and whether the words "
       "on the manifest make a session leave the study card out of a quick calculation",
       "in 4 of the 6 scripts with the sentence and in 6 of 6 without it; in a round of v2.12.24, in 1 of 3")
check("interpretation-rules.md has the section of v2.12.29 before the one of v2.12.28, with two bullets: the sentence "
      "word for word, with what the function does not do (it runs no script; it cannot tell a teaching example), and "
      "what was measured and what was not, each number once; the section says that no function changed and ends "
      "with the last thing not measured",
      lambda: rules.index("## Rules added in v2.12.29\n") < rules.index("## Rules added in v2.12.28\n")
      and len([ln for ln in sec.splitlines() if ln.startswith("- **")]) == 2
      and sec.count('now ends with: "' + SENTENCE.strip() + '"') == 1 and "No function changed." in sec
      and "it reads the scripts and runs none, so it prints \"PASSED\" for a script that stops with an error" in sec
      and "gives `no_run_manifest` for one without the call and prints \"FAILED\": that finding is then outside the rule" in sec
      and missing(flat(sec), _rw) == [] and sec.rstrip().endswith("in a round of v2.12.24, in 1 of 3)."),
      missing(flat(sec), _rw))
_cw = ("41 sessions, 40 valid", "0 of 12 sessions without the sentence and in 11 of 12 with it", "p = 0.00001",
       "6 of 6 and 5 of 6 by request", "6 of 6 sessions either way", "USD 0.02 higher per session",
       "the 24 scripts ended with `run_manifest` in both versions", "on 49 deliveries", "gave one finding",
       "8 valid sessions per version", "7 of them after the last edit", "4 of the 5 got `no_run_manifest`",
       "in 7 of 8 sessions without the sentence and in 4 of 8 with it", "against 3 of 3 without it (p = 0.10)",
       "2 of 5 answers number the eleven blocks in each version", "7447 and 7328 characters on average",
       "p = 0.78", "in 5 of 5 answers without the sentence and in 3 of 5 with it, 10 in the other two",
       "broken for 4 of the 10 answers", "6894 against 7575 characters; p = 0.09",
       "in 4 of the 6 quick-calculation scripts with the sentence and in 6 of 6 without it",
       "from 34875 to 35175 bytes", "section 4 has 10201 bytes and the rule 279 words",
       "section 4 at most 10201 bytes, the delivery rule at most 279 words, the file below 36000 bytes")
check("the CHANGELOG entry quotes the sentence and has each measured number once: the two Consultant requests, the "
      "two batches of the Teacher request, the sizes and the bounds",
      missing(flat(entry), _cw) == [] and entry.count('"' + SENTENCE.strip() + '"') == 1, missing(flat(entry), _cw))
check("the entry says what the release does not show and what was left as it is: no finding in a Consultant delivery, "
      "the check that catches no defect in these sessions, the reading that was not blind, the small effect five "
      "sessions cannot see, the script that passes and stops, the study card, and the plan that missed two bounds",
      missing(flat(entry), ("No call of the Consultant sessions returned a finding",
                            "not that the check catches a defect",
                            "What a session does with a finding in a Consultant delivery was therefore not seen",
                            "was not blind", "Five sessions per version cannot see a small effect",
                            "printed \"PASSED\" for a script that stopped with an error",
                            "too few sessions to tell an effect of the words on the manifest from chance",
                            "The plan of this release had checked only the bound on the whole file",
                            "No function changed", "the description is unchanged")) == [], flat(entry)[:200])

# ---- counts and package ----
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_rc = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
if CURRENT:
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), and the number of test files is the one on disk",
          lambda: _m.group(1) == _rc.group(1) == _md.group(1)
          and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py"))),
          (_m and _m.groups(), _rc and _rc.group(1), _md and _md.group(1)))
else:
    print("SKIP the count of checks: it holds only while 2.12.29 is the current version")
with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
    names = z.namelist()
    packed = z.read("econometrics/SKILL.md").replace(b"\r\n", b"\n").decode("utf-8")
    packed_rules = z.read("econometrics/references/interpretation-rules.md").replace(b"\r\n", b"\n").decode("utf-8")
    packed_rep = z.read("econometrics/scripts/reporting.py").replace(b"\r\n", b"\n").decode("utf-8")
if CURRENT:
    check("the package has this release's SKILL.md, interpretation-rules.md and reporting.py (the same text as the "
          "repository's), and nothing of tools/ or tests/",
          packed == skill and packed_rules == rules and packed_rep == read("econometrics/scripts/reporting.py")
          and not [x for x in names if "usage_" in x or x.startswith(("tools/", "tests/"))],
          (packed == skill, packed_rules == rules))
else:
    print("SKIP the package check: it holds only while 2.12.29 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
