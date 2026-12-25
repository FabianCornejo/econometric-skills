"""v2.12.29: one sentence of section 4 of SKILL.md tells the session to run the delivery check of v2.12.26 after the
last edit of its scripts and says of which scripts the run manifest is asked: the release's own checks.

`reporting.deliverable_check` is tested in tests/test_reporting.py and the harness in tests/test_usage_evals.py.
This file holds what belongs to the release: the version in its three places, the one documented change of SKILL.md
(undone, the file is the one of v2.12.25 to v2.12.28), that the sentence is the measured text and sits where it was
measured, that no rule of section 4 left, the bounds on the size of the section and of the delivery rule (which two
older tests held until this release), that the function does what the reference says of it, the section of
interpretation-rules.md and the CHANGELOG entry (its measured part, and its bullets on the tests, the routing round
and the reviews) as the texts whose numbers were checked against
the logs of the measurement (SHA-256 of each, so that no sentence enters, leaves or changes a number unseen; the
first review found that a list of quoted numbers let both happen), a list of figures and statements that the two texts
must both have (the hashes do not say that the texts agree; the list does, for what is in it), and the package.
The measurements are in claude/medicoes-v2.12.29.md and claude/scripts/v21229 of the development repository.

Run from the repository root:  python3 tests/test_v21229.py
"""
import contextlib
import hashlib
import io
import json
import os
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
check("the two older size checks undo the later documented changes before they measure, keep their own bounds (10000 "
      "bytes and 259 words) and say where the bound on the current file is",
      'SC.undo_since(skill, "SKILL.md", "2.12.9")' in t2129 and '9000 < len(sec4_at9.encode("utf-8")) < 10000' in t2129
      and 'SC.undo_since(skill_md, "SKILL.md", "2.12.28")' in t2610 and "0 < len(deliver_2128.split()) < 259" in t2610
      and "tests/test_v21229.py" in t2129 and "tests/test_v21229.py" in t2610)

# ---- the function does what the reference says of it ----
MARK_DIR = "ECONOMETRICS_TEST_V21229_MARK_DIR"


def mark(name):
    """What a run of the script would leave: a file named after it in the folder of the test. The folder comes from
    the environment and not from __file__, so that the text run by exec(), by import or in a child process leaves it
    too (the second review: with __file__ an exec() of the text raised NameError and left nothing)."""
    return f"import os\nopen(os.path.join(os.environ[{MARK_DIR!r}], {name + '.ran'!r}), 'w').close()\n"


SK = "import os, sys\nsys.path.insert(0, os.environ.get('ECONOMETRICS_SKILL_DIR', '.'))\nimport reporting\n"
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    os.environ[MARK_DIR] = str(d)
    (d / "analysis.py").write_text(mark("analysis") + SK + "x = 1 / 0\nreporting.run_manifest(simulated=True)\n",
                                   encoding="utf-8")
    (d / "class_example.py").write_text(mark("class_example") + "import numpy as np\n"
                                        "print(np.random.default_rng(1).normal(size=3).mean())\n", encoding="utf-8")
    (d / "helpers.py").write_text(mark("helpers") + "def twice(x):\n    return 2 * x\n", encoding="utf-8")
    (d / "quick.py").write_text(mark("quick") + SK + "import helpers\nprint(helpers.twice(21))\n"
                                "reporting.run_manifest(simulated=True)\n", encoding="utf-8")

    def run(*names, **kw):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = reporting.deliverable_check([str(d / n) for n in names], **kw)
        return r, buf.getvalue()

    r_err, o_err = run("analysis.py")
    r_cls, o_cls = run("class_example.py")
    r_two, o_two = run("quick.py", "helpers.py")
    r_alone, _ = run("helpers.py")
    left = sorted(x.name for x in d.iterdir())
    del os.environ[MARK_DIR]
check("the function reads and runs nothing: a script that would stop with ZeroDivisionError before its run_manifest "
      "call passes, the first printed line says that no script was run (the reference of this release says so), and "
      "none of the four scripts ran or was imported or had its text executed: each would have written a file named "
      "after it, and the folder holds the four scripts only",
      r_err["passed"] is True and r_err["warnings"] == [] and "1 script(s) read, none run" in o_err
      and "PASSED on the two items read" in o_err and left == ["analysis.py", "class_example.py", "helpers.py", "quick.py"],
      (o_err[-200:], left))
check("the function cannot tell a teaching example: a simulated example with no run_manifest call gets "
      "no_run_manifest and 'FAILED', which the sentence of section 4 puts outside the rule of the manifest; the "
      "action of the finding is the text the sessions of the measurement read ('if the script produces numbers "
      "for a report, end it with ...'), which does not speak of a teaching example (in the backlog)",
      r_cls["passed"] is False and [w["code"] for w in r_cls["warnings"]] == ["no_run_manifest"]
      and "FAILED: 1 finding" in o_cls
      and "if the script produces numbers for a report, end it with reporting.run_manifest" in flat(o_cls), o_cls[-300:])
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
SEC_SHA = "a36adf17b6d1708d61675ca2bf5fa609787458f168c4e9967bef7341423d7be1"
ENTRY_SHA = "c8a945c3120e9e7503c657626091ba01ab9ea88c105ba08c9b104b798f67a5db"
bullets = [ln.split("**")[1] for ln in sec.splitlines() if ln.startswith("- **")]
check("interpretation-rules.md has the section of v2.12.29 before the one of v2.12.28, with seven bullets: the sentence "
      "word for word with what the function does not do (it runs no script; it cannot tell a teaching example), what "
      "was measured, the quick request measured again, the sessions that leave the skeleton, the Consultant request "
      "with no data yet, the Teacher request, and what was not measured; the section says that no function changed "
      "and is the text whose numbers were checked against the logs (SHA-256 of the whole section)",
      lambda: rules.index("## Rules added in v2.12.29\n") < rules.index("## Rules added in v2.12.28\n")
      and bullets == ["Run the delivery check after the last edit.", "What was measured.",
                      "The quick request, measured again.", "Sessions that leave the skeleton",
                      "A Consultant request with no data yet", "The Teacher request", "Not measured:"]
      and sec.count('now ends with: "' + SENTENCE.strip() + '"') == 1 and "No function changed." in sec
      and "it reads the scripts and runs none, so it prints \"PASSED\" for a script that stops with an error" in sec
      and "gives `no_run_manifest` for one without the call and prints \"FAILED\": that finding is then outside the rule" in sec
      and sha(sec) == SEC_SHA,
      (bullets, sha(sec)))
check("the two older statements of the reference that this section leans on are as they were: the rule "
      "'Deliverables carry a run manifest' still asks the manifest of 'every script that produces numbers for a "
      "report', and the section of v2.12.26 still says that the function 'reads the files, never runs them'",
      rules.count("- **Deliverables carry a run manifest.** Every script that produces numbers for a report ends with "
                  "`reporting.run_manifest(") == 1
      and rules.count('`reporting.deliverable_check(["analysis.py", "helpers.py"])` reads the files, never runs them, '
                      "and returns findings") == 1)
measured = entry.split("\n- **Tests:**", 1)[0]
check("the CHANGELOG entry quotes the sentence once, and its part before the bullet on the tests (the origin, the "
      "sentence, the three stages of the measurement, the reading blind to the version, the sessions that leave the "
      "skeleton, the request with no data yet, the Teacher mode, the owner's decision, what was seen and left, and "
      "the two older bounds) is the text whose numbers were checked against the logs (SHA-256)",
      entry.count('"' + SENTENCE.strip() + '"') == 1 and "\n- **Tests:**" in entry and sha(measured) == ENTRY_SHA
      and "No function changed" in measured and "the description is unchanged" in measured, sha(measured))
_both = ("0 of 12 sessions without the sentence and in 11 of 12 with it", "p = 0.00001", "6 of 6 and 5 of 6 by request",
         "USD 0.02 higher per session", "the 24 scripts ended with `run_manifest` in both versions",
         "2936 against 3384 characters", "in 3 of 6 sessions against 6 of 6", "in 4 of 6 scripts against 6 of 6",
         "12 sessions without the sentence, 14 with it",
         "in 9 of 12 sessions without the sentence and in 12 of 14 with it (p = 0.63)", "in 0 of 12 and in 12 of 14",
         "3143 against 3466 characters, p = 0.03", "11.39 without the sentence and 11.29 with it",
         "11.39 either way in the 36 sessions", "2335 against 2595 in those 36 (p = 0.005)",
         "4.56 against 5.00 in the 36 (p = 0.30)", "0.64 item",
         "5 of the 39 answers", "Three of the 21 quick-request sessions", "against 0 of 18 without it (p = 0.23)",
         "12, 11 and 9 of the 12 items", "125 sessions on record", "5 sessions without the sentence and 4 with it",
         "a rate up to 0.53 is still compatible", "in 7 of 8 sessions without the sentence and in 4 of 8 with it",
         "in 5 of 8 and in 1 of 8 (p = 0.12)", "2 of 5 answers number the eleven blocks in each version",
         "7447 and 7328 characters on average",
         "in 5 of 5 answers without the sentence and in 3 of 5 with it, 10 in the other two",
         "1 of the 5 with the sentence was read blind", "a fall from 90% to 20% in 54% of the trials",
         "6894 against 7575 characters", "in 4 of 6 sessions without the sentence and in 1 of 6 with it (p = 0.24)",
         # the second review: three figures the two texts gave and the list did not have
         "76 sessions in three stages", "p = 0.82", "p = 0.005",
         # the second review: what the texts gave in the 36 sessions only, the limit of the reading, the second reader
         "2310 characters against 2595 in the 39 answers (p = 0.001)", "4.00 against 5.00 in the 39 (p = 0.047)",
         "in 18 of 18 sessions without the sentence and in 15 of 21 with it",
         "the three sessions that left the skeleton and three of the first batch",
         "the same twelve items in fewer words, and fewer points outside them",
         "the reading marks whether an item is there, not how far it goes",
         "613 of the 624 marks", "11.72 items against 11.48 (p = 0.36",
         "Claude Code 2.1.339 with the model `claude-opus-5-5`", "a simulation the user asks for (power, Monte Carlo)",
         "a request with panel data", "differed from the plugin of v2.12.28 in `SKILL.md` only",
         "(the two batches together, counted after the rules)",
         "(both then loaded `econometrics`, so they had the sentence before they answered)")
check(f"the reference and the entry agree on the {len(_both)} figures and statements listed in this file, each once in "
      "each text (so that one of them cannot be corrected in one text without the other; what is outside the list is "
      "held by the two hashes only)",
      missing(flat(sec).lower(), [w.lower() for w in _both]) == []
      and missing(flat(measured).lower(), [w.lower() for w in _both]) == [] and len(set(_both)) == len(_both),
      (missing(flat(sec).lower(), [w.lower() for w in _both]), missing(flat(measured).lower(), [w.lower() for w in _both])))

# the bullets after the measured part: until the second review no check held them (a number of the routing round or
# of the reviews could change unseen), and the count of test_v21228.py was checked only through a difference
tail = entry.split("\n- **Tests:**", 1)[1].split("\n- **Checks:**", 1)[0] if "\n- **Tests:**" in entry and "\n- **Checks:**" in entry else ""
TAIL_SHA = "262cb8cd0f8e01c176da9336f2fbd92a15edfd797ef6f3c7783c00bd16262bd6"
check("the three bullets of the entry after the measured part (the tests, the routing round, the reviews) are the "
      "text whose numbers were checked against the logs of the round and the two triages (SHA-256); nothing in the "
      "entry is left as provisional; and the bullet of the counts says in words what happened to test_v21228.py "
      "(from 31 to 28, three checks that are SKIP lines now)",
      sha(tail) == TAIL_SHA and tail.count("\n- **Routing round, with this `SKILL.md`**") == 1
      and tail.count("\n- **Reviews:** two, ") == 1 and "when this entry was written" not in entry
      and "`test_v21228.py` from 31 to 28: three of its checks hold only while 2.12.28 is the current version" in entry,
      sha(tail))

# ---- counts and package ----
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_ar = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files \((\d+) in (\d+) in v2\.12\.28; `test_v21229\.py`, new, (\d+); and "
                r"`test_v21228\.py` from (\d+) to (\d+):", entry)
n_own = len(re.findall(r"^ *check\(", read("tests/test_v21229.py"), re.M))
_rc = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
if CURRENT:
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), the number of test files is the one on disk, the entry gives this file "
          "the number of checks it has, and its total is the one of v2.12.28 plus this file minus the three checks "
          "of test_v21228.py that are SKIP lines now",
          lambda: _m.group(1) == _rc.group(1) == _md.group(1)
          and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py")))
          and int(_ar.group(5)) == n_own and int(_ar.group(2)) == int(_ar.group(4)) + 1
          and int(_ar.group(1)) == int(_ar.group(3)) + n_own - (int(_ar.group(6)) - int(_ar.group(7))),
          (_m and _m.groups(), _rc and _rc.group(1), _md and _md.group(1), _ar and _ar.groups(), n_own))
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
