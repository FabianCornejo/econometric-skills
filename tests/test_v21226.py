"""v2.12.26: reporting.deliverable_check and the code of a finding: the release's own checks.

The function and the codes are tested in tests/test_reporting.py (pairs) and tests/test_api_docs.py (the keys the
docstrings give). This file holds what belongs to the release: the version in its three places, that SKILL.md is
the file of v2.12.25 (the function enters with no rule that asks for it), the paragraph of interpretation-rules.md
and the CHANGELOG entry with each measured number once (the measurement is in claude/medicoes-v2.12.26.md and
claude/scripts/v21226 of the development repository), each statement of the texts about what the function does and
does not do tried on the function, and the package.

Run from the repository root:  python3 tests/test_v21226.py
"""
import ast
import hashlib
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
    if isinstance(cond, tuple):
        cond, info = cond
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


TMP = Path(tempfile.mkdtemp())
_k = [0]


def script(text):
    _k[0] += 1
    q = TMP / f"t{_k[0]:02d}.py"
    q.write_bytes(text.encode("utf-8"))
    return q


def codes(text):
    return [w["code"] for w in reporting.deliverable_check(script(text), show=False)["warnings"]]


def _refused(arg, why):
    try:
        reporting.deliverable_check(arg, show=False)
    except ValueError as e:
        return why in str(e)
    return False


def _printed(q):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        reporting.deliverable_check(q)
    return buf.getvalue()


END = "import reporting\nreporting.run_manifest(simulated=True)\n"
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.26 — ", 1)[1].split("\n## v2.12.25 — ", 1)[0] if "## v2.12.26 — " in cl else ""
ef = flat(entry)
check("version 2.12.26 or later in reporting.py and the marketplace; the v2.12.26 entry of the CHANGELOG exists, before "
      "v2.12.25's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 26) and version(mk["version"]) >= (2, 12, 26)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.26 — ") < cl.index("## v2.12.25 — "),
               (reporting.SKILL_VERSION, mk["version"])))

# ---- SKILL.md is the file of v2.12.25
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.25")
check("SKILL.md did not change in v2.12.26: with every later documented change undone it is the file of v2.12.25 "
      "(SHA-256, line ends as LF), and tests/skillmd_changes.py registers no change for 2.12.26",
      lambda: (bad == [] and sha(undone) == "6bb6110d0b4c398ebbfaabbe6b4787ca14fe457fac88bca1c9f426b8a5c35b82"
               and "2.12.26" not in [v for v, _ in SC.CHANGES["SKILL.md"]], (bad, sha(undone))))

# ---- the paragraph of interpretation-rules.md
rules = read("econometrics/references/interpretation-rules.md")
sec = rules.split("## Rules added in v2.12.26\n", 1)[1].split("\n## Rules added in ", 1)[0] \
    if "## Rules added in v2.12.26\n" in rules else ""
sf = flat(sec)
check("interpretation-rules.md has the section of v2.12.26 before the one of v2.12.25, with its three bullets",
      lambda: (rules.index("## Rules added in v2.12.26\n") < rules.index("## Rules added in v2.12.25\n")
               and re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)
               == ["A delivered script can be read before it goes out.", "What was measured, and what was not.",
                   "A finding has a code."], re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)))
MEASURED = ("38 saved Claude Code sessions", "37 deliveries with a script, 41 scripts", "missing in 2 deliveries",
            "34 deliveries of an analysis of a data file")
check("the section and the CHANGELOG entry give each measured number once, the same in both: the sessions, the "
      "deliveries and scripts, the 2 deliveries without the manifest, the 34 with nothing found",
      lambda: (missing(sf, MEASURED) == [] and missing(ef, MEASURED) == [], (missing(sf, MEASURED), missing(ef, MEASURED))))
check("both texts say what the sample cannot show: no script with such a path (finding one is tested on constructed "
      "scripts only), no session of the Claude app, no Teacher-mode script, no measure of how often a session would "
      "call the function",
      lambda: (missing(sf, ("so finding a path is tested only on constructed scripts", "Not measured: sessions of the "
                            "Claude app, where the working folder is the sandbox", "scripts of the Teacher mode",
                            "how often a session would call the function, since nothing in `SKILL.md` asks for it")) == []
               and missing(ef, ("so finding a path is tested only on constructed scripts", "No session of the Claude "
                                "app, where the working folder is the sandbox and such a path is more likely: not "
                                "measured", "No script of the Teacher mode", "Nothing measures how often a session "
                                "would call the function")) == []))
check("the entry gives the three decisions with their numbers: the alarm in 3 scripts of 2 deliveries when every file "
      "is read on its own, the study card left out (of its 3 alarms one was false), and no sentence of SKILL.md",
      lambda: missing(ef, ("gave an alarm in 3 scripts of 2 deliveries that are in order", "of its 3 alarms one was "
                           "false, a Reviewer's re-analysis", "No sentence of `SKILL.md` asks for the function",
                           "gave the prototype's result script by script",
                           "which first had to reproduce its own log of 20 December on its 35 sessions, and did")) == [])

# ---- what the texts say the function does, tried on the function
PATHS = {"/mnt/user-data": 'D = "/mnt/user-data/uploads/a.csv"\n', "/mnt/skills": 'D = "/mnt/skills/user/x"\n',
         "/mnt/project": 'D = "/mnt/project/a.csv"\n', "/mnt/attach": 'D = "/mnt/attach/a.csv"\n',
         "/home/claude": 'D = "/home/claude/a.csv"\n', "/tmp/claude...": 'D = "/tmp/claude-0/a.csv"\n',
         "AppData\\Local\\Temp\\claude\\": 'D = r"C:\\Users\\x\\AppData\\Local\\Temp\\claude\\s\\1\\scratchpad\\a.csv"\n',
         "plugins/cache/<marketplace>/econometrics/<version>": 'D = "~/.claude/plugins/cache/econometric-skills/econometrics/2.12.26/scripts"\n'}
for _name, _src in PATHS.items():
    check(f"the path the section and the entry name as {_name} is written in both, in code marks, and a script that "
          "carries it is refused with 'forbidden_path' and nothing else",
          lambda n=_name, s=_src: (f"`{n}`" in sec and f"`{n}`" in entry and codes(s + END) == ["forbidden_path"],
                                   (f"`{n}`" in sec, f"`{n}`" in entry, codes(s + END))))
check("'comments included': the same path in a comment is refused; 'never runs it': a script that would stop the "
      "interpreter is read and passes",
      lambda: (codes("# saved in /home/claude/a.csv\n" + END) == ["forbidden_path"]
               and codes("import sys\nsys.exit(3)\n" + END) == [], codes("# saved in /home/claude/a.csv\n" + END)))
check("'the manifest is asked of the delivery': a script with the manifest and a module without it pass in one call, "
      "and the module alone gives 'no_run_manifest'",
      lambda: (reporting.deliverable_check([script(END), script("def f():\n    return 1\n")], show=False)["passed"]
               and codes("def f():\n    return 1\n") == ["no_run_manifest"]))
_UNSEEN = ('import reporting\ngetattr(reporting, "run_manifest")(simulated=True)\n',
           "import functools, reporting\nfunctools.partial(reporting.run_manifest, simulated=True)()\n",
           "import reporting\nf, g = reporting.run_manifest, 1\nf(simulated=True)\n",
           "import reporting\nf: object = reporting.run_manifest\nf(simulated=True)\n")
_NB = TMP / "a.ipynb"
_NB.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}', encoding="utf-8")
check("the limits the docstring and the entry state hold as stated: the study card is not read (a manifest that names "
      "a card that does not exist passes), a path built in pieces is not seen, a call under a condition that never "
      "holds or inside a function that is never called counts, four calls the syntax tree does not show are not "
      "seen (getattr, partial, unpacking, an annotated assignment), /home/claude inside a longer path is not taken "
      "for the sandbox folder, a notebook and a folder are refused, each for its own reason",
      lambda: (codes('import reporting\nreporting.run_manifest(simulated=True, study_card="nao_existe.json")\n') == []
               and codes('import os\nD = os.path.join("/home", "claude", "a.csv")\n' + END) == []
               and codes("import reporting\nif False:\n    reporting.run_manifest()\n") == []
               and "study card" in reporting.deliverable_check.__doc__ and "A path built in pieces" in entry
               and "a call under a condition that never holds, or inside a function that is never called, counts as a call" in entry
               and codes("import reporting\ndef end():\n    reporting.run_manifest(simulated=True)\n") == []
               and [codes(s_) for s_ in _UNSEEN] == [["no_run_manifest"]] * 4
               and missing(flat(reporting.deliverable_check.__doc__), ("through getattr or functools.partial", "(unpacking, an annotated assignment)",
                                                                      "inside a function that is never called")) == []
               and "a call through `getattr` or `functools.partial`, or by a name bound by unpacking or by an annotated assignment" in entry
               and codes('D = "/data/home/claude/x.csv"\n' + END) == [] and "`/home/claude` after a letter, a digit or a dot" in entry
               and _refused(_NB, "reads .py scripts only") and _NB.is_file() and _refused(TMP, "is a folder")))


check("'PASSED' says two things and no more: the printed line names what is not read, as the section says",
      lambda: ("\"PASSED\" says those two things and no more" in sec
               and _printed(script(END)).splitlines()[-1]
               == "  PASSED (two items only: the study card, the numbers and the answer are not read)"))


# ---- the codes: the ones the entry names are the ones in the source, function by function
def _codes_in(func):
    src = Path(reporting.__file__).read_text(encoding="utf-8")
    node = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == func][0]
    return {k.value.value for n in ast.walk(node) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_finding"
            for k in n.keywords if k.arg == "code"}


def _codes_named(func):
    m = re.search(r"`%s` \(((?:`[a-z_]+`(?:, )?)+)\)" % func, entry)
    return set(re.findall(r"`([a-z_]+)`", m.group(1))) if m else set()


check("the entry names, function by function, the codes that are in the source of study_card and run_manifest (3 and "
      "7, one of them in both), and the three of deliverable_check",
      lambda: (_codes_named("study_card") == _codes_in("study_card") and len(_codes_in("study_card")) == 3
               and _codes_named("run_manifest") == _codes_in("run_manifest") and len(_codes_in("run_manifest")) == 7
               and _codes_in("study_card") & _codes_in("run_manifest") == {"card_changed_by_hand"}
               and _codes_in("deliverable_check") == {"forbidden_path", "no_run_manifest", "script_not_parsed"}
               and all(f"`{c}`" in entry for c in _codes_in("deliverable_check")),
               (_codes_named("study_card"), _codes_named("run_manifest"))))
check("the functions of the other modules pass no code yet (the entry says so): no call to _finding with code= outside "
      "reporting.py, read from the sources; this check goes when the first module is revised",
      lambda: ("The other functions' findings get a code when their module is revised." in entry
               and [p.name for p in sorted((ROOT / "econometrics" / "scripts").glob("*.py")) if p.name != "reporting.py"
                    and re.search(r"_finding\([^)]*\bcode=", p.read_text(encoding="utf-8"), re.S)] == [])
      if version(reporting.SKILL_VERSION) == (2, 12, 26) else True)

# ---- the examples named in the entry, VALIDATION.md and the README
_ex = sorted((ROOT / "examples").glob("*.py"))
_exm = [q.name for q in _ex if "no_run_manifest" in [w["code"] for w in reporting.deliverable_check(q, show=False)["warnings"]]]
check("the entry's sentence on the repository's example scripts has the numbers the function gives today (how many "
      "there are, in how many the manifest item fires)",
      lambda: (f"On the {len(_ex)} example scripts of this repository, which are not behind a report, the manifest item "
               f"fires in {len(_exm)}:" in ef, (len(_ex), len(_exm))))
val = read("VALIDATION.md")
check("VALIDATION.md has the row of reporting.deliverable_check at level B, and the README names the function",
      lambda: (len(re.findall(r"^\| `reporting\.deliverable_check` \| B \|", val, re.M)) == 1
               and "`reporting.deliverable_check` (v2.12.26)" in read("README.md")))
check("the entry gives the mutants and the pairs as counted: 23 pairs for paths and 17 for calls in "
      "tests/test_reporting.py (the lengths of its two tables, read by AST)",
      lambda: ({n.targets[0].id: len(n.value.elts) for n in ast.parse(read("tests/test_reporting.py")).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("_FORB", "_MAN")}
               == {"_FORB": 23, "_MAN": 17} and "23 for paths" in ef and "17 for calls" in ef
               and "112 mutants of the new code, 112 caught with a FAIL line" in ef))

# ---- counts and package
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_rc = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
if version(reporting.SKILL_VERSION) == (2, 12, 26):
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), and the number of test files is the one on disk",
          lambda: (_m.group(1) == _rc.group(1) == _md.group(1)
                   and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py"))),
                   (_m and _m.groups(), _rc and _rc.group(1), _md and _md.group(1))))
else:
    print("SKIP the count of checks: it holds only while 2.12.26 is the current version")
with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
    names = z.namelist()
    packed = z.read("econometrics/scripts/reporting.py").replace(b"\r\n", b"\n").decode("utf-8")
    packed_rules = z.read("econometrics/references/interpretation-rules.md").replace(b"\r\n", b"\n").decode("utf-8")
    packed_skill = z.read("econometrics/SKILL.md").replace(b"\r\n", b"\n").decode("utf-8")
if version(reporting.SKILL_VERSION) == (2, 12, 26):
    check("the package has this release's reporting.py (with deliverable_check), interpretation-rules.md and SKILL.md "
          "(the same text as the repository's), and nothing of tools/ or tests/",
          lambda: (packed == read("econometrics/scripts/reporting.py") and "def deliverable_check(" in packed
                   and packed_rules == rules and packed_skill == skill
                   and not [x for x in names if x.startswith(("tools/", "tests/"))], (packed_rules == rules,)))
else:
    print("SKIP the package check: it holds only while 2.12.26 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
