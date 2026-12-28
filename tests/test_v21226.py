"""v2.12.26: reporting.deliverable_check and the code of a finding: the release's own checks.

The function and the codes are tested in tests/test_reporting.py (tables of scripts) and tests/test_api_docs.py (the
keys the docstrings give). This file holds what belongs to the release: the version in its three places, that SKILL.md is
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
import io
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
# v2.12.27: study_card, run_manifest, deliverable_check and cross_check print a line (and the finding) also with
# show=False. The calls this file makes outside a capture would put those lines between its PASS and FAIL lines: what a
# check does not capture goes to this buffer, and the lines of the file go to the real output through say().
# say() flushes each line: at exit Python flushes the stream that sys.stdout names, which is the buffer, and the real
# output only when the object is released. Under `coverage run` it is not, and the last block of the lines of this
# file was lost with exit code 0 (the CI job that measures coverage, second CI of this release's corrections).
_STDOUT = sys.stdout
sys.stdout = io.StringIO()


def say(*a):
    print(*a, file=_STDOUT, flush=True)



def check(name, cond, info=""):
    if callable(cond):
        try:
            cond = cond()
        except Exception as e:  # noqa: BLE001
            cond, info = False, f"{type(e).__name__}: {e}"
    if isinstance(cond, tuple):
        cond, info = cond
    ok.append(bool(cond))
    say(("PASS " if cond else "FAIL ") + name, "" if cond else info)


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


def script(text, name=None):
    _k[0] += 1
    q = TMP / (name or f"t{_k[0]:02d}.py")
    q.write_bytes(text.encode("utf-8"))
    return q


def codes(*texts):
    """The codes of the findings for one call with these scripts (texts, or paths already written)."""
    qs = [t if isinstance(t, Path) else script(t) for t in texts]
    return [w["code"] for w in reporting.deliverable_check(qs if len(qs) > 1 else qs[0], show=False)["warnings"]]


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
DOC = flat(reporting.deliverable_check.__doc__)
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.26 — ", 1)[1].split("\n## v2.12.25 — ", 1)[0] if "## v2.12.26 — " in cl else ""
ef = flat(entry)
check("version 2.12.26 or later in reporting.py and the marketplace; the v2.12.26 entry of the CHANGELOG exists, before "
      "v2.12.25's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 26) and version(mk["version"]) >= (2, 12, 26)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.26 — ") < cl.index("## v2.12.25 — "),
               (reporting.SKILL_VERSION, mk["version"], entry.count("@@"))))

# ---- SKILL.md is the file of v2.12.25
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.25")
check("SKILL.md did not change in v2.12.26: with every later documented change undone it is the file of v2.12.25 "
      "(SHA-256, line ends as LF), and tests/skillmd_changes.py registers no change for 2.12.26",
      lambda: (bad == [] and sha(undone) == "6bb6110d0b4c398ebbfaabbe6b4787ca14fe457fac88bca1c9f426b8a5c35b82"
               and "2.12.26" not in [v for v, _ in SC.CHANGES["SKILL.md"]], (bad, sha(undone))))

# ---- the section of interpretation-rules.md and the CHANGELOG entry
rules = read("econometrics/references/interpretation-rules.md")
sec = rules.split("## Rules added in v2.12.26\n", 1)[1].split("\n## Rules added in ", 1)[0] \
    if "## Rules added in v2.12.26\n" in rules else ""
sf = flat(sec)
check("interpretation-rules.md has the section of v2.12.26 before the one of v2.12.25, with its four bullets",
      lambda: (rules.index("## Rules added in v2.12.26\n") < rules.index("## Rules added in v2.12.25\n")
               and re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)
               == ["The scripts of a delivery can be read before they go out.", "The manifest item and the rule it reads.",
                   "What was measured, and what was not.", "A finding has a code."], re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)))
SAMPLE = ("38 saved Claude Code sessions", "37 deliveries with a script, 41 scripts; 2 deliveries have more than one script")
check("the section and the CHANGELOG entry give the sample once each, in the same words (the sessions, the deliveries, "
      "the scripts, the deliveries with more than one script), and what the manifest item flags in it: 4 scripts in 3 "
      "deliveries; the entry also gives the 1 delivery of 34 analyses of a data file",
      lambda: (missing(sf, SAMPLE + ("flags 4 scripts in 3 deliveries",)) == []
               and missing(ef, SAMPLE + ("on the 41 scripts it flags 4, in 3 deliveries",
                                         "In the 34 deliveries of an analysis of a data file it flags 1")) == [],
               (missing(sf, SAMPLE + ("flags 4 scripts in 3 deliveries",)), missing(ef, SAMPLE))))
NOT_SF = ("so finding a path is tested only on constructed scripts", "a script that gives no number to the report and that "
          "nobody imports (a data generator), which gets the finding", "sessions of the Claude app, where the working folder "
          "is the sandbox", "scripts of the Teacher mode", "a session that delivers numbers and no script, which gives the "
          "function nothing to read", "how often a session would call the function, since nothing in `SKILL.md` asks for it",
          "was chosen after these data were seen")
NOT_EF = ("so finding a path is tested only on constructed scripts", "the sample has none, so that side is not measured",
          "No session of the Claude app, where the working folder is the sandbox and such a path is more likely: not measured",
          "No script of the Teacher mode", "numbers delivered with no script give the function nothing to read",
          "Nothing measures how often a session would call the function",
          "It was chosen after the data were seen, so its count is inside the sample",
          "shows that the port lost nothing, and no more", "no session has been shown them")
check("both texts say what the sample cannot show, each limit once: no script with a listed path, no script that gives "
      "no number and that nobody imports, no session of the Claude app, no Teacher-mode script, a delivery with no "
      "script, how often a session would call the function, and that the rule of the manifest was chosen after the data",
      lambda: (missing(sf, NOT_SF) == [] and missing(ef, NOT_EF) == [], (missing(sf, NOT_SF), missing(ef, NOT_EF))))
TOLD = ("which first had to reproduce its own log of 20 December on its 35 sessions, and did",
        "which the author read as scratch files left in the folder",
        "both gave numbers to the answer and both were listed as delivered",
        "The user then chose the rule the review proposed, which is the one released",
        "By the letter of the rule written before the result, a folder could have been read",
        "The author took the scripts by name all the same",
        "of its 3 alarms one was false, a Reviewer's re-analysis",
        "was wrong in that one delivery; the user kept the decision for this release")
check("the entry tells the measurement as it went: the detector that reproduced its own log, the reading of two side "
      "checks that was wrong and what showed it, who chose the rule released, that taking the scripts by name was the "
      "author's choice and not what the rule written before asked, the study card left out with its count, and the "
      "reason given for no sentence in SKILL.md, wrong in one delivery",
      lambda: (missing(ef, TOLD) == [], missing(ef, TOLD)))

# ---- the list of paths: the same nine in the function, its docstring, the section and the entry; each one found
PATHS = {"/mnt/user-data": 'D = "/mnt/user-data/uploads/a.csv"\n', "/mnt/skills": 'D = "/mnt/skills/user/x"\n',
         "/mnt/project": 'D = "/mnt/project/a.csv"\n', "/mnt/attach": 'D = "/mnt/attach/a.csv"\n',
         "/home/claude": 'D = "/home/claude/a.csv"\n', "/root/.claude": 'D = "/root/.claude/skills/synced/x/econometrics"\n',
         "/tmp/claude[-N]": 'D = "/tmp/claude-0/a.csv"\n',
         "AppData\\Local\\Temp\\claude\\": 'D = r"C:\\Users\\x\\AppData\\Local\\Temp\\claude\\s\\1\\scratchpad\\a.csv"\n',
         "plugins/cache/<marketplace>/econometrics/<version>": 'D = "~/.claude/plugins/cache/econometric-skills/econometrics/2.12.26/scripts"\n'}
_first = entry.split("\n- **The list of paths is a list", 1)[0]          # the entry up to the end of its first bullet
_sec1 = sec.split("\n- **The manifest item and the rule it reads.**", 1)[0]
check("the list the function prints is the nine paths this test writes, in order",
      lambda: (reporting._FORBIDDEN_LISTED.split(", ") == list(PATHS), reporting._FORBIDDEN_LISTED))
for _name, _src in PATHS.items():
    check(f"the listed path {_name} is written in the first bullet of the section and of the entry (in code marks) and in "
          "the head of the docstring, and a script that carries it gets 'forbidden_path' and nothing else",
          lambda n=_name, s=_src: (f"`{n}`" in _sec1 and f"`{n}`" in _first and n in DOC.split("Returns a dict")[0]
                                   and codes(s + END) == ["forbidden_path"],
                                   (f"`{n}`" in _sec1, f"`{n}`" in _first, n in DOC.split("Returns a dict")[0], codes(s + END))))
check("the three texts say the list is not every sandbox path, and the entry says what was left out and why",
      lambda: ("It is a list, not every sandbox path" in DOC and "The list of paths is a list, not every sandbox path" in sf
               and missing(ef, ("The list of paths is a list, not every sandbox path", "`/root` outside `.claude`, which would "
                                "take every real root user for the sandbox", "none comes from memory")) == []
               and codes('D = "/root/dados.csv"\n' + END) == [], missing(ef, ("`/root` outside `.claude`",))))
check("'comments included': a listed path in a comment is found; 'never runs them': a script that would stop the "
      "interpreter is read and passes",
      lambda: (codes("# saved in /home/claude/a.csv\n" + END) == ["forbidden_path"]
               and codes("import sys\nsys.exit(3)\n" + END) == [] and "comments included" in DOC
               and "without running them" in DOC, codes("# saved in /home/claude/a.csv\n" + END)))
check("which paths count, as the entry says: not after a letter, a digit, a dot, ~ or a closing brace (one script for "
      "each passes, six in all), not a longer name (four pass, one of them /tmp/claude-notes), and at the end of a "
      "sentence it does, as does /tmp/claude-0",
      lambda: ([codes(s + END) for s in ('D = "/data/home/claude/x"\n', 'U = "https://x.org/home/claude/x"\n',
                                         'V = "http://127.0.0.1/home/claude/x"\n', 'D = "./tmp/claude/x"\n',
                                         'D = "~/tmp/claude-test/x"\n', 'b = "."\nD = f"{b}/mnt/user-data/x"\n',
                                         'D = "/home/claudia/x"\n', 'D = "/tmp/claude.csv"\n', 'D = "/mnt/user-data.bak/x"\n',
                                         'D = "/tmp/claude-notes/x"\n')] == [[]] * 10
               and codes("# saved in /home/claude.\n" + END) == ["forbidden_path"]
               and codes('D = "/tmp/claude-0/x"\n' + END) == ["forbidden_path"]
               and missing(ef, ("after a letter, a digit, a dot, `~` or the closing brace of an interpolated piece it does not",
                                "`/data/home/claude`", "`./tmp/claude`", "`~/tmp/claude-test`", "`/tmp/claude.csv`",
                                "`/mnt/user-data.bak`", "after `/tmp/claude` only a hyphen and a number count",
                                "at the end of a string, of a line or of a sentence it does")) == [],
               missing(ef, ("after a letter, a digit, a dot, `~` or the closing brace of an interpolated piece it does not",
                            "after `/tmp/claude` only a hyphen and a number count"))))
check("a path joined at run time is not seen and a path written whole inside an f-string is, as the docstring and the "
      "entry say",
      lambda: (codes('import os\nD = os.path.join("/home", "claude", "a.csv")\n' + END) == []
               and codes('n = 1\nD = f"/home/claude/saida_{n}.csv"\n' + END) == ["forbidden_path"]
               and "A path joined at run time (os.path.join, a piece interpolated in an f-string) is not text and is not seen" in DOC
               and "A path joined at run time is not text and is not seen" in ef
               and "a path written whole inside an f-string is" in ef))

# ---- the manifest: each script, unless another script of the call imports it
_main = script("import pecas\n" + END, "principal.py")
_mod = script("def f():\n    return 1\n", "pecas.py")
_side = script("print(1 + 1)\n", "conferencia.py")
check("the rule of the manifest as the three texts state it: a script and the module it imports pass in one call; the "
      "module alone gets the finding; a second script with no call that nobody imports gets it though the first has "
      "the manifest (the delivery the first version let pass)",
      lambda: (codes(_main, _mod) == [] and codes(_mod) == ["no_run_manifest"] and codes(_main, _mod, _side) == ["no_run_manifest"]
               and "except a script that another script of the same call imports (a module)" in DOC
               and "a script with no call to `run_manifest` that no other script of the call imports" in sf
               and missing(ef, ("The manifest is asked of each script, unless another script of the call imports it",
                                "neither does a second script with no call that nobody imports, though the first has the manifest")) == [],
               (codes(_main, _mod), codes(_mod), codes(_main, _mod, _side))))
_SCOPE = ("it gives the finding for any script of the call without the call, a teaching example included. ",
          "and gives the finding for any script of the call without the call, a teaching example included. ")
check("the scope of the rule is said and not decided: the three texts say the function cannot tell a script that "
      "produces numbers for a report, in one sentence that ends at the teaching example (the docstring and the "
      "reference in the same words), and none says that the item does not apply to some kind of script, that it is "
      "not asked of one, or that the reader decides",
      lambda: ("The function cannot tell which script that is: " + _SCOPE[0] + "A script that another one imports" in DOC
               and "The function cannot tell which script that is: " + _SCOPE[0] + "Nor does it read" in sf
               and "the function cannot tell which script that is, " + _SCOPE[1] + "A script that another one imports" in ef
               and not [t for t in (DOC, sf, ef) if re.search(r"does not apply to|it does not apply|is not asked of a|"
                                                               r"not required (?:of|for)|the reader (?:says|decides)",
                                                               t.replace("\"does not apply\"", ""))],
               [bool(re.search(r"does not apply|the reader", t)) for t in (DOC, sf, ef)]))
_wmod = script("import reporting\ndef fecha():\n    return reporting.run_manifest(simulated=True)\n", "comum.py")
_wa = script("import comum\ncomum.fecha()\n", "estimar.py")
_cyc = [script("import volta_b\nprint(1.5)\n", "volta_a.py"), script("import volta_a\nprint(2.5)\n", "volta_b.py")]
_wnum = [script("import conf_num\n" + END, "principal_num.py"), script("print(1.5)\n", "conf_num.py")]
check("the limits of the rule of the manifest are in the three texts, each with the behaviour it states: a call made "
      "through a function of the imported module is not seen (the script gets the finding); an imported script is "
      "not asked, also when it prints numbers; scripts that import each other pass; with a script that was not "
      "parsed the call is asked of no script",
      lambda: (codes(_wa, _wmod) == ["no_run_manifest"] and codes(*_wnum) == [] and codes(_wnum[1]) == ["no_run_manifest"]
               and codes(*_cyc) == [] and codes(_cyc[0]) == ["no_run_manifest"]
               and codes(_side, script("def f(:\n", "quebra.py")) == ["script_not_parsed"]
               and missing(DOC, ("a function of a module the script imports that makes the call",
                                 "is taken for a module and is not asked for the call: also when it prints numbers of its own, "
                                 "when the import is written where it never runs",
                                 "Scripts that import each other in a circle pass with no call in any",
                                 "the call is then asked of no script of the call")) == []
               and missing(ef, ("a function of a module the script imports that makes the call",
                                "is taken for a module and is not asked for the call: also when it prints numbers of its own, "
                                "when the import is written where it never runs",
                                "Scripts that import each other in a circle pass with no call in any",
                                "the call is asked of no script of the call")) == []
               and missing(sf, ("A call made through a function of a module the script imports is not seen in the script",
                                "is taken for a module and is not asked for the call: also when it prints numbers of its own, "
                                "when the import is written where it never runs",
                                "Scripts that import each other in a circle pass with no call in any",
                                "the call is asked of no script")) == [],
               (codes(_wa, _wmod), codes(*_cyc), missing(DOC, ("a function of a module the script imports that makes the call",)),
                missing(ef, ("the call is asked of no script of the call",)), missing(sf, ("the call is asked of no script",)))))
check("what the function does not read, as the docstring says: the study card (a manifest that names a card that does "
      "not exist passes) and the place and the arguments of the call (run_manifest() as the first statement passes)",
      lambda: (codes('import reporting\nreporting.run_manifest(simulated=True, study_card="nao_existe.json")\n') == []
               and codes("import reporting\nreporting.run_manifest()\nx = 1\n") == []
               and "the study card (run_manifest reports a card that is missing or was changed, when the script passes study_card=)" in DOC
               and "(`reporting.run_manifest()` as the first statement counts)" in DOC
               and "`reporting.run_manifest()` as the first statement passes" in ef))
check("what the texts say of the calls is stated once in each: whose function it is cannot be told, a call that never "
      "runs counts, and a call made in another way is not seen (the scripts are in the table of tests/test_reporting.py)",
      lambda: (missing(DOC, ("whose function it is cannot be told", "A call made in another way is not seen (getattr, "
                             "functools.partial, a name bound by unpacking, by an annotated assignment or from another name, "
                             "a function of a module the script imports that makes the call)",
                             "and the finding is then a false alarm")) == []
               and missing(ef, ("The function cannot tell whose function the name is", "A call made in another way is not seen, "
                                "and the finding is then a false alarm")) == [],
               (missing(DOC, ("whose function it is cannot be told",)), missing(ef, ("The function cannot tell whose function the name is",)))))
_NB = TMP / "a.ipynb"
_NB.write_text('{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}', encoding="utf-8")
check("a notebook and a folder are refused, each for its own reason, as the entry says",
      lambda: (_refused(_NB, "reads .py scripts only") and _NB.is_file() and _refused(TMP, "is a folder")
               and "A folder is refused, and so is a file that is not `.py`" in ef and "`.ipynb` is refused" in ef))
_byte = TMP / "byte.py"
_byte.write_bytes(b"x = 1\n# m\xe9dia\n")
check("a script that is not parsed: the byte is said and not 'does not compile'; a script that does not compile is said "
      "to; the texts give the Python versions the difference was tried on",
      lambda: ([w["message"] for w in reporting.deliverable_check(_byte, show=False)["warnings"]]
               == ["byte.py has a byte that is not valid utf-8 on line 2, so its calls were not read, and the call to run_manifest was asked of no script of this call"]
               and codes("x = 1\nreturn x\n" + END) == ["script_not_parsed"]
               and "tried on 3.10.20, 3.11.18, 3.12.3, 3.13.18 and 3.14.6" in ef
               and "a byte outside its declared encoding or a null byte" in sf
               and "a byte outside its declared encoding or a null byte" in DOC,
               [w["message"] for w in reporting.deliverable_check(_byte, show=False)["warnings"]]))
check("'PASSED' covers the two items read and no more: the printed line says what was read and what was not, the "
      "Returns block says that passed covers nothing else, and the section says the same",
      lambda: (_printed(script(END)).splitlines()[-2]      # the last one is about the answer (v2.12.36)
               == "  PASSED on the two items read (the listed paths; a call to run_manifest in each script that no other "
                  "imports). Not read: the study card, the numbers, the answer"
               and '"passed" bool, True when none of the three findings below was produced; it covers nothing else' in DOC
               and '"PASSED" says that none of the three findings was produced, and no more' in sf))


# ---- the codes: the ones the entry names are the ones in the source, function by function
def _finding_calls(path, func=None):
    """The calls to _finding in a source file (in one function of it, when named), each as (line, the code or None): the
    code is the keyword code= or a fourth positional argument ("?" when it is not a literal)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func] if func else [tree]
    out = []
    for top in nodes:
        for n in ast.walk(top):
            if isinstance(n, ast.Call) and (getattr(n.func, "id", None) == "_finding" or getattr(n.func, "attr", None) == "_finding"):
                kw = [k.value for k in n.keywords if k.arg == "code"] + list(n.args[3:4])
                out.append((n.lineno, kw[0].value if kw and isinstance(kw[0], ast.Constant) else ("?" if kw else None)))
    return out


def _codes_in(func):
    return {c for _, c in _finding_calls(reporting.__file__, func) if c}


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
               (_codes_named("study_card"), _codes_named("run_manifest"), _codes_in("deliverable_check"))))
_others = [p for p in sorted((ROOT / "econometrics" / "scripts").glob("*.py")) if p.name != "reporting.py"]
_calls = {p.name: _finding_calls(p) for p in _others}
if version(reporting.SKILL_VERSION) == (2, 12, 26):
    check("the functions of the other modules pass no code yet (the entry says so): every call to _finding outside "
          "reporting.py, read by the syntax tree, has no code, by keyword or as a fourth argument (more than 100 calls "
          "are read); this check goes when the first module is revised",
          lambda: ("The other functions' findings get a code when their module is revised." in entry
                   and sum(len(v) for v in _calls.values()) > 100
                   and [(n, ln) for n, v in _calls.items() for ln, c in v if c is not None] == [],
                   (sum(len(v) for v in _calls.values()), [(n, ln) for n, v in _calls.items() for ln, c in v if c is not None][:5])))
else:       # until v2.12.27 this was a check that passed as True in a later version, and counted (first review of v2.12.27)
    say("SKIP the functions of the other modules pass no code yet: it holds only while 2.12.26 is the current version "
        "(the release test of the current version has the check)")

# ---- the examples named in the entry, VALIDATION.md and the README
_ex = sorted(q for q in (ROOT / "examples").glob("*.py") if not q.name.startswith("_"))
_helpers = sorted(q for q in (ROOT / "examples").glob("*.py") if q.name.startswith("_"))


def _examples():
    exm = [q.name for q in _ex if "no_run_manifest" in codes(q, *_helpers)]       # computed here: a call that raises is a FAIL
    return (f"Of the {len(_ex)} example scripts of this repository, each passed with the helper module it imports, "
            f"{len(exm)} have no call to `run_manifest` and get the finding" in ef and len(_helpers) == 1
            and 0 < len(exm) < len(_ex), (len(_ex), len(exm), [q.name for q in _helpers]))


check("the entry's sentence on the repository's example scripts has the numbers the function gives today: how many "
      "examples there are (the helper module is not one) and in how many the finding comes when each is passed with "
      "the helper it imports", _examples)
val = read("VALIDATION.md")
check("VALIDATION.md has the row of reporting.deliverable_check at level B, and the README names the function",
      lambda: (len(re.findall(r"^\| `reporting\.deliverable_check` \| B \|", val, re.M)) == 1
               and "`reporting.deliverable_check` (v2.12.26)" in read("README.md")))
_tables = {n.targets[0].id: len(n.value.elts) for n in ast.parse(read("tests/test_reporting.py")).body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("_FORB", "_MAN", "_IMP", "_COMPILE26")}
check("the entry gives the rows of the tables of tests/test_reporting.py as they are counted here by the syntax tree "
      "(paths, calls, imports, and the seven errors of the compiler); its sentence on the mutants is a record of "
      "the development repository that this test cannot count, and is only required to be there",
      lambda: (f"{_tables['_FORB']} rows for paths" in ef and f"{_tables['_MAN']} for calls and {_tables['_IMP']} for imports" in ef
               and _tables["_COMPILE26"] == 7 and "for seven errors" in ef
               and re.search(r"(\d+) mutants of the new code, \1 caught with a FAIL line", ef) is not None, _tables))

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
    say("SKIP the count of checks: it holds only while 2.12.26 is the current version")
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
                   and not [x for x in names if x.startswith(("tools/", "tests/"))],
                   (packed == read("econometrics/scripts/reporting.py"), packed_rules == rules, packed_skill == skill)))
else:
    say("SKIP the package check: it holds only while 2.12.26 is the current version")

sys.stdout = _STDOUT          # at exit Python flushes the stream sys.stdout names: the real one again
say(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
