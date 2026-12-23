"""v2.12.27: with show=False a finding of reporting is still printed; a name the output cannot encode; the codes of
cross_check: the release's own checks.

The behaviour is tested in tests/test_reporting.py (the block of v2.12.27). This file holds what belongs to the release:
the version in its three places, that SKILL.md is still the file of v2.12.25, the section of interpretation-rules.md
and the CHANGELOG entry with each measured number once (the measurement is in claude/medicoes-v2.12.27.md and
claude/scripts/v21227 of the development repository), each statement of the two texts about what the functions do
tried on the functions, and the package.

Run from the repository root:  python3 tests/test_v21227.py
"""
import ast
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import warnings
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


def printed(f, *a, **k):
    """(result, what the call printed, how many Python warnings it emitted)."""
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(buf):
        warnings.simplefilter("always")
        r = f(*a, **k)
    return r, buf.getvalue(), len(w)


def full(ws):
    return "".join(f"  {w['level'].upper()}: {w['message']}\n    action: {w['action']}\n    code: {w['code']}\n" for w in ws)


TMP = Path(tempfile.mkdtemp())
_k = [0]


def new(ext):
    _k[0] += 1
    return TMP / f"t{_k[0]:02d}{ext}"


def script(text):
    q = new(".py")
    q.write_bytes(text.encode("utf-8"))
    return q


K = dict(question="q", estimand="e", design="d")
mk = json.loads(read(".claude-plugin/marketplace.json"))["plugins"][0]
cl = read("CHANGELOG.md")
entry = cl.split("## v2.12.27 — ", 1)[1].split("\n## v2.12.26 — ", 1)[0] if "## v2.12.27 — " in cl else ""
ef = flat(entry)
check("version 2.12.27 or later in reporting.py and the marketplace; the v2.12.27 entry of the CHANGELOG exists, before "
      "v2.12.26's, with no placeholder left in it",
      lambda: (version(reporting.SKILL_VERSION) >= (2, 12, 27) and version(mk["version"]) >= (2, 12, 27)
               and entry != "" and "@@" not in entry and cl.index("## v2.12.27 — ") < cl.index("## v2.12.26 — "),
               (reporting.SKILL_VERSION, mk["version"], entry.count("@@"))))

# ---- SKILL.md is still the file of v2.12.25
skill = read("econometrics/SKILL.md")
undone, bad = SC.undo_since(skill, "SKILL.md", "2.12.25")
check("SKILL.md did not change in v2.12.27: with every later documented change undone it is the file of v2.12.25 "
      "(SHA-256, line ends as LF), tests/skillmd_changes.py registers no change for 2.12.26 or 2.12.27, and the entry "
      "says so",
      lambda: (bad == [] and sha(undone) == "6bb6110d0b4c398ebbfaabbe6b4787ca14fe457fac88bca1c9f426b8a5c35b82"
               and not {"2.12.26", "2.12.27"} & {v for v, _ in SC.CHANGES["SKILL.md"]}
               and "`SKILL.md` did not change, so no routing round was run." in ef, (bad, sha(undone))))

# ---- the section of interpretation-rules.md and the CHANGELOG entry
rules = read("econometrics/references/interpretation-rules.md")
sec = rules.split("## Rules added in v2.12.27\n", 1)[1].split("\n## Rules added in ", 1)[0] \
    if "## Rules added in v2.12.27\n" in rules else ""
sf = flat(sec)
check("interpretation-rules.md has the section of v2.12.27 before the one of v2.12.26, with its four bullets",
      lambda: (rules.index("## Rules added in v2.12.27\n") < rules.index("## Rules added in v2.12.26\n")
               and re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)
               == ["With `show=False` a finding is still printed.", "What was measured, and what was not.",
                   "The findings of `cross_check` have a code.", "A name the output cannot encode does not stop these functions."],
               re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)))
SAMPLE = ("39 saved Claude Code sessions", "each in a folder made for it: 43 scripts", "15 of the 101 calls to these four functions pass `show=False`, in 11 deliveries",
          "In 4 of those calls, of 3 deliveries, the manifest on disk holds a finding that no output of the session shows: each "
          "time the notice that the study card was amended", "In the three, the final answer reports the amendment all the same",
          "Two delivered scripts keep `study_card(..., amend=True, show=False)`")
check("the section and the CHANGELOG entry give the sample once each, in the same words: the sessions and the scripts, "
      "the calls with show=False and their deliveries, the calls whose finding no output of the session shows, that "
      "the answer reports the amendment in the three, and the two scripts that keep amend=True; the entry also gives "
      "the calls by function, which add up",
      lambda: (missing(sf, SAMPLE) == [] and missing(ef, SAMPLE) == []
               and "(10 of 38 calls of `run_manifest`, 4 of 37 of `study_card`, 1 of 26 of `cross_check`; no script calls "
                   "`deliverable_check`" in ef and 10 + 4 + 1 == 15 and 38 + 37 + 26 == 101,
               (missing(sf, SAMPLE), missing(ef, SAMPLE))))
NOT = ("sessions of the Claude app", "Jupyter", "what a session does with these lines",
       "an output sent to a file that nobody reads, which no form of reporting reaches",
       "The other functions of the skill that take `show` were not changed")
check("both texts say what was not measured, each limit once: the Claude app, Jupyter, what a session does with the "
      "lines, an output that nobody reads, and that the other functions with show were not changed, with their count "
      "(66 calls in 25 of the 39 deliveries); the entry adds that whether a finding of theirs is lost was not read",
      lambda: (missing(sf, NOT) == [] and missing(ef, NOT) == []
               and "(66 calls with `show=False` in 25 of the 39 deliveries)" in sf
               and "66 of their calls in 25 of the 39 deliveries pass `show=False` (in 31 functions), and whether a finding "
                   "of theirs is lost that way was not read" in ef, (missing(sf, NOT), missing(ef, NOT))))
TOLD = ("Measured before any code, with the rule of decision written first",
        "Three forms were measured on prototypes outside the package",
        "By the letter of that rule the warning passed",
        "The author recommended against it for two facts the rule had not foreseen, found in the same measurement and told as such",
        "one of the 43 scripts ignores every `UserWarning`", "under `python -W error` a function that returned its result stops the script",
        "The user chose the form released",
        "In the first round of the prototypes 10 of the author's 30 expected results were wrong",
        "one case on each side, not a rate")
check("the entry tells the decision as it went: the measurement before the code, the three forms, that the Python "
      "warning passed by the letter of the rule written before, the two facts found after it that made the author "
      "recommend against it, who chose, the author's 10 wrong expectations of the first round, and that the two "
      "scripts with amend=True are one case on each side; the section gives the two facts in its own words",
      lambda: (missing(ef, TOLD) == [] and "a script that ignores `UserWarning` silences it (1 of the 43 scripts does), and under "
               "`python -W error` it stops the script" in sf, missing(ef, TOLD)))


# ---- the statements of the two texts, tried on the functions
def _amended():
    card = new(".json")
    reporting.study_card(card, show=False, **K)
    reporting.study_card(card, show=False, amend=True, reason="r", question="q", estimand="e", design="d2")
    return card


def _example_line():
    card = _amended()
    reporting._QUIET_SHOWN.clear()
    r1, out1, w1 = printed(reporting.run_manifest, simulated=True, study_card=card, show=False)
    r2, out2, _ = printed(reporting.run_manifest, simulated=True, study_card=card, show=False)
    line = "run_manifest (show=False): 1 finding(s): card_amended"
    return (out1 == "  " + line + "\n" + full(r1["warnings"]) and out2 == "  " + line + "\n" and w1 == 0
            and [w["code"] for w in r2["warnings"]] == ["card_amended"] and f"`{line}`" in sf and f"`{line}`" in ef
            and "No Python warning is emitted." in ef, (out1, out2))


check("the line both texts give as the example is the line run_manifest prints for a card that was amended, with "
      "show=False: under it the finding in full the first time, the line only the second time with the finding still "
      "in 'warnings', and no Python warning, as the entry says", _example_line)


def _later_message():
    a, b = script("print(1.5)\n"), script("print(2.5)\n")
    reporting._QUIET_SHOWN.clear()
    _, out1, _ = printed(reporting.deliverable_check, a, show=False)
    r2, out2, _ = printed(reporting.deliverable_check, b, show=False)
    said = "is in the returned `warnings` and not on the screen"
    return (a.name in out1 and b.name not in out2 and b.name in r2["warnings"][0]["message"]
            and out2 == "  deliverable_check (show=False): 1 finding(s): no_run_manifest\n"
            and "the message of a later finding of the same code (another file, another script, other numbers) " + said in sf
            and "The later findings of a code already printed are in the returned `warnings` and not on the screen, also when "
                "their message differs (another file, another script, other numbers)" in ef, (out1, out2))


check("the limit both texts state, tried: a later finding of a code already printed, about another script, is named in "
      "'warnings' and not on the screen", _later_message)


def _two_in_one_call():
    a, b = script("print(1.5)\n"), script("print(2.5)\n")
    reporting._QUIET_SHOWN.clear()
    r, out, _ = printed(reporting.deliverable_check, [a, b], show=False)
    return (out.count("  WARNING: ") == 2 and a.name in out and b.name in out and len(r["warnings"]) == 2
            and "Two findings of one call that share a new code both come in full" in sf
            and "Two findings of one call that share a new code both come in full" in ef
            and "for `deliverable_check`, pass the scripts of a delivery in one call" in ef, out)


check("'two findings of one call that share a new code both come in full' (both texts), tried on deliverable_check "
      "with two scripts in one call, which is what the entry tells the reader to do", _two_in_one_call)


def _nothing_without_finding():
    card = new(".json")
    reporting._QUIET_SHOWN.clear()
    outs = [printed(reporting.study_card, card, show=False, **K)[1],
            printed(reporting.run_manifest, simulated=True, show=False)[1],
            printed(reporting.deliverable_check, script("import reporting\nreporting.run_manifest(simulated=True)\n"), show=False)[1],
            printed(reporting.cross_check, {"a": 1.0, "b": 1.03}, se=0.1, show=False)[1]]
    return (outs == ["", "", "", ""] and "A call with no finding prints nothing" in sf
            and "A call with no finding prints nothing, as before" in ef, outs)


check("'a call with no finding prints nothing' (both texts), tried on the four functions with show=False",
      _nothing_without_finding)


def _show_true_every_time():
    reporting._QUIET_SHOWN.clear()
    outs = [printed(reporting.cross_check, {"a": 1.0, "b": 3.0}, se=0.2)[1] for _ in range(3)]
    return (all(o.count("  WARNING: Independent routes disagree") == 1 and "(show=False)" not in o for o in outs)
            and "with `show=True` every finding is printed in full every time, as before" in sf
            and "with `show=True` nothing changed: every finding in full, every time" in ef, outs[2])


check("'with show=True every finding is printed in full every time' (both texts), tried three times in a row",
      _show_true_every_time)


def _loop():
    for show, lines_said in ((False, "2003"), (True, "10000")):
        reporting._QUIET_SHOWN.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            for i in range(2000):
                reporting.cross_check({"a": 1.0, "b": 2.0 + i * 1e-3}, se=0.1, show=show)
        got = buf.getvalue().splitlines()
        if len(got) != int(lines_said) or (not show and sum("(show=False)" in l for l in got) != 2000):
            return False, (show, len(got))
    return ("A loop of 2000 calls of `cross_check` with a finding and `show=False` prints 2003 lines, 2000 of them the one line "
            "of the call" in sf and "A loop of 2000 calls of `cross_check` with a finding and `show=False` prints 2003 lines, 2000 "
            "of them the one line of the call (with `show=True` the same loop prints 10000)" in ef, "the sentence")


check("the loop both texts give, run here: 2000 calls of cross_check with a finding print 2003 lines with show=False, "
      "2000 of them the line of the call, and 10000 with show=True (the entry)", _loop)


def _new_interpreter():
    code = (f"import sys\nsys.path.insert(0, {str(ROOT / 'econometrics' / 'scripts')!r})\nimport reporting\n"
            "reporting.cross_check({'a': 1.0, 'b': 3.0}, se=0.2, show=False)\n"
            "reporting.cross_check({'a': 1.0, 'b': 3.0}, se=0.2, show=False)\n")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    outs = [subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, env=env).stdout.decode("utf-8") for _ in range(2)]
    return (all(o.count("  WARNING: ") == 1 and o.count("(show=False)") == 2 for o in outs)
            and "\"The first time\" is by function and by process: a new interpreter prints the finding in full again." in ef
            and "the first time its code comes from that function with `show=False` in the process" in sf, outs)


check("'the first time' is by process, as both texts say: each of two new interpreters prints the finding in full once "
      "and the line twice", _new_interpreter)


# ---- the codes of cross_check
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


XC = ["routes_not_checked", "routes_disagree", "agreement_uninformative", "check_weak"]


def _xc_codes():
    src = [c for _, c in _finding_calls(reporting.__file__, "cross_check")]
    got = [printed(reporting.cross_check, e, se=s)[0]["warnings"] for e, s in (
        ({"a": 1.0}, 0.2), ({"a": 1.0, "b": 3.0}, 0.2), ({"a": 0.10, "b": 0.12}, 0.2), ({"a": 1.0, "b": 1.3}, 0.5))]
    return (sorted(src) == sorted(XC) and [[w["code"] for w in g] for g in got] == [[c] for c in XC]
            and "(`routes_not_checked`, `routes_disagree`, `agreement_uninformative`, `check_weak`)" in ef
            and "`routes_not_checked` (fewer than two routes), `routes_disagree`, `agreement_uninformative` and `check_weak`" in sf
            and all(list(g[0]) == ["level", "message", "action", "code"] for g in got), (src, got))


check("the four codes of cross_check that the entry and the section name are the ones its source passes, each produced "
      "here by its case, as the fourth key of the finding", _xc_codes)
_others = [p for p in sorted((ROOT / "econometrics" / "scripts").glob("*.py")) if p.name != "reporting.py"]
_calls = {p.name: _finding_calls(p) for p in _others}
_in_rep = [c for _, c in _finding_calls(reporting.__file__)]
check("every finding of reporting.py has a code (no call to _finding there is without one), and the functions of the "
      "other modules pass none yet, as the entry says (more than 100 calls are read by the syntax tree); the second "
      "half of this check goes when the first other module is revised",
      lambda: (None not in _in_rep and "?" not in _in_rep and len(_in_rep) >= 17
               and "The other functions' findings get a code when their module is revised." in ef
               and sum(len(v) for v in _calls.values()) > 100
               and ([(n, ln) for n, v in _calls.items() for ln, c in v if c is not None] == []
                    or version(reporting.SKILL_VERSION) != (2, 12, 27)),
               (_in_rep, [(n, ln) for n, v in _calls.items() for ln, c in v if c is not None][:5])))


# ---- a name the output cannot encode
def _escape():
    raw = io.BytesIO()
    strict = io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="\n")
    r = None
    with contextlib.redirect_stdout(strict):
        r = reporting.run_manifest(files=["an\udce1lise.py"], seed=1)
        strict.flush()
    plain = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
    try:
        print("an\udce1lise.py", file=plain)
        plain.flush()
        raised = False
    except UnicodeEncodeError:
        raised = True
    return (raised and raw.getvalue().count(b"an\\udce1lise.py") == 2 and list(r["files"]) == ["an\udce1lise.py"]
            and "an\udce1lise.py" in r["warnings"][0]["message"]
            and "print such a name with an escape (`an\\udce1lise.py`) and return; the returned value keeps the name as given" in sf
            and "They print the name with an escape (`an\\udce1lise.py`) and return; the returned value keeps the name as given" in ef,
            (raised, raw.getvalue()[-200:]))


check("the escape both texts show is what is printed: on a strict UTF-8 output, where print() of the name raises, "
      "run_manifest with a file of that name prints it as an\\udce1lise.py (in the file line and in the finding) and "
      "returns, and the returned value keeps the name as given", _escape)


def _card_field():
    try:
        reporting.study_card(new(".json"), show=False, data="an\udce1lise.csv", **K)
    except UnicodeEncodeError:
        return ("A study card with such text in a field is still refused, with the interpreter's error, when the card is hashed" in sf
                and "Still refused, with the interpreter's error: a study card with such text in a field (the card cannot be hashed)" in ef)
    return False, "no UnicodeEncodeError"


check("the limit both texts state, tried: a study card with such text in a field is refused with the interpreter's "
      "error (UnicodeEncodeError)", _card_field)

# ---- VALIDATION.md, the tests named in the entry, counts and package
val = read("VALIDATION.md")
check("VALIDATION.md: the rows of the four functions say what changed in v2.12.27, each once, and the count of "
      "functions is unchanged (317, as the entry's line of levels says)",
      lambda: (all(len(re.findall(r"^\| `reporting\.%s` \| B \|.*v2\.12\.27" % f, val, re.M)) == 1
                   for f in ("study_card", "run_manifest", "deliverable_check", "cross_check"))
               and "317 public functions" in val and "(317): A replicated against a fixed reference: 153" in ef
               and "(unchanged: no function was added)" in ef))
check("the entry's sentence on the mutants is a record of the development repository that this test cannot count, and "
      "is only required to be there with one number said twice; so is its sentence on the 20 inputs compared with "
      "v2.12.26",
      lambda: (re.search(r"(\d+) mutants of the new code, \1 caught with a FAIL line", ef) is not None
               and "On the output of the four functions over 20 inputs, v2.12.26 and this release print the same with "
                   "`show=True` except the code line of `cross_check`" in ef))
_m = re.search(r"\*\*Checks:\*\* (\d+) in (\d+) files", entry)
_rc = re.search(r"\*\*(\d+) checks\*\* in `tests/`", read("README.md"))
_md = re.search(r"(\d+) tested checks", mk["description"])
if version(reporting.SKILL_VERSION) == (2, 12, 27):
    check("the number of checks is the same in the CHANGELOG entry, the README and the marketplace description (read "
          "from the files, not fixed here), and the number of test files is the one on disk",
          lambda: (_m.group(1) == _rc.group(1) == _md.group(1)
                   and int(_m.group(2)) == len(list((ROOT / "tests").glob("test_*.py"))),
                   (_m and _m.groups(), _rc and _rc.group(1), _md and _md.group(1))))
else:
    print("SKIP the count of checks: it holds only while 2.12.27 is the current version")
with zipfile.ZipFile(ROOT / "dist" / "econometrics.skill") as z:
    names = z.namelist()
    packed = z.read("econometrics/scripts/reporting.py").replace(b"\r\n", b"\n").decode("utf-8")
    packed_rules = z.read("econometrics/references/interpretation-rules.md").replace(b"\r\n", b"\n").decode("utf-8")
    packed_skill = z.read("econometrics/SKILL.md").replace(b"\r\n", b"\n").decode("utf-8")
if version(reporting.SKILL_VERSION) == (2, 12, 27):
    check("the package has this release's reporting.py (with _report_findings), interpretation-rules.md and SKILL.md "
          "(the same text as the repository's), and nothing of tools/ or tests/",
          lambda: (packed == read("econometrics/scripts/reporting.py") and "def _report_findings(" in packed
                   and packed_rules == rules and packed_skill == skill
                   and not [x for x in names if x.startswith(("tools/", "tests/"))],
                   (packed == read("econometrics/scripts/reporting.py"), packed_rules == rules, packed_skill == skill)))
else:
    print("SKIP the package check: it holds only while 2.12.27 is the current version")

print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
