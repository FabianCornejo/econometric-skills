"""v2.12.27: with show=False a finding of reporting is still printed; a name the output cannot encode; the codes of
cross_check: the release's own checks.

The behaviour is tested in tests/test_reporting.py (the block of v2.12.27). This file holds what belongs to the release:
the version in its three places, that SKILL.md is still the file of v2.12.25, the section of interpretation-rules.md
and the CHANGELOG entry with each measured number once (the measurement is in claude/medicoes-v2.12.27.md and
claude/scripts/v21227 of the development repository), each statement of the two texts about what the functions do
tried on the functions, and the package. A check that finds a sentence of the entry can say that the sentence is
there, not that it is true: what the records say is for a reader of the development repository.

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
check("interpretation-rules.md has the section of v2.12.27 before the one of v2.12.26, with its five bullets",
      lambda: (rules.index("## Rules added in v2.12.27\n") < rules.index("## Rules added in v2.12.26\n")
               and re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)
               == ["With `show=False` a finding is still printed.", "What was measured, and what was not.",
                   "The findings of `cross_check` have a code.", "A name the output cannot encode does not stop these functions.",
                   "`script_not_parsed` says that the call was asked of no script."],
               re.findall(r"^- \*\*([^*]+)\*\*", sec, re.M)))
SAMPLE = ("39 saved Claude Code sessions", "each in a folder made for it: 43 scripts", "15 of the 101 calls to these four functions pass `show=False`, in ",
          "In 4 of those calls, of 3 deliveries, the manifest on disk holds a finding that no output of the session shows: each "
          "time the notice that the study card was amended", "In the three, the final answer reports the amendment all the same",
          "Two delivered scripts keep `study_card(..., amend=True, show=False)`")


def _sample():
    by_fn = re.search(r"\((\d+) of (\d+) calls of `run_manifest`, (\d+) of (\d+) of `study_card`, (\d+) of (\d+) of `cross_check`; "
                      r"no script calls `deliverable_check`", ef)
    total = re.search(r"(\d+) of the (\d+) calls to these four functions pass `show=False`, in (\d+) scripts of (\d+) deliveries", ef)
    if not (by_fn and total):
        return False, "the sentences with the calls by function or with the total are not in the entry"
    n = [int(x) for x in by_fn.groups()]
    return (missing(sf, SAMPLE) == [] and missing(ef, SAMPLE) == []
            and n[0] + n[2] + n[4] == int(total.group(1)) and n[1] + n[3] + n[5] == int(total.group(2))
            and f"pass `show=False`, in {total.group(4)} deliveries" in sf
            and f"one of the {total.group(3)} scripts prints the returned findings itself" in ef,
            (missing(sf, SAMPLE), missing(ef, SAMPLE), n, total.groups()))


check("the section and the CHANGELOG entry give the sample once each, in the same words: the sessions and the scripts, "
      "the calls with show=False and their deliveries, the calls whose finding no output of the session shows, that "
      "the answer reports the amendment in the three, and the two scripts that keep amend=True; the calls by function "
      "that the entry gives, read from it, add up to its two totals, and its number of scripts is the one of the "
      "sentence on the script that prints the findings itself", _sample)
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
check("both texts give the limit of an output that a command cuts, with the numbers of the measurement: 53 of the 202 "
      "commands that run Python, in 26 of the 39 sessions; the entry adds the runs cut in the three deliveries, and "
      "that whether the line would have been seen was not measured",
      lambda: ("53 of the 202 commands that run Python in those sessions end in a pipe (`tail`, `head`, `grep`), in 26 of the 39 "
               "sessions" in sf
               and "53 of the 202 commands that run Python cut their output with a pipe (`tail`, `head`, `grep`), in 26 of the 39 "
                   "sessions, and a printed finding is cut with the rest: in those three deliveries, 6 of the 7 runs of the "
                   "delivered script after the first were cut. Whether the line now printed would have been seen there was "
                   "not measured." in ef))
TOLD = ("Measured before any code, with the rule of decision written first",
        "Three forms were measured on prototypes outside the package",
        "By the letter of that rule the warning passed",
        "The author recommended against it all the same, for two cases the plan had listed and that he then weighed more than the rule did",
        "what the measurement added is that one of the 43 scripts does",
        "under `python -W error` a function that returned its result stops the script",
        "a warning that did not reach a tool result would have left no trace, so that part cannot be observed",
        "The user chose to print, one line per call",
        "In the first round of the prototypes 10 of the author's 30 expected results were wrong",
        "one case on each side, not a rate",
        "The first commit of this change printed a finding in full the first time its code came",
        "The independent review showed what that hides",
        "The user then chose the form released, each new message in full up to five of a code, measured on a prototype before it was written")
check("the entry has the sentences that tell how the form was chosen (this check finds each of them once; that they "
      "tell it as it went is for a reader of the plan and of the logs): the measurement before the code, the three "
      "forms, that the Python warning passed by the letter of the rule written before, that the author recommended "
      "against it for two cases the plan had listed, the one fact the measurement added, what cannot be observed, who "
      "chose, the author's 10 wrong expectations, the two scripts with amend=True as one case on each side, and that "
      "the form of the first commit was changed after the review; the section gives the two cases in its own words",
      lambda: (missing(ef, TOLD) == [] and "a script that ignores `UserWarning` silences it (1 of the 43 scripts does), and under "
               "`python -W error` it stops the script" in sf, missing(ef, TOLD)))


# ---- the statements of the two texts, tried on the functions
def _amended():
    card = new(".json")
    reporting.study_card(card, show=False, **K)
    reporting.study_card(card, show=False, amend=True, reason="r", question="q", estimand="e", design="d2")
    return card


EARLIER = " (in full earlier in this process)"
PAST = ("; not in full: this function had already printed 5 messages of that code in this process, read the returned "
        "warnings")


def _example_line():
    card = _amended()
    reporting._QUIET_SHOWN.clear()
    r1, out1, w1 = printed(reporting.run_manifest, simulated=True, study_card=card, show=False)
    r2, out2, _ = printed(reporting.run_manifest, simulated=True, study_card=card, show=False)
    line = "run_manifest (show=False): 1 finding(s): card_amended"
    return (out1 == "  " + line + "\n" + full(r1["warnings"]) and out2 == "  " + line + EARLIER + "\n" and w1 == 0
            and [w["code"] for w in r2["warnings"]] == ["card_amended"] and f"`{line}`" in sf and f"`{line}`" in ef
            and "is marked `(in full earlier in this process)`" in sf and "is marked `(in full earlier in this process)`" in ef
            and "No Python warning is emitted." in ef, (out1, out2))


check("the line both texts give as the example is the line run_manifest prints for a card that was amended, with "
      "show=False: under it the finding in full the first time; the second time the line with the mark both texts "
      "give, the finding still in 'warnings'; and no Python warning, as the entry says", _example_line)


def _subjects():
    reporting._QUIET_SHOWN.clear()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        reporting.cross_check({"ols": 1.0, "iv": 3.0}, se=0.2, label="price elasticity", show=False)
        reporting.cross_check({"ols": 0.5, "iv": 2.0}, se=0.1, label="income elasticity", show=False)
        reporting.cross_check({"dr": 0.1, "ipw": 0.9}, se=0.1, label="ATT", show=False)
        reporting.run_manifest(files=[TMP / "vendas.csv"], show=False)
        reporting.run_manifest(files=[TMP / "clientes.csv"], show=False)
    out = buf.getvalue()
    said = re.search(r"\((\d+) lines for that script where the first form printed 11, each estimate and each file named once\)", ef)
    return (said is not None and len(out.splitlines()) == int(said.group(1))
            and [out.count(s) for s in ("on the price elasticity:", "on the income elasticity:", "on the ATT:", "vendas.csv", "clientes.csv")] == [1] * 5
            and "of three checks that disagree on three estimates, and of two manifests with two missing files, the screen named "
                "one estimate and one file" in ef, (len(out.splitlines()), said and said.group(1)))


check("the script the entry tells of, run here: three checks that disagree on three estimates and two manifests with "
      "two missing files, all with show=False, name each estimate and each file once, in the number of lines the "
      "entry gives", _subjects)


def _past_five():
    reporting._QUIET_SHOWN.clear()
    got = [printed(reporting.run_manifest, files=[TMP / f"falta{i}.csv"], show=False) for i in range(6)]
    r, out, _ = got[5]
    again = printed(reporting.run_manifest, files=[TMP / "falta5.csv"], show=True)[1]
    return (all(o.count("  WARNING: ") == 1 for _, o, _ in got[:5])
            and out == "  run_manifest (show=False): 1 finding(s): file_missing (WARNING not in full)" + PAST + "\n"
            and "falta5.csv" in r["warnings"][0]["message"] and again.count("falta5.csv") == 2 and again.count("  WARNING: ") == 1
            and "up to five different messages of one code" in sf and "up to five different messages of one code" in ef
            and "is marked with its level, `(WARNING not in full)`, and the line then ends by saying to read the returned `warnings`" in sf
            and "is marked with its level, `(WARNING not in full)`, and the line then ends by saying to read the returned `warnings`" in ef
            and "that finding is not on the screen, and a call with `show=True` prints it" in sf
            and "Past the five, a finding with a new message is in the returned `warnings` and not on the screen; its line says so, "
                "with its level" in ef and reporting._QUIET_MAX == 5, (out, again[-200:]))


check("the limit both texts state, tried: of six manifests with six missing files the first five come in full and the "
      "sixth is in the line only, marked with its level and 'not in full' as both texts quote it, with the words on "
      "the returned warnings; its message is in 'warnings' and not on the screen, and the same call with show=True "
      "prints it", _past_five)


def _two_in_one_call():
    a, b = script("print(1.5)\n"), script("print(2.5)\n")
    reporting._QUIET_SHOWN.clear()
    r, out, _ = printed(reporting.deliverable_check, [a, b], show=False)
    return (out.count("  WARNING: ") == 2 and a.name in out and b.name in out and len(r["warnings"]) == 2
            and "Two findings of one call with new messages both come in full" in sf
            and "Two findings of one call with new messages both come in full" in ef, out)


check("'two findings of one call with new messages both come in full' (both texts), tried on deliverable_check with "
      "two scripts in one call", _two_in_one_call)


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
    said = re.search(r"A loop of 2000 calls of `cross_check` with a finding and `show=False` prints (\d+) lines when each call has "
                     r"other numbers in its message \(the 2000 lines of the calls and the first five findings\) and (\d+) when the "
                     r"message is the same \(with `show=True` the same loop prints (\d+)\)", ef)
    said_s = re.search(r"A loop of 2000 calls of `cross_check` with a finding and `show=False` prints (\d+) lines when each call has "
                       r"other numbers in its message and (\d+) when the message is the same", sf)
    if not (said and said_s):
        return False, "the sentence of the loop is not in the entry or not in the section"
    got = {}
    for vary in (True, False):
        for show in (False, True):
            reporting._QUIET_SHOWN.clear()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                for i in range(2000):
                    reporting.cross_check({"a": 1.0, "b": 2.0 + (i * 1e-3 if vary else 0)}, se=0.1, show=show)
            lines = buf.getvalue().splitlines()
            got[(vary, show)] = (len(lines), sum("(show=False)" in l for l in lines), sum(l.startswith("  WARNING: ") for l in lines))
    return (got == {(True, False): (int(said.group(1)), 2000, 5), (False, False): (int(said.group(2)), 2000, 1),
                    (True, True): (int(said.group(3)), 0, 2000), (False, True): (int(said.group(3)), 0, 2000)}
            and said.groups()[:2] == said_s.groups(), (got, said.groups(), said_s.groups()))


check("the loop both texts give, run here with the numbers read from them: 2000 calls of cross_check with a finding and "
      "show=False print the lines the texts say when each call has other numbers (2000 lines of the calls and five "
      "findings) and when the message is the same (2000 and one finding), and with show=True the number the entry "
      "gives, either way", _loop)


def _run(code):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    head = f"import os, sys\nsys.path.insert(0, {str(ROOT / 'econometrics' / 'scripts')!r})\nimport reporting\n"
    return subprocess.run([sys.executable, "-B", "-c", head + code], capture_output=True, env=env).stdout.decode("utf-8")


_CALL = "reporting.cross_check({'a': 1.0, 'b': 3.0}, se=0.2, show=False)\n"


def _new_interpreter():
    outs = [_run(_CALL + _CALL) for _ in range(2)]
    return (all(o.count("  WARNING: ") == 1 and o.count("(show=False)") == 2 and o.count(EARLIER) == 1 for o in outs)
            and "\"In the process\" is the interpreter: a new interpreter prints a message in full again" in ef
            and "\"In the process\" is the interpreter" in sf, outs)


check("'in the process' is the interpreter, as both texts say: each of two new interpreters prints the finding in full "
      "once, and its second call the line marked as in full earlier", _new_interpreter)
if hasattr(os, "fork"):
    check("a process started by fork inherits what its parent printed, as both texts say: the child's first call with "
          "the message its parent printed in full prints the line marked as in full earlier, and no finding",
          lambda: (lambda o: (o.count("  WARNING: ") == 1 and o.splitlines()[-1] == "  cross_check (show=False): 1 finding(s): "
                              "routes_disagree" + EARLIER
                              and "a process started by fork inherits what its parent printed" in ef
                              and "a process started by fork inherits what its parent printed" in sf, o))(
              _run(_CALL + "sys.stdout.flush()\npid = os.fork()\nif pid == 0:\n    " + _CALL
                   + "    sys.stdout.flush()\n    os._exit(0)\nos.waitpid(pid, 0)\n")))
else:
    print("SKIP a process started by fork inherits what its parent printed: this system has no fork (Windows)")


def _audit_tool():
    sys.path.insert(0, str(ROOT / "tools"))
    import answer_audit
    reporting._QUIET_SHOWN.clear()
    outs = "".join(printed(reporting.run_manifest, files=[TMP / f"audit{i}.csv"], show=False)[1] for i in (0, 0, 1, 2, 3, 4, 5))
    lines = outs.splitlines()
    kinds = {"full": [l for l in lines if l.startswith("  WARNING: ")], "plain": [l for l in lines if l.endswith("finding(s): file_missing")],
             "earlier": [l for l in lines if l.endswith(EARLIER)], "past": [l for l in lines if l.endswith(PAST)]}
    seen = {k: [bool(answer_audit._LABEL.search(l)) for l in v] for k, v in kinds.items()}
    return (seen == {"full": [True] * 5, "plain": [False] * 5, "earlier": [False], "past": [False]}
            and "The line of the call does not begin with `WARNING` or `NOTICE`: the audit tool of the repository "
                "(`tools/answer_audit.py`) reads the findings printed in full and none of these lines, also the one that marks "
                "a finding as not in full" in ef, seen)


check("what the entry says of the audit tool, tried with the tool's own pattern for a warning line: it matches the "
      "five findings printed in full and none of the three kinds of line of the call (plain, in full earlier, not in "
      "full)", _audit_tool)


def _not_parsed():
    broken, bare = script("def f(:\n"), script("print(1.5)\n")
    reporting._QUIET_SHOWN.clear()
    r, out, _ = printed(reporting.deliverable_check, [broken, bare], show=False)
    clause = ", and the call to run_manifest was asked of no script of this call"
    return ([w["code"] for w in r["warnings"]] == ["script_not_parsed"] and r["warnings"][0]["message"].endswith(clause)
            and out.count(clause) == 1 and bare.name not in out and f'"{clause}"' in sf and f'"{clause}"' in ef, out)


check("the words both texts quote from the finding script_not_parsed are the end of its message: with one script that "
      "does not compile and another without the manifest, in one call with show=False, the only finding is that one, "
      "and it says the call was asked of no script", _not_parsed)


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
check("every finding of reporting.py has a code: no call to _finding there is without one (17 calls or more)",
      lambda: (None not in _in_rep and "?" not in _in_rep and len(_in_rep) >= 17, _in_rep))
if version(reporting.SKILL_VERSION) == (2, 12, 27):
    check("the functions of the other modules pass no code yet, as the entry says (more than 100 calls are read by the "
          "syntax tree); this check goes when the first other module is revised",
          lambda: ("The other functions' findings get a code when their module is revised." in ef
                   and sum(len(v) for v in _calls.values()) > 100
                   and [(n, ln) for n, v in _calls.items() for ln, c in v if c is not None] == [],
                   [(n, ln) for n, v in _calls.items() for ln, c in v if c is not None][:5]))
else:
    print("SKIP the functions of the other modules pass no code yet: it holds only while 2.12.27 is the current version")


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
        print(r["warnings"][0]["message"], file=plain)           # a script that prints the returned message itself
        plain.flush()
        raised = False
    except UnicodeEncodeError:
        raised = True
    return (raised and raw.getvalue().count(b"an\\udce1lise.py") == 2 and list(r["files"]) == ["an\udce1lise.py"]
            and "an\udce1lise.py" in r["warnings"][0]["message"]
            and "print such a name with an escape (`an\\udce1lise.py`) and return; the returned value keeps the name as given, "
                "so a script that prints a returned message itself still raises there" in sf
            and "They print the name with an escape (`an\\udce1lise.py`) and return; the returned value keeps the name as given, "
                "so a script that prints a returned message itself still raises there" in ef,
            (raised, raw.getvalue()[-200:]))


check("the escape both texts show is what is printed: on a strict UTF-8 output run_manifest with a file of that name "
      "prints it as an\\udce1lise.py (in the file line and in the finding) and returns; the returned value keeps the "
      "name as given, and print() of the returned message raises on that output, as both texts say", _escape)


def _other_outputs():
    raw = io.BytesIO()
    lenient = io.TextIOWrapper(raw, encoding="utf-8", errors="surrogateescape", newline="\n")   # what Python sets with the C locale
    with contextlib.redirect_stdout(lenient):
        reporting.run_manifest(files=["an\udce1lise.py"], seed=1, show=False)
        lenient.flush()
    cp = io.BytesIO()
    strict = io.TextIOWrapper(cp, encoding="cp1252", errors="strict", newline="\n")
    with contextlib.redirect_stdout(strict):
        reporting.cross_check({"a": 1.0, "b": 1.03}, se=0.1)
        strict.flush()
    return (b"an\xe1lise.py" in raw.getvalue() and b"udce1" not in raw.getvalue()
            and b"a 1, b 1.03 \\u2192 agree" in cp.getvalue()
            and "With no locale set, or the C locale, Python writes the byte as it is and nothing changes" in sf
            and "With no locale set, or the C locale, Python writes such a byte as it is, in v2.12.26 too, and nothing changes" in ef
            and "on a strict cp1252 stream that a script installs as its output after the import, the arrow of `cross_check` "
                "comes as `\\u2192` where v2.12.26 raised" in ef, (raw.getvalue()[-80:], cp.getvalue()))


check("the two other outputs the texts speak of, tried: on a UTF-8 stream with the error handler Python uses under the "
      "C locale the byte is written as it is, with no escape; on a strict cp1252 stream installed after the import "
      "the arrow of cross_check comes as \\u2192 (that v2.12.26 raised there is a record of the development "
      "repository)", _other_outputs)


def _card_field():
    try:
        reporting.study_card(new(".json"), show=False, data="an\udce1lise.csv", **K)
    except UnicodeEncodeError:
        return ("A study card with such text in a field is still refused, with the interpreter's error, when the card is hashed" in sf
                and "Still refused, with the interpreter's error: a study card with such text in a field (the card cannot be hashed)" in ef)
    return False, "no UnicodeEncodeError"


check("the limit both texts state, tried: a study card with such text in a field is refused with the interpreter's "
      "error (UnicodeEncodeError)", _card_field)

# ---- the test files that send what their checks do not capture to a buffer
def _buffered_files():
    """{name: tree} of the test files whose module replaces sys.stdout with an io.StringIO for the rest of the file."""
    out = {}
    for q in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(q.read_text(encoding="utf-8"))
        if any(isinstance(n, ast.Assign) and len(n.targets) == 1 and ast.unparse(n.targets[0]) == "sys.stdout"
               and ast.unparse(n.value) == "io.StringIO()" for n in tree.body):
            out[q.name] = tree
    return out


def _say_flushes():
    bad = []
    files = _buffered_files()
    for name, tree in files.items():
        say = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "say"]
        prints = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"]
        inside = [n for n in ast.walk(say[0]) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"] if say else []
        kw = {k.arg: ast.unparse(k.value) for k in prints[0].keywords} if len(prints) == 1 else {}
        if not (len(say) == 1 and len(prints) == 1 and inside == prints and kw == {"file": "_STDOUT", "flush": "True"}):
            bad.append((name, len(say), [(n.lineno, [k.arg for k in n.keywords]) for n in prints]))
    return len(files) >= 8 and bad == [], (sorted(files), bad)


check("the test files that replace sys.stdout with a buffer for the whole file (eight or more: what their checks do "
      "not capture goes there) write their own lines through say(), the only call to print() in the file, to the "
      "saved stream and with flush=True: a line printed otherwise would go to the buffer, and one not flushed was "
      "lost at exit under `coverage run` (the second CI of the corrections of this release)", _say_flushes)

_LEAK = ("import ctypes, sys\n"
         "ctypes.pythonapi.Py_IncRef(ctypes.py_object(sys.stdout))       # a reference to the stream that is never released\n")


def _to_file(code, *args):
    """(exit code, what a new interpreter wrote to a file given as its standard output) with the output buffered:
    PYTHONUNBUFFERED is taken out of the environment."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    log = new(".log")
    with open(log, "wb") as fo:
        p = subprocess.run([sys.executable, "-B", "-c", code, *args], stdout=fo, stderr=subprocess.PIPE, env=env)
    return p.returncode, log.read_bytes().replace(b"\r\n", b"\n").decode("utf-8", "replace")


# The condition in which a line that was not flushed is lost: sys.stdout replaced, and the saved stream never released.
_lost = _to_file(_LEAK + "import io\nout = sys.stdout\nsys.stdout = io.StringIO()\nprint('a line with no flush', file=out)\n")
_kept = _to_file(_LEAK + "import io\nout = sys.stdout\nsys.stdout = io.StringIO()\nprint('a line with a flush', file=out, flush=True)\n")
if _lost == (0, "") and _kept == (0, "a line with a flush\n"):
    def _lines_survive():
        target = ROOT / "tests" / "test_v21226.py"
        rc, text = _to_file(_LEAK + "import runpy\nt = sys.argv[1]\nsys.argv = [t]\nrunpy.run_path(t, run_name='__main__')\n", str(target))
        final = re.findall(r"^(\d+)/(\d+) checks passed$", text, re.M)
        return (rc == 0 and len(final) == 1 and final[0][0] == final[0][1] and len(re.findall(r"^PASS ", text, re.M)) == int(final[0][0])
                and "test_v21226.py" in _buffered_files(), (rc, final, text[-200:]))

    check("one of those files, run in a new interpreter with its output buffered, sent to a file, and the stream never "
          "released (the condition in which, here, a line printed with no flush is lost and one printed with a flush is "
          "kept: both tried first): tests/test_v21226.py writes every PASS line and its final line", _lines_survive)
else:
    print("SKIP the lines of a file that prints through say() survive a stream that is never released: in this "
          f"interpreter that condition does not lose a line printed with no flush (tried: {_lost}, {_kept}), so the "
          "check would pass for any say()")

# ---- VALIDATION.md, the tests named in the entry, counts and package
val = read("VALIDATION.md")
check("VALIDATION.md: the rows of the four functions say what changed in v2.12.27, each once, and the count of "
      "functions is unchanged (317, as the entry's line of levels says)",
      lambda: (all(len(re.findall(r"^\| `reporting\.%s` \| B \|.*v2\.12\.27" % f, val, re.M)) == 1
                   for f in ("study_card", "run_manifest", "deliverable_check", "cross_check"))
               and "317 public functions" in val and "(317): A replicated against a fixed reference: 153" in ef
               and "(unchanged: no function was added)" in ef))
check("the entry's sentences on the mutants and on the reviews are records of the development repository that this "
      "test cannot count: they are only required to be there, the mutants with the number caught equal to the number "
      "run; so is its sentence on the 20 inputs compared with v2.12.26",
      lambda: (re.search(r"(\d+) mutants of the new code, \1 caught with a FAIL line", ef) is not None
               and re.search(r"\*\*Reviews:\*\* r1, on the first commits of this change \(head `556643e`\): no finding of the first "
                             r"severity, 5 of the second, 9 of the third", ef) is not None
               and "On the output of the four functions over 20 inputs, v2.12.26 and this release print the same with "
                   "`show=True` except the code line of `cross_check` and the message of `script_not_parsed`" in ef))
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
