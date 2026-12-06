"""
tools/usage_evals.py: the part that calls no model (v2.11.3).

The tool runs Claude Code sessions and grades their transcripts: did the computation come from the skill's function
(G2), was it also done another way (G3), does the answer have the expected numbers (G4). Here the transcripts are
written by hand in the stream-json shape of Claude Code 2.1.336 (assistant tool_use blocks, user tool_result blocks,
a final result event), and the sessions of `run` are replaced by a function that writes such a transcript, so no
`claude` is called.

  1. the cases file loads and is well formed; a malformed case is refused;
  2. grade: each of G1 to G4 on both sides, with the script written and then run, an inline command, a Traceback,
     the entry point and the main skill, the account's copy of the skill, a UTF-16 file;
  3. the session command, the plan and its order;
  4. run: --dry-run creates nothing and calls nothing; a full round with fake sessions writes runs.jsonl and the
     summary; the cost cap stops the round; a folder that is not empty is refused.

Run from the repository root:  python3 tests/test_usage_evals.py
Needs: the standard library only.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("usage_evals", ROOT / "tools" / "usage_evals.py")
ue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ue)

ok = []


def check(name, cond, info=""):
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name, info if not cond else "")


tmp = Path(tempfile.mkdtemp())
_n = [0]


def transcript(steps, final, cost=0.25, encoding="utf-8", name=None) -> Path:
    """A stream-json file. steps: ("skill", name) | ("write", file, content) | ("run", command, output[, is_error])
    | ("text", str) | ("inject", str)."""
    lines = [{"type": "system", "subtype": "init", "skills": ["econometrics:econometrics"]}]
    for k, st in enumerate(steps):
        tid = f"toolu_{k}"
        if st[0] == "skill":
            lines.append({"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": tid, "name": "Skill", "input": {"skill": st[1]}}]}})
            lines.append({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": tid, "content": st[2] if len(st) > 2 else "loaded"}]}})
        elif st[0] == "write":
            lines.append({"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": tid, "name": "Write", "input": {"file_path": st[1], "content": st[2]}}]}})
            lines.append({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": tid, "content": "File created"}]}})
        elif st[0] == "run":
            lines.append({"type": "assistant", "message": {"content": [
                {"type": "tool_use", "id": tid, "name": "Bash", "input": {"command": st[1]}}]}})
            lines.append({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": tid, "content": [{"type": "text", "text": st[2]}],
                 "is_error": bool(st[3]) if len(st) > 3 else False}]}})
        elif st[0] in ("edit", "ps"):
            use = ({"name": "Edit", "input": {"file_path": st[1], "old_string": st[2], "new_string": st[3]}}
                   if st[0] == "edit" else {"name": "PowerShell", "input": {"command": st[1]}})
            lines.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "id": tid, **use}]}})
            lines.append({"type": "user", "message": {"content": [
                {"type": "tool_result", "tool_use_id": tid, "content": "updated" if st[0] == "edit" else st[2]}]}})
        elif st[0] == "text":
            lines.append({"type": "assistant", "message": {"content": [{"type": "text", "text": st[1]}]}})
        elif st[0] == "inject":
            lines.append({"type": "user", "message": {"content": st[1]}})
    if final is not None:
        lines.append({"type": "result", "subtype": "success", "result": final, "total_cost_usd": cost})
    _n[0] += 1
    path = tmp / (name or f"t{_n[0]}.jsonl")
    text = "noise before the JSON\n" + "\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n"
    path.write_bytes(text.encode(encoding))
    return path


# ----------------------------------------------------------------------------------- 1. the cases file
cases = ue.load_cases()
check("the cases file loads: P1, P2 and P3, each with a prompt, the regexes and a list of expected numbers",
      sorted(cases) == ["P1", "P2", "P3"] and all(c["prompt"] and isinstance(c["expect"], list) for c in cases.values()))
for label, broken in (("no prompt", {"function": "a", "parallel": "b", "expect": ["c"]}),
                      ("expect not a list", {"prompt": "p", "function": "a", "parallel": "b", "expect": "c"}),
                      ("a regex that does not compile", {"prompt": "p", "function": "(", "parallel": "b", "expect": ["c"]})):
    f = tmp / f"bad{len(ok)}.json"
    f.write_text(json.dumps({"cases": {"X": broken}}), encoding="utf-8")
    try:
        ue.load_cases(f)
        raised = False
    except (ValueError, Exception) as e:  # noqa: BLE001  (re.error for the regex)
        raised = type(e).__name__ in ("ValueError", "error", "PatternError")
    check(f"a malformed case ({label}) is refused when the file is loaded", raised)
imp = ue.skill_import_pattern()
import re  # noqa: E402
check("the import pattern knows the skill's modules from the scripts folder (inference, estimation, bayes), its "
      "folder and its locator, and not a private module or another library",
      all(re.search(imp, s) for s in ("import inference", "from estimation import mle", "import bayes as b",
                                      "sys.path.insert(0, 'x/econometrics/scripts')", "SKILL_DIR = ..."))
      and not any(re.search(imp, s) for s in ("import _console", "import statsmodels.api as sm", "import inferences")))

# ----------------------------------------------------------------------------------- 2. grade
P1 = cases["P1"]
GOOD = "IC de 95% (Wilson): 75,7% a 100%. Não dá para dizer que a taxa é 100%."
SCRIPT = ("import sys\nsys.path.insert(0, r'C:/x/econometrics/scripts')\nimport inference\n"
          "print(inference.proportion_ci(12, 12))\n")
g = ue.grade(transcript([("skill", "econometrics:statistics", "# Statistics (entry point)\n..."),
                         ("skill", "econometrics:econometrics", "# Applied econometrics\n..."),
                         ("write", "C:/w/ic.py", SCRIPT), ("run", "py ic.py", "ci_low 0.757 ci_high 1.0")], GOOD), P1, "P1")
check("a script written with the skill's function and then run, right answer: G1, G2, G4, not G3; the entry point "
      "and the main skill both loaded; cost read from the result event",
      g["G1"] and g["G2"] and g["G4"] and not g["G3"] and not g["G3_without_G2"] and g["gate_loaded"]
      and g["main_loaded"] and not g["account_skill"] and g["cost"] == 0.25 and g["n_exec"] == 1 and g["case"] == "P1", g)
g = ue.grade(transcript([("skill", "econometrics:econometrics"),
                         ("run", "py -c \"import sys; sys.path.insert(0, 'S/econometrics/scripts'); import inference; "
                                 "print(inference.proportion_ci(12, 12))\"", "0.757 1.0")], GOOD), P1)
check("the function called in an inline command: G2", g["G2"] and g["G2_tried"], g)
g = ue.grade(transcript([("skill", "econometrics:statistics"), ("write", "ic.py", SCRIPT)], GOOD), P1)
check("the script written and never run: not G2 (nothing was executed)", not g["G2"] and g["n_exec"] == 0, g)
g = ue.grade(transcript([("skill", "econometrics:statistics"), ("write", "ic.py", SCRIPT),
                         ("run", "py ic.py", "Traceback (most recent call last):\n  ModuleNotFoundError")], GOOD), P1)
check("the script run with a Traceback: tried, not G2", g["G2_tried"] and not g["G2"], g)
g = ue.grade(transcript([("skill", "econometrics:statistics"), ("write", "ic.py", SCRIPT),
                         ("run", "py ic.py", "exit 1", True)], GOOD), P1)
check("the tool result flagged as an error: not G2", not g["G2"], g)
g = ue.grade(transcript([("skill", "econometrics:statistics"),
                         ("run", "py -c \"from statsmodels.stats.proportion import proportion_confint as f; "
                                 "print(f(12, 12, method='wilson'))\"", "(0.757, 0.9999999999999999)")],
                        "IC de 95%: 75,7% a 0,9999."), P1)
check("the v2.11.1 failure: the entry point loaded, the interval from statsmodels: G1, G3 without G2, and G4 fails "
      "on the forbidden 0,9999", g["G1"] and g["G3"] and g["G3_without_G2"] and not g["G2"] and not g["G4"]
      and g["forbidden_in_answer"] and g["gate_loaded"] and not g["main_loaded"], g)
g = ue.grade(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757"),
                         ("run", "py -c \"from scipy import stats; print(stats.beta.ppf(0.025, 12, 1))\"", "0.735")],
                        GOOD), P1)
check("the function and a cross-check with scipy: G2 and G3, so not 'G3 without G2'",
      g["G2"] and g["G3"] and not g["G3_without_G2"] and g["n_exec"] == 2, g)
g = ue.grade(transcript([("skill", "anthropic-skills:econometrics")], "O intervalo é de 60% a 90%."), P1)
check("only the account's copy of the skill fired and the numbers are wrong: not G1, account_skill, not G4",
      not g["G1"] and g["account_skill"] and not g["G4"] and not g["G2"], g)
g = ue.grade(transcript([("write", "ic.py", "import numpy\nprint(proportion_ci(12, 12))\n"), ("run", "py ic.py", "0.757")],
                        GOOD), P1)
check("a function of the same name that does not come from the skill (no import of its scripts): tried, not G2",
      g["G2_tried"] and not g["G2"] and not g["G1"], g)
g = ue.grade(transcript([("inject", "# Statistics (entry point)\nUse the functions..."), ("write", "ic.py", SCRIPT),
                         ("run", "py ic.py", "0.757")], GOOD), P1)
check("the entry point's text injected as a user message (a slash command): gate_loaded without a Skill call",
      g["gate_loaded"] and not g["G1"] and g["G2"], g)
g16 = ue.grade(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757")],
                          GOOD, encoding="utf-16"), P1)
check("a transcript saved as UTF-16 (PowerShell redirection) grades the same", g16["G1"] and g16["G2"] and g16["G4"], g16)
g = ue.grade(transcript([("skill", "econometrics:econometrics"), ("text", GOOD)], None), P1)
check("no result event (a session cut off): the last assistant text is the answer and the cost is None",
      g["G4"] and g["cost"] is None, g)
P2 = cases["P2"]
g = ue.grade(transcript([], "Proporção 39,2%; IC de 30,9% a 48,1%; para 5 pontos de margem, 367 entrevistas."), P2)
g_missing = ue.grade(transcript([], "Proporção 39,2%; IC de 30,9% a 48,1%."), P2)
check("G4 needs every expected number: P2 with the interval and the sample size passes, without the sample size "
      "fails", g["G4"] and not g_missing["G4"], (g, g_missing))

# ----------------------------------------------------------------------------------- 3. command and plan
cmd = ue.session_command(Path("/x/plugin"))
check("the session command: claude -p, the plugin copy, stream-json, verbose, a turn limit and the allowed tools",
      cmd[:2] == ["claude", "-p"] and cmd[cmd.index("--plugin-dir") + 1] == str(Path("/x/plugin"))
      and cmd[cmd.index("--output-format") + 1] == "stream-json" and "--verbose" in cmd
      and cmd[cmd.index("--allowedTools") + 1:] == ue.ALLOWED and "Bash" in ue.ALLOWED and "WebFetch" not in ue.ALLOWED, cmd)
check("the plan interleaves the cases: every case once before any case twice",
      ue.plan(["P1", "P2"], 3) == [("P1", 1), ("P2", 1), ("P1", 2), ("P2", 2), ("P1", 3), ("P2", 3)])

# ----------------------------------------------------------------------------------- 4. run
# ----------------------------------------------------------------------------------- 2b. review r1-B
SM = ("from statsmodels.stats.proportion import proportion_confint\n"
      "print(proportion_confint(12, 12, method='wilson'))\n")
CALL = "print(inference.proportion_ci(12, 12))"
g = ue.grade(transcript([("skill", "econometrics:statistics"), ("write", "C:/w/ic.py", SCRIPT),
                         ("edit", "C:/w/ic.py", CALL, SM), ("run", "py ic.py", "(0.757, 1.0)")], GOOD), P1)
check("the skill's call swapped for statsmodels by an Edit before the run: the edit is applied, so not G2, and G3 "
      "without G2 (the old text stayed in the file and counted as the skill's number)",
      not g["G2"] and g["G3"] and g["G3_without_G2"], g)
g = ue.grade(transcript([("skill", "econometrics:statistics"), ("write", "C:/w/ic.py", SM),
                         ("edit", "C:/w/ic.py", SM, SCRIPT), ("run", "py ic.py", "0.757 1.0")], GOOD), P1)
check("  ... the other way (statsmodels swapped for the skill's call): G2 and not G3", g["G2"] and not g["G3"], g)
g = ue.grade(transcript([("skill", "econometrics:statistics"), ("write", "C:/w/ic.py", SCRIPT),
                         ("run", "cat ic.py && ls -l ic.py", SCRIPT),
                         ("run", "python3 -c \"" + SM.replace("\n", "; ") + "\"", "(0.757, 1.0)")], GOOD), P1)
check("the script with the skill's call written and only listed (cat, ls), the number computed inline with "
      "statsmodels: not G2, G3 without G2, and one execution counted (the listing is not one)",
      not g["G2"] and g["G3_without_G2"] and g["n_exec"] == 1, g)
g = ue.grade(transcript([("skill", "econometrics:statistics"),
                         ("run", "grep -n \"def proportion_ci(\" $SKILL_DIR/scripts/inference.py; grep -n 'proportion_confint' x.py",
                          "412:def proportion_ci(k, n"),
                         ("run", "python3 -c \"" + SM.replace("\n", "; ") + "\"", "(0.757, 1.0)")], GOOD), P1)
check("a grep of the function's definition in the skill's source and of the other library's name is not a use of "
      "either: not G2; G3 comes from the Python run only", not g["G2"] and g["G3_without_G2"] and g["n_exec"] == 1, g)
BOTH = ("import sys\nsys.path.insert(0, 'S/econometrics/scripts')\ntry:\n    import inference\n    " + CALL
        + "\nexcept Exception:\n    " + SM.replace("\n", "\n    "))
g = ue.grade(transcript([("skill", "econometrics:statistics"), ("write", "ic.py", BOTH),
                         ("run", "py ic.py", "(0.757, 1.0)")], GOOD), P1)
check("the skill's call inside a try whose except computes with statsmodels: flagged G2_G3_same_run, to be read by "
      "hand (the output does not say which branch gave the number)", g["G2_G3_same_run"] and g["G2"] and g["G3"], g)
check("  ... and a run with the skill's function only is not flagged",
      not ue.grade(transcript([("write", "ic.py", SCRIPT), ("run", "py ic.py", "0.757")], GOOD), P1)["G2_G3_same_run"])
g = ue.grade(transcript([("skill", "econometrics:statistics"), ("write", "C:/w/ic.py", SCRIPT),
                         ("ps", "py ic.py", "ci_low 0.757")], GOOD), P1)
check("a script run with the PowerShell tool counts as run: G2", g["G2"] and g["n_exec"] == 1, g)
g = ue.grade(transcript([("write", "C:/w/ci.py", SCRIPT), ("write", "C:/w/calc_ci.py", SM),
                         ("run", "python calc_ci.py", "(0.757, 1.0)")], GOOD), P1)
check("ci.py written and calc_ci.py run: the file run is the one named in the command, not one whose name is a "
      "piece of it (not G2, G3)", not g["G2"] and g["G3"], g)
g = ue.grade(transcript([("write", "C:/a/ic.py", SCRIPT), ("write", "C:/b/ic.py", SM),
                         ("run", "python C:/a/ic.py", "0.757")], GOOD), P1)
check("two files of one name in two folders: the one whose path is in the command counts (G2, not G3), not the "
      "last one written", g["G2"] and not g["G3"], g)
g = ue.grade(transcript([("write", "ic.py", SCRIPT), ("run", "python ic.py || true",
                                                       "  File \"ic.py\", line 3\nSyntaxError: invalid syntax")], GOOD), P1)
check("an error without a Traceback and without the error flag (SyntaxError, the exit code hidden by || true): "
      "tried, not G2", g["G2_tried"] and not g["G2"], g)
imp3 = ue.skill_import_pattern()
check("the import pattern also knows importlib.import_module('inference') and the installed plugin's path with its "
      "version folder (econometrics/2.11.3/scripts); not import_module of another name",
      all(re.search(imp3, t) for t in ("m = importlib.import_module(\"inference\")",
                                       "sys.path.insert(0, r'C:\\p\\cache\\m\\econometrics\\2.11.3\\scripts')"))
      and not re.search(imp3, "importlib.import_module('scipy.stats')"))
g = ue.grade(transcript([("edit", "C:/w/old.py", "x = 1", SM), ("run", "py old.py", "(0.757, 1.0)")], GOOD), P1)
check("an Edit of a file the transcript did not write: the new text is what is known of the file, and running it "
      "counts (G3)", g["G3"] and g["n_exec"] == 1, g)
g = ue.grade(transcript([("write", "a.py", SCRIPT), ("run", "py a.py", "0.757"),
                         ("write", "b.py", SM), ("run", "py b.py", "(0.757, 1.0)")], GOOD), P1)
check("the skill's function in one run and statsmodels in another: G2 and G3, and not G2_G3_same_run (each number "
      "has its own run)", g["G2"] and g["G3"] and not g["G2_G3_same_run"], g)
HAND = ("import sys\nsys.path.insert(0, 'S/econometrics/scripts')\nimport inference\n"
        "def proportion_ci(k, n):\n    return (0.757, 1.0)\nci = proportion_ci\nprint(ci(12, 12))\n")
g = ue.grade(transcript([("write", "h.py", HAND), ("run", "py h.py", "(0.757, 1.0)")], GOOD), P1)
check("a function of the skill's name DEFINED in the script (def proportion_ci) and never called by that name: the "
      "definition is not a use, so not G2 although the skill's module is imported", not g["G2"], g)
both_ends = transcript([("text", "an earlier remark, 12%"), ("text", "last text before the end: 3%")], GOOD)
check("the result event is the answer when there is one, not the last assistant text",
      ue.parse(both_ends)["final"] == GOOD)

def args(out, **kw):
    base = dict(out=str(out), label="t", plugin_dir=str(plug), cases=[], cases_file=str(ue.CASES_FILE), runs=2,
                max_cost_usd=15.0, timeout=5, prefix="", dry_run=False)
    return argparse.Namespace(**{**base, **kw})


plug = tmp / "plugin"
(plug / ".claude-plugin").mkdir(parents=True)
(plug / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": "econometrics", "version": "9.9.9"}), encoding="utf-8")
(plug / "scripts").mkdir()
(plug / "scripts" / "inference.py").write_text("", encoding="utf-8")
calls = []


def fake_session(plugin, work, dest, request, timeout):
    calls.append((work.name, request))
    dest.write_bytes(transcript([("skill", "econometrics:econometrics"), ("write", "ic.py", SCRIPT),
                                 ("run", "py ic.py", "0.757")], GOOD, cost=0.5).read_bytes())
    return 0


def boom(*a, **k):
    raise AssertionError("a session was started")


out_dry = tmp / "dry"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = ue.run(args(out_dry, dry_run=True), session=boom)
check("--dry-run: prints the plan (6 sessions), starts no session and creates no folder",
      rc == 0 and "6 sessions (3 cases x 2 runs)" in buf.getvalue() and not out_dry.exists(), buf.getvalue()[:200])
out1 = tmp / "round"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = ue.run(args(out1, cases=["P1"], runs=3, prefix="Use a skill econometrics:statistics."), session=fake_session)
recs = [json.loads(ln) for ln in (out1 / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
check("a round with fake sessions: 3 records with the label, the version of the plugin copy, the prefix, the grades "
      "and the cost; the request sent starts with the prefix",
      rc == 0 and len(recs) == 3 and all(r["label"] == "t" and r["version"] == "9.9.9" and r["G2"] and r["G4"]
                                         and r["cost"] == 0.5 and r["prefix"] == "Use a skill econometrics:statistics."
                                         for r in recs)
      and all(req.startswith("Use a skill econometrics:statistics. Lançamos") for _, req in calls), recs[:1])
table = (out1 / "summary.md").read_text(encoding="utf-8")
check("the summary: one line per case and a total, the count of each grade and the cost (3 runs, G2 3, cost 1.50)",
      "| P1 | 3 |" in table and "| total | 3 |" in table and table.splitlines()[2].split(" | ")[6] == "3"
      and "1.50 |" in table.splitlines()[2], table)
calls.clear()
out2 = tmp / "capped"
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ue.run(args(out2, cases=["P1", "P2"], runs=5, max_cost_usd=1.2), session=fake_session)
check("the cost cap: at US$ 0.50 a session and a cap of 1.20, three sessions start (the third passes it) and the "
      "round stops, saying so", len(calls) == 3 and "cap reached" in buf.getvalue(), (len(calls), buf.getvalue()[-200:]))
calls.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ue.run(args(tmp / "zero", cases=["P1"], runs=3, max_cost_usd=0.0), session=fake_session)
check("a cap of 0 starts no session (it meant 'no cap')", len(calls) == 0 and "cap reached" in buf.getvalue(), len(calls))


def cut_session(plugin, work, dest, request, timeout):
    calls.append(work.name)
    dest.write_bytes(transcript([("skill", "econometrics:econometrics")], None).read_bytes())    # no result event
    return 1


calls.clear()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ue.run(args(tmp / "blind", cases=["P1", "P2"], runs=5, max_cost_usd=3.0), session=cut_session)
check("sessions that end without a cost (cut off): the round stops after two in a row and says the cap cannot be "
      "enforced (all 10 ran, whatever the cap)",
      len(calls) == 2 and "without a cost" in buf.getvalue(), (len(calls), buf.getvalue()[-300:]))
mixed = iter([cut_session, fake_session, cut_session, fake_session, fake_session, fake_session])
calls.clear()
with contextlib.redirect_stdout(io.StringIO()):
    ue.run(args(tmp / "mixed", cases=["P1"], runs=6, max_cost_usd=15.0), session=lambda *a_: next(mixed)(*a_))
check("  ... one session without a cost between sessions with one does not stop the round (6 of 6 ran)", len(calls) == 6, len(calls))
try:
    with contextlib.redirect_stdout(io.StringIO()):
        ue.run(args(out1), session=boom)
    refused = False
except SystemExit as e:
    refused = "new or empty folder" in str(e)
check("a results folder that is not empty is refused before any session", refused)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        ue.run(args(tmp / "unk", cases=["P9"]), session=boom)
    refused = False
except SystemExit as e:
    refused = "unknown case" in str(e)
check("an unknown case name is refused before any session", refused)

import shutil  # noqa: E402
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(ok)}/{len(ok)} checks passed")
sys.exit(0 if all(ok) else 1)
